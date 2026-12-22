"""LangGraph 主问答链：入口、FAQ、记忆、意图、检索、工具和生成。"""
from __future__ import annotations

import re
from typing import Annotated, TypedDict

from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage
from langgraph.config import get_stream_writer
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode

from base.config import config
from base.logger import logger
from tools_lib import query_score_line


class QAState(TypedDict, total=False):
    query: str
    source_filter: str | None
    session_id: str | None
    trace: dict
    history: list[dict]
    summary: str
    entry_route: str
    faq_answer: str
    need_rag: bool
    classification: dict
    rewrite: object
    retrieval_queries: list[str]
    documents: list
    contexts: list[str]
    context: str
    tool_result: str
    answer: str
    messages: Annotated[list[AnyMessage], add_messages]


GREETING_PATTERNS = (
    (r"^(你好|您好|hi|hello)", "你好！我是考研就业智能助手，专注考研择校、专业方向与就业答疑，很高兴为你服务！"),
    (r"^(你是谁|您是谁|你叫什么|你的名字|who are you)", "我是考研就业智能助手，你的考研与就业咨询助手，致力于提供考研政策和就业方向相关的解答！"),
    (r"^(在吗|在不在|有人吗)", "我在！我是考研就业智能助手，随时为你解答考研与就业问题！"),
    (r"^(干嘛呢|你在干嘛|做什么)", "我正在待命，随时为你解答考研与就业相关的问题！有什么我可以帮你的？"),
)
SCORE_DATA_REQUEST = re.compile(r"复试分数线|复试线|录取分数线|分数线|招生人数|招生名额")
SCHOOL_HINT = re.compile(r"大学|学院|研究院|研究生院|理工|师范|交通|科技|农大|医科|财经|政法|邮电|民族")


def _history_text(state):
    parts = []
    if state.get("summary"):
        parts.append("较早对话摘要：\n" + state["summary"])
    parts.extend(
        f"Q: {turn['question']}\nA: {turn['answer']}"
        for turn in state.get("history", [])
    )
    return "\n".join(parts) or "（无）"


def build_qa_graph(bm25, rag, mysql_client):
    """创建可复用图实例；模型和外部连接由应用生命周期持有。"""

    def load_memory(state: QAState):
        session_id = state.get("session_id")
        if not session_id:
            return {"history": [], "summary": ""}
        return {
            "history": mysql_client.fetch_recent_history(session_id),
            "summary": mysql_client.fetch_session_summary(session_id),
        }

    def route_request(state: QAState):
        query = state["query"].strip()
        for pattern, response in GREETING_PATTERNS:
            if re.match(pattern, query, re.IGNORECASE):
                if state.get("trace") is not None:
                    state["trace"].update({"layer": "greeting", "contexts": []})
                return {"entry_route": "greeting", "answer": response}
        if SCORE_DATA_REQUEST.search(query) and SCHOOL_HINT.search(query):
            if state.get("trace") is not None:
                state["trace"].update({"layer": "tool", "contexts": []})
            return {"entry_route": "tool"}
        return {"entry_route": "faq"}

    def route_entry(state: QAState):
        return state["entry_route"]

    def emit_fixed_answer(state: QAState):
        writer = get_stream_writer()
        answer = state.get("answer", "")
        if answer:
            writer(answer)
        return {"answer": answer}

    def faq_search(state: QAState):
        trace = state.get("trace")
        answer, need_rag = bm25.search(
            state["query"], subject=state.get("source_filter"), trace=trace
        )
        if trace is not None:
            trace.update({"layer": "faq" if answer else "rag", "contexts": []})
        return {"faq_answer": answer or "", "need_rag": need_rag}

    def route_faq(state: QAState):
        if state.get("faq_answer"):
            return "faq_answer"
        return "classify" if state.get("need_rag", True) else "no_answer"

    def no_answer(state: QAState):
        answer = "未找到答案，请联系人工客服。"
        return emit_fixed_answer({**state, "answer": answer})

    def faq_answer(state: QAState):
        writer = get_stream_writer()
        answer = state["faq_answer"]
        writer(answer)
        return {"answer": answer}

    def classify(state: QAState):
        classification = rag.classify_query(state["query"])
        if state.get("trace") is not None:
            state["trace"]["classification"] = classification
        if classification.get("intent"):
            scores = classification["intent"].get("scores", [])
            if state.get("trace") is not None:
                state["trace"]["intent_candidates"] = scores
        return {"classification": classification}

    def route_classification(state: QAState):
        category = state["classification"]["category"]
        if category == "待澄清":
            if state.get("trace") is not None:
                state["trace"].update({"layer": "clarification", "contexts": []})
            return "clarification"
        if category == "通用知识":
            return "answer"
        return "rewrite"

    def rewrite(state: QAState):
        result = rag.rewrite_query(
            state["query"], state.get("history"), state.get("summary", "")
        )
        queries = list(result.sub_queries[:3]) or [result.rewritten_query]
        if state.get("trace") is not None:
            state["trace"]["query_rewrite"] = {
                "original": result.original_query,
                "rewritten": result.rewritten_query,
                "enabled": rag.query_rewriter is not None,
                "sub_queries": list(result.sub_queries),
                "used_fallback": result.used_fallback,
                "latency_ms": round(result.latency_ms, 2),
            }
        return {"rewrite": result, "retrieval_queries": queries}

    def retrieve(state: QAState):
        documents = rag.retrieve_documents(
            state["retrieval_queries"],
            state["classification"],
            state.get("source_filter"),
            state.get("trace"),
        )
        return {"documents": documents}

    def format_context(state: QAState):
        documents = state.get("documents", [])
        contexts = rag.format_context(documents)
        context = "\n\n".join(contexts) if contexts else "未找到相关专业知识"
        trace = state.get("trace")
        if trace is not None:
            trace["category"] = "专业咨询"
            trace["contexts"] = contexts
            trace["formatted_contexts"] = contexts
        return {"contexts": contexts, "context": context}

    def stream_answer(state: QAState, scenario: str, prompt: str):
        writer = get_stream_writer()
        answer_parts = []
        try:
            for chunk in rag._get_generation_model(scenario).stream(prompt):
                if chunk.content:
                    text = str(chunk.content)
                    answer_parts.append(text)
                    writer(text)
        except Exception as exc:
            logger.exception("%s 场景生成失败: %s", scenario, exc)
            fallback = f"抱歉，处理出错，请联系客服：{config.CUSTOMER_SERVICE_PHONE}"
            answer_parts.append(fallback)
            writer(fallback)
        if not answer_parts:
            fallback = f"抱歉，暂时无法生成回答，请联系客服：{config.CUSTOMER_SERVICE_PHONE}"
            answer_parts.append(fallback)
            writer(fallback)
        return "".join(answer_parts)

    def tool_agent(state: QAState):
        classification = state.get("classification", {})
        scenario = "kb" if classification.get("category") == "专业咨询" else "general"
        context = state.get("context", "") if scenario == "kb" else "通用知识（未使用知识库）"
        user_prompt = rag.build_prompt(
            scenario, state["query"], state.get("history"),
            context=context, summary=state.get("summary", ""),
        )
        system_rules = rag_prompts_tool_system() + (
            "\nKB 回答只能依据给定证据，缺少依据时明确说明信息不足；"
            "对话历史只用于理解指代，不作为事实来源。"
            if scenario == "kb" else
            "\n当前为通用知识场景，不使用知识库内容。"
        )
        messages = [
            SystemMessage(content=system_rules),
            HumanMessage(content=user_prompt),
        ]
        writer = get_stream_writer()
        answer_parts = []
        response = None
        try:
            model = rag._get_generation_model(scenario).bind_tools([query_score_line])
            for chunk in model.stream(messages):
                response = chunk if response is None else response + chunk
                if chunk.content:
                    text = str(chunk.content)
                    answer_parts.append(text)
                    writer(text)
        except Exception as exc:
            logger.exception("主图生成节点失败: %s", exc)
            text = f"抱歉，处理出错，请联系客服：{config.CUSTOMER_SERVICE_PHONE}"
            writer(text)
            return {"answer": text, "messages": messages}

        if getattr(response, "tool_calls", None):
            source_text = state["query"] + "\n" + _history_text(state)
            missing = set()
            for call in response.tool_calls:
                args = call.get("args", {})
                for field in ("school", "major", "year"):
                    value = str(args.get(field, "")).strip()
                    evidence_text = state["query"] if field == "year" else source_text
                    if not value or value not in evidence_text:
                        missing.add(field)
            if missing:
                labels = {"school": "学校", "major": "专业或专业代码", "year": "明确年份"}
                answer = "请补充" + "、".join(labels[field] for field in ("school", "major", "year")
                                            if field in missing) + "，我再查询数据库。"
                writer(answer)
                if state.get("trace") is not None:
                    state["trace"].update({
                        "scenario": "tool", "tool_called": False,
                        "tool_clarification": sorted(missing), "contexts": [],
                    })
                return {"answer": answer}
            if state.get("trace") is not None:
                state["trace"].update({"scenario": "tool", "tool_called": True})
            tool_call_message = AIMessage(
                content=response.content or "",
                tool_calls=response.tool_calls,
            )
            return {"messages": messages + [tool_call_message], "scenario": "tool"}

        answer = "".join(answer_parts)
        if not answer:
            answer = f"抱歉，暂时无法生成回答，请联系客服：{config.CUSTOMER_SERVICE_PHONE}"
            writer(answer)
        if state.get("trace") is not None:
            state["trace"].update({
                "scenario": scenario, "tool_called": False,
                "category": classification.get("category"),
            })
        return {"answer": answer}

    def route_tool_agent(state: QAState):
        last = state.get("messages", [])[-1] if state.get("messages") else None
        return "tools" if last is not None and getattr(last, "tool_calls", None) else "save"

    def clarification(state: QAState):
        answer = state["classification"].get("clarification", "请补充你想了解的具体方向。")
        return emit_fixed_answer({**state, "answer": answer})

    def tool_final_answer(state: QAState):
        messages = state.get("messages", [])
        tool_results = [str(message.content) for message in messages
                        if message.type == "tool"]
        tool_result = "\n".join(tool_results) or "工具未返回可用数据。"
        prompt = rag.build_prompt(
            "tool", state["query"], state.get("history"),
            summary=state.get("summary", ""), tool_result=tool_result,
        )
        if state.get("trace") is not None:
            state["trace"].update({
                "scenario": "tool", "tool_called": True,
                "tool_result": tool_result, "contexts": [],
            })
        return {"answer": stream_answer(state, "tool", prompt)}

    def save(state: QAState):
        session_id = state.get("session_id")
        answer = state.get("answer", "")
        if not session_id or not answer:
            return {}
        updated_summary = state.get("summary", "")
        prior_turns = state.get("history", [])
        if (
            config.ENABLE_CONVERSATION_SUMMARY
            and mysql_client.summary_storage_available
            and len(prior_turns) >= 5
        ):
            try:
                updated_summary = rag.summarize_memory(updated_summary, prior_turns[0])
                if state.get("trace") is not None:
                    state["trace"]["summary_updated"] = True
            except Exception as exc:
                logger.warning("会话摘要失败，继续保留最近 5 轮: %s", exc)
                if state.get("trace") is not None:
                    state["trace"]["summary_updated"] = False
        mysql_client.update_session_history(
            session_id,
            state["query"],
            answer,
            summary=updated_summary if config.ENABLE_CONVERSATION_SUMMARY else None,
        )
        return {"summary": updated_summary}

    builder = StateGraph(QAState)
    builder.add_node("load_memory", load_memory)
    builder.add_node("route_request", route_request)
    builder.add_node("fixed_answer", emit_fixed_answer)
    builder.add_node("faq_search", faq_search)
    builder.add_node("faq_answer", faq_answer)
    builder.add_node("no_answer", no_answer)
    builder.add_node("classify", classify)
    builder.add_node("rewrite", rewrite)
    builder.add_node("retrieve", retrieve)
    builder.add_node("format_context", format_context)
    builder.add_node("tool_agent", tool_agent)
    builder.add_node("clarification", clarification)
    builder.add_node("tools", ToolNode([query_score_line]))
    builder.add_node("tool_final_answer", tool_final_answer)
    builder.add_node("save", save)

    builder.add_edge(START, "load_memory")
    builder.add_edge("load_memory", "route_request")
    builder.add_conditional_edges("route_request", route_entry, {
        "greeting": "fixed_answer", "faq": "faq_search", "tool": "tool_agent",
    })
    builder.add_edge("fixed_answer", "save")
    builder.add_conditional_edges("faq_search", route_faq, {
        "faq_answer": "faq_answer", "classify": "classify", "no_answer": "no_answer",
    })
    builder.add_edge("faq_answer", "save")
    builder.add_edge("no_answer", "save")
    builder.add_conditional_edges("classify", route_classification, {
        "clarification": "clarification",
        "answer": "tool_agent",
        "rewrite": "rewrite",
    })
    builder.add_edge("clarification", "save")
    builder.add_edge("rewrite", "retrieve")
    builder.add_edge("retrieve", "format_context")
    builder.add_edge("format_context", "tool_agent")
    builder.add_conditional_edges("tool_agent", route_tool_agent, {
        "tools": "tools", "save": "save",
    })
    builder.add_edge("tools", "tool_final_answer")
    builder.add_edge("tool_final_answer", "save")
    builder.add_edge("save", END)
    return builder.compile()


def rag_prompts_tool_system():
    from rag_qa.core.prompts import RAGPrompts
    return RAGPrompts.tool_agent_system_prompt(config.CUSTOMER_SERVICE_PHONE)

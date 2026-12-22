"""
RAG 智能问答主系统
功能：
1. 问题分类（通用知识 / 专业咨询）
2. 专业问题 → 向量库检索 + 重排序
3. 通用问题 → 直接回答
"""
import os
import re
from pathlib import Path

from langchain.chat_models import init_chat_model
from base.config import config
from base.logger import logger
from rag_qa.core.prompts import RAGPrompts
from rag_qa.core.query_classifier import QueryClassifier
from rag_qa.core.vector_store import VectorStore
from rag_qa.core.strategy_selector import StrategySelector
from rag_qa.core.query_rewrite import QueryRewriter
from rag_qa.core.multi_channel import MultiChannelRetriever
from rag_qa.core.intent_router import IntentRouter


class RAGSystem:
    """RAG 问答系统核心类"""

    def __init__(self, intent_cache=None):
        logger.info("初始化 RAG 智能问答系统...")

        # 1. 初始化问题分类器（BERT 微调模型）
        self.classifier = QueryClassifier()
        logger.info("问题分类器加载完成")

        # 2. 初始化向量存储（Milvus + BGE-M3 + Reranker）
        self.vector_store = VectorStore()
        self.multi_channel_retriever = MultiChannelRetriever(self.vector_store)
        self.intent_router = (
            IntentRouter(cache=intent_cache) if config.ENABLE_INTENT_ROUTER else None
        )
        self.strategy_selector = None
        logger.info("向量检索引擎加载完成")

        # 按回答场景惰性创建模型客户端，避免加载未使用的温度配置。
        self._generation_models = {}

        # 配置启用时构造查询改写客户端；部署可通过配置关闭。
        self.query_rewriter = QueryRewriter() if config.ENABLE_QUERY_REWRITE else None


    def generate_answer(self, query, source_filter=None, history=None, trace=None):
        """
        根据用户问题生成最终答案（核心入口）
        :param query: 用户问题
        :param source_filter: 学科过滤（可选）
        :param history: 最近若干轮对话历史
        :param trace: 可观测性出口（可选），传入一个 dict 会被回填：
                      category - 问题分类结果（'通用知识' / '专业咨询'）
                      contexts - 实际拼进 prompt 的上下文列表；空列表需结合
                                 category 区分「压根未检索」与「检索为空」
                      生产链路不传此参数，行为零改变。
        :return: 最终回答
        """
        if not query or len(query.strip()) == 0:
            return "请输入有效的问题~"

        # 获取历史记录, 拼接为字符串
        if history is None:
            history = []
        history_context = "\n".join([f"Q:{i['question']}\nA:{i['answer']}" for i in history])

        # ====================== 1. 问题分类 ======================
        classification = self.classifier.predict_with_confidence(query.strip())
        query_category = classification["category"]
        if trace is not None:
            trace["classification"] = dict(classification)
        logger.info(f"问题分类结果: [{query_category}] → {query}")

        # ====================== 2. 构建提示词 ======================
        if query_category == "通用知识":
            # 通用知识：无知识库，直接回答
            if trace is not None:
                trace["category"] = query_category
                trace["contexts"] = []   # 显式空：表示压根没走检索，区别于「检索为空」
            prompt = RAGPrompts.rag_prompt().format(
                context="通用知识",
                history=history_context,
                question=query,
                phone=config.CUSTOMER_SERVICE_PHONE
            )
            generation_scenario = "general"
        else:
            # 专业咨询：从 Milvus 混合检索 + 重排序
            logger.info("开始执行向量检索...")
            retrieval_query = query
            retrieval_queries = [query]
            if self.query_rewriter is not None:
                rewrite_result = self.query_rewriter.rewrite(query, history=history)
                retrieval_query = rewrite_result.rewritten_query
                retrieval_queries = list(rewrite_result.sub_queries[:3]) or [retrieval_query]
                if trace is not None:
                    trace["query_rewrite"] = {
                        "original": rewrite_result.original_query,
                        "rewritten": rewrite_result.rewritten_query,
                        "sub_queries": list(rewrite_result.sub_queries),
                        "used_fallback": rewrite_result.used_fallback,
                        "latency_ms": round(rewrite_result.latency_ms, 2),
                    }
                logger.info(
                    "检索查询改写完成 fallback=%s 子问题数=%s",
                    rewrite_result.used_fallback,
                    len(rewrite_result.sub_queries),
                )

            if config.ENABLE_CONFIDENCE_ROUTING:
                documents = self.multi_channel_retriever.retrieve(
                    query=retrieval_queries,
                    category=query_category,
                    confidence=classification["confidence"],
                    source_filter=source_filter,
                    source=classification["source"],
                    trace=trace,
                )
            else:
                # 原策略选择器保留为默认基线与消融实验路径。
                ss = StrategySelector(vector_store=self.vector_store)
                documents = ss.strategy_select(query=retrieval_query, source_filter=source_filter)

            if trace is not None:
                # 此处记录的 documents 与下方拼进 {context} 的是同一批，
                # 保证评估指标对齐「真实送进 LLM 的上下文」
                trace["category"] = query_category
                trace["contexts"] = [doc.page_content for doc in documents] if documents else []

            if documents:
                # 元数据来自实际入库字段；不把 ingestion timestamp 伪装成知识有效年份。
                formatted_contexts = []
                for index, doc in enumerate(documents, start=1):
                    metadata = doc.metadata or {}
                    source_name = metadata.get("source")
                    timestamp = metadata.get("timestamp")
                    details = [str(value) for value in (source_name, timestamp)
                               if value and value != "unknown"]
                    header = f"【证据 {index}" + (f"｜数据源：{' / '.join(details)}" if details else "") + "】"
                    formatted_contexts.append(f"{header}\n{doc.page_content}")
                context = "\n\n".join(formatted_contexts)
                if trace is not None:
                    trace["formatted_contexts"] = formatted_contexts
                    trace["contexts"] = formatted_contexts
                logger.info(f"检索到 {len(documents)} 条有效参考内容")
            else:
                logger.warning("向量库未检索到相关内容")
                context = "未找到相关专业知识"

            # 构建 RAG 提示词
            prompt_version = "v2" if config.ENABLE_STRICT_KB_GROUNDING else None
            prompt = RAGPrompts.rag_prompt(version=prompt_version).format(
                context=context,
                history=history_context,
                question=query,
                phone=config.CUSTOMER_SERVICE_PHONE,
            )
            generation_scenario = "kb"

        logger.debug(f"最终发送大模型提示词: {prompt[:300]}...")

        # ====================== 3. 调用大模型生成答案 ======================
        try:
            # 流式返回
            for chunk in self._get_generation_model(generation_scenario).stream(prompt):
                if chunk.content:
                    yield chunk.content

        except Exception as e:
            logger.error(f"LLM 流式错误: {e}")
            yield f"抱歉，处理出错，请联系客服：{config.CUSTOMER_SERVICE_PHONE}"

    def _get_generation_model(self, scenario):
        """按场景缓存生成客户端，避免共享 mutable temperature 状态。"""
        if scenario not in self._generation_models:
            generation_params = {
                "kb": (config.KB_TEMPERATURE, config.KB_TOP_P),
                "tool": (config.TOOL_TEMPERATURE, config.TOOL_TOP_P),
                "general": (config.GENERAL_TEMPERATURE, config.GENERAL_TOP_P),
                "intent": (config.KB_TEMPERATURE, config.KB_TOP_P),
                "summary": (config.KB_TEMPERATURE, config.KB_TOP_P),
            }
            temperature, top_p = generation_params.get(scenario, (0.1, 1.0))
            self._generation_models[scenario] = init_chat_model(
                model=config.LLM_MODEL,
                model_provider="openai",
                api_key=config.LLM_API_KEY,
                base_url=config.LLM_BASE_URL,
                temperature=temperature,
                top_p=top_p,
            )
        return self._generation_models[scenario]

    def classify_query(self, query):
        """优先使用意图树；无匹配或失败时回退到原 BERT 分类器。"""
        if self.intent_router is not None:
            intent = self.intent_router.route(query)
            if intent.get("ambiguous"):
                candidates = intent["scores"][:2]
                clarification = (
                    f"你想了解“{candidates[0]['path']}”，还是“{candidates[1]['path']}”？"
                    "请补充一个方向，我再为你查找。"
                )
                return {
                    "category": "待澄清",
                    "confidence": candidates[0]["score"],
                    "source": "intent_tree",
                    "intent": intent,
                    "clarification": clarification,
                }
            if intent.get("matched"):
                best = intent["scores"][0]
                return {
                    "category": "专业咨询",
                    "confidence": best["score"],
                    "source": "intent_tree",
                    "intent": intent,
                    "source_filter": intent.get("source_filter"),
                    "effective_year": self._extract_effective_year(query),
                }
        classification = self.classifier.predict_with_confidence(query)
        return {**classification, "intent": None}

    def rewrite_query(self, query, history=None, summary=""):
        if self.query_rewriter is None:
            from rag_qa.core.query_rewrite import RewriteResult
            return RewriteResult(query, query, (query,))
        return self.query_rewriter.rewrite(query, history, summary)

    def retrieve_documents(self, queries, classification, source_filter=None, trace=None):
        effective_year = None
        if config.ENABLE_CLASSIFICATION_FILTERS:
            source_filter = source_filter or classification.get("source_filter")
            effective_year = classification.get("effective_year")
        if config.ENABLE_CONFIDENCE_ROUTING:
            return self.multi_channel_retriever.retrieve(
                query=queries,
                category=classification["category"],
                confidence=classification["confidence"],
                source_filter=source_filter,
                source=classification["source"],
                effective_year=effective_year,
                trace=trace,
            )
        experiment_strategy = os.environ.get("EXPERIMENT_STRATEGY", "").strip().lower()
        if experiment_strategy in {"auto", "hyde", "subquery"} and not config.ENABLE_CLASSIFICATION_FILTERS:
            if self.strategy_selector is None:
                self.strategy_selector = StrategySelector(vector_store=self.vector_store)
            query = queries[0] if isinstance(queries, (list, tuple)) else queries
            return self.strategy_selector.strategy_select(query=query, source_filter=source_filter)
        elif experiment_strategy in {"auto", "hyde", "subquery"}:
            logger.warning("分类过滤启用时跳过旧策略选择器，避免绕过 effective_year 条件")
        if isinstance(queries, str):
            queries = [queries]
        return self.multi_channel_retriever.retrieve_explicit_queries(
            queries, source_filter=source_filter, effective_year=effective_year, trace=trace
        )

    @staticmethod
    def _extract_effective_year(query):
        """只接受问题中明确的四位年份，不把入库时间推断成有效年份。"""
        match = re.search(r"\b(20\d{2})\s*年?\b", query or "")
        return match.group(1) if match else None

    @staticmethod
    def format_context(documents):
        groups = {}
        for doc in documents:
            query = (doc.metadata or {}).get("retrieval_query") or ""
            groups.setdefault(query, []).append(doc)
        multi_query = len([key for key in groups if key]) > 1
        formatted = []
        index = 0
        for retrieval_query, group_docs in groups.items():
            if multi_query:
                formatted.append(f"### 子问题：{retrieval_query or '原始问题'}")
            for doc in group_docs:
                index += 1
                metadata = doc.metadata or {}
                file_path = metadata.get("file_path")
                details = [str(value) for value in (
                    metadata.get("source"), metadata.get("effective_year"),
                    metadata.get("doc_type"), Path(file_path).name if file_path else None,
                ) if value and value != "unknown"]
                header = f"【证据 {index}" + (
                    f"｜{' / '.join(details)}" if details else ""
                ) + "】"
                formatted.append(f"{header}\n{doc.page_content}")
        return formatted

    def build_prompt(self, scenario, question, history, context="", summary="", tool_result=""):
        history_context = []
        if summary:
            history_context.append("较早对话摘要：\n" + summary)
        history_context.extend(
            f"Q:{turn['question']}\nA:{turn['answer']}" for turn in (history or [])
        )
        history_text = "\n".join(history_context)
        if scenario == "tool":
            return RAGPrompts.tool_answer_prompt().format(
                history=history_text or "（无）",
                question=question,
                tool_result=tool_result,
            )
        version = "v2" if scenario == "kb" and config.ENABLE_STRICT_KB_GROUNDING else None
        return RAGPrompts.rag_prompt(version=version).format(
            context=context if scenario == "kb" else "通用知识（未使用知识库）",
            history=history_text or "（无）",
            question=question,
            phone=config.CUSTOMER_SERVICE_PHONE,
        )

    def summarize_memory(self, previous_summary, old_turn):
        prompt = RAGPrompts.summarize_prompt().format(
            summary=previous_summary or "（无）",
            turns=f"Q: {old_turn['question']}\nA: {old_turn['answer']}",
        )
        response = self._get_generation_model("summary").invoke(prompt)
        summary = str(response.content or "").strip()
        if not summary:
            raise ValueError("对话摘要模型返回空内容")
        return summary[:200]


if __name__ == '__main__':
    # 测试 RAG 主系统
    rag_system = RAGSystem()

    # 测试三种策略都会自动走
    #answer = rag_system.generate_answer(query="AI智能应用学科的课程目录是怎样的")# 直接检索
    #answer = rag_system.generate_answer(query="人工智能学科和AI智能应用学科区别是什么") # 子查询检索
    answer = rag_system.generate_answer(query="人工智能学科在教育领域的应用有哪些？")# 假设问题检索
    print(answer)

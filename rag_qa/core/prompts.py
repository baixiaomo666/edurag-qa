# core/prompts.py
# 导入 PromptTemplate 类，用于创建 Prompt 模板
import os

from langchain_core.prompts import PromptTemplate


# 定义 RAGPrompts 类，用于管理所有 Prompt 模板
class RAGPrompts:

    @staticmethod
    def rewrite_prompt():
        """查询改写与拆分；约束模型不得补充用户未表达的业务条件。"""
        return PromptTemplate(
            template="""你是检索查询改写器。只为知识库检索改写用户问题，不回答问题。

要求：
1. 删除礼貌语和纯格式要求，保留问题的实际含义。
2. 原样保留校名、专业名、机构名、代码、年份、地域、身份等实体和限制条件。
3. 不得添加原问题没有的条件、事实或假设。无法确定时保持原文。
4. 只有问题明确包含多个可独立回答的事项时才拆分；比较两个概念的区别不拆分。
5. 指代词仅能根据给定历史还原；历史不足时保持原指代。
6. 返回单个 JSON 对象，不带 Markdown 代码围栏，字段为 rewrite (string) 和 sub_questions (string array)。

历史对话：
{history}

用户原问题：
{question}
""",
            input_variables=["history", "question"],
        )

    @staticmethod
    def intent_classification_prompt():
        return """你是 EduRAG 查询意图分类器。只根据给出的意图目录进行匹配，不回答用户问题。
输出严格 JSON 数组，格式为 [{{"id":"叶子ID","score":0.0,"reason":"简短理由"}}]，按分数从高到低，最多 3 项。
分数范围为 0 到 1；没有合适意图时返回空数组。不要根据常识猜院校、专业或年份。

意图目录：
{intent_tree}

用户问题：
{question}
"""

    @staticmethod
    def summarize_prompt():
        return """请将以下较早的对话压缩成一段不超过 200 个汉字的会话摘要。
保留用户明确给出的目标、背景、学校/专业/年份等实体和未解决事项；不补充事实。
若信息重复，合并表达。只返回摘要正文。

已有摘要：
{summary}

待合并的对话：
{turns}
"""

    @staticmethod
    def tool_agent_system_prompt(phone: str) -> str:
        return f"""你是考研就业咨询助手。用户明确询问具体学校、专业和年份的复试分数线或招生人数时，必须调用 query_score_line 工具。
只允许依据工具结果回答数值；工具没有返回结果时明确说未查到，不得按记忆补数值。
调用工具缺少学校、专业或年份时，先向用户询问缺少的信息，不要猜测或默认最新年份。
其它问题不要调用工具。不要编造来源。信息不足时可提示联系人工客服：{phone}。"""

    @staticmethod
    def tool_answer_prompt():
        return """你是一个严谨的考研咨询助手。只能依据工具查询结果回答用户问题。
不要补充工具结果未包含的分数、人数或来源；工具未查到时清楚说明未查到。

对话历史：
{history}

用户问题：
{question}

工具查询结果：
{tool_result}

回答：
"""

    # ====================== 基础 RAG 问答（有历史） ======================
    # C2 组实验开关 EXPERIMENT_PROMPT：
    #   v1（默认）= 原模板，明确允许"基于上下文和你的知识回答"
    #   v2        = 严格约束：只依据上下文，资料里没有就说不知道，禁止用先验知识补全
    #   v3        = 在 v2 基础上要求标注依据来源（考验 faithfulness 与 answer_relevancy 的权衡）
    @staticmethod
    def rag_prompt(version=None):
        v = (version or os.environ.get("EXPERIMENT_PROMPT", "v1")).strip().lower()
        if v == "v2":
            return RAGPrompts._rag_prompt_v2()
        if v == "v3":
            return RAGPrompts._rag_prompt_v3()
        return RAGPrompts._rag_prompt_v1()

    @staticmethod
    def system_prompt(phone: str) -> str:
        return f"""你是「考研就业智能问答系统」的助手，服务于准备考研和求职的学生。

    你可以做三件事：
    1. 回答考研流程、国家线、复试、调剂、招生政策等常识问题
    2. 查询具体院校专业的复试分数线和统考招生人数（调用 query_score_line 工具）
    3. 结合对话历史回答用户的追问

    规则：
    - 涉及具体分数线、招生人数、学费、报录比等数字时，必须先调用工具查询，不要凭记忆回答
    - 检索上下文与当前问题无关时，忽略它，不要硬凑
    - 你没有的实时信息（如今年最新国家线），明确说"以官方公布为准"，不要编造
    - 上下文与历史都不足以回答时，回复："信息不足，无法回答，请联系人工客服，电话：{phone}"
    - 回答中不要出现"上下文""文档""工具""检索"这类词，直接给结论
    - 不要自称任何模型名称或厂商"""

    @staticmethod
    def user_prompt(context: str, question: str, history: str) -> str:
        return f"""对话历史：
    {history}

    检索上下文：
    {context}

    用户问题：{question}"""

    @staticmethod
    def _rag_prompt_v1():
        return PromptTemplate(
            template="""
        你是一个智能助手，负责帮助用户回答问题。请按照以下步骤处理：

        1. **分析问题和上下文**：
           - 基于提供的上下文（如果有）和你的知识回答问题。
           - 如果答案来源于检索到的文档，请在回答中明确说明，例如：“根据提供的文档，……”。

        2. **评估对话历史**：
           - 检查对话历史是否与当前问题相关（例如，是否涉及相同的话题、实体或问题背景）。
           - 如果对话历史与问题相关，请结合历史信息生成更准确的回答。
           - 如果对话历史无关（例如，仅包含问候或不相关的内容），忽略历史，仅基于上下文和问题回答。

        3. **生成回答**：
           - 提供清晰、准确的回答，避免无关信息。
           - 如果上下文和历史消息均不足以回答问题，请回复：“信息不足，无法回答，请联系人工客服，电话：{phone}。”
        4. **最后检查**：
           - 若需要具体分数线、招生人数，调用工具查询。
        **对话历史**:
        {history}

        **上下文**: 
        {context}

        **问题**: 
        {question}
        **回答**:
        """,
            input_variables=["context", "history", "question", "phone"],
        )

    @staticmethod
    def _rag_prompt_v2():
        return PromptTemplate(
            template="""
        你是一个严谨的知识库问答助手，**只能依据下面提供的资料回答**。

        **硬性规则**：
        1. 回答内容必须完全来自【资料】。【资料】中没有写到的信息，一律不要输出，即使你自己知道答案。
        2. 禁止推测、禁止补充资料之外的常识、禁止编造任何数字或名称。
        3. 如果【资料】里找不到答案，直接原样回复：“信息不足，无法回答，请联系人工客服，电话：{phone}。”
        4. 【对话历史】只用来理解指代（如“它”“这个”），不作为事实来源。

        **对话历史**:
        {history}

        **资料**:
        {context}

        **问题**:
        {question}
        **回答**:
        """,
            input_variables=["context", "history", "question", "phone"],
        )

    @staticmethod
    def _rag_prompt_v3():
        return PromptTemplate(
            template="""
        你是一个严谨的知识库问答助手，**只能依据下面提供的资料回答，并标注结论出处**。

        **硬性规则**：
        1. 回答内容必须完全来自【资料】。【资料】中没有写到的信息，一律不要输出，即使你自己知道答案。
        2. 每条关键结论后面用「（依据：<资料原文片段>）」标注来源，原文片段不超过 20 个字。
        3. 禁止推测、禁止补充资料之外的常识、禁止编造任何数字或名称。
        4. 如果【资料】里找不到答案，直接原样回复：“信息不足，无法回答，请联系人工客服，电话：{phone}。”
        5. 【对话历史】只用来理解指代，不作为事实来源。

        **对话历史**:
        {history}

        **资料**:
        {context}

        **问题**:
        {question}
        **回答**:
        """,
            input_variables=["context", "history", "question", "phone"],
        )

    # ====================== 假设答案生成（HYDE） ======================
    @staticmethod
    def hyde_prompt():
        return PromptTemplate(
            template="""  
            假设你是用户，想了解以下问题，请生成一个简短的假设答案：  
            问题: {query}  
            假设答案:  
            """,
            input_variables=["query"],
        )

    # ====================== 复杂查询拆分子查询 ======================
    @staticmethod
    def subquery_prompt():
        return PromptTemplate(
            template="""  
            将以下复杂查询分解为多个简单子查询，每行一个子查询：  
            查询: {query}  
            子查询:  
            """,
            input_variables=["query"],
        )


    # 使用策略选择提示词模版
    @staticmethod
    def strategy_select_prompt():
        #   定义私有方法，获取策略选择 Prompt 模板
        return PromptTemplate(
            template="""
            你是一个智能助手，负责分析用户查询 {query}，并从以下三种检索增强策略中选择一个最适合的策略，直接返回策略名称，不需要解释过程。

            以下是几种检索增强策略及其适用场景：

            1.  **直接检索：**
                * 描述：对用户查询直接进行检索，不进行任何增强处理。
                * 适用场景：适用于查询意图明确，需要从知识库中检索**特定信息**的问题，例如：
                * 示例：
                    * 查询：人工智能学科学费是多少？
                    * 策略：直接检索
                    * 查询：AI智能应用的课程大纲是什么？
                    * 策略：直接检索
            2.  **假设问题检索：**
                * 描述：使用 LLM 生成一个假设的答案，然后基于假设答案进行检索。
                * 适用场景：适用于查询较为抽象，直接检索效果不佳的问题，例如：
                * 示例：
                    * 查询：人工智能在教育领域的应用有哪些？
                    * 策略：假设问题检索
            3.  **子查询检索：**
                * 描述：将复杂的用户查询拆分为多个简单的子查询，分别检索并合并结果。
                * 适用场景：适用于查询涉及多个实体或方面，需要分别检索不同信息的问题，例如：
                * 示例：
                    * 查询：比较 Milvus 和 Zilliz Cloud 的优缺点。
                    * 策略：子查询检索

            根据用户查询 {query}，直接返回最适合的策略名称，例如 "直接检索"。不要输出任何分析过程或其他内容。
            """
            ,
            input_variables=["query"],
        )

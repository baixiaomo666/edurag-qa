# base/config.py
import configparser
import json
import os

# 获取项目根目录
"""
integrated_qa_system      # 🎯项目根目录
└── base
    ├── __init__.py
    └── config.py        # 当前文件
├── config.ini
"""
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class Config:
    # 初始化配置，加载 config.ini 文件
    def __init__(self, config_file='config.ini'):
        # 拼接绝对路径
        self.config_path = os.path.join(BASE_DIR, config_file)

        # 创建配置解析器
        self.config = configparser.ConfigParser()
        # 读取配置文件
        self.config.read(self.config_path, encoding='utf-8')

        # MySQL 配置
        self.MYSQL_HOST = self.config.get('mysql', 'host', fallback='localhost')  # MySQL 主机地址
        self.MYSQL_USER = self.config.get('mysql', 'user', fallback='root')  # MySQL 用户名
        self.MYSQL_PASSWORD = self.config.get('mysql', 'password', fallback='root')  # MySQL 密码
        self.MYSQL_DATABASE = self.config.get('mysql', 'database', fallback='subjects_kg')  # MySQL 数据库名
        self.MYSQL_QA_TABLE = self.config.get('mysql', 'qa_table', fallback='jpkb')  # FAQ 题库表名

        # Redis 配置
        self.REDIS_HOST = self.config.get('redis', 'host', fallback='localhost')  # Redis 主机地址
        self.REDIS_PORT = self.config.getint('redis', 'port', fallback=6379)  # Redis 端口
        # self.REDIS_PASSWORD = self.config.get('redis', 'password', fallback='123456')       # Redis 密码
        self.REDIS_DB = self.config.getint('redis', 'db', fallback=0)  # Redis 数据库编号

        # 日志配置
        self.LOG_FILE = self.config.get('logger', 'log_file', fallback='logs/app.log')  # 日志文件路径


        # ===================== Milvus 向量库配置 =====================
        self.MILVUS_URI = os.getenv(
            "MILVUS_URI",
            os.getenv("MILVUS_PORT", self.config.get("milvus", "uri", fallback="http://localhost:19530")),
        )
        self.MILVUS_DATABASE_NAME = os.getenv("MILVUS_DATABASE_NAME", self.config.get("milvus", "database_name", fallback="itcast"))
        self.MILVUS_COLLECTION_NAME = os.getenv("MILVUS_COLLECTION_NAME", self.config.get("milvus", "collection_name", fallback="edurag"))
        self.MILVUS_SEARCH_TIMEOUT_SECONDS = self.config.getfloat(
            "milvus", "search_timeout_seconds", fallback=5.0
        )

        # ===================== LLM 大模型配置 =====================
        self.LLM_MODEL = self.config.get("llm", "model", fallback="deepseek-v4-flash")
        self.LLM_API_KEY= os.getenv("DEEPSEEK_API_KEY", self.config.get("llm", "llm_api_key"))
        self.LLM_BASE_URL= os.getenv("DEEPSEEK_BASE_URL",self.config.get("llm", "llm_base_url", fallback="https://api.deepseek.com"))

        # 模型路径可由环境变量覆盖，支持本地开发、容器挂载与不同部署环境。
        self.BGE_M3_MODEL_PATH = os.getenv(
            "BGE_M3_MODEL_PATH",
            self.config.get("models", "bge_m3_path", fallback=r"D:\Program\Develop\bge-m3"),
        )
        self.BGE_RERANKER_MODEL_PATH = os.getenv(
            "BGE_RERANKER_MODEL_PATH",
            self.config.get("models", "bge_reranker_path", fallback=r"D:\Program\Develop\bge-reranker-large"),
        )
        self.BERT_CLASSIFIER_MODEL_PATH = os.getenv(
            "BERT_QUERY_CLASSIFIER_MODEL_PATH",
            self.config.get("models", "bert_classifier_path", fallback=r"D:\Program\Develop\bert_query_classifier"),
        )

        # ===================== 检索分块参数 =====================
        self.PARENT_CHUNK_SIZE = self.config.getint("retrieval", "parent_chunk_size", fallback=1200)
        self.CHILD_CHUNK_SIZE = self.config.getint("retrieval", "child_chunk_size", fallback=300)
        self.CHUNK_OVERLAP = self.config.getint("retrieval", "chunk_overlap", fallback=50)
        self.RETRIEVAL_K = self.config.getint("retrieval", "retrieval_k", fallback=3)
        self.CANDIDATE_M = self.config.getint("retrieval", "candidate_m", fallback=2)

        # RAG 改进默认启用；部署环境可在 config.ini 中按需关闭单项能力。
        self.ENABLE_QUERY_REWRITE = self.config.getboolean(
            "rag", "enable_query_rewrite", fallback=True
        )
        self.QUERY_REWRITE_TIMEOUT_SECONDS = self.config.getfloat(
            "rag", "query_rewrite_timeout_seconds", fallback=3.0
        )
        self.ENABLE_CONFIDENCE_ROUTING = self.config.getboolean(
            "rag", "enable_confidence_routing", fallback=True
        )
        self.ROUTING_PARALLEL_THRESHOLD = self.config.getfloat(
            "rag", "routing_parallel_threshold", fallback=0.60
        )
        self.ROUTING_DIRECTED_THRESHOLD = self.config.getfloat(
            "rag", "routing_directed_threshold", fallback=0.85
        )
        self.MULTI_CHANNEL_TOP_K = self.config.getint(
            "rag", "multi_channel_top_k", fallback=max(self.RETRIEVAL_K, 6)
        )
        self.ENABLE_STRICT_KB_GROUNDING = self.config.getboolean(
            "rag", "strict_kb_grounding", fallback=True
        )
        self.ENABLE_INTENT_ROUTER = self.config.getboolean(
            "rag", "enable_intent_router", fallback=True
        )
        self.ENABLE_CLASSIFICATION_FILTERS = self.config.getboolean(
            "rag", "enable_classification_filters", fallback=True
        )
        self.ENABLE_CONVERSATION_SUMMARY = self.config.getboolean(
            "rag", "enable_conversation_summary", fallback=True
        )
        self.INTENT_MIN_SCORE = self.config.getfloat(
            "rag", "intent_min_score", fallback=0.35
        )
        self.INTENT_AMBIGUITY_RATIO = self.config.getfloat(
            "rag", "intent_ambiguity_ratio", fallback=0.80
        )
        self.INTENT_CACHE_TTL_SECONDS = self.config.getint(
            "rag", "intent_cache_ttl_seconds", fallback=3600
        )
        self.KB_TEMPERATURE = self.config.getfloat("rag", "kb_temperature", fallback=0.0)
        self.KB_TOP_P = self.config.getfloat("rag", "kb_top_p", fallback=1.0)
        self.TOOL_TEMPERATURE = self.config.getfloat("rag", "tool_temperature", fallback=0.3)
        self.TOOL_TOP_P = self.config.getfloat("rag", "tool_top_p", fallback=0.8)
        self.GENERAL_TEMPERATURE = self.config.getfloat("rag", "general_temperature", fallback=0.7)
        self.GENERAL_TOP_P = self.config.getfloat("rag", "general_top_p", fallback=1.0)
        self.POSTPROCESS_ORDER = tuple(
            item.strip().lower()
            for item in self.config.get(
                "rag", "postprocess_order",
                fallback="deduplicate,normalize,rerank,truncate",
            ).split(",")
            if item.strip()
        )
        if not (
            0.0 <= self.ROUTING_PARALLEL_THRESHOLD
            <= self.ROUTING_DIRECTED_THRESHOLD <= 1.0
        ):
            raise ValueError(
                "RAG 路由阈值必须满足 0 <= routing_parallel_threshold "
                "<= routing_directed_threshold <= 1"
            )
        if self.QUERY_REWRITE_TIMEOUT_SECONDS <= 0:
            raise ValueError("query_rewrite_timeout_seconds 必须大于 0")
        if self.MILVUS_SEARCH_TIMEOUT_SECONDS <= 0:
            raise ValueError("milvus.search_timeout_seconds 必须大于 0")
        if self.MULTI_CHANNEL_TOP_K < self.CANDIDATE_M:
            raise ValueError("multi_channel_top_k 不能小于 candidate_m")
        if not (0.0 <= self.INTENT_MIN_SCORE <= 1.0):
            raise ValueError("intent_min_score 必须在 [0, 1] 范围内")
        if not (0.0 <= self.INTENT_AMBIGUITY_RATIO <= 1.0):
            raise ValueError("intent_ambiguity_ratio 必须在 [0, 1] 范围内")
        if self.INTENT_CACHE_TTL_SECONDS <= 0:
            raise ValueError("intent_cache_ttl_seconds 必须大于 0")
        if set(self.POSTPROCESS_ORDER) != {"deduplicate", "normalize", "rerank", "truncate"} or len(self.POSTPROCESS_ORDER) != 4:
            raise ValueError(
                "postprocess_order 必须且仅能包含 deduplicate, normalize, rerank, truncate 各一次"
            )
        for name, temperature in (
            ("kb_temperature", self.KB_TEMPERATURE),
            ("tool_temperature", self.TOOL_TEMPERATURE),
            ("general_temperature", self.GENERAL_TEMPERATURE),
        ):
            if not 0.0 <= temperature <= 2.0:
                raise ValueError(f"{name} 必须在 [0, 2] 范围内")
        for name, top_p in (
            ("kb_top_p", self.KB_TOP_P),
            ("tool_top_p", self.TOOL_TOP_P),
            ("general_top_p", self.GENERAL_TOP_P),
        ):
            if not 0.0 < top_p <= 1.0:
                raise ValueError(f"{name} 必须在 (0, 1] 范围内")

        # ===================== FAQ 关键词层参数 =====================
        # 置信阈值：全库 softmax 的分母随题库规模变化，同一数值在不同题库下含义不同，
        # 必须可配置并随题库重新标定（见项目根 _calibrate_faq.py）
        self.FAQ_THRESHOLD = self.config.getfloat("retrieval", "faq_threshold", fallback=0.66)
        # 题库快照与单条答案的缓存 TTL（秒），避免题库更新后旧快照/旧答案长期生效
        self.FAQ_SNAPSHOT_TTL = self.config.getint("retrieval", "faq_snapshot_ttl", fallback=3600)
        self.ANSWER_CACHE_TTL = self.config.getint("retrieval", "answer_cache_ttl", fallback=3600)

        # ===================== 应用业务配置 =====================
        try:
            self.VALID_SOURCES = json.loads(
                self.config.get("app", "valid_sources", fallback='["ai","java","test","ops","bigdata"]')
            )
        except json.JSONDecodeError as exc:
            raise ValueError("app.valid_sources 必须是合法 JSON 数组") from exc
        if not isinstance(self.VALID_SOURCES, list) or not self.VALID_SOURCES or not all(
            isinstance(source, str) and source.strip() for source in self.VALID_SOURCES
        ):
            raise ValueError("app.valid_sources 必须是非空字符串组成的 JSON 数组")
        self.CUSTOMER_SERVICE_PHONE = self.config.get("app", "customer_service_phone", fallback="13800138001")

# 单例模式：全局只加载一次配置
config = Config()

if __name__ == '__main__':
    print("MySQL 主机:", config.MYSQL_HOST)
    print("Redis 端口:", config.REDIS_PORT)
    print("日志路径:", config.LOG_FILE)

# RAG 检索链路改造与运行说明

## 当前改造

| 能力 | 当前实现 | 默认状态 |
|---|---|---|
| 查询改写 | 术语 JSON 映射、保留原问题、结构化 JSON 解析、异常回退、延迟 trace | 默认开启 |
| 分类置信度 | BERT softmax 概率与判定来源；人工覆盖项单独标识 | 仅观测 |
| LangGraph 主链 | FAQ、意图分类、检索、工具调用、生成、历史摘要与保存均由 StateGraph 编排 | 主路径 |
| 意图树 | 考研、计算机、就业三级意图树；Redis 缓存分类；相近叶子触发澄清；失败回退 BERT | 开启 |
| 分数线工具 | LangChain tool + LangGraph ToolNode；缺参数时要求补充，查无数据时不生成数字 | 按模型工具调用 |
| 多通道 | 全局检索、显式 source 定向检索、置信度路由、通道并行、去重归一化、统一 rerank | 默认开启 |
| 证据格式 | 证据编号、学科、有效年份、文件类型、文件路径；改写多查询按子问题分组 | 专业咨询启用 |
| KB 生成 | 仅依据证据回答；资料不足时按客服兜底文案回答；温度 0、top-p 1 | 开启 |
| 通用知识生成 | 不拼知识库证据；温度 0.7、top-p 1 | 当前通用分支 |
| 模型部署配置 | BGE-M3、reranker、BERT 路径支持配置文件和环境变量 | 可选 |

分类分数尚未经统计校准，0.60/0.85 是可配置的路由阈值，不代表校准概率。当前按用户要求默认启用该路由；部署后应持续观测各路由命中率、误过滤率、召回和延迟，并按评测结果调整阈值。

## 配置

将下列内容放入 `config.ini` 的 `[rag]` 区域。`config.example.ini` 提供完整示例。

```ini
[rag]
enable_query_rewrite = true
query_rewrite_timeout_seconds = 3
enable_confidence_routing = true
routing_parallel_threshold = 0.60
routing_directed_threshold = 0.85
multi_channel_top_k = 6
strict_kb_grounding = true
```

`enable_classification_filters` 默认开启。意图树匹配结果可提供学科 `source`，问题中的明确 20xx 年可提供 `effective_year`；用户传入的 `source_filter` 优先。BERT 的二分类标签不会映射成学科。年份必须来自人工审核清单，入库时间戳不会当作有效年份。缺少有效年份的文档不会通过年份条件命中。

### 元数据补录与重入库

在文档根目录放置 `document_metadata.json`，键为相对根目录的文件路径。例如：

```json
{
  "kaoyan_data/复试/示例政策.pdf": {"effective_year": "2026"},
  "cs_data/招生/某校招生目录.pdf": {"effective_year": "2027"}
}
```

`source` 从学科目录名（如 `kaoyan_data`）读取；`doc_type`、`file_path` 由导入器写入。对不适用年份或无法核实的文档省略 `effective_year`。确认清单后执行：

```powershell
python scripts/reindex_documents.py rag_qa/data
```

脚本对当前配置的 Milvus collection 执行 upsert，不会清空 collection。启用年份过滤前应完成元数据补录、重入库并检查年份字段覆盖率。如部署所用 Milvus 对历史记录查询动态字段有限制，先创建新 collection、重入库并切换配置。可通过 `enable_classification_filters = false` 暂停分类过滤。

意图树仅负责分类路由，主题 prompt 片段暂不启用。

保留现有 `EXPERIMENT_STRATEGY` 作为旧检索链的对照开关。可通过 `enable_confidence_routing` 对照多通道路由与显式查询检索；关闭新链路时仍使用原策略选择器。

## 建议评测顺序

1. 复现旧检索基线：关闭意图树、严格 KB Prompt、改写和置信度路由，并设置 `EXPERIMENT_STRATEGY=auto`；保存 `eval_runs/` 原始结果。
2. 以默认配置运行完整链路，采集改写前后问题、各通道路由、P50/P95 延迟和 RAGAS 指标。
3. 使用已标注的 `source_filter` 样本比较全局、定向和并行组的召回、错误过滤率及延迟。
4. 检查知识库严格提示词的 faithfulness、answer_relevancy 和无证据样本拒答率；按结果调整阈值或单项开关。

旧策略选择器只在显式设置 `EXPERIMENT_STRATEGY=auto|hyde|subquery` 时进入主图；未设置该变量时主图直接检索，不再串行调用 LLM 选择策略。

`MultiChannelRetriever` 通过有界线程池并行调用现有同步 Milvus 客户端，避免在 FastAPI 事件循环里嵌套 `asyncio.run`。实际吞吐与共享 embedding/client 的并发安全仍需在目标 Milvus、模型设备和服务进程数下压测后确认。

## 部署和评测事项

- 应用数据库前先执行 `mysql_qa/migrations/001_create_conversation_summaries.sql`。若表缺失，主问答仍可工作，但摘要会停用并回退最近 5 轮。
- 分类驱动过滤依赖知识文档中的 `source` 和经审核的 `effective_year`。部署前检查元数据覆盖率与过滤结果；如元数据尚未就绪，可先关闭 `enable_classification_filters`。
- 分数线工具使用现有 `score_line` 表及 `school / major / year / score / enroll` 字段；调用失败会进入图节点错误处理，不以模型记忆补数字。
- 意图树按当前知识库 `source` 标签建立；BERT softmax 和 LLM 意图分数均未经概率校准。先对意图歧义率、误路由率、拒答率和端到端 P50/P95 做评测，再按配置调整阈值。
- `MultiChannelRetriever` 通过有界线程池并行调用现有同步 Milvus 客户端，避免在 FastAPI 事件循环里嵌套 `asyncio.run`。共享 embedding/client 的并发安全仍需在目标模型设备和 Milvus 版本上压测。

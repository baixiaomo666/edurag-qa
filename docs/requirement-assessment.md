# RAG 检索链路需求达成度评估

- 评估对象：`D:\Study\code6\intergrated_qa_system`
- 评估依据：《RAG检索链路改进需求文档》v1.0（R1–R7 + 非功能需求 + 第 6 节验收指标）
- 评估日期：2026-12-13
- 评估方式：需求逐条对照源码、运行离线契约验证（41 项断言）、核对评测产物与 git 状态

## 1. 结论

**功能实现基本完成，验收指标未达成，按需求文档自身的验收口径评定为「未达标」。**

| 维度 | 结果 |
|---|---|
| 7 项功能需求（R1–R7） | 7 项均有代码落地，其中 4 项与需求原文存在偏差 |
| 需求指定的验收指标 | 0 项完成，无任何评测数据 |
| 第 6 节实验设计（G0–G4 五组对照） | 未执行，无消融表，无结论文档 |
| 数据集补充（20 条口语化样本） | 不存在 |
| 工程状态 | 全部改动未提交（23 项未跟踪文件），无法复现基线 |

代码交付完成度约 85%，验收达成度 0%。当前状态属于「实现完成、验证缺失」，不能视为需求交付完成。

## 2. 评估范围与方法

已通读：

- 需求文档全部 249 行，逐条拆解为可验证的功能点与验收指标
- `rag_qa/core/` 下 15 个模块，含 4 个新增模块（`query_rewrite.py` 129 行、`multi_channel.py` 175 行、`postprocess.py` 106 行、`intent_router.py` 138 行）
- `base/config.py`、`app.py`、`faq_milvus.py`、`mysql_qa/`、`rag_qa/rag_assesment/`、`docs/`、`README.md`
- 全部评测产物 `eval_runs/`

已执行：

- 全部模块 `py_compile` 通过
- 离线契约验证脚本 `_tmp/verify_req.py`：覆盖改写解析与回退、通道选择分支、后处理稳定性、意图树过滤与歧义判定，结果 37/41 通过，失败的 4 项均为需求原文要求但实现缺失的点
- 首次评估时仅 MySQL 3306 可用（Milvus 19530、Redis 6379 未监听），端到端与 RAGAS 评测无法执行；同日 18:53 复查时三服务均已就绪（见第 5 节第 5 条）

## 3. 逐条对照

### R1 查询改写（P0）

| 项 | 结论 |
|---|---|
| 规则层同义词 JSON | 已实现，`rag_qa/core/query_synonyms.json` |
| LLM 层改写 + 子问题拆分 | 已实现，返回结构化 JSON 并校验字段 |
| 兜底：失败回退 / 标点拆分 | 已实现，异常时回退原问题并按 `？?；;\n` 最多拆 3 条 |
| 验收：100 题 recall +3pt、P50 ≤ 300ms | **未验证** |

补充：同义词表仅 3 条（复试线、初试、报录比），远小于需求举例的覆盖面，属于「结构正确、内容稀疏」。

### R2 多通道 + 置信度驱动（P0）

| 项 | 结论 |
|---|---|
| 三档置信度路由 | 已实现，0.60/0.85，另加「非专业咨询→全局」「无 source_filter→全局」两条防御分支 |
| 通道并行 | 已实现，但用 `ThreadPoolExecutor` 而非需求指定的 `asyncio.gather`（代码注释说明理由：同步 Milvus 客户端 + 避免事件循环内嵌套 asyncio） |
| 去重 + 统一 rerank | 已实现 |
| `vector_store.py` 拆出 `search_global()` / `search_directed(filter)` | **未实现**，仍是单函数 `hybrid_search_with_reranker(query, k, source_filter, ...)` |
| 保留 StrategySelector 作消融 | 已实现，旧类保留 |
| 验收：低置信度样本召回 +5pt、P50 ≤ 1.1 倍基线 | **未验证** |

设计偏离：需求要求通道 B「按分类结果限定学科/年份」，实现改为「只接受调用方显式传入的 source_filter」，并在 `docs/rag-chain-rollout.md:35` 明确「系统不会把 BERT 标签自行映射成学科、学校或年份」。这使通道 B 的前提从「分类驱动」变为「调用方驱动」，是实质性的方案变更，需求文档未同步。

### R3 后处理链（P1）

| 项 | 结论 |
|---|---|
| 去重（chunk id 保最高分） | 已实现，key 优先 `parent_id`，其次 `id`，否则内容哈希 |
| 分数归一化 [0,1] | 已实现，min-max；常量序列返回全 1.0 |
| bge-reranker 精排 | 已实现，异常时降级为归一化分排序 |
| 截断 topN | 已实现 |
| 顺序可配置 | **未实现**，阶段顺序硬编码 |
| 验收：重复执行稳定、分数分布可观测 | 稳定性已由契约验证证明；分数分布仅写 trace，未形成报告 |

### R4 上下文格式化（P1）

| 项 | 结论 |
|---|---|
| 证据含来源元信息 | 已实现，格式为 `【证据 N｜数据源：{source} / {timestamp}】` |
| 需求指定格式「学校 年份 文档类型」 | **未采用**，实现以「数据源 / 入库时间」代替，代码注释说明不让入库时间冒充知识有效年份 |
| 多子问题 `### 子问题 N` 分组编号 | **未实现** |
| 通用知识不拼上下文并显式标注 | 已实现（`通用知识（未使用知识库）`） |
| 验收：faithfulness 不降、20 条人工抽查 | **未验证** |

### R5 场景化 Prompt + 分场景温度（P1）

| 项 | 结论 |
|---|---|
| KB / TOOL / GENERAL 三套 Prompt | 已实现，另有 v1/v2/v3 三版 KB Prompt 可由 `EXPERIMENT_PROMPT` 切换 |
| KB 严格约束（仅依据资料、不足说不知道） | 已实现，`ENABLE_STRICT_KB_GROUNDING` 默认 True 走 v2 |
| 分场景温度 | 已实现：KB 0.0/1.0、TOOL 0.3/0.8、GENERAL 0.7/1.0 |
| 温度写入 `base/config.py` | **未实现**，硬编码于 `rag_qa/core/rag_system.py:178` 的字典，需求改动点明确列出该文件 |
| 验收：100 题 faithfulness 提升、不编造来源 | **未验证** |

### R6 对话摘要压缩（P2）

| 项 | 结论 |
|---|---|
| conversations 摘要字段 | 已实现，独立表 `conversation_summaries`（migration 001） |
| 超 5 轮压缩早期历史、≤200 字 | 已实现，`prior_turns >= 5` 时对 `prior_turns[0]` 摘要并截断 200 字 |
| 优先读摘要 + 最近 5 轮 | 已实现，`fetch_recent_history` LIMIT 5 |
| 失败降级 | 已实现，表缺失（错误码 1146）自动关闭摘要存储，回退最近 5 轮 |
| 验收：连续 10 轮上下文不爆、摘要可抽检 | **未验证** |

这是 7 条中实现最完整、与需求原文最一致的一条。

### R7 意图树 MVP（P2）

| 项 | 结论 |
|---|---|
| 三级 DOMAIN→CATEGORY→TOPIC JSON | 已实现，8 个叶子，`source` 定义在 DOMAIN 层、叶子继承 |
| LLM 输出 `{id, score, reason}` + 0.35 过滤 + top3 | 已实现 |
| top1/top2 比值 > 0.8 触发澄清 | 已实现，歧义时不下发 source_filter |
| BERT 保留对照、意图命中优先 | 已实现，未命中回退 BERT |
| 叶子绑定学科/年份过滤条件与提示片段 | **未实现**，叶子仅有 `source`、`examples`、`path`，无年份过滤、无 prompt 片段 |
| Redis 缓存 | 已实现，按树版本 + 查询哈希，TTL 3600s |
| 验收：一致率相对 68.3% +10pt、歧义样本正确澄清 | **未验证** |

## 4. 非功能需求

| 项 | 结论 |
|---|---|
| 端到端 P50 增幅 ≤15% | 未测量 |
| 每阶段 trace | 仅提供出口。`app.py:122` 调用 `qa_system.query()` 时未传 `trace`，生产链路实际不可观测；仅评测脚本 `eval_pipeline.py` 传参 |
| 改写失败回退 | 已实现并有日志 |
| 意图失败回退 BERT | 已实现 |
| reranker 超时跳过 | **部分实现**：仅捕获 `predict` 异常降级，无超时控制；Milvus 查询有 `MILVUS_SEARCH_TIMEOUT_SECONDS` |
| 开关控制 + 关闭时行为一致 | 已实现（`ENABLE_QUERY_REWRITE` 等），但无回归测试证明 |
| 支持消融评测 | 接口具备，实验未做 |

## 5. 主要阻塞

1. **验收数据为零**。`eval_runs/summary.csv` 仅有 `baseline`（72 样本，faithfulness 0.797 / answer_relevancy 0.929 / context_precision 0.882 / context_recall 0.898 / P50 12500ms）与 `mix_smoke2`（4 样本）。`exp_a123`、`a4`、`b`、`b2`、`c1`、`c2_v1-v3` 均为三代之前的历史实验，与新主链无对应关系。README 第 14 行亦注明「下列数字来自 LangGraph 主链切换前的历史评测……新主链尚未重新评测」。
2. **20 条口语化补充集不存在**。全项目检索「口语化 / colloquial / 口头」无结果；`rag_qa/rag_assesment/` 仅有 `kaoyan_qa_100.json`（实际 120 条）、`category_overrides.json` 与两个评测脚本。
3. **改动未提交**，23 项未跟踪文件覆盖全部新增模块、SQL migration、`docs/rag-chain-rollout.md`。无基线快照则「开关关闭时行为与当前一致」不可验证，也无法回溯。
4. **配置缺口**：`config.ini` 无 `[rag]` 段，`ENABLE_QUERY_REWRITE` 与 `ENABLE_CONFIDENCE_ROUTING` 实际取默认值 False；`config.ini` 的 `collection_name = edurag` 与 `base/config.py` 的 fallback `edurag_0421` 不一致，换环境易查错集合。
5. **知识库数据量不足**（18:53 复查新增）：服务就绪后核对 Milvus `itcast.edurag`，仅 41 行向量（kaoyan 22 / cs 10 / employment 9，写入时间 2026-10-15）。链路能跑通，但该规模覆盖不了 120 题评测集，据此算出的 context_recall 不具代表性，补齐全量数据前不宜作为验收依据。

## 6. 建议行动（按优先级）

1. **提交当前实现**，打一个「全开关关闭」的基线 tag，作为后续所有对照的起点。
2. **补 20 条口语化改写样本**，与 100 题合并为评测集（注意实际为 120 条，先厘清口径）。
3. **执行 G0–G4 五组实验**，用现有 `eval_pipeline.py` + `eval_ragas.py`，产出第 6 节要求的消融表与结论文档。这是验收的唯一缺口，其余均为锦上添花。
4. **收敛需求偏差**：二选一——补 `search_global/search_directed` 并恢复分类驱动；或在需求文档中登记「通道 B 改为显式过滤驱动」的设计变更，避免代码与需求长期错位。
5. **补齐四个小缺口**：R4 子问题分组编号、R5 温度入配置、R7 叶子绑年份与提示片段、R3 阶段顺序可配置。工作量各约 1–2 小时。
6. **接线 trace**：`app.py:122` 传入 trace 字典并落日志，否则非功能「可观测」不成立。

## 附录 A：离线契约验证结果

脚本：`_tmp/verify_req.py`，解释器 `D:/Program/Develop/Anaconda3/envs/edu_rag/python.exe`，不连 Milvus / MySQL / LLM。

通过 37 项，失败 4 项。失败项对应第 3 节标注的四处缺口：`search_global/search_directed` 未拆分、意图树叶子未绑定年份与提示片段、子问题分组未实现、温度未走配置。

覆盖的通过项：

- 配置默认值：改写关闭、置信度路由关闭、意图树开启、阈值 0.60/0.85
- R1：同义词加载、术语标准化、专名保留、JSON 解析、异常回退、标点兜底拆分
- R2：通用知识→全局、低置信度→全局、中置信度→并行、高置信度→定向、无 filter 防误定向、旧 StrategySelector 保留
- R3：去重保最高分、topN 截断、归一化区间、重复执行稳定、父块去重 key、常量序列
- R4：证据头生成、通用知识标注
- R5：三档温度取值、v2 严格 Prompt 内容
- R7：8 叶子展开、source 绑定、0.35 过滤、top3 截断、歧义触发、歧义不下发 filter、单意图命中

## 附录 B：复现命令

```bash
cd D:/Study/code6/intergrated_qa_system
D:/Program/Develop/Anaconda3/envs/edu_rag/python.exe _tmp/verify_req.py
```

端到端与 RAGAS 评测需 Milvus 19530、Redis 6379、MySQL 3306 同时可用（2026-12-13 18:53 复查时三服务均已就绪，Milvus 集合位于 `itcast` 库而非默认库）。

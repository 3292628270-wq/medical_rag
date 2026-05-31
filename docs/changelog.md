# 修改记录

## 2026-05-12: 添加 Rerank 精排模块

### 新增文件
- `src/MedicalRag/core/Reranker.py` — 基于 CrossEncoder 的文档精排器，使用 `BAAI/bge-reranker-v2-m3` 模型
- `scripts/05_eval_rag_rerank.py` — Baseline vs Rerank 对比评测脚本
- `docs/rerank_eval_report.md` — 评测报告
- `docs/changelog.md` — 本文件
- `docs/bug_log.md` — Bug 记录

### 修改文件
- `src/MedicalRag/config/models.py`
  - 新增 `RerankConfig` 配置模型（enabled, model_name, top_k, retrieve_top_k, device）
  - `AppConfig` 新增 `rerank: RerankConfig` 字段

- `src/MedicalRag/config/app_config.yaml`
  - 新增 `rerank` 配置段

- `src/MedicalRag/core/HybridRetriever.py`
  - 构造函数新增 `rerank_config` 参数
  - `_get_relevant_documents` 中增加 rerank 精排步骤：召回 → rerank → 返回 top_k
  - 返回值新增 `rerank_time` 字段

- `src/MedicalRag/rag/SimpleRag.py`
  - 初始化时根据 rerank 配置扩大粗召数量（retrieve_top_k）
  - 传递 `rerank_config` 给 `MedicalHybridRetriever`
  - `update_search_config` 同步传递 rerank 配置

- `src/MedicalRag/rag/MultiDialogueRag.py`
  - 同 SimpleRag，初始化时扩大粗召数量并传递 rerank 配置

### 依赖
- 新增 `sentence-transformers` 包（用于加载 CrossEncoder 模型）

### 设计说明
- Rerank 为可选功能，通过 `rerank.enabled` 配置开关控制
- 开启 rerank 时，粗召数量自动扩大到 `retrieve_top_k`（默认 30），精排后返回 `top_k`（默认 5）
- Rerank 模型在首次调用时懒加载，后续复用同一实例
- 检索结果中每条文档新增 `rerank_score` 字段

### 评测结论（20 条样本，公平对比）
| 指标 | Baseline | Rerank | 变化 |
|------|----------|--------|------|
| Answer Relevancy | 0.7025 | 0.6648 | -0.038 |
| Faithfulness | 0.8705 | 0.7230 | -0.148 |
| Context Recall | 0.8544 | 0.8621 | +0.008 |
| Context Precision | 0.7522 | 0.7121 | -0.040 |

**结论**: bge-reranker-v2-m3 在当前医疗数据集上未带来提升，不建议开启。详见 `docs/rerank_eval_report.md`。

---

## 2026-05-14: MedicalAgent 优化（意图识别 + 三阶段检索 + 重试优化）

### 新增文件
- `src/MedicalRag/agent/IntentClassifier.py` — 意图识别模块，基于 LLM 分类用户输入意图（诊断/药物/检查/科普/紧急）
- `docs/changelog.md` — 更新本文件

### 修改文件
- `src/MedicalRag/agent/MedicalAgent.py`
  - 新增 `intent_classify` 节点：用户输入先进入意图识别
  - `route_entry` 改为：有意图 → 意图识别 → 根据意图决定是否追问
  - `route_after_intent`：诊断走追问，其他意图跳过追问直接检索
  - `route_to_subgraphs`：传递 intent 到子查询
  - `search_one`：传递 intent 给 SearchGraph
  - `gather_answer`：用 `synthesis_rag` 专用模板替换 `basic_rag` 模板

- `src/MedicalRag/agent/SearchGraph.py`
  - `SearchMessagesState` 新增 `intent`、`judge_reason`、`judge_suggestion` 字段
  - 新增 `intent_db_search` 函数：基于意图直接生成 SearchRequest，跳过 LLM tool calling
  - 新增 `INTENT_SEARCH_PARAMS`：意图 → 检索参数映射
  - `SearchGraph.__init__` 新增 `intent` 参数和 reranker 初始化
  - `build_search_graph`：有意图时用 `intent_db_search`，否则用 `llm_db_search`
  - `judge` 输出改为结构化反馈（兼容旧格式 Y/N）

- `src/MedicalRag/core/KnowledgeBase.py`
  - 新增 `three_stage_search()` 方法：RRF 召回 → Weighted Sum 归一化精排 → CrossEncoder Rerank

- `src/MedicalRag/core/HybridRetriever.py`
  - 新增 `intent` 参数
  - `_get_relevant_documents`：有意图时调用三阶段检索

- `src/MedicalRag/config/models.py`
  - `RerankConfig` 新增 `rerank_top_k`、`intent_weights` 字段

- `src/MedicalRag/prompts/templates.py`
  - 新增 `intent_classification` 意图识别 prompt
  - 新增 `synthesis_rag` 多子答案综合 prompt

### 设计说明
- **意图识别**：非诊断类查询（药物、检查、科普）跳过追问，直接检索
- **三阶段检索**：RRF 粗召 top-50 → Weighted Sum 精排 top-15 → CrossEncoder Rerank top-K
- **意图路由**：不同意图使用不同的检索权重（如药物查询偏重 BM25）
- **跳过 tool calling**：有意图时直接生成 SearchRequest，省一次 LLM 调用
- **结构化 judge**：输出 pass/reason/suggestion，兼容旧格式 Y/N
- **综合 prompt**：多子答案使用专用 synthesis_rag 模板，替代 basic_rag

# Medical RAG - 医疗智能问答系统

基于 LangGraph + Milvus + 知识图谱的三引擎医疗问答系统，支持多轮问诊、意图路由、并行检索和自动评测。

## 🌟 核心特性

- **三引擎检索架构**：向量检索 + KG 并行召回 + 融合排序，answer_relevancy 提升 8.1%
- **意图路由**：5 类意图识别（诊断/药物/检查/科普/紧急），驱动不同交互流程
- **多轮问诊**：主动追问 → 背景提取 → 查询拆分 → 并行检索 → 事实验证
- **知识图谱集成**：CMeIE 3,621 疾病 × 28,914 关系，12 种关系类型
- **教材处理管线**：语义切分 → 结构化摘要 → 实体标注，18,787 chunks
- **自动评测**：ragas 框架，50 题评测集，3 轮取平均

## 🏗️ 系统架构

```
用户 query
  ├→ 意图识别（Ollama qwen2.5:7b，0.5s）
  ├→ 诊断类：追问 → 背景提取
  └→ 查询拆分（Ollama，3s）
       ├→ db_search：Milvus 向量检索 30 条（bge-m3 + BM25，weights [0.8, 0.2]）
       └→ kg_search：KG 三元组查询 + 实体匹配 chunk
            ↓
       merge_results：final_score = base_score + intersection × 0.15，取 top-10
            ↓
       rag 生成（MIMO API）
            ↓
       judge 事实验证（诊断类一次，不过加免责声明）
```

## 📁 项目结构

```
src/MedicalRag/
├── agent/              # 智能体模块
│   ├── MedicalAgent.py       # 多轮问诊主图
│   ├── SearchGraph.py        # 检索子图（db_search + kg_search + merge）
│   ├── IntentClassifier.py   # 意图识别
│   ├── KGClient.py           # 知识图谱客户端
│   ├── kg_search.py          # KG 并行召回节点
│   ├── schemas.py            # 数据模型（AskMess, SplitQuery 等）
│   ├── intent_search_params.py  # 意图检索参数
│   └── tools/                # 工具（WebSearch, AgentTools）
├── baseline/           # 基线 RAG（评测用）
│   ├── SimpleRag.py          # 单轮 RAG
│   ├── MultiDialogueRag.py   # 多轮 RAG
│   ├── RagBase.py            # RAG 基类
│   └── RagEvaluate.py        # ragas 评测
├── core/               # 核心组件
│   ├── KnowledgeBase.py      # Milvus 多向量知识库
│   ├── HybridRetriever.py    # 混合检索器
│   ├── Reranker.py           # CrossEncoder 精排
│   └── IngestionPipeline.py  # 数据入库管线
├── config/             # 配置管理
├── embed/              # 嵌入模型（bge-m3 + BM25）
├── prompts/            # Prompt 模板
└── api/                # FastAPI 后端
scripts/                # 脚本
├── 00_chunk_textbooks.py     # 教材切分 + 结构化摘要
├── 02b_ingest_textbooks.py   # 教材向量化入库
├── 03_tag_entities.py        # 实体标注（16K chunks）
├── 06f_eval_group.py         # 单组评测
└── 06g_eval_full_auto.py     # 全自动评测（多轮取平均）
```

## 🚀 快速开始

### 环境准备

```bash
# 安装依赖
pip install -r requirements.txt

# 启动 Ollama（用于意图识别、摘要生成）
ollama pull qwen2.5:7b

# 启动 Milvus
cd Milvus && docker-compose up -d

# 设置环境变量
export MIMO_API_KEY="your-key"
export MIMO_BASE_URL="https://token-plan-cn.xiaomimimo.com/v1"
```

### 数据入库

```bash
# QA 数据入库
python scripts/02_ingest_data.py

# 教材入库（需要先切分）
python scripts/00_chunk_textbooks.py --input_dir /path/to/textbooks
python scripts/02b_ingest_textbooks.py

# 实体标注（可选，用于 KG 融合排序）
python scripts/03_tag_entities.py
```

### 启动服务

```bash
# 后端
python run_api.py

# 前端
cd frontend && npm run dev
```

## 📊 评测结果

### 数据集

| 评测集 | 题数 | 来源 |
|--------|------|------|
| medical_eval_50.jsonl | 50 | 教材反刍(20) + KG组合(15) + 精选(15) |

### 指标（50 题 × 3 轮平均）

| 指标 | SimpleRAG baseline | Agent+KG 三引擎 | 变化 |
|------|-------------------|----------------|------|
| answer_relevancy | 0.587 ± 0.020 | 0.634 ± 0.007 | **+8.1%** ✓ |
| faithfulness | 0.702 ± 0.006 | 0.679 ± 0.019 | -3.2% |

### 组件贡献

| 组件 | answer_relevancy | 说明 |
|------|-----------------|------|
| QA 数据（基线） | 0.25 | 纯 QA 无法回答临床推理题 |
| **+ 教材** | **+0.33 (+130%)** | 最大提升点 |
| **+ Agent + KG** | **+0.08 (+8.1%)** | KG 并行召回 + 融合排序 |

## 🔧 配置说明

### LLM 配置

```yaml
llm:
  provider: openai
  model: mimo-v2.5
  env_key_name: MIMO_API_KEY
  base_url: https://token-plan-cn.xiaomimimo.com/v1
  temperature: 0.1
```

### 检索配置

```yaml
# 所有意图统一 2 路检索，与 SimpleRAG baseline 一致
# 配置在 src/MedicalRag/agent/intent_search_params.py
_BASE_REQUESTS = [
    {"anns_field": "summary_dense", "metric_type": "COSINE", "search_params": {"ef": 64}, "limit": 50},
    {"anns_field": "text_sparse", "metric_type": "IP", "search_params": {"drop_ratio_search": 0.0}, "limit": 50},
]
_BASE_WEIGHTS = [0.8, 0.2]
_BASE_LIMIT = 30
```

### 知识图谱

```bash
# CMeIE KG 数据
data/cmeie_kg.db  # SQLite，3,621 疾病 / 28,914 关系
# 关系类型：symptom, drug, complication, lab_test, causes, diff_diagnosis, ...
```

### 网络搜索

```yaml
agent:
  network_search_enabled: false  # 评测时关闭，生产环境按需开启
```

## 📚 数据资产

| 资源 | 规模 | 说明 |
|------|------|------|
| QA 数据 | 49,943 条 | 华佗医疗问答对 |
| 教材 chunk | 18,787 条 | 10 本核心临床教材，结构化摘要 |
| CMeIE KG | 3,621 疾病 / 28,914 关系 | SQLite，零依赖 |
| 实体标注 | 16,294 条 | 教材 chunk 的医学实体标注 |
| 评测集 | 50 题 | 教材反刍 + KG 组合 + 精选 |

## 🛠️ 评测脚本

```bash
# 单次评测
python scripts/06f_eval_group.py --mode baseline
python scripts/06f_eval_group.py --mode agent

# 全自动评测（3 轮取平均，结果自动保存带时间戳）
python scripts/06g_eval_full_auto.py --runs 3
```

结果自动保存到 `docs/eval_final_YYYYMMDD_HHMM.json`。

## 📄 License

MIT License

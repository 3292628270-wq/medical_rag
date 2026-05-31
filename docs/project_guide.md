# 医疗智能问答系统 — 项目详解（面试复习用）

## 一、项目概述

### 是什么
一个面向医疗领域的 RAG（检索增强生成）智能问答系统。用户输入症状或问题，系统通过检索知识库中的医疗文档，结合 LLM 生成专业回答。

### 核心能力
- **多轮问诊**：主动追问用户补充信息，支持上下文连续对话
- **意图识别**：自动判断用户是诊断问诊、药物查询、检查解读等，走不同处理流程
- **混合检索**：稠密向量（语义理解）+ 稀疏向量（关键词匹配）融合检索
- **事实验证**：LLM 判断回答是否忠实于检索文档，不通过则重试
- **网络检索补充**：本地文档不足时自动搜索专业医疗网站

### 技术栈
| 层 | 技术 |
|---|------|
| Agent 框架 | LangGraph (状态图 + 并行分发) |
| RAG 框架 | LangChain (chain + retriever) |
| 向量数据库 | Milvus 2.6 (本地模式) |
| 嵌入模型 | bge-m3 (Ollama 本地部署, 1024维) |
| Rerank 模型 | bge-reranker-v2-m3 (CrossEncoder) |
| LLM | mimo-v2.5 / qwen-max (API) |
| 后端 | FastAPI |
| 前端 | React + TypeScript + Vite |
| 评测 | ragas (AnswerRelevancy, Faithfulness, ContextRecall, ContextPrecision) |

---

## 二、系统架构

### 整体流程
```
用户输入
  ↓
意图识别（LLM 分类：诊断/药物/检查/科普/紧急）
  ├─ 诊断 → 追问补充信息 → 查询拆分/改写
  └─ 其他 → 跳过追问，直接检索
  ↓
并行子查询（最多3个）
  ↓ 每个子查询独立执行
SearchGraph:
  DB检索（三阶段：RRF召回 → 加权精排 → Rerank）
    → 网络检索（判断文档是否充足，条件触发）
    → LLM 生成回答
    → 事实验证（judge，不通过则重试）
  ↓
多子答案综合（专用 synthesis prompt）
  ↓
输出最终回答
```

### 核心模块
```
src/MedicalRag/
├── agent/                  # 智能体
│   ├── MedicalAgent.py     # 多轮问诊主类
│   ├── SearchGraph.py      # 单轮检索图
│   ├── IntentClassifier.py # 意图识别
│   └── tools/              # 工具（DB检索、网络搜索）
├── core/                   # 核心检索
│   ├── KnowledgeBase.py    # 知识库（Milvus 操作）
│   ├── HybridRetriever.py  # 混合检索器
│   ├── Reranker.py         # CrossEncoder 精排
│   └── DBFactory.py        # 知识库单例工厂
├── rag/                    # RAG 组件
│   ├── RagBase.py          # RAG 基类
│   ├── SimpleRag.py        # 基础 RAG
│   ├── MultiDialogueRag.py # 多轮对话 RAG
│   └── RagEvaluate.py      # 评测
├── config/                 # 配置
│   ├── models.py           # Pydantic 配置模型
│   └── app_config.yaml     # 配置文件
├── prompts/                # Prompt 模板
│   └── templates.py
└── embed/                  # 嵌入相关
    ├── sparse.py           # BM25 稀疏向量
    └── vocab/              # 领域词表
```

---

## 三、检索系统详解

### 3.1 向量字段设计

Milvus 中存储三个向量字段，各自承担不同的检索职责：

| 字段 | 类型 | 来源 | 用途 |
|------|------|------|------|
| `summary_dense` | FLOAT_VECTOR (1024维) | bge-m3 编码 question | 语义匹配问题 |
| `text_dense` | FLOAT_VECTOR (1024维) | bge-m3 编码 answer | 语义匹配答案 |
| `text_sparse` | SPARSE_FLOAT_VECTOR | BM25 编码 answer | 关键词精确匹配 |

每条数据存储：`pk`(主键) + `question` + `answer` + 三个向量 + 元数据(source, source_name等)

**为什么要三个向量字段？**
- `summary_dense`：用户问"尿频尿急怎么办"，编码后和 question 字段的向量做余弦相似度，能匹配到语义相近的问题
- `text_sparse`：用户问"阿莫西林用量"，BM25 能精确匹配到包含"阿莫西林"这个词的文档，向量检索可能匹配不到

### 3.2 混合检索实现

**Milvus 原生混合查询**：同时发起多路 ANN 搜索，用 Ranker 融合结果。

```python
# KnowledgeBase._hybrid_search()
anns = []
for item in search.requests:
    anns.append(self._build_ann_search_request(query, item))

if search.fuse.method == "rrf":
    rank = RRFRanker(search.fuse.k)  # score = 1/(k + rank), k=60
elif search.fuse.method == "weighted":
    rank = WeightedRanker(*search.fuse.weights)  # score = w1*s1 + w2*s2

result = self.client.hybrid_search(
    collection_name=search.collection_name,
    reqs=anns, ranker=rank, limit=search.limit
)
```

两种融合策略的区别：
- **WeightedRanker**：`score = w1 * score1 + w2 * score2`，用实际相似度分数加权，默认权重 [0.8, 0.2]。问题是不同向量字段的分数尺度不同（COSINE 0~1，IP 可能负数），直接加权不合理
- **RRFRanker**：`score = 1/(k + rank)`，只看排名位置不看分数大小，k=60。天然解决分数尺度不一致的问题，但丢失了分数大小信息

### 3.3 三阶段检索

```
Stage 1: RRF 多路召回 top-50
  三路向量同时搜索，RRF 融合（不依赖分数尺度，适合粗筛）
  ↓
Stage 2: Weighted Sum 归一化精排 top-15
  对每路分数做 min-max 归一化，按意图权重加权求和
  ↓
Stage 3: CrossEncoder Rerank top-K
  bge-reranker-v2-m3 对 query-document 对打分，精排
```

**Stage 1 为什么用 RRF？**
RRF 只看排名不看分数，天然解决 summary_dense（COSINE 0~1）和 text_sparse（IP 可能负数）分数尺度不一致的问题，适合粗筛。

**Stage 2 为什么要做归一化？**
```python
# KnowledgeBase.three_stage_search()
for ann_idx, ann in enumerate(requests):
    scores = [c["scores"].get(ann.anns_field, 0) for c in candidates]
    min_s, max_s = min(scores), max(scores)
    range_s = max_s - min_s if max_s != min_s else 1
    w = weights[ann_idx]
    for c in candidates:
        norm = (c["scores"].get(ann.anns_field, 0) - min_s) / range_s
        c["weighted_score"] = c.get("weighted_score", 0) + norm * w
```
Stage 1 的 RRF 结果已经缩小了候选范围（50个），这时候可以用实际分数做更精细的排序。但分数尺度仍然不同，所以先做 min-max 归一化（映射到 0~1），再按权重加权。

**Stage 3 Rerank 的原理：**
CrossEncoder 和 Embedding 模型不同：
- Embedding 模型：query 和 document 各自编码成向量，再算相似度。两者独立编码，没有交互
- CrossEncoder：把 query 和 document 拼接成一个序列输入模型，有充分的交叉注意力，理解更精细

```
Embedding:  query → [向量A]  document → [向量B]  similarity(A, B)
CrossEncoder: [CLS] query [SEP] document [SEP] → 打分
```

**意图 → Stage 2 权重**：
| 意图 | summary_dense | text_dense | text_sparse | 设计理由 |
|------|:---:|:---:|:---:|------|
| 诊断 | 0.5 | 0.2 | 0.3 | 语义理解为主，匹配相似症状 |
| 药物查询 | 0.2 | 0.3 | **0.5** | BM25 精确匹配药名 |
| 检查解读 | **0.6** | 0.2 | 0.2 | 语义理解检查指标含义 |
| 健康科普 | 0.4 | **0.4** | 0.2 | 均衡，覆盖多种表述 |
| 紧急 | **0.7** | 0.2 | 0.1 | 快速匹配紧急症状 |

### 3.4 BM25 稀疏向量

**分词器**：`pkuseg`（北京大学开源的中文分词器），使用医学领域模型 `domain_model="medicine"`。医学术语分词更准确，例如"急性阑尾炎"不会被切成"急性/阑尾/炎"。

**词表构建**：
```python
# scripts/01_build_vocab.py
vocab = Vocabulary()
vectorizer = BM25Vectorizer(vocab, domain_model="medicine")
qa_rows = load_dataset("json", data_files="data/qa_50000.jsonl")
for toks in vectorizer.tokenize_parallel(qa_rows['text'], workers=8):
    vocab.add_document(toks)  # 统计词频和文档频率
vocab.freeze()
vocab.save("vocab.pkl.gz")
```

从 5 万条医疗 QA 数据集中统计每个词的文档频率（DF），用于计算 IDF。词表是数据集驱动的，如果新增文档需要重新构建。

**BM25 打分公式**：
```
score(D, Q) = Σ IDF(qi) * (f(qi, D) * (k1 + 1)) / (f(qi, D) + k1 * (1 - b + b * |D|/avgdl))
```
- `f(qi, D)`：词 qi 在文档 D 中的词频
- `IDF(qi)`：逆文档频率 = log((N - df(qi) + 0.5) / (df(qi) + 0.5) + 1)
- `k1=1.5`：词频饱和参数
- `b=0.75`：文档长度归一化参数

---

## 四、Agent 架构详解

### 4.1 MedicalAgent（多轮问诊）

使用 LangGraph 的 `StateGraph` 定义状态图：

```python
# MedicalAgent.build_graph()
g = StateGraph(MedicalAgentState)

g.add_node("intent_classify", intent_classify)    # 意图识别
g.add_node("ask", ask_judge)                       # 追问
g.add_node("extract_ask_and_reply", extract)       # 提取背景
g.add_node("check_update_background", update_bg)   # 更新背景
g.add_node("split_query", judge_split_query)       # 查询拆分
g.add_node("search_one", search_one)               # 单轮检索
g.add_node("answer", gather_answer)                # 综合答案

# 条件路由
g.add_conditional_edges(START, route_entry, {
    "intent_classify": "intent_classify",
    "check_update_background": "check_update_background",
})
g.add_conditional_edges("intent_classify", route_after_intent, {
    "ask": "ask",                           # 诊断 → 追问
    "check_update_background": "bg_update",  # 其他 → 直接检索
})
```

**状态管理**（`MedicalAgentState`）：
```python
class MedicalAgentState(TypedDict, total=False):
    intent: IntentResult                    # 意图分类结果
    dialogue_messages: List[BaseMessage]    # 完整对话历史
    asking_messages: List[List[BaseMessage]] # 追问轮次消息（二维）
    background_info: str                    # 用户背景（症状、病史）
    sub_query: SplitQuery                   # 拆分后的子查询
    sub_query_results: Annotated[List, add] # 并行结果（add reducer 自动聚合）
    multi_summary: List[str]                # 轮次摘要
    running_summary: str                    # 长期摘要
    final_answer: str                       # 最终回答
```

**并行分发**：使用 LangGraph 的 `Send` API，将多个子查询分发到独立的 `search_one` 节点并行执行：
```python
def route_to_subgraphs(state):
    queries = sq.sub_query[:3]  # 最多3个子查询
    return [Send("search_one", {"query": q, "intent": intent}) for q in queries]
```

### 4.2 SearchGraph（单轮检索图）

每个子查询独立执行一个完整的 SearchGraph：

```python
# SearchGraph.build_search_graph()
g = StateGraph(SearchMessagesState)

# 有意图时用意图直接检索，否则用 LLM tool calling
if self.intent:
    db_search_node = partial(intent_db_search, ...)  # 跳过 LLM，直接生成参数
else:
    db_search_node = partial(llm_db_search, ...)     # LLM 决定检索参数

g.add_node("db_search", db_search_node)
g.add_node("web_search", network_search_node)  # 条件触发网络搜索
g.add_node("rag", rag_node)                    # LLM 生成回答
g.add_node("judge", judge_node)                # 事实验证
g.add_node("finish_success", ...)
g.add_node("finish_fail", ...)

# 重试回路
g.add_conditional_edges("judge", judge_router, {
    "pass": "finish_success",
    "retry": "rag",      # 重试：重新生成
    "fail": "finish_fail",
})
```

**judge 节点（事实验证）**：
```python
def judge(state, llm, show_debug):
    judge_ai = llm.invoke([
        SystemMessage(content="根据文档内容和用户查询，判断模型摘要是否遵循了事实...仅输出Y或N"),
        HumanMessage(content=f"文档内容:\n{format_document_str(docs)}\n用户查询:\n{query}\n模型摘要:\n{summary}")
    ])
    result = judge_ai.content.strip()
    if 'y' in result:
        state["judge_result"] = "pass"
    elif retries_left > 0:
        state["retry"] = retries_left - 1
        state["judge_result"] = "retry"  # 重试
    else:
        state["judge_result"] = "fail"   # 放弃
```

**网络搜索判断**：
```python
# llm_network_search()
# 先判断本地文档是否充足
result = judge_chain.invoke({
    "query": state['query'],
    "docs": format_document_str(state.get('docs', []))
})
# 只有判断需要搜索时才触发
if result.need_search and result.search_query.strip():
    # 执行 Tavily 搜索
    search_ai = network_search_llm.invoke({"search_query": result.search_query})
```

**网络搜索配置**（`WebSearch.py`）：
```python
result = client.search(
    query=query, max_results=cnt,
    search_depth="advanced",           # 高级搜索，自带内容提取和排序
    include_domains=[                  # 只搜专业医疗网站
        "dxy.cn",                      # 丁香园
        "medsci.cn",                   # 梅斯医学
        "mayoclinic.org",              # 梅奥诊所
        "pubmed.ncbi.nlm.nih.gov"      # PubMed
    ]
)
```

### 4.3 LangGraph 节点、边、状态设计详解

#### 状态（State）

状态是 LangGraph 的核心，所有节点通过读写状态来通信：

```python
class MedicalAgentState(TypedDict, total=False):
    intent: IntentResult                    # 意图识别结果
    dialogue_messages: List[BaseMessage]    # 完整对话历史
    asking_messages: List[List[BaseMessage]] # 追问轮次消息（二维）
    background_info: str                    # 用户背景（症状、病史）
    ask_obj: AskMess                        # 追问判断结果
    sub_query: SplitQuery                   # 拆分后的子查询
    sub_query_results: Annotated[List, add] # 并行结果（add reducer 自动聚合）
    multi_summary: List[str]                # 轮次摘要
    running_summary: str                    # 长期摘要
    curr_input: str                         # 当前用户输入
    final_answer: str                       # 最终回答
```

**关键设计**：`sub_query_results: Annotated[List, add]` — 这是 LangGraph 的 **reducer** 机制。多个并行节点（search_one）返回的结果自动用 `operator.add` 合并到同一个列表里，不需要手动管理线程。

#### 节点（Node）

每个节点是一个普通 Python 函数，接收 state 字典，修改后返回：

```python
# 医学意图识别
def intent_classify(state, classifier):
    result = classifier.classify(state["curr_input"])
    state["intent"] = result    # 写入状态
    return state

# 判断是否追问
def ask_judge(state, llm):
    # ... LLM 判断是否需要追问
    state["ask_obj"] = patch
    state["curr_ask_num"] += 1
    return state

# 单轮检索（可并行多个实例）
def search_one(task_input, search_graph):
    query = task_input["query"]
    intent = task_input.get("intent")
    # 创建独立的 SearchGraph 实例执行检索
    result = search_graph.run({"query": query, "intent": intent, ...})
    return {"sub_query_results": [result]}  # 通过 add reducer 聚合
```

节点通过 `partial()` 绑定外部依赖：
```python
g.add_node("ask", partial(ask_judge, llm=self.normal_llm))
g.add_node("search_one", partial(search_one, search_graph=self.search_graph))
```

#### 边（Edge）

三种类型的边：

**1. 固定边**：A 执行完一定到 B
```python
g.add_edge("extract_ask_and_reply", "split_query")
g.add_edge("split_query", "search_one")
g.add_edge("search_one", "answer")
g.add_edge("answer", END)
```

**2. 条件边**：根据状态决定去哪个节点
```python
# 路由函数：读取状态，返回目标节点名
def route_entry(state):
    if state.get("background_info"):
        return "check_update_background"  # 有背景 → 跳过追问
    return "intent_classify"              # 无意图 → 先识别

# 注册条件边
g.add_conditional_edges(START, route_entry, {
    "intent_classify": "intent_classify",
    "check_update_background": "check_update_background",
})
```

**3. 并行分发边**：一个节点同时触发多个实例
```python
def route_to_subgraphs(state):
    queries = sq.sub_query[:3]
    return [Send("search_one", {"query": q, "intent": intent}) for q in queries]

g.add_conditional_edges("split_query", route_to_subgraphs, ["search_one"])
```

`Send` 是 LangGraph 的并行机制 — 返回多个 `Send` 对象，每个对应一个独立的 `search_one` 节点实例。

#### 重试回路

SearchGraph 的核心设计 — `rag → judge → (retry) → rag`：

```python
# judge 路由函数
def judge_router(state):
    return state.get("judge_result", "fail")

# 条件边：judge 的输出决定下一步
g.add_conditional_edges("judge", judge_router, {
    "pass": "finish_success",    # 通过 → 结束
    "retry": "rag",              # 重试 → 回到 rag 重新生成
    "fail": "finish_fail",       # 失败 → 结束（附警告）
})
```

重试次数通过 state 中的 `retry` 计数器控制，每次 judge 判定 retry 时减 1，到 0 后判定 fail。

#### 设计模式总结

| 模式 | 实现 | 用在哪 |
|------|------|--------|
| 条件路由 | `add_conditional_edges(node, router_fn, mapping)` | 意图分支、追问判断 |
| 并行分发 | `Send` API + `add` reducer | 子查询并行检索 |
| 重试回路 | `add_conditional_edges` 回到自身 | judge 不通过时重试 |
| 状态传递 | 节点函数接收 state，修改后返回 | 所有节点 |
| Reducer 聚合 | `Annotated[List, add]` | 并行结果自动合并 |
| 节点复用 | `partial(func, ...)` 绑定参数 | search_one 用不同的 SearchGraph |

### 4.4 意图识别实现

```python
# IntentClassifier.py
class IntentType(str, Enum):
    DIAGNOSIS = "diagnosis"           # 诊断问诊
    DRUG_INQUIRY = "drug_inquiry"     # 药物查询
    TEST_INTERPRETATION = "test"      # 检查解读
    HEALTH_KNOWLEDGE = "knowledge"    # 健康科普
    EMERGENCY = "emergency"           # 紧急情况

class IntentClassifier:
    def classify(self, user_input: str) -> IntentResult:
        result = self.llm.invoke([
            SystemMessage(content="你是一个医疗助手的意图分类器..."),
            HumanMessage(content=f"用户输入：{user_input}")
        ])
        parsed = self._fixing_parser.parse(result.content)
        return parsed  # IntentResult(intent=IntentType, confidence=0.9, reasoning="...")
```

**路由逻辑**：
```python
def route_after_intent(state):
    intent = state.get("intent")
    if intent and intent.intent != IntentType.DIAGNOSIS:
        return "check_update_background"  # 非诊断 → 跳过追问
    return "ask"                          # 诊断 → 追问
```

### 4.5 查询拆分

```python
# judge_split_query()
# LLM 判断是否需要拆分
class SplitQuery(BaseModel):
    need_split: bool = False
    sub_query: List[str] = []        # 拆分后的子查询（最多3个）
    rewrite_query: str = ""          # 改写后的查询
```

示例：
- "肚子痛怎么办" → `need_split=False, rewrite_query="腹痛的病因及治疗"`
- "腹痛伴有发热和腹泻" → `need_split=True, sub_query=["急性腹痛的病因", "发热伴腹泻的鉴别诊断", "腹痛腹泻的治疗方案"]`

### 4.6 意图直接检索（跳过 LLM tool calling）

当意图已知时，直接根据意图生成 `SearchRequest`，跳过 LLM 决定参数的步骤：

```python
# SearchGraph.py - intent_db_search()
INTENT_SEARCH_PARAMS = {
    "diagnosis": {
        "requests": [
            {"anns_field": "summary_dense", "metric_type": "COSINE", "limit": 50},
            {"anns_field": "text_sparse", "metric_type": "IP", "limit": 50},
        ],
        "weights": [0.7, 0.3],
        "limit": 10,
    },
    "drug_inquiry": {
        "requests": [
            {"anns_field": "text_sparse", "metric_type": "IP", "limit": 50},  # BM25 优先
            {"anns_field": "summary_dense", "metric_type": "COSINE", "limit": 50},
        ],
        "weights": [0.6, 0.4],
        "limit": 5,
    },
    # ...
}

# 直接构建 SearchRequest，不经过 LLM
search_req = SearchRequest(
    query=query,
    requests=[SingleSearchRequest(**r) for r in params["requests"]],
    fuse=FusionSpec(method="weighted", weights=params["weights"]),
    limit=params["limit"],
)
```

---

## 五、上下文管理

### MultiDialogueRag 的策略（完整实现）

```python
# MultiDialogueRag._maybe_compress_history()
# 1. 计算当前历史的总 token 数
total_chars = "\n".join([m.content for m in hist.messages])
estimate_token = ESTIMATE_FUNCTION_REGISTRY["tiktoken"](total_chars)

# 2. 判断是否需要压缩
if estimate_token < llm_max_token * max_token_threshold:
    return  # 不需要压缩

# 3. 压缩：取最旧的 50% 消息，用 LLM 生成摘要
cutoff = max(2, len(hist.messages) // cut_dialogue_scale)  # cut_dialogue_scale=2
old_msgs = hist.messages[:cutoff]
summary = llm.invoke([SystemMessage("生成摘要..."), old_msgs])

# 4. 累积摘要，裁剪历史
running_summaries[session_id] += "\n" + summary
hist.messages = hist.messages[cutoff:]  # 保留后半段
```

**文档上下文截断**：
```python
# MultiDialogueRag._build_document_context()
# 根据剩余 token 预算动态截断文档
remain_token = llm_max_token - 已占用token
for idx, d in enumerate(documents):
    if used + doc_tokens <= remain_token:
        parts.append(header + body)      # 放得下整篇
    else:
        keep_chars = remain / avg_tokens_per_char
        parts.append(header + body[:keep_chars] + "...[截断]")
        break
```

### MedicalAgent 的策略
- 按条数触发：`multi_summary >= 8` 时压缩最旧 4 条
- `running_summary` 只增不减

---

## 六、评测体系

### ragas 指标原理

| 指标 | 计算方式 | 评估对象 |
|------|---------|---------|
| **Answer Relevancy** | LLM 从回答中提取关键陈述，检查每条是否和问题相关 | 回答质量 |
| **Faithfulness** | LLM 从回答中提取关键陈述，检查每条是否能从检索文档中推导出来 | 回答质量 |
| **Context Recall** | LLM 从参考答案中提取关键陈述，检查有多少能从检索文档中找到 | 检索质量 |
| **Context Precision** | 检索文档中相关内容的排名位置，相关内容排在前面得分高 | 检索质量 |

### 评测流程
```python
# scripts/05_eval_rag_rerank.py
evaluator = RagasRagEvaluate(rag=rag, eval_datasets=eval_data, eval_llm=mimo_v2_5_pro)
evaluator.do_sample(20)
result = evaluator.do_evaluate(
    datasets_query_field_name="new_question",
    datasets_reference_field_name="answer"
)
# result.to_pandas() → 各指标均值
```

### 评测结论
- Rerank（bge-reranker-v2-m3）在当前数据集上**未带来整体提升**
- Context Recall 在 top_k=10 时有提升（+16.7%），但 Faithfulness 下降
- 原因：通用 rerank 模型对医疗术语理解有限，且 CrossEncoder 的 max_length=1024 会截断长文档

---

## 七、数据流水线

```
scripts/01_build_vocab.py    → 从医疗QA构建BM25词表
scripts/02_ingest_data.py    → 数据入库Milvus（向量化 + 存储）
scripts/03_search_data.py    → 检索功能验证
scripts/04_basic_rag.py      → 基础RAG测试
scripts/05_eval_rag.py       → RAG评测
scripts/07_single_dialogue_agent.py → 单轮Agent测试
scripts/08_medical_agent.py  → 多轮问诊Agent测试
```

数据格式（huatuo-qa）：
```json
{
  "question": "尿频尿急怎么回事",
  "answer": "尿频的原因很多...",
  "question_hash": "34551873...",
  "new_question": "尿频尿急并伴有血尿可能是什么原因？",
  "new_answer": "1. 常见病因：..."
}
```

---

## 八、API 接口

FastAPI 后端（`run_api.py` 启动，端口 8001）：

| 接口 | 功能 |
|------|------|
| POST /chat | 多轮对话（MedicalAgent） |
| POST /ask | 单轮问答（SimpleRAG） |
| POST /search | 知识库检索 |
| POST /ingest | 数据入库 |
| POST /search-agent | SearchGraph 单轮检索 |
| GET /health | 健康检查 |

---

## 九、设计决策与取舍（面试常问）

### Q: 为什么用混合检索而不是纯向量检索？
**A**: 纯向量检索是语义匹配，对具体药名、检查指标等精确关键词匹配不准。BM25 稀疏向量能精确匹配关键词，两者互补。实测混合检索比纯向量检索效果好。

### Q: 为什么自建 BM25 词表而不是用 Milvus 原生 BM25？
**A**: 自建词表可以用 `pkuseg` 医学领域分词器，对医学术语分词更准确。Milvus 原生 BM25 用通用分词器，可能把"急性阑尾炎"切成"急性/阑尾/炎"，不如领域分词器准确。

### Q: 为什么用意图识别而不是让 LLM 自由选择检索参数？
**A**: LLM 不理解项目特有的向量字段含义（summary_dense vs text_sparse），自由选择不可预测不可调试。意图识别 + 规则路由更可控，相同输入永远走相同路径。

### Q: 为什么 judge 重试时要改写 query？
**A**: 原来的重试是"盲目重试"——相同 query + 相同文档，LLM 大概率生成类似回答。改写 query 后可以检索到不同文档，重试才有意义。

### Q: Rerank 效果不好，为什么还要保留？
**A**: Rerank 对检索指标（Context Recall/Precision）有正向贡献，对回答指标（Faithfulness）有负向贡献。保留为可选功能（`rerank.enabled` 配置开关），后续换医疗领域专用 rerank 模型可能改善。

### Q: 为什么用 LangGraph 而不是纯 LangChain？
**A**: LangGraph 的状态图 + 条件路由 + 并行分发（Send API）比 LangChain 的 chain 更适合复杂的 Agent 工作流。特别是重试回路、并行子查询这些场景，LangGraph 表达力更强。

### Q: 如何处理 LLM 幻觉？
**A**: 三层防护：1) Prompt 要求"严格基于文档回答"；2) judge 节点验证回答是否忠实于文档；3) 不通过则重试，重试时改写 query 补充检索。

### Q: 为什么三阶段检索而不是单阶段？
**A**: 单阶段（RRF 或 Weighted）各有局限：RRF 丢失分数大小信息，Weighted 有分数尺度不一致问题。三阶段各取所长：RRF 粗筛（不依赖分数尺度）→ 归一化 Weighted 精排（用实际分数）→ CrossEncoder Rerank（交叉注意力精排）。每阶段候选集递减（50→15→K），计算成本可控。

### Q: 并行子查询之间会有重复文档吗？
**A**: 会。如果两个子查询语义相近（如"急性胃肠炎的症状"和"急性胃肠炎的表现"），可能检索到相同文档。目前没有做去重，因为重复文档在综合阶段不会造成大问题（LLM 会自然去重）。后续可以在 `gather_answer` 中按 pk 去重。

---

## 十、关键文件速查

| 文件 | 作用 |
|------|------|
| `src/MedicalRag/agent/MedicalAgent.py` | 多轮问诊主类，LangGraph 图定义 |
| `src/MedicalRag/agent/SearchGraph.py` | 单轮检索图，含 intent_db_search 和 judge |
| `src/MedicalRag/agent/IntentClassifier.py` | 意图识别 |
| `src/MedicalRag/core/KnowledgeBase.py` | Milvus 知识库，含 three_stage_search |
| `src/MedicalRag/core/HybridRetriever.py` | LangChain Retriever 接口 |
| `src/MedicalRag/core/Reranker.py` | CrossEncoder 精排 |
| `src/MedicalRag/config/models.py` | 所有配置 Pydantic 模型 |
| `src/MedicalRag/config/app_config.yaml` | 运行时配置 |
| `src/MedicalRag/prompts/templates.py` | 所有 Prompt 模板 |
| `src/MedicalRag/rag/RagEvaluate.py` | ragas 评测封装 |
| `src/MedicalRag/agent/tools/WebSearch.py` | Tavily 网络搜索 |

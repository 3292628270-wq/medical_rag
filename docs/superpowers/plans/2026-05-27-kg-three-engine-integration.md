# KG 三引擎协同架构 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 将 KG 从查询扩展器改为并行事实引擎，与 Milvus 向量检索并行召回，用 KG 三元组作为事实准绳过滤和提升文档排名。

**Architecture:** SearchGraph 中 db_search 和 kg_search 并行执行，写入不同的 state key（避免竞态），merge_results 统一合并排序后送入 rag 节点生成答案。Prompt 中 KG 事实作为"绝对事实"优先级高于教材文档。

**Tech Stack:** LangGraph (StateGraph + Send API), Milvus (pymilvus 2.6, ARRAY fields), CMeIE KG (SQLite), Ollama qwen2.5:7b (NER), mimo-v2.5 (generation)

---

## 文件结构

| 文件 | 操作 | 职责 |
|------|------|------|
| `src/MedicalRag/agent/schemas.py` | 修改 | SearchMessagesState 新增 db_docs、kg_facts、kg_related_docs |
| `src/MedicalRag/core/KnowledgeBase.py` | 修改 | AllFields 加 entities，schema 加 entities ARRAY 字段 |
| `scripts/03_tag_entities.py` | 新建 | 离线实体标注：LLM 提取实体 + KG 交集验证 |
| `src/MedicalRag/agent/kg_search.py` | 新建 | KG 并行召回节点 |
| `src/MedicalRag/agent/SearchGraph.py` | 修改 | build_search_graph 加并行节点、merge、去除旧 KG 扩展、rag 传入 kg_facts |
| `src/MedicalRag/prompts/templates.py` | 修改 | basic_rag 加 kg_facts_section 占位符 |

---

### Task 1: 扩展 SearchMessagesState

**Files:**
- Modify: `src/MedicalRag/agent/SearchGraph.py:46-60`

- [ ] **Step 1: 在 SearchGraph.py 的 SearchMessagesState 中新增三个字段**

在 `judge_suggestion: str` 之后添加：

```python
class SearchMessagesState(TypedDict, total=False):
    query: str
    intent: Optional[str]
    main_messages: List[Union[HumanMessage, AIMessage]]
    other_messages: List[BaseMessage]
    # db_search 写入（与 kg_search 隔离，避免并行竞态）
    db_docs: List[Document]
    # kg_search 写入
    kg_facts: str                   # KG 三元组格式化文本
    kg_related_docs: List[Document] # 实体匹配的 chunk
    # merge_results 写入
    docs: List[Document]            # 最终合并排序后的 top-N
    summary: str
    retry: int
    final: str
    judge_result: str
    judge_reason: str
    judge_suggestion: str
```

- [ ] **Step 2: 验证语法**

```bash
python -c "import sys; sys.path.insert(0,'src'); from MedicalRag.agent.SearchGraph import SearchMessagesState; print('OK')"
```

Expected: `OK`

---

### Task 2: KnowledgeBase 加 entities ARRAY 字段

**Files:**
- Modify: `src/MedicalRag/core/KnowledgeBase.py:20-26` (AllFields)
- Modify: `src/MedicalRag/core/KnowledgeBase.py:130-132` (schema 定义)

- [ ] **Step 1: AllFields 加 "entities"**

`src/MedicalRag/core/KnowledgeBase.py:20` 附近，将：

```python
AllFields = [
    "pk", "text",
    "summary", "document",
    "source", "source_name",
    "lt_doc_id", "chunk_id",
    "summary_dense", "text_dense", "text_sparse"
]
```

改为：

```python
AllFields = [
    "pk", "text",
    "summary", "document",
    "source", "source_name",
    "lt_doc_id", "chunk_id",
    "summary_dense", "text_dense", "text_sparse",
    "entities"
]
```

- [ ] **Step 2: schema 加 entities ARRAY 字段**

在 `text_sparse` 字段定义之后、`if self.embedding_config.text_sparse.provider == "self":` 之前，添加：

```python
schema.add_field(
    field_name="entities",
    datatype=DataType.ARRAY,
    element_type=DataType.VARCHAR,
    max_capacity=50,
    max_length=128,
)
```

- [ ] **Step 3: 验证 schema 创建不报错**

```bash
python -c "
import sys; sys.path.insert(0,'src')
from MedicalRag.config.loader import ConfigLoader
from MedicalRag.core.KnowledgeBase import MedicalHybridKnowledgeBase
config = ConfigLoader().config
config.milvus.drop_old = False  # 不实际创建
kb = MedicalHybridKnowledgeBase(config)
print('AllFields:', [f for f in dir(kb) if not f.startswith('_')])
print('OK')
" 2>&1 | grep -v "protobuf\|warn\|UserWarning"
```

Expected: `OK`

---

### Task 3: 离线实体标注脚本

**Files:**
- Create: `scripts/03_tag_entities.py`

- [ ] **Step 1: 创建脚本**

```python
"""
离线实体标注：给 Milvus 中的教材 chunk 添加 entities 字段。

用 Ollama qwen2.5:7b 提取 chunk 中的医学实体，与 CMeIE KG 实体名做交集验证。

用法:
    python scripts/03_tag_entities.py [--workers 8] [--batch_size 50]
"""

import argparse
import json
import logging
import os
import sqlite3
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

KG_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "cmeie_kg.db")
OLLAMA_URL = "http://localhost:11435"
OLLAMA_MODEL = "qwen2.5:7b"

ENTITY_PROMPT = """请从以下医学文本中提取所有医学实体，包括：疾病名、症状名、药物名、检查项目名。

只输出 JSON 数组，不要输出其他内容。每个实体一个字符串。

文本：
{text}

输出格式：["实体1", "实体2", "实体3"]"""


def load_kg_entities(db_path: str) -> set:
    """从 CMeIE KG 加载所有实体名"""
    conn = sqlite3.connect(db_path)
    entities = set()
    # 疾病名
    for row in conn.execute("SELECT name FROM diseases"):
        entities.add(row[0])
    # 症状名
    for row in conn.execute("SELECT DISTINCT symptom FROM symptom_disease"):
        entities.add(row[0])
    # relations 中的 object（药物、检查等）
    for row in conn.execute("SELECT DISTINCT object FROM relations"):
        entities.add(row[0])
    conn.close()
    logger.info(f"KG 实体总数: {len(entities)}")
    return entities


def extract_entities(text: str, ollama_url: str, model: str) -> list:
    """用 LLM 从文本中提取实体"""
    import urllib.request

    body = json.dumps({
        "model": model,
        "messages": [{"role": "user", "content": ENTITY_PROMPT.format(text=text[:1500])}],
        "temperature": 0.1,
        "max_tokens": 300,
    }).encode("utf-8")

    req = urllib.request.Request(
        f"{ollama_url}/v1/chat/completions",
        data=body,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        data = json.loads(resp.read().decode("utf-8"))
        content = data["choices"][0]["message"]["content"]
        # 去除 think 标签
        content = re.sub(r"<think>.*?</think>", "", content, flags=re.DOTALL).strip()
        return json.loads(content[content.find("["):content.rfind("]") + 1])


import re


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--batch_size", type=int, default=50)
    args = parser.parse_args()

    # 1. 加载 KG 实体
    kg_entities = load_kg_entities(KG_PATH)

    # 2. 连接 Milvus
    from pymilvus import MilvusClient
    from MedicalRag.config.loader import ConfigLoader
    config = ConfigLoader().config
    client = MilvusClient(uri=config.milvus.uri, token=config.milvus.token)

    # 3. 读取所有教材 chunk
    results = client.query(
        collection_name=config.milvus.collection_name,
        filter='source == "literature"',
        output_fields=["pk", "text", "source_name"],
        limit=50000,
    )
    logger.info(f"教材 chunk 总数: {len(results)}")

    # 4. 过滤已有 entities 的
    to_process = [r for r in results if not r.get("entities")]
    logger.info(f"待标注: {len(to_process)}")

    # 5. 并行提取实体
    success = 0
    fail = 0
    lock = threading.Lock()
    start = time.time()

    def process_one(item):
        nonlocal success, fail
        pk = item["pk"]
        text = item.get("text", "")
        try:
            raw_entities = extract_entities(text, OLLAMA_URL, OLLAMA_MODEL)
            # 与 KG 实体做交集
            matched = [e for e in raw_entities if e in kg_entities]
            if matched:
                client.upsert(
                    collection_name=config.milvus.collection_name,
                    data=[{"pk": pk, "entities": matched[:50]}],
                )
            with lock:
                success += 1
        except Exception as e:
            with lock:
                fail += 1
            logger.warning(f"标注失败 pk={pk}: {e}")

    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futures = [ex.submit(process_one, item) for item in to_process]
        for i, f in enumerate(as_completed(futures)):
            f.result()
            if (i + 1) % 100 == 0:
                elapsed = time.time() - start
                rate = (i + 1) / elapsed
                eta = (len(to_process) - i - 1) / max(rate, 0.01)
                logger.info(f"进度: {i+1}/{len(to_process)} ({success} ok, {fail} fail) ETA: {eta/60:.0f}min")

    logger.info(f"完成! 成功: {success}, 失败: {fail}, 耗时: {(time.time()-start)/60:.1f}min")


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: 验证脚本语法**

```bash
python -c "import py_compile; py_compile.compile('scripts/03_tag_entities.py', doraise=True)" && echo "OK"
```

Expected: `OK`

---

### Task 4: KG 并行召回节点

**Files:**
- Create: `src/MedicalRag/agent/kg_search.py`

- [ ] **Step 1: 创建 kg_search.py**

```python
"""
KG 并行召回节点

从 query 中提取实体 → 查 KG 三元组 → 格式化事实 + Milvus 实体匹配 chunk
"""

import logging
from typing import List

from langchain_core.documents import Document

from .KGClient import KGClient
from ..config.models import AppConfig

logger = logging.getLogger(__name__)


def kg_search_node(
    state: dict,
    kg_client: KGClient,
    app_config: AppConfig,
    show_debug: bool = False,
) -> dict:
    """
    KG 并行召回节点。

    写入:
        state["kg_facts"]         — KG 三元组格式化文本
        state["kg_related_docs"]  — entities 包含 KG 实体的 chunk
    """
    query = state.get("query", "")

    # 1. 从 query 提取实体
    entities = kg_client.extract_entities(query)
    all_entities = entities["diseases"] + entities["symptoms"]

    if not all_entities:
        if show_debug:
            logger.info("KG: 未提取到实体，跳过")
        return {"kg_facts": "", "kg_related_docs": []}

    # 2. 查 KG 三元组
    facts_parts = []
    kg_entity_set = set()

    for disease in entities["diseases"][:3]:
        info = kg_client.lookup_disease(disease)
        lines = [f"疾病：{disease}"]
        if info["symptoms"]:
            symptoms = ", ".join(s for s, _ in info["symptoms"][:5])
            lines.append(f"常见症状：{symptoms}")
            kg_entity_set.update(s for s, _ in info["symptoms"][:5])
        if info["drugs"]:
            drugs = ", ".join(d for d, _ in info["drugs"][:5])
            lines.append(f"治疗药物：{drugs}")
            kg_entity_set.update(d for d, _ in info["drugs"][:5])
        if info["complications"]:
            lines.append(f"并发症：{', '.join(info['complications'][:5])}")
            kg_entity_set.update(info["complications"][:5])
        if info["lab_tests"]:
            lines.append(f"相关检查：{', '.join(info['lab_tests'][:5])}")
            kg_entity_set.update(info["lab_tests"][:5])
        kg_entity_set.add(disease)
        facts_parts.append("。".join(lines) + "。")

    for symptom in entities["symptoms"][:3]:
        related = kg_client.lookup_symptom(symptom)
        if related:
            diseases = ", ".join(d for d, _ in related[:5])
            facts_parts.append(f"症状：{symptom}。可能疾病：{diseases}。")
            kg_entity_set.add(symptom)
            kg_entity_set.update(d for d, _ in related[:5])

    kg_facts = "\n".join(f"- {f}" for f in facts_parts)

    # 3. Milvus ARRAY_CONTAINS 检索实体匹配 chunk
    kg_related_docs = []
    if kg_entity_set:
        try:
            from pymilvus import MilvusClient
            client = MilvusClient(uri=app_config.milvus.uri, token=app_config.milvus.token)

            # 用 ARRAY_CONTAINS_ANY 过滤（Milvus 2.6 支持）
            # 如果不支持，退化为逐个 ARRAY_CONTAINS
            entity_list = list(kg_entity_set)[:10]
            filter_expr = " or ".join(
                f"ARRAY_CONTAINS(entities, '{e}')" for e in entity_list
            )

            results = client.search(
                collection_name=app_config.milvus.collection_name,
                data=[kg_client._encode_query_for_search(query)],
                anns_field="summary_dense",
                search_params={"metric_type": "COSINE", "params": {"ef": 64}},
                limit=10,
                output_fields=["text", "summary", "document", "source", "source_name",
                               "lt_doc_id", "chunk_id", "entities"],
                filter=filter_expr,
            )

            if results and results[0]:
                for hit in results[0]:
                    kg_related_docs.append(
                        Document(
                            page_content=hit.get("text", ""),
                            metadata={
                                "pk": hit.get("pk", ""),
                                "distance": hit.get("distance", 0),
                                "chunk_id": hit.get("chunk_id", -1),
                                "summary": hit.get("summary", ""),
                                "document": hit.get("document", ""),
                                "source": hit.get("source", ""),
                                "source_name": hit.get("source_name", ""),
                                "lt_doc_id": hit.get("lt_doc_id", ""),
                                "entities": hit.get("entities", []),
                            },
                        )
                    )
        except Exception as e:
            logger.warning(f"KG Milvus 检索失败: {e}")

    if show_debug:
        logger.info(f"KG 召回: {len(kg_related_docs)} 条 chunk, {len(kg_entity_set)} 个实体")

    return {"kg_facts": kg_facts, "kg_related_docs": kg_related_docs}
```

- [ ] **Step 2: 验证语法**

```bash
python -c "import py_compile; py_compile.compile('src/MedicalRag/agent/kg_search.py', doraise=True)" && echo "OK"
```

Expected: `OK`

---

### Task 5: 修改 SearchGraph — 并行节点 + merge + 去除旧扩展

**Files:**
- Modify: `src/MedicalRag/agent/SearchGraph.py`

这是核心改动，涉及三个部分：去除旧 KG 扩展、添加并行节点、添加 merge_results、修改 rag 节点。

- [ ] **Step 1: 去除 intent_db_search 中的 KG 查询扩展**

`src/MedicalRag/agent/SearchGraph.py:109-116`，删除：

```python
    # KG 查询扩展：扩展检索 query 的关键词
    search_query = query
    try:
        from .KGClient import KGClient
        kg = KGClient()
        search_query = kg.expand_query(query)
    except Exception as e:
        logger.warning(f"KG 扩展失败，使用原始 query: {e}")
```

并将后续的 `search_query` 改回 `query`（第 119、136 行）。

- [ ] **Step 2: intent_db_search 写入 db_docs 而不是 docs**

将 `state["docs"].extend(docs)` 改为 `state["db_docs"] = docs`。

- [ ] **Step 3: 新增 merge_results 节点函数**

在 `intent_db_search` 函数之后添加：

```python
def merge_results(
    state: SearchMessagesState,
    show_debug: bool,
) -> SearchMessagesState:
    """合并 db_search 和 kg_search 的结果，用 KG 实体匹配加分排序"""
    db_docs = state.get("db_docs", [])
    kg_docs = state.get("kg_related_docs", [])
    kg_facts = state.get("kg_facts", "")

    # 去重（按 pk）
    seen_pks = set()
    merged = []
    for doc in db_docs + kg_docs:
        pk = doc.metadata.get("pk", id(doc))
        if pk not in seen_pks:
            seen_pks.add(pk)
            merged.append(doc)

    # 从 kg_facts 提取实体集合
    kg_entity_set = set()
    if kg_facts:
        for line in kg_facts.split("\n"):
            line = line.strip("- ").strip()
            for part in line.split("。"):
                if "：" in part:
                    _, val = part.split("：", 1)
                    for entity in val.split("，"):
                        entity = entity.strip()
                        if entity:
                            kg_entity_set.add(entity)

    # 加分排序：entities 字段与 KG 实体交集数
    def entity_score(doc):
        doc_entities = doc.metadata.get("entities", [])
        if not doc_entities or not kg_entity_set:
            return 0
        return len(set(doc_entities) & kg_entity_set)

    merged.sort(key=lambda d: (entity_score(d), d.metadata.get("distance", 0)), reverse=True)

    # 保留 top-10
    final_docs = merged[:10]

    if show_debug:
        logger.info(f"merge: db={len(db_docs)} + kg={len(kg_docs)} → {len(merged)} 去重 → top-{len(final_docs)}")

    return {"docs": final_docs}
```

- [ ] **Step 4: 修改 build_search_graph — 添加并行节点和 merge**

在 `build_search_graph` 方法中，将：

```python
g.add_node("db_search", db_search_node)
# ... network_search_node, rag_node 等
g.set_entry_point("db_search")

if self.config.agent.network_search_enabled:
    g.add_edge("db_search", "web_search")
    g.add_edge("web_search", "rag")
else:
    g.add_edge("db_search", "rag")
```

改为：

```python
g.add_node("db_search", db_search_node)

# KG 并行召回节点
from .kg_search import kg_search_node
from .KGClient import KGClient
kg_node = partial(
    kg_search_node,
    kg_client=KGClient(),
    app_config=self.config,
    show_debug=self.config.multi_dialogue_rag.console_debug,
)
g.add_node("kg_search", kg_node)

# merge_results 节点
merge_node = partial(
    merge_results,
    show_debug=self.config.multi_dialogue_rag.console_debug,
)
g.add_node("merge_results", merge_node)

g.add_node("web_search", network_search_node)
g.add_node("rag", rag_node)
# ... finish_success, finish_disclaimer, finish_fail, judge 不变

g.set_entry_point("db_search")

# db_search 和 kg_search 并行 → merge_results
g.add_edge("db_search", "merge_results")
g.add_edge("kg_search", "merge_results")

if self.config.agent.network_search_enabled:
    g.add_edge("merge_results", "web_search")
    g.add_edge("web_search", "rag")
else:
    g.add_edge("merge_results", "rag")

# rag → judge 等后续逻辑不变
```

- [ ] **Step 5: 修改 rag 节点，传入 kg_facts**

在 `rag` 函数中，将 prompt 构建改为：

```python
def rag(
    state: SearchMessagesState,
    llm: BaseChatModel,
    show_debug: bool
) -> SearchMessagesState:
    if show_debug:
        logger.info(f"开始RAG...")
    sys = get_prompt_template("basic_rag")["system"]
    user = get_prompt_template("basic_rag")["user"]

    # 构建 KG 事实段落
    kg_facts = state.get("kg_facts", "")
    if kg_facts:
        kg_section = (
            "\n# 绝对事实关系（来自知识图谱，不可编造）\n"
            f"{kg_facts}\n"
            "回答时必须优先基于以上事实关系，不允许编造实体间关系。\n"
        )
    else:
        kg_section = ""

    prompt = [
        SystemMessage(content=sys),
        HumanMessage(content=user.format(
            kg_facts_section=kg_section,
            all_document_str=format_document_str(state.get("docs", [])),
            input=state["query"]
        ))
    ]

    # ... 后续 llm.stream 逻辑不变
```

- [ ] **Step 6: 验证语法**

```bash
python -c "import sys; sys.path.insert(0,'src'); from MedicalRag.agent.SearchGraph import SearchGraph; print('OK')"
```

Expected: `OK`

---

### Task 6: 修改 basic_rag prompt 模板

**Files:**
- Modify: `src/MedicalRag/prompts/templates.py:11-21`

- [ ] **Step 1: 在 BASIC_RAG_USER_PROMPT 中加入 kg_facts_section 占位符**

将：

```python
BASIC_RAG_USER_PROMPT = """# 要求
1. 必须严格基于提供的参考资料回答问题
2. 如果参考资料中没有相关信息，请明确说明"根据提供的资料无法回答此问题"
3. 回答要专业、准确，同时通俗易懂，不需要长篇大论
4. 不要编造或推测未在资料中提及的信息
5. 如涉及具体诊疗建议，请提醒用户咨询专业医生
# 参考资料
{all_document_str}
# 用户问题
{input}
请基于以上参考资料回答用户问题。如果资料不足以回答问题，请如实说明。"""
```

改为：

```python
BASIC_RAG_USER_PROMPT = """# 要求
1. 必须严格基于提供的参考资料回答问题
2. 如果参考资料中没有相关信息，请明确说明"根据提供的资料无法回答此问题"
3. 回答要专业、准确，同时通俗易懂，不需要长篇大论
4. 不要编造或推测未在资料中提及的信息
5. 如涉及具体诊疗建议，请提醒用户咨询专业医生
{kg_facts_section}# 参考资料
{all_document_str}
# 用户问题
{input}
请基于以上参考资料回答用户问题。如果资料不足以回答问题，请如实说明。"""
```

注意：`{kg_facts_section}` 后面没有换行——当 KG 事实为空时，空字符串不会产生多余空行。

- [ ] **Step 2: 验证模板格式化不报错**

```bash
python -c "
import sys; sys.path.insert(0,'src')
from MedicalRag.prompts.templates import get_prompt_template
tmpl = get_prompt_template('basic_rag')
# 无 KG 事实
result = tmpl['user'].format(kg_facts_section='', all_document_str='test docs', input='test query')
assert 'test docs' in result
assert '绝对事实' not in result
# 有 KG 事实
kg = '\n# 绝对事实关系\n- 疾病：感冒。症状：发热。\n'
result2 = tmpl['user'].format(kg_facts_section=kg, all_document_str='test docs', input='test query')
assert '绝对事实' in result2
print('OK')
"
```

Expected: `OK`

---

### Task 7: 验证完整链路

- [ ] **Step 1: 验证所有 import 正常**

```bash
python -c "
from MedicalRag.agent.SearchGraph import SearchGraph, SearchMessagesState
from MedicalRag.agent.kg_search import kg_search_node
from MedicalRag.agent.KGClient import KGClient
from MedicalRag.prompts.templates import get_prompt_template
print('All imports OK')
" 2>&1 | grep -v "protobuf\|warn\|UserWarning"
```

Expected: `All imports OK`

- [ ] **Step 2: 验证 KGClient 实体提取**

```bash
python -c "
import sys; sys.path.insert(0,'src')
from MedicalRag.agent.KGClient import KGClient
kg = KGClient()
e = kg.extract_entities('高血压患者出现蛋白尿该如何处理')
print('diseases:', e['diseases'])
print('symptoms:', e['symptoms'])
" 2>&1 | grep -v "protobuf\|warn\|UserWarning"
```

Expected: diseases 包含"高血压"和/或"蛋白尿"

- [ ] **Step 3: 验证 SearchGraph 构建成功**

```bash
python -c "
import sys; sys.path.insert(0,'src')
from MedicalRag.config.loader import ConfigLoader
from MedicalRag.core.utils import create_llm_client
from MedicalRag.agent.SearchGraph import SearchGraph
config = ConfigLoader().config
llm = create_llm_client(config.llm)
sg = SearchGraph(config, llm, intent='diagnosis')
sg.build_search_graph()
print('SearchGraph build OK')
print('Nodes:', list(sg.search_graph.get_graph().nodes))
" 2>&1 | grep -v "protobuf\|warn\|UserWarning"
```

Expected: nodes 包含 `db_search`, `kg_search`, `merge_results`, `rag`, `judge`

- [ ] **Step 4: 运行一次完整查询测试**

```bash
export MIMO_API_KEY="tp-cjk1tqwtcf8yy94xo7nw9117wj5rrow1wla7iuot4nswb2sj"
python -c "
import sys, os; sys.path.insert(0,'src')
from MedicalRag.config.loader import ConfigLoader
from MedicalRag.core.utils import create_llm_client
from MedicalRag.agent.SearchGraph import SearchGraph
from langchain_core.messages import HumanMessage
config = ConfigLoader().config
config.agent.network_search_enabled = False
llm = create_llm_client(config.llm)
sg = SearchGraph(config, llm, intent='diagnosis')
sg.build_search_graph()
result = sg.run({
    'query': '高血压患者出现蛋白尿该如何处理',
    'intent': 'diagnosis',
    'main_messages': [HumanMessage(content='高血压患者出现蛋白尿该如何处理')],
    'other_messages': [], 'db_docs': [], 'kg_facts': '', 'kg_related_docs': [],
    'docs': [], 'summary': '', 'retry': 2, 'final': '',
})
print('KG facts:', result.get('kg_facts', '')[:200])
print('DB docs:', len(result.get('db_docs', [])))
print('KG docs:', len(result.get('kg_related_docs', [])))
print('Final docs:', len(result.get('docs', [])))
print('Answer:', (result.get('final') or result.get('summary', ''))[:200])
" 2>&1 | grep -E "KG facts:|DB docs:|KG docs:|Final docs:|Answer:"
```

Expected: KG facts 非空，DB docs 和 KG docs 各有结果，Final docs 合并后有内容

---

### Task 8: 评测

- [ ] **Step 1: 用现有评测集跑一轮 SimpleRAG baseline vs Agent+KG**

在 `scripts/06f_eval_group.py` 中已有的 baseline 和 kg 模式基础上，确认 Agent 模式使用了新的 KG 并行召回。

- [ ] **Step 2: 记录结果到 docs/eval_summary.md**

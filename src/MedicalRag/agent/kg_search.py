"""
KG 并行召回节点

从 query 中提取实体 → 查 KG 三元组 → 格式化事实 + Milvus 实体匹配 chunk
"""

import logging
import os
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
        if info["causes"]:
            lines.append(f"病因：{', '.join(info['causes'][:5])}")
            kg_entity_set.update(info["causes"][:5])
        if info["diff_diagnosis"]:
            lines.append(f"鉴别诊断：{', '.join(info['diff_diagnosis'][:5])}")
            kg_entity_set.update(info["diff_diagnosis"][:5])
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

    # 3. 从 SQLite 实体映射中查找包含 KG 实体的 chunk
    kg_related_docs = []
    if kg_entity_set:
        try:
            import sqlite3
            import json as _json
            entity_db_path = os.path.join(
                os.path.dirname(__file__), "..", "..", "..", "data", "chunk_entities.db"
            )
            if os.path.exists(entity_db_path):
                conn = sqlite3.connect(entity_db_path)
                rows = conn.execute("SELECT pk, entities FROM chunk_entities").fetchall()
                conn.close()

                entity_list = list(kg_entity_set)
                scored = []
                for pk, entities_json in rows:
                    chunk_entities = set(_json.loads(entities_json) if entities_json else [])
                    overlap = chunk_entities & kg_entity_set
                    if overlap:
                        scored.append((pk, len(overlap), chunk_entities))

                # 按交集数排序，取 top-10
                scored.sort(key=lambda x: x[1], reverse=True)

                if scored:
                    from pymilvus import MilvusClient
                    client = MilvusClient(uri=app_config.milvus.uri, token=app_config.milvus.token)
                    top_pks = [s[0] for s in scored[:10]]

                    for pk, overlap_count, chunk_entities in scored[:10]:
                        # 从 Milvus 读取完整 chunk
                        hits = client.get(
                            collection_name=app_config.milvus.collection_name,
                            ids=[pk] if isinstance(pk, str) else [pk],
                            output_fields=["text", "summary", "document", "source", "source_name",
                                           "lt_doc_id", "chunk_id"],
                        )
                        if hits:
                            hit = hits[0]
                            kg_related_docs.append(
                                Document(
                                    page_content=hit.get("text", ""),
                                    metadata={
                                        "pk": pk,
                                        "distance": 0,
                                        "chunk_id": hit.get("chunk_id", -1),
                                        "summary": hit.get("summary", ""),
                                        "document": hit.get("document", ""),
                                        "source": hit.get("source", ""),
                                        "source_name": hit.get("source_name", ""),
                                        "lt_doc_id": hit.get("lt_doc_id", ""),
                                        "entities": list(chunk_entities),
                                    },
                                )
                            )
        except Exception as e:
            logger.warning(f"KG 实体检索失败: {e}")

    if show_debug:
        logger.info(f"KG 召回: {len(kg_related_docs)} 条 chunk, {len(kg_entity_set)} 个实体")

    return {"kg_facts": kg_facts, "kg_related_docs": kg_related_docs}

"""
教材结构化摘要向量化入库

与 QA 数据不同，教材 chunk 的摘要带有结构化标签（核心主题、疾病/症状等）。
本脚本在嵌入前清理标签字符，并将清理后的关键词串拼接到 text 字段头部，
提升 BM25 和 text_dense 的关键词密度。

用法:
    python scripts/02b_ingest_textbooks.py --input data/textbook_chunks.jsonl [--batch_size 100]

注意事项:
    - 保护现有 QA 数据：临时设置 drop_old=False
    - 不重建索引：复用已有索引，避免影响已有检索
    - 自动去重：hash_id = md5(原始summary)，中断重跑不会重复插入
"""

import argparse
import hashlib
import logging
import re
from copy import deepcopy
from pathlib import Path

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from datasets import load_dataset
from tqdm import tqdm

from MedicalRag.config.loader import ConfigLoader
from MedicalRag.core.IngestionPipeline import IngestionPipeline, prepare_multi_vector_documents
from MedicalRag.core.KnowledgeBase import MedicalHybridKnowledgeBase
from MedicalRag.embed.sparse import Vocabulary
from langchain_core.documents import Document
from typing import List, Dict, Any

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# 结构化摘要清理
# ---------------------------------------------------------------------------

SUMMARY_LABELS = [
    "核心主题：", "核心主题:",
    "疾病/症状：", "疾病/症状:",
    "核心逻辑：", "核心逻辑:",
    "关键词：", "关键词:",
]


def clean_summary_for_embedding(raw_summary: str) -> str:
    """
    剔除模板标签和占位词，只保留纯实体和逻辑文本，用于 embedding 和 BM25。
    """
    text = raw_summary
    for label in SUMMARY_LABELS:
        text = text.replace(label, " ")
    # 移除孤立的占位词
    text = text.replace("\n无\n", "\n").replace(" 无 ", " ")
    if text.startswith("无\n"):
        text = text[2:]
    # 移除多余空白和空行
    text = re.sub(r"\s+", " ", text).strip()
    return text


def prepare_textbook_documents(raw_records: List[Dict[str, Any]]) -> List[Document]:
    """
    教材文档预处理（替代 prepare_multi_vector_documents 的 literature 路径）。

    关键改动:
    1. summary_dense 嵌入清理后的摘要（无模板标签）
    2. text = 清理摘要 + 正文 → text_dense + BM25 均受益于关键词密度
    3. metadata.summary 保持原始结构化格式 → LLM 阅读用
    """
    documents = []

    for record in tqdm(raw_records, desc="预处理教材文档"):
        raw_summary = str(record.get("summary", "") or "")
        document_text = str(record.get("document", "") or "")
        source = str(record.get("source", "literature") or "literature")
        source_name = str(record.get("source_name", "") or "")
        lt_doc_id = str(record.get("lt_doc_id", "") or "")
        chunk_id = record.get("chunk_id", -1)

        # 清理摘要 → embedding 用
        cleaned = clean_summary_for_embedding(raw_summary)

        # text = 清理摘要关键词 + 正文 → text_dense + BM25
        text = f"{cleaned}\n\n{document_text}"

        # 元数据：保留原始结构化摘要（LLM 阅读）
        metadata = {
            "summary": raw_summary,       # 结构化格式，LLM 阅读
            "document": document_text,    # chunk 正文
            "source": source,
            "source_name": source_name,
            "hash_id": hashlib.md5(raw_summary.encode("UTF-8")).hexdigest(),
            "lt_doc_id": lt_doc_id,
            "chunk_id": chunk_id,
        }

        # 额外字段（source_path, char_count 等）
        for key, value in record.items():
            if key not in ("summary", "document", "source", "source_name", "lt_doc_id", "chunk_id"):
                metadata[key] = value

        doc = Document(
            page_content=text,       # 存入 Milvus 的 text 字段 → BM25 + text_dense
            metadata=metadata,
        )
        documents.append(doc)

    return documents


# ---------------------------------------------------------------------------
# IngestionPipeline 子类：覆盖 run 方法
# ---------------------------------------------------------------------------

class TextbookIngestionPipeline(IngestionPipeline):
    """教材专用入库管线：跳过 create_collection + build_index，保护已有数据"""

    def run(self, raw_records: List[Dict[str, Any]]) -> bool:
        if self.config.embedding.text_sparse.provider == "self":
            _vocab = Vocabulary.load(self.config.embedding.text_sparse.vocab_path_or_name)
            if _vocab is None:
                raise RuntimeError("请完成词表初始化")

        try:
            logger.info("预处理教材文档（清理标签 + 拼接关键词）...")
            documents = prepare_textbook_documents(raw_records)

            batch_size = 100
            total_inserted = 0

            logger.info(f"开始插入 {len(documents)} 个文档 (batch_size={batch_size})...")
            for i in tqdm(range(0, len(documents), batch_size)):
                batch = documents[i:i + batch_size]
                ids = self.kb.add_documents(batch)
                total_inserted += ids

            logger.info(f"入库完成！共插入 {total_inserted} 条教材 chunk")
            return True

        except Exception:
            logger.exception("教材入库失败")
            return False


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="教材结构化摘要向量化入库")
    parser.add_argument("--input", default="data/textbook_chunks.jsonl", help="教材 JSONL 路径")
    parser.add_argument("--batch_size", type=int, default=100, help="批量插入大小")
    parser.add_argument("--dry_run", action="store_true", help="仅预处理不入库，查看样例")
    args = parser.parse_args()

    # 1. 加载数据
    logger.info(f"加载数据: {args.input}")
    raw_data = load_dataset("json", data_files=args.input, split="train")
    logger.info(f"共 {len(raw_data)} 条教材 chunk")

    if args.dry_run:
        docs = prepare_textbook_documents(raw_data)
        logger.info(f"预处理完成: {len(docs)} 个 Document")
        # 展示样例
        for i, doc in enumerate(docs[:3]):
            logger.info(f"\n=== 样例 {i+1} [{doc.metadata['source_name']}] ===")
            logger.info(f"  source_path: {doc.metadata.get('source_path', '?')}")
            logger.info(f"  summary (LLM用): {doc.metadata['summary'][:120]}...")
            logger.info(f"  text 前200字: {doc.page_content[:200]}...")
            logger.info(f"  hash_id: {doc.metadata['hash_id']}")
        return

    # 2. 配置
    config_manager = ConfigLoader()
    config = config_manager.config

    # 保护现有数据
    logger.info("设置 drop_old=False (保护已有 QA 数据)")
    config.milvus.drop_old = False

    # 覆盖字段映射
    config.data.summary_field = "summary"
    config.data.document_field = "document"
    config.data.default_source = "literature"

    # 3. 入库
    pipeline = TextbookIngestionPipeline(config)
    success = pipeline.run(raw_data)

    if success:
        logger.info(f"✅ 教材入库完成，输出: data/textbook_chunks.jsonl")


if __name__ == "__main__":
    main()

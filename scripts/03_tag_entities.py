"""
离线实体标注：给教材 chunk 标注医学实体，存入 SQLite。

用 Ollama qwen2.5:7b 提取 chunk 中的医学实体，与 CMeIE KG 实体名做交集验证。
实体映射存入 data/chunk_entities.db（pk → entities），不修改 Milvus schema。

用法:
    python scripts/03_tag_entities.py [--workers 8]
"""

import argparse
import json
import logging
import os
import re
import sqlite3
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

KG_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "cmeie_kg.db")
ENTITY_DB_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "chunk_entities.db")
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
    for row in conn.execute("SELECT name FROM diseases"):
        entities.add(row[0])
    for row in conn.execute("SELECT DISTINCT symptom FROM symptom_disease"):
        entities.add(row[0])
    for row in conn.execute("SELECT DISTINCT object FROM relations"):
        entities.add(row[0])
    conn.close()
    logger.info(f"KG 实体总数: {len(entities)}")
    return entities


def init_entity_db(db_path: str):
    """初始化实体映射 SQLite"""
    conn = sqlite3.connect(db_path)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS chunk_entities (
            pk TEXT PRIMARY KEY,
            source_name TEXT,
            entities TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)
    conn.commit()
    conn.close()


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
        content = re.sub(r"<think>.*?</think>", "", content, flags=re.DOTALL).strip()

        # 找到 JSON 数组
        start = content.find("[")
        end = content.rfind("]")
        if start == -1 or end == -1 or end <= start:
            return []
        return json.loads(content[start:end + 1])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    # 1. 加载 KG 实体
    kg_entities = load_kg_entities(KG_PATH)

    # 2. 初始化 SQLite
    init_entity_db(ENTITY_DB_PATH)

    # 3. 连接 Milvus
    from pymilvus import MilvusClient
    from MedicalRag.config.loader import ConfigLoader
    config = ConfigLoader().config
    client = MilvusClient(uri=config.milvus.uri, token=config.milvus.token)

    # 4. 读取所有教材 chunk（Milvus query 限制 limit <= 16384）
    results = client.query(
        collection_name=config.milvus.collection_name,
        filter='source == "literature"',
        output_fields=["pk", "text", "source_name"],
        limit=16384,
    )
    logger.info(f"教材 chunk 总数: {len(results)}")

    # 5. 过滤已有 entities 的
    conn = sqlite3.connect(ENTITY_DB_PATH)
    existing = set(row[0] for row in conn.execute("SELECT pk FROM chunk_entities"))
    conn.close()
    to_process = [r for r in results if r["pk"] not in existing]
    logger.info(f"待标注: {len(to_process)} (已有: {len(existing)})")

    # 6. 并行提取实体
    success = 0
    fail = 0
    lock = threading.Lock()
    start = time.time()

    def process_one(item):
        nonlocal success, fail
        pk = item["pk"]
        text = item.get("text", "")
        source_name = item.get("source_name", "")
        try:
            raw_entities = extract_entities(text, OLLAMA_URL, OLLAMA_MODEL)
            matched = [e for e in raw_entities if e in kg_entities]
            # 写入 SQLite
            local_conn = sqlite3.connect(ENTITY_DB_PATH)
            local_conn.execute(
                "INSERT OR REPLACE INTO chunk_entities (pk, source_name, entities) VALUES (?, ?, ?)",
                (pk, source_name, json.dumps(matched, ensure_ascii=False)),
            )
            local_conn.commit()
            local_conn.close()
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
    logger.info(f"实体映射已存入: {ENTITY_DB_PATH}")


if __name__ == "__main__":
    main()

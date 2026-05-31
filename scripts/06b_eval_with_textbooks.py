"""
教材贡献度评测 — 控制单变量

对比同一检索管线（SimpleRAG）在有/无教材数据下的 ragas 指标，
唯一变量：是否包含教材（source=literature）chunk。

用法:
    python scripts/06b_eval_with_textbooks.py [--sample_size 20]
"""

import json
import logging
import os
import random
import sys
from collections import Counter

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)
logging.getLogger("httpx").setLevel(logging.WARNING)

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from MedicalRag.config.loader import ConfigLoader
from MedicalRag.baseline.SimpleRag import SimpleRAG
from MedicalRag.baseline.RagEvaluate import run_ragas_eval
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from datasets import load_dataset
from tqdm import tqdm

MIMO_BASE_URL = os.getenv("MIMO_BASE_URL", "https://token-plan-cn.xiaomimimo.com/v1")
MIMO_API_KEY = os.getenv("MIMO_API_KEY", "")
EVAL_MODEL = "mimo-v2.5"   # 不用 pro，更快
GEN_MODEL = "mimo-v2.5"

SAMPLE_SIZE = 20


def is_bad_sample(question: str, answer: str) -> tuple:
    """过滤问题样本"""
    if len(answer.strip()) < 50:
        return True, f"答案过短({len(answer)}字)"
    if any(kw in question for kw in ["种子", "菜地", "施肥", "浇水", "发芽", "盆栽"]):
        return True, "非医学问题"
    if len(question) < 15 and ("这种" in question or "该" in question or "上述" in question):
        return True, "指代不明"
    return False, ""


def run_one(label: str, config, expr_filter: str, samples, eval_llm, eval_emb):
    """跑一组评测。expr_filter=None 表示不过滤（QA+教材），= 'source == \"qa\"' 表示仅 QA。"""
    logger.info(f"\n{'='*60}")
    logger.info(f"  {label}")
    logger.info(f"{'='*60}")

    rag = SimpleRAG(config)

    # 设置过滤条件
    if expr_filter:
        for req in rag.search_config.requests:
            req.expr = expr_filter
        rag.update_search_config(rag.search_config)

    qs, ctxs, resps, refs = [], [], [], []
    for item in tqdm(samples, desc=label):
        q = item["question"]
        r = rag.answer(q, return_document=True)
        qs.append(q)
        resps.append(r["answer"])
        ctxs.append([d.metadata.get("document", d.page_content) for d in r["documents"]])
        refs.append(str(item["reference"]))

    # 打印样例
    for i in range(min(3, len(qs))):
        logger.info(f"[样例{i+1}] Q: {qs[i][:50]}...")
        logger.info(f"  A: {resps[i][:100]}...")

    df = run_ragas_eval(qs, resps, ctxs, refs, eval_llm, eval_emb, max_workers=2)
    metrics = {}
    for col in df.columns:
        if col not in ("user_input", "retrieved_contexts", "response", "reference"):
            val = df[col].dropna().mean()
            metrics[col] = float(val)
    return metrics


def main():
    config_manager = ConfigLoader()
    config = config_manager.config

    # 加载新评测集
    raw_data = load_dataset("json", data_files="data/eval/medical_eval_20.jsonl", split="train")
    sampled = list(raw_data)
    logger.info(f"评测集: {len(sampled)} 题 "
                f"(教材={sum(1 for s in sampled if s.get('source_type')=='textbook')}, "
                f"KG={sum(1 for s in sampled if s.get('source_type')=='kg')})")

    # 评测 LLM
    eval_llm = ChatOpenAI(
        base_url=MIMO_BASE_URL, model=EVAL_MODEL,
        api_key=MIMO_API_KEY, temperature=0.0,
    )
    eval_emb = OpenAIEmbeddings(
        model="bge-m3", base_url="http://localhost:11435/v1",
        api_key="sk-local", check_embedding_ctx_length=False,
    )

    # ====== 组1: QA only ======
    metrics_qa = run_one(
        "SimpleRAG (QA only)",
        config,
        expr_filter='source == "qa"',
        samples=sampled,
        eval_llm=eval_llm,
        eval_emb=eval_emb,
    )

    # ====== 组2: QA + 教材 ======
    metrics_all = run_one(
        "SimpleRAG (QA + 教材)",
        config,
        expr_filter=None,   # 不过滤，搜全部
        samples=sampled,
        eval_llm=eval_llm,
        eval_emb=eval_emb,
    )

    # ====== 汇总 ======
    print("\n" + "=" * 70)
    print(f"教材贡献度评测 (n={SAMPLE_SIZE})")
    print(f"生成: {GEN_MODEL} | 评测: {EVAL_MODEL}")
    print(f"检索: SimpleRAG, summary_dense + text_sparse, weighted [0.8, 0.2]")
    print("=" * 70)
    print(f"{'指标':<25} {'QA only':>12} {'QA+教材':>12} {'提升':>12}")
    print("-" * 61)
    for key in metrics_qa:
        qa = metrics_qa[key]
        all_v = metrics_all.get(key, 0)
        diff = all_v - qa
        sign = "+" if diff >= 0 else ""
        print(f"{key:<25} {qa:>12.4f} {all_v:>12.4f} {sign}{diff:>11.4f}")
    print("=" * 70)

    # 保存
    os.makedirs("docs", exist_ok=True)
    result = {
        "sample_size": SAMPLE_SIZE,
        "generation_llm": GEN_MODEL,
        "eval_llm": EVAL_MODEL,
        "retrieval": "SimpleRAG, summary_dense+text_sparse, weighted [0.8,0.2]",
        "qa_only": metrics_qa,
        "qa_plus_textbooks": metrics_all,
        "comparison": {
            k: {"qa_only": metrics_qa[k], "qa_textbooks": metrics_all.get(k, 0),
                "diff": metrics_all.get(k, 0) - metrics_qa[k]}
            for k in metrics_qa
        },
    }
    from datetime import datetime
    timestamp = datetime.now().strftime("%Y%m%d_%H%M")
    out_file = f"docs/textbook_eval_results_{timestamp}.json"
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    print(f"\n结果: {out_file}")


if __name__ == "__main__":
    main()

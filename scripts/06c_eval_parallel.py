"""
并行评测脚本 — 两组同时跑，中间结果存盘防崩溃

用法:
    python scripts/06c_eval_parallel.py
"""

import json, logging, os, sys, time
from concurrent.futures import ProcessPoolExecutor, as_completed

logging.basicConfig(level=logging.WARNING)
logger = logging.getLogger(__name__)
logging.getLogger("httpx").setLevel(logging.WARNING)

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

MIMO_BASE_URL = os.getenv("MIMO_BASE_URL", "https://token-plan-cn.xiaomimimo.com/v1")
MIMO_API_KEY = os.getenv("MIMO_API_KEY", "")
EVAL_MODEL = "mimo-v2.5"


def run_one_group(args):
    """单个评测组（独立进程）"""
    label, expr_filter = args

    from MedicalRag.config.loader import ConfigLoader
    from MedicalRag.baseline.SimpleRag import SimpleRAG
    from MedicalRag.baseline.RagEvaluate import run_ragas_eval
    from langchain_openai import ChatOpenAI, OpenAIEmbeddings
    from datasets import load_dataset
    from tqdm import tqdm

    config = ConfigLoader().config
    rag = SimpleRAG(config)
    if expr_filter:
        for req in rag.search_config.requests:
            req.expr = expr_filter
        rag.update_search_config(rag.search_config)

    eval_data = load_dataset("json", data_files="data/eval/medical_eval_20.jsonl", split="train")

    eval_llm = ChatOpenAI(base_url=MIMO_BASE_URL, model=EVAL_MODEL, api_key=MIMO_API_KEY, temperature=0.0)
    eval_emb = OpenAIEmbeddings(model="bge-m3", base_url="http://localhost:11435/v1", api_key="sk-local", check_embedding_ctx_length=False)

    qs, ctxs, resps, refs = [], [], [], []
    for item in tqdm(eval_data, desc=label):
        q = item["question"]
        r = rag.answer(q, return_document=True)
        qs.append(q)
        resps.append(r["answer"])
        ctxs.append([d.metadata.get("document", d.page_content) for d in r["documents"]])
        refs.append(str(item["reference"]))

    # 存盘防崩溃
    os.makedirs("data/eval/.cache", exist_ok=True)
    fname = label.replace(" ", "_").replace("+", "plus").replace("/", "_")
    with open(f"data/eval/.cache/{fname}.json", "w") as f:
        json.dump({"qs": qs, "ctxs": ctxs, "resps": resps, "refs": refs}, f, ensure_ascii=False)

    print(f"[{label}] 答案完成，开始评测...", flush=True)
    from ragas.metrics import AnswerRelevancy, Faithfulness
    from ragas.llms import LangchainLLMWrapper
    from ragas.embeddings import LangchainEmbeddingsWrapper
    from ragas import evaluate, EvaluationDataset
    from ragas.run_config import RunConfig
    import pandas as pd

    wrapped_llm = LangchainLLMWrapper(eval_llm)
    wrapped_emb = LangchainEmbeddingsWrapper(eval_emb)
    df = pd.DataFrame({"user_input": qs, "retrieved_contexts": ctxs, "response": resps, "reference": refs})
    ds = EvaluationDataset.from_pandas(df)
    result = evaluate(
        dataset=ds,
        metrics=[AnswerRelevancy(llm=wrapped_llm, embeddings=wrapped_emb), Faithfulness(llm=wrapped_llm)],
        run_config=RunConfig(max_workers=4, timeout=600),
    )
    metrics = {}
    for col in result.to_pandas().columns:
        if col not in ("user_input", "retrieved_contexts", "response", "reference"):
            val = result.to_pandas()[col].dropna().mean()
            metrics[col] = float(val)
    return label, metrics


def main():
    from concurrent.futures import ThreadPoolExecutor
    import threading

    tasks = [
        ("QA only", 'source == "qa"'),
        ("QA+教材", None),
    ]

    t0 = time.time()
    results = {}
    lock = threading.Lock()

    def run_with_lock(args):
        label, metrics = run_one_group(args)
        with lock:
            results[label] = metrics
            print(f"[{label}] 完成!", flush=True)
        return label, metrics

    with ThreadPoolExecutor(max_workers=2) as ex:
        futures = [ex.submit(run_with_lock, t) for t in tasks]
        for f in as_completed(futures):
            f.result()

    print("\n" + "=" * 70)
    print(f"教材贡献度评测 (n=20, 并行, {time.time()-t0:.0f}s)")
    print(f"生成: mimo-v2.5 | 评测: {EVAL_MODEL}")
    print("=" * 70)
    keys = ["answer_relevancy", "faithfulness"]
    print(f"{'指标':<25} {'QA only':>12} {'QA+教材':>12} {'提升':>12}")
    print("-" * 61)
    for k in keys:
        qa = results["QA only"].get(k, 0)
        all_v = results["QA+教材"].get(k, 0)
        diff = all_v - qa
        sign = "+" if diff >= 0 else ""
        print(f"{k:<25} {qa:>12.4f} {all_v:>12.4f} {sign}{diff:>11.4f}")
    print("=" * 70)

    os.makedirs("docs", exist_ok=True)
    with open("docs/textbook_eval_results.json", "w") as f:
        json.dump({
            "sample_size": 20, "generation_llm": "mimo-v2.5", "eval_llm": EVAL_MODEL,
            "qa_only": results["QA only"], "qa_plus_textbooks": results["QA+教材"],
            "comparison": {
                k: {"qa_only": results["QA only"].get(k, 0), "qa_textbooks": results["QA+教材"].get(k, 0),
                    "diff": results["QA+教材"].get(k, 0) - results["QA only"].get(k, 0)}
                for k in keys
            },
        }, f, indent=2, ensure_ascii=False)
    print("结果: docs/textbook_eval_results.json")


if __name__ == "__main__":
    main()

"""
KG 贡献度评测 — 固定 SimpleRAG，对比有无 KG 查询扩展

用法: python scripts/06d_eval_kg.py
"""

import json, logging, os, sys, time

logging.basicConfig(level=logging.WARNING)
logger = logging.getLogger(__name__)
logging.getLogger("httpx").setLevel(logging.WARNING)

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

MIMO_BASE_URL = os.getenv("MIMO_BASE_URL", "https://token-plan-cn.xiaomimimo.com/v1")
MIMO_API_KEY = os.getenv("MIMO_API_KEY", "")

from MedicalRag.config.loader import ConfigLoader
from MedicalRag.baseline.SimpleRag import SimpleRAG
from MedicalRag.agent.KGClient import KGClient
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from datasets import load_dataset
from tqdm import tqdm

EVAL_MODEL = "mimo-v2.5"
config = ConfigLoader().config
kg = KGClient()
eval_data = load_dataset("json", data_files="data/eval/medical_eval_20.jsonl", split="train")

eval_llm = ChatOpenAI(base_url=MIMO_BASE_URL, model=EVAL_MODEL, api_key=MIMO_API_KEY, temperature=0.0)
eval_emb = OpenAIEmbeddings(model="bge-m3", base_url="http://localhost:11435/v1", api_key="sk-local", check_embedding_ctx_length=False)


from concurrent.futures import ThreadPoolExecutor, as_completed

def answer_one(item, with_kg):
    rag = SimpleRAG(config)
    q = item["question"]
    search_q = kg.expand_query(q) if with_kg else q
    r = rag.answer(search_q, return_document=True)
    return {
        "query": q,
        "answer": r["answer"],
        "contexts": [d.metadata.get("document", d.page_content) for d in r["documents"]],
        "reference": str(item["reference"]),
    }

def run(name, with_kg):
    items = list(eval_data)
    qs, ctxs, resps, refs = [], [], [], []

    with ThreadPoolExecutor(max_workers=8) as ex:
        futures = {ex.submit(answer_one, item, with_kg): item for item in items}
        for f in tqdm(as_completed(futures), total=len(items), desc=name):
            r = f.result()
            qs.append(r["query"])
            resps.append(r["answer"])
            ctxs.append(r["contexts"])
            refs.append(r["reference"])

    # 只跑 2 指标（同教材评测），加速
    from ragas import evaluate, EvaluationDataset
    from ragas.metrics import AnswerRelevancy, Faithfulness
    from ragas.llms import LangchainLLMWrapper
    from ragas.embeddings import LangchainEmbeddingsWrapper
    from ragas.run_config import RunConfig
    import pandas as pd

    wrapped_llm = LangchainLLMWrapper(eval_llm)
    wrapped_emb = LangchainEmbeddingsWrapper(eval_emb)
    df_raw = pd.DataFrame({"user_input": qs, "retrieved_contexts": ctxs, "response": resps, "reference": refs})
    ds = EvaluationDataset.from_pandas(df_raw)
    result = evaluate(
        dataset=ds,
        metrics=[AnswerRelevancy(llm=wrapped_llm, embeddings=wrapped_emb), Faithfulness(llm=wrapped_llm)],
        run_config=RunConfig(max_workers=4, timeout=600),
    )
    df = result.to_pandas()
    metrics = {}
    for col in df.columns:
        if col not in ("user_input", "retrieved_contexts", "response", "reference"):
            val = df[col].dropna().mean()
            metrics[col] = float(val)
    return metrics


t0 = time.time()

m_no_kg = run("无KG (QA+教材)", with_kg=False)
m_kg = run("KG扩展 (QA+教材)", with_kg=True)

print("\n" + "=" * 70)
print(f"KG 贡献度评测 (n=20, {time.time()-t0:.0f}s)")
print(f"生成: mimo-v2.5 | 评测: {EVAL_MODEL}")
print("=" * 70)
keys = ["answer_relevancy", "faithfulness"]
print(f"{'指标':<25} {'无KG':>12} {'KG扩展':>12} {'提升':>12}")
print("-" * 61)
for k in keys:
    base = m_no_kg.get(k, 0)
    kg_v = m_kg.get(k, 0)
    diff = kg_v - base
    sign = "+" if diff >= 0 else ""
    print(f"{k:<25} {base:>12.4f} {kg_v:>12.4f} {sign}{diff:>11.4f}")
print("=" * 70)

from datetime import datetime
timestamp = datetime.now().strftime("%Y%m%d_%H%M")
os.makedirs("docs", exist_ok=True)
out_file = f"docs/kg_eval_results_{timestamp}.json"
with open(out_file, "w") as f:
    json.dump({
        "timestamp": datetime.now().isoformat(),
        "sample_size": 20, "generation_llm": "mimo-v2.5", "eval_llm": EVAL_MODEL,
        "without_kg": m_no_kg, "with_kg": m_kg,
        "comparison": {
            k: {"without_kg": m_no_kg.get(k, 0), "with_kg": m_kg.get(k, 0),
                "diff": m_kg.get(k, 0) - m_no_kg.get(k, 0)}
            for k in keys
        },
    }, f, indent=2, ensure_ascii=False)
print(f"结果: {out_file}")

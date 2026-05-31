"""
单组评测脚本 — 由 shell 并行拉起两个进程

用法:
    python scripts/06f_eval_group.py --mode baseline    # 无KG
    python scripts/06f_eval_group.py --mode kg           # +KG
    python scripts/06f_eval_group.py --mode agent        # Agent+KG
"""

import argparse, json, logging, os, sys, time, random
from datetime import datetime

logging.basicConfig(level=logging.WARNING)
logging.getLogger("httpx").setLevel(logging.WARNING)

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

MIMO_BASE_URL = os.getenv("MIMO_BASE_URL", "https://token-plan-cn.xiaomimimo.com/v1")
MIMO_API_KEY = os.getenv("MIMO_API_KEY", "")
EVAL_MODEL = "mimo-v2.5"

from MedicalRag.config.loader import ConfigLoader
from MedicalRag.baseline.SimpleRag import SimpleRAG
from MedicalRag.agent.KGClient import KGClient
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from datasets import load_dataset
from tqdm import tqdm

config = ConfigLoader().config
eval_data = load_dataset("json", data_files="data/eval/medical_eval_50.jsonl", split="train")
# 固定种子保证两组题目相同
items = list(eval_data)

eval_llm = ChatOpenAI(base_url=MIMO_BASE_URL, model="mimo-v2.5", api_key=MIMO_API_KEY, temperature=0.0)
eval_emb = OpenAIEmbeddings(model="bge-m3", base_url="http://localhost:11435/v1", api_key="sk-local", check_embedding_ctx_length=False)

parser = argparse.ArgumentParser()
parser.add_argument("--mode", required=True, choices=["baseline", "kg", "agent"])
args = parser.parse_args()

kg = KGClient()

# ---- 答案生成 ----
rag = SimpleRAG(config)
agent_llm = None
ic = None

if args.mode == "agent":
    from MedicalRag.core.utils import create_llm_client
    from MedicalRag.agent.SearchGraph import SearchGraph
    from MedicalRag.agent.IntentClassifier import IntentClassifier
    from langchain_core.messages import HumanMessage
    agent_llm = create_llm_client(config.llm)
    ic = IntentClassifier(agent_llm)

qs, ctxs, resps, refs = [], [], [], []
for item in tqdm(items, desc=args.mode):
    q = item["question"]
    ref = str(item["reference"])

    if args.mode == "agent":
        search_q = kg.expand_query(q)
        intent = ic.classify(search_q)
        intent_str = intent.intent.value
        sg = SearchGraph(config, agent_llm, intent=intent_str)
        sg.build_search_graph()
        result = sg.run({
            "query": search_q, "intent": intent_str,
            "main_messages": [HumanMessage(content=search_q)],
            "other_messages": [], "docs": [], "summary": "",
            "retry": config.agent.max_attempts, "final": "",
        })
        ans = result.get("final") or result.get("summary") or ""
        docs = result.get("docs", [])
    else:
        search_q = kg.expand_query(q) if args.mode == "kg" else q
        r = rag.answer(search_q, return_document=True)
        ans = r["answer"]
        docs = r["documents"]

    qs.append(q)
    resps.append(ans)
    ctxs.append([d.metadata.get("document", d.page_content) for d in docs])
    refs.append(ref)

# ---- Ragas 评测 ----
from ragas import evaluate, EvaluationDataset
from ragas.metrics import AnswerRelevancy, Faithfulness
from ragas.llms import LangchainLLMWrapper
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.run_config import RunConfig
import pandas as pd

wrapped_llm = LangchainLLMWrapper(eval_llm)
wrapped_emb = LangchainEmbeddingsWrapper(eval_emb)
df = pd.DataFrame({"user_input": qs, "retrieved_contexts": ctxs, "response": resps, "reference": refs})
ds = EvaluationDataset.from_pandas(df)

t0 = time.time()
result = evaluate(
    dataset=ds,
    metrics=[AnswerRelevancy(llm=wrapped_llm, embeddings=wrapped_emb), Faithfulness(llm=wrapped_llm)],
    run_config=RunConfig(max_workers=8, timeout=600),
)
elapsed = time.time() - t0

metrics = {}
for col in result.to_pandas().columns:
    if col not in ("user_input", "retrieved_contexts", "response", "reference"):
        val = result.to_pandas()[col].dropna().mean()
        metrics[col] = float(val)

timestamp = datetime.now().strftime("%Y%m%d_%H%M")
out_file = f"docs/eval_{args.mode}_{timestamp}.json"
os.makedirs("docs", exist_ok=True)
with open(out_file, "w") as f:
    json.dump({
        "mode": args.mode,
        "timestamp": datetime.now().isoformat(),
        "elapsed": elapsed,
        "metrics": metrics,
        "eval_dataset": "data/eval/medical_eval_20.jsonl",
        "generation_llm": "mimo-v2.5",
        "eval_llm": EVAL_MODEL,
    }, f, indent=2, ensure_ascii=False)

print(f"[{args.mode}] 完成! {elapsed:.0f}s")
for k, v in metrics.items():
    print(f"  {k}: {v:.4f}")
print(f"  结果: {out_file}")

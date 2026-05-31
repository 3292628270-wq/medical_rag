"""
Agent 流程贡献度评测（KG+教材环境下）

对比: SimpleRAG vs Agent RAG（意图路由+事实验证+重试），均有 KG 扩展

用法: python scripts/06e_eval_agent_kg.py
"""

import json, logging, os, sys, time
from concurrent.futures import ThreadPoolExecutor, as_completed

logging.basicConfig(level=logging.WARNING)
logger = logging.getLogger(__name__)
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("MedicalRag").setLevel(logging.WARNING)

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

MIMO_BASE_URL = os.getenv("MIMO_BASE_URL", "https://token-plan-cn.xiaomimimo.com/v1")
MIMO_API_KEY = os.getenv("MIMO_API_KEY", "")

from MedicalRag.config.loader import ConfigLoader
from MedicalRag.baseline.SimpleRag import SimpleRAG
from MedicalRag.agent.KGClient import KGClient
from MedicalRag.agent.IntentClassifier import IntentClassifier
from MedicalRag.agent.SearchGraph import SearchGraph
from MedicalRag.core.utils import create_llm_client
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_core.messages import HumanMessage
from datasets import load_dataset
from tqdm import tqdm

EVAL_MODEL = "mimo-v2.5"
config = ConfigLoader().config
config.agent.network_search_enabled = False
kg = KGClient()
eval_data = load_dataset("json", data_files="data/eval/medical_eval_20.jsonl", split="train")

eval_llm = ChatOpenAI(base_url=MIMO_BASE_URL, model=EVAL_MODEL, api_key=MIMO_API_KEY, temperature=0.0)
eval_emb = OpenAIEmbeddings(model="bge-m3", base_url="http://localhost:11435/v1", api_key="sk-local", check_embedding_ctx_length=False)

llm = create_llm_client(config.llm)
ic = IntentClassifier(llm)


def answer_simple(item):
    rag = SimpleRAG(config)
    q = item["question"]
    search_q = kg.expand_query(q)
    r = rag.answer(search_q, return_document=True)
    return {"query": q, "answer": r["answer"],
            "contexts": [d.metadata.get("document", d.page_content) for d in r["documents"]],
            "reference": str(item["reference"])}


def answer_agent(item):
    q = item["question"]
    search_q = kg.expand_query(q)
    intent = ic.classify(search_q)
    intent_str = intent.intent.value
    sg = SearchGraph(config, llm, intent=intent_str)
    sg.build_search_graph()
    init = {"query": search_q, "intent": intent_str,
            "main_messages": [HumanMessage(content=search_q)],
            "other_messages": [], "docs": [], "summary": "",
            "retry": config.agent.max_attempts, "final": ""}
    result = sg.run(init)
    ans = result.get("final") or result.get("summary") or ""
    docs = result.get("docs", [])
    return {"query": q, "answer": ans,
            "contexts": [d.metadata.get("document", d.page_content) for d in docs],
            "reference": str(item["reference"])}


def do_ragas(qs, ctxs, resps, refs):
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
    return metrics


def run(name, answer_fn):
    items = list(eval_data)
    qs, ctxs, resps, refs = [], [], [], []
    with ThreadPoolExecutor(max_workers=8) as ex:
        futures = {ex.submit(answer_fn, item): item for item in items}
        for f in tqdm(as_completed(futures), total=len(items), desc=name):
            r = f.result()
            qs.append(r["query"]); resps.append(r["answer"])
            ctxs.append(r["contexts"]); refs.append(r["reference"])
    return do_ragas(qs, ctxs, resps, refs)


t0 = time.time()
m_simple = run("SimpleRAG+KG", answer_simple)
m_agent = run("AgentRAG+KG", answer_agent)

n = len(list(eval_data))
print("\n" + "=" * 70)
print(f"Agent 贡献度评测 (n={n}, {time.time()-t0:.0f}s, KG+教材环境)")
print(f"生成: mimo-v2.5 | 评测: {EVAL_MODEL}")
print("=" * 70)
keys = ["answer_relevancy", "faithfulness"]
print(f"{'指标':<25} {'SimpleRAG+KG':>14} {'AgentRAG+KG':>14} {'提升':>12}")
print("-" * 61)
for k in keys:
    base = m_simple.get(k, 0)
    agent = m_agent.get(k, 0)
    diff = agent - base
    sign = "+" if diff >= 0 else ""
    print(f"{k:<25} {base:>14.4f} {agent:>14.4f} {sign}{diff:>11.4f}")
print("=" * 70)

os.makedirs("docs", exist_ok=True)
with open("docs/agent_eval_results.json", "w") as f:
    json.dump({
        "sample_size": n, "generation_llm": "mimo-v2.5", "eval_llm": EVAL_MODEL,
        "simple_rag_kg": m_simple, "agent_rag_kg": m_agent,
        "comparison": {
            k: {"simple": m_simple.get(k, 0), "agent": m_agent.get(k, 0),
                "diff": m_agent.get(k, 0) - m_simple.get(k, 0)}
            for k in keys
        },
    }, f, indent=2, ensure_ascii=False)
print("结果: docs/agent_eval_results.json")

"""
全自动评测脚本：baseline vs Agent+KG，多次运行取平均，一次性输出结果。

用法:
    python scripts/06g_eval_full_auto.py [--runs 3] [--sample_size 20]
"""

import argparse, json, logging, os, sys, time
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
from MedicalRag.core.utils import create_llm_client
from MedicalRag.agent.SearchGraph import SearchGraph
from MedicalRag.agent.IntentClassifier import IntentClassifier
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_core.messages import HumanMessage
from datasets import load_dataset
from tqdm import tqdm
import numpy as np

from ragas import evaluate, EvaluationDataset
from ragas.metrics import AnswerRelevancy, Faithfulness
from ragas.llms import LangchainLLMWrapper
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.run_config import RunConfig
import pandas as pd


def run_ragas(qs, ctxs, resps, refs, eval_llm, eval_emb):
    """跑 ragas 评测，返回 metrics dict"""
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


def run_baseline_once(config, eval_data, eval_llm, eval_emb):
    """跑一次 baseline"""
    rag = SimpleRAG(config)
    qs, ctxs, resps, refs = [], [], [], []
    for item in tqdm(eval_data, desc="baseline"):
        q = item["question"]
        r = rag.answer(q, return_document=True)
        qs.append(q)
        resps.append(r["answer"])
        ctxs.append([d.metadata.get("document", d.page_content) for d in r["documents"]])
        refs.append(str(item["reference"]))
    return run_ragas(qs, ctxs, resps, refs, eval_llm, eval_emb)


def run_agent_kg_once(config, eval_data, eval_llm, eval_emb, llm, kg, ic):
    """跑一次 Agent+KG"""
    qs, ctxs, resps, refs = [], [], [], []
    for item in tqdm(eval_data, desc="agent+KG"):
        q = item["question"]
        intent = ic.classify(q)
        sg = SearchGraph(config, llm, intent=intent.intent.value)
        sg.build_search_graph()
        result = sg.run({
            "query": q, "intent": intent.intent.value,
            "main_messages": [HumanMessage(content=q)],
            "other_messages": [], "db_docs": [], "kg_facts": "", "kg_related_docs": [],
            "docs": [], "summary": "", "retry": 2, "final": "",
        })
        ans = result.get("final") or result.get("summary") or ""
        docs = result.get("docs", [])
        qs.append(q)
        resps.append(ans)
        ctxs.append([d.metadata.get("document", d.page_content) for d in docs])
        refs.append(str(item["reference"]))
    return run_ragas(qs, ctxs, resps, refs, eval_llm, eval_emb)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=int, default=3, help="每组跑几次取平均")
    parser.add_argument("--sample_size", type=int, default=20, help="采样数量")
    args = parser.parse_args()

    config = ConfigLoader().config
    config.agent.network_search_enabled = False
    llm = create_llm_client(config.llm)
    kg = KGClient()
    ic = IntentClassifier(llm)

    eval_data = load_dataset("json", data_files="data/eval/medical_eval_50.jsonl", split="train")
    eval_llm = ChatOpenAI(base_url=MIMO_BASE_URL, model=EVAL_MODEL, api_key=MIMO_API_KEY, temperature=0.0)
    eval_emb = OpenAIEmbeddings(model="bge-m3", base_url="http://localhost:11435/v1", api_key="sk-local", check_embedding_ctx_length=False)

    all_baseline = []
    all_agent = []

    for run_idx in range(args.runs):
        print(f"\n{'='*60}")
        print(f"  Run {run_idx + 1}/{args.runs}")
        print(f"{'='*60}")

        t0 = time.time()
        m_base = run_baseline_once(config, eval_data, eval_llm, eval_emb)
        t1 = time.time()
        m_agent = run_agent_kg_once(config, eval_data, eval_llm, eval_emb, llm, kg, ic)
        t2 = time.time()

        all_baseline.append(m_base)
        all_agent.append(m_agent)

        print(f"  baseline: {m_base} ({t1-t0:.0f}s)")
        print(f"  agent+KG: {m_agent} ({t2-t1:.0f}s)")

    # 计算平均和标准差
    keys = ["answer_relevancy", "faithfulness"]

    print(f"\n{'='*70}")
    print(f"最终结果 ({args.runs} 次运行, n={args.sample_size})")
    print(f"生成: mimo-v2.5 | 评测: {EVAL_MODEL}")
    print(f"{'='*70}")
    print(f"{'指标':<25} {'baseline':>14} {'Agent+KG':>14} {'变化':>12}")
    print("-" * 65)

    final_results = {}
    for k in keys:
        base_vals = [r.get(k, 0) for r in all_baseline]
        agent_vals = [r.get(k, 0) for r in all_agent]
        base_mean = np.mean(base_vals)
        base_std = np.std(base_vals)
        agent_mean = np.mean(agent_vals)
        agent_std = np.std(agent_vals)
        diff = agent_mean - base_mean
        sign = "+" if diff >= 0 else ""
        pct = diff / base_mean * 100 if base_mean > 0 else 0

        print(f"{k:<25} {base_mean:.4f}±{base_std:.4f} {agent_mean:.4f}±{agent_std:.4f} {sign}{diff:.4f} ({sign}{pct:.1f}%)")
        final_results[k] = {
            "baseline_mean": base_mean, "baseline_std": base_std,
            "agent_mean": agent_mean, "agent_std": agent_std,
            "diff": diff, "diff_pct": pct,
        }

    print("=" * 70)

    # 保存
    timestamp = datetime.now().strftime("%Y%m%d_%H%M")
    out_file = f"docs/eval_final_{timestamp}.json"
    os.makedirs("docs", exist_ok=True)
    with open(out_file, "w") as f:
        json.dump({
            "timestamp": datetime.now().isoformat(),
            "runs": args.runs,
            "sample_size": args.sample_size,
            "generation_llm": "mimo-v2.5",
            "eval_llm": EVAL_MODEL,
            "results": final_results,
            "raw_baseline": all_baseline,
            "raw_agent": all_agent,
        }, f, indent=2, ensure_ascii=False)
    print(f"\n结果已保存: {out_file}")


if __name__ == "__main__":
    main()

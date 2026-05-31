"""
RAG 评测对比脚本：Baseline vs Rerank (不同 top_k)
评测 LLM: mimo-v2.5-pro | 生成 LLM: mimo-v2.5 (通过 app_config.yaml)
粗召数量: 15 | 测试 top_k: 3, 5, 10
"""
import logging
import json
import os
import sys
from copy import deepcopy

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)
logging.getLogger("httpx").setLevel(logging.WARNING)

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from MedicalRag.config.loader import ConfigLoader
from MedicalRag.baseline.SimpleRag import SimpleRAG
from MedicalRag.baseline.RagEvaluate import RagasRagEvaluate
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from datasets import load_dataset

# API 配置
MIMO_BASE_URL = os.getenv("MIMO_BASE_URL", "https://token-plan-cn.xiaomimimo.com/v1")
MIMO_API_KEY = os.getenv("MIMO_API_KEY", "")
EVAL_MODEL = "mimo-v2.5-pro"  # 评测用更强的模型

SAMPLE_SIZE = 20
RETRIEVE_TOP_K = 15  # rerank 粗召数量
TOP_K_LIST = [3, 5, 10]  # 测试不同的最终返回数量


def run_eval(config, label: str, top_k: int, sample_size: int = SAMPLE_SIZE):
    """运行一次评测，返回指标字典"""
    logger.info(f"========== {label} (top_k={top_k}) ==========")
    logger.info(f"Rerank enabled: {config.rerank.enabled}")

    rag = SimpleRAG(config)

    # baseline 也需要召回 top_k 个文档
    if not config.rerank.enabled:
        for req in rag.search_config.requests:
            req.limit = max(req.limit, top_k)
        rag.search_config.limit = max(rag.search_config.limit, top_k)
        rag.update_search_config(rag.search_config)

    eval_data = load_dataset("json", data_files="data/eval/new_qa_200.jsonl", split="train")

    eval_llm = ChatOpenAI(
        base_url=MIMO_BASE_URL,
        model=EVAL_MODEL,
        api_key=MIMO_API_KEY,
        temperature=0.0,
    )
    eval_embedding = OpenAIEmbeddings(
        model="bge-m3",
        base_url="http://localhost:11435/v1",
        api_key="sk-local",
        check_embedding_ctx_length=False,
    )

    evaluator = RagasRagEvaluate(
        rag_components=rag,
        eval_datasets=eval_data,
        eval_llm=eval_llm,
        embedding=eval_embedding,
    )
    evaluator.do_sample(sample_size)
    result = evaluator.do_evaluate(
        datasets_query_field_name="new_question",
        datasets_reference_field_name="answer",
    )

    df = result.to_pandas()
    metrics = {}
    for col in df.columns:
        if col not in ("user_input", "retrieved_contexts", "response", "reference"):
            val = df[col].dropna().mean()
            if val is not None and not (isinstance(val, float) and val != val):
                metrics[col] = float(val)
    logger.info(f"[{label}] top_k={top_k} 指标: {json.dumps(metrics, indent=2, ensure_ascii=False)}")
    return metrics


def main():
    config_manager = ConfigLoader()
    base_config = config_manager.config

    all_results = {}

    for top_k in TOP_K_LIST:
        # --- Baseline ---
        baseline_config = deepcopy(base_config)
        baseline_config.rerank.enabled = False
        baseline_metrics = run_eval(baseline_config, "Baseline", top_k)

        # --- Rerank ---
        rerank_config = deepcopy(base_config)
        rerank_config.rerank.enabled = True
        rerank_config.rerank.top_k = top_k
        rerank_config.rerank.retrieve_top_k = RETRIEVE_TOP_K
        rerank_metrics = run_eval(rerank_config, "Rerank", top_k)

        all_results[f"top_k={top_k}"] = {
            "baseline": baseline_metrics,
            "rerank": rerank_metrics,
        }

    # --- 汇总输出 ---
    print("\n" + "=" * 80)
    print("评测结果汇总")
    print(f"生成 LLM: mimo-v2.5 | 评测 LLM: {EVAL_MODEL} | 粗召: {RETRIEVE_TOP_K} | 样本: {SAMPLE_SIZE}")
    print("=" * 80)

    for tk, data in all_results.items():
        print(f"\n--- {tk} ---")
        print(f"{'指标':<25} {'Baseline':>12} {'Rerank':>12} {'提升':>12}")
        print("-" * 60)
        for key in data["baseline"]:
            base_val = data["baseline"][key]
            rerank_val = data["rerank"].get(key, 0)
            diff = rerank_val - base_val
            sign = "+" if diff >= 0 else ""
            print(f"{key:<25} {base_val:>12.4f} {rerank_val:>12.4f} {sign}{diff:>11.4f}")
    print("=" * 80)

    os.makedirs("docs", exist_ok=True)
    with open("docs/eval_results.json", "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)
    print("\n结果已保存到 docs/eval_results.json")


if __name__ == "__main__":
    main()

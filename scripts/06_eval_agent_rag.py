"""
Agent RAG 评测脚本
使用 SearchGraph（单轮 Agent）评测，包含：
- 意图识别 + 意图路由检索
- 三阶段检索（RRF → Weighted Sum → Rerank）
- 事实验证 + 重试
- 网络搜索补充

与 05_eval_rag_rerank.py（SimpleRAG 评测）对比，看 Agent 流程的效果。
"""
import logging
import json
import os
import sys

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)
logging.getLogger("httpx").setLevel(logging.WARNING)

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from MedicalRag.config.loader import ConfigLoader
from MedicalRag.agent.IntentClassifier import IntentClassifier
from MedicalRag.agent.SearchGraph import SearchGraph
from MedicalRag.core.utils import create_llm_client
from MedicalRag.baseline.RagEvaluate import run_ragas_eval
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_core.documents import Document
from datasets import Dataset
from tqdm import tqdm

# API 配置
MIMO_BASE_URL = os.getenv("MIMO_BASE_URL", "https://token-plan-cn.xiaomimimo.com/v1")
MIMO_API_KEY = os.getenv("MIMO_API_KEY", "")
EVAL_MODEL = "mimo-v2.5-pro"

SAMPLE_SIZE = 20


class AgentRAGEvaluator:
    """基于 SearchGraph 的 Agent RAG 评测器"""

    def __init__(self, config):
        self.config = config
        # 关闭网络搜索，纯本地检索评测
        self.config.agent.network_search_enabled = False
        self.power_model = create_llm_client(config.llm)
        self.intent_classifier = IntentClassifier(self.power_model)

    def answer_single(self, query: str) -> dict:
        """单次问答：意图识别 → SearchGraph 检索生成"""
        # 1. 意图识别
        intent_result = self.intent_classifier.classify(query)
        intent_str = intent_result.intent.value

        # 2. 创建意图专用 SearchGraph
        sg = SearchGraph(self.config, self.power_model, intent=intent_str)

        # 3. 执行检索 + 生成
        from langchain_core.messages import HumanMessage
        init_state = {
            "query": query,
            "intent": intent_str,
            "main_messages": [HumanMessage(content=query)],
            "other_messages": [],
            "docs": [],
            "summary": "",
            "retry": self.config.agent.max_attempts,
            "final": "",
        }
        out_state = sg.run(init_state)

        answer = out_state.get("final") or out_state.get("summary") or ""
        docs = out_state.get("docs", [])

        return {
            "answer": answer,
            "documents": docs,
            "intent": intent_str,
        }

    def evaluate(self, eval_data, sample_size: int = SAMPLE_SIZE):
        """批量评测"""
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

        sampled = eval_data.shuffle().select(range(min(sample_size, len(eval_data))))

        response_list = []
        contexts_list = []
        queries_list = []
        references_list = []
        intents_list = []

        for item in tqdm(sampled, desc="Agent RAG 评测"):
            query = item["new_question"]
            reference = item["answer"]

            result = self.answer_single(query)

            response_list.append(result["answer"])
            contexts_list.append([d.metadata.get("document", d.page_content) for d in result["documents"]])
            queries_list.append(query)
            references_list.append(str(reference))
            intents_list.append(result["intent"])

        for i in range(len(queries_list)):
            logger.info(f"[样本 {i+1}] Q: {queries_list[i][:50]}...")
            logger.info(f"  A: {response_list[i][:100]}...")
            logger.info(f"  docs: {len(contexts_list[i])} 条, intent: {intents_list[i]}")

        # 使用统一的 ragas 评测函数
        df = run_ragas_eval(
            queries=queries_list,
            responses=response_list,
            contexts=contexts_list,
            references=references_list,
            eval_llm=eval_llm,
            eval_embedding=eval_embedding,
            max_workers=2,
            timeout=900,
        )

        from collections import Counter
        intent_dist = Counter(intents_list)

        return df, intent_dist


def main():
    config_manager = ConfigLoader()
    config = config_manager.config

    eval_data = load_dataset("json", data_files="data/eval/new_qa_200.jsonl", split="train")

    evaluator = AgentRAGEvaluator(config)
    df, intent_dist = evaluator.evaluate(eval_data, sample_size=SAMPLE_SIZE)

    # 输出结果
    metrics = {}
    for col in df.columns:
        if col not in ("user_input", "retrieved_contexts", "response", "reference"):
            val = df[col].dropna().mean()
            if val is not None and not (isinstance(val, float) != val):
                metrics[col] = float(val)

    print("\n" + "=" * 60)
    print("Agent RAG 评测结果")
    print(f"样本数: {SAMPLE_SIZE} | 生成 LLM: {config.llm.model} | 评测 LLM: {EVAL_MODEL}")
    print("=" * 60)
    for k, v in metrics.items():
        print(f"  {k:<25} {v:.4f}")
    print("=" * 60)

    print(f"\n意图分布: {dict(intent_dist)}")

    os.makedirs("docs", exist_ok=True)
    with open("docs/agent_eval_results.json", "w", encoding="utf-8") as f:
        json.dump({"metrics": metrics, "intent_distribution": dict(intent_dist), "sample_size": SAMPLE_SIZE}, f, indent=2, ensure_ascii=False)
    print("\n结果已保存到 docs/agent_eval_results.json")


if __name__ == "__main__":
    from datasets import load_dataset
    main()

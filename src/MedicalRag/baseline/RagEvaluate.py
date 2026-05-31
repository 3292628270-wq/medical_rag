from ragas import evaluate
from ragas.dataset_schema import EvaluationResult
from ragas.metrics import AnswerRelevancy, Faithfulness, ContextRecall, ContextPrecision
from abc import ABC, abstractmethod
from ragas.llms import LangchainLLMWrapper
from langchain_community.chat_models import ChatOpenAI
from .RagBase import BasicRAG
from datasets import Dataset
from langchain_core.language_models import BaseChatModel
from langchain_core.embeddings import Embeddings
from ragas.llms import LangchainLLMWrapper
from ragas.embeddings import LangchainEmbeddingsWrapper
from tqdm import tqdm
import pandas as pd
from ragas import EvaluationDataset
from ragas.run_config import RunConfig
from typing import List, Optional
import logging

logger = logging.getLogger(__name__)


def run_ragas_eval(
    queries: List[str],
    responses: List[str],
    contexts: List[List[str]],
    references: List[str],
    eval_llm: BaseChatModel,
    eval_embedding: Optional[Embeddings] = None,
    max_workers: int = 4,
    timeout: int = 900,
) -> pd.DataFrame:
    """通用的 ragas 评测函数。

    适用于 SimpleRAG、MultiDialogueRag 和 Agent 的评测。
    调用方只需收集好 query、response、contexts、reference 列表即可。

    Returns:
        包含各指标列的 DataFrame
    """
    valid = [i for i, r in enumerate(responses) if r.strip()]
    if len(valid) < len(responses):
        logger.warning(f"过滤掉 {len(responses) - len(valid)} 个空答案")
        queries = [queries[i] for i in valid]
        contexts = [contexts[i] for i in valid]
        responses = [responses[i] for i in valid]
        references = [references[i] for i in valid]

    wrapped_llm = LangchainLLMWrapper(eval_llm)
    wrapped_emb = LangchainEmbeddingsWrapper(eval_embedding) if eval_embedding else None

    df = pd.DataFrame({
        "user_input": queries,
        "retrieved_contexts": contexts,
        "response": responses,
        "reference": references,
    })
    eval_dataset = EvaluationDataset.from_pandas(df)

    metrics = [
        AnswerRelevancy(llm=wrapped_llm, embeddings=wrapped_emb) if wrapped_emb else AnswerRelevancy(llm=wrapped_llm),
        Faithfulness(llm=wrapped_llm),
        ContextRecall(llm=wrapped_llm),
        ContextPrecision(llm=wrapped_llm),
    ]
    # AnswerRelevancy requires embeddings
    if wrapped_emb is None:
        metrics = metrics[1:]  # skip AnswerRelevancy

    logger.info(f"开始 ragas 评测，数据集大小: {len(df)}")
    results = evaluate(
        dataset=eval_dataset,
        metrics=metrics,
        run_config=RunConfig(max_workers=max_workers, timeout=timeout),
    )
    logger.info(f"ragas 评测完成")

    return results.to_pandas()


class RagEvaluateBase(ABC):
    def __init__(self, rag_components: BasicRAG, eval_datasets: Dataset, eval_llm: BaseChatModel, embedding=None) -> None:
        self.rag = rag_components
        self.eval_datasets = eval_datasets
        self.eval_llm = LangchainLLMWrapper(eval_llm)
        self.embedding = LangchainEmbeddingsWrapper(embedding)
    
    def do_sample(self, sample_data: int):
        """ 采样评测数据集 """
        self.eval_datasets = self.eval_datasets.shuffle().select(range(sample_data))
        
    @abstractmethod
    def do_evaluate(self, datasets_query_field_name: str, datasets_reference_field_name: str):
        pass
        
            
class RagasRagEvaluate(RagEvaluateBase):
    def __init__(self, rag_components: BasicRAG, eval_datasets: Dataset, eval_llm: BaseChatModel, embedding=None) -> None:
        super().__init__(rag_components, eval_datasets, eval_llm, embedding)
        
    def do_evaluate(self, datasets_query_field_name: str, datasets_reference_field_name: str) -> EvaluationResult:
        response_list = []
        retrieved_contexts_list = []
        queries_list = []
        references_list = []
        for data_item in tqdm(self.eval_datasets, desc="Answering questions"):
            rag_response = self.rag.answer(query=data_item[datasets_query_field_name], return_document=True)
            
            retrieved_contexts_list.append([document.metadata['document'] for document in rag_response["documents"]])
            response_list.append(rag_response["answer"])
            queries_list.append(str(data_item[datasets_query_field_name]))
            references_list.append(str(data_item[datasets_reference_field_name]))
        df = pd.DataFrame(
            {
                "user_input": queries_list,
                "retrieved_contexts": retrieved_contexts_list,
                "response": response_list,
                "reference": references_list,
            }
        )
        rag_results = EvaluationDataset.from_pandas(df)
        results = evaluate(
            dataset=rag_results,
            metrics=[
                AnswerRelevancy(llm=self.eval_llm, embeddings=self.embedding),
                Faithfulness(llm=self.eval_llm),
                ContextRecall(llm=self.eval_llm),
                ContextPrecision(llm=self.eval_llm),
            ],
            run_config=RunConfig(
                max_workers=4,
                timeout=900
            )
        )
        return results
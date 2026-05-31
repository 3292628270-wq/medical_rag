import logging
from typing import List, Dict, Any, Optional, Union, Callable
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from ..config.models import *
from .KnowledgeBase import MedicalHybridKnowledgeBase
from .Reranker import Reranker
import time

logger = logging.getLogger(__name__)

class MedicalHybridRetriever(BaseRetriever):
    """医疗混合检索器 - LangChain标准接口，支持三阶段检索"""

    knowledge_base: MedicalHybridKnowledgeBase
    search_config: SearchRequest
    reranker: Optional[Reranker]
    rerank_config: Optional[RerankConfig]
    intent: Optional[str]

    def __init__(
        self,
        knowledge_base: MedicalHybridKnowledgeBase,
        search_config: SearchRequest,
        rerank_config: Optional[RerankConfig] = None,
        intent: Optional[str] = None,
    ):
        reranker = None
        if rerank_config and rerank_config.enabled:
            reranker = Reranker(
                model_name=rerank_config.model_name,
                top_k=rerank_config.top_k,
                device=rerank_config.device,
            )
        super().__init__(
            knowledge_base=knowledge_base,
            search_config=search_config,
            reranker=reranker,
            rerank_config=rerank_config,
            intent=intent,
        )

    def _get_relevant_documents(
        self,
        inputs: dict
    ) -> List[Document]:
        """检索逻辑：三阶段检索 或 传统检索"""
        query = inputs.get("input", "")
        self.search_config.query = query
        start_time = time.time()

        # 如果有 reranker 且有 intent，使用三阶段检索
        if self.reranker is not None and self.rerank_config and self.intent:
            weights = self.rerank_config.intent_weights.get(
                self.intent,
                [0.4, 0.3, 0.3]  # 默认权重
            )
            documents = self.knowledge_base.three_stage_search(
                query=query,
                requests=self.search_config.requests,
                collection_name=self.search_config.collection_name,
                output_fields=self.search_config.output_fields,
                weights=weights,
                recall_limit=self.rerank_config.retrieve_top_k,
                rerank_top_k=self.rerank_config.rerank_top_k,
                reranker=self.reranker,
            )
            search_time = time.time() - start_time
            return {"documents": documents, "search_time": search_time, "rerank_time": 0}

        # 传统检索
        documents = self.knowledge_base.search(self.search_config)
        search_time = time.time() - start_time

        if self.reranker is not None:
            rerank_start = time.time()
            documents = self.reranker.rerank(query, documents)
            rerank_time = time.time() - rerank_start
            logger.info(f"Rerank 耗时: {rerank_time:.3f}s")
        else:
            rerank_time = 0

        return {"documents": documents, "search_time": search_time, "rerank_time": rerank_time}

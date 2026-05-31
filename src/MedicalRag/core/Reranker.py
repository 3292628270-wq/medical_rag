"""
Rerank 精排模块 - 使用 CrossEncoder 对召回文档重排序
"""
import logging
from typing import List, Optional
from langchain_core.documents import Document

logger = logging.getLogger(__name__)


class Reranker:
    """基于 CrossEncoder 的文档精排器"""

    def __init__(
        self,
        model_name: str = "BAAI/bge-reranker-v2-m3",
        top_k: int = 5,
        device: Optional[str] = None,
    ):
        self.model_name = model_name
        self.top_k = top_k
        self._model = None
        self._device = device

    def _load_model(self):
        if self._model is not None:
            return
        from sentence_transformers import CrossEncoder
        import torch

        device = self._device
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"

        logger.info(f"正在加载 Rerank 模型: {self.model_name} (device={device})")
        self._model = CrossEncoder(self.model_name, max_length=1024, device=device)
        logger.info("Rerank 模型加载完成")

    def rerank(
        self, query: str, documents: List[Document], top_k: Optional[int] = None
    ) -> List[Document]:
        """对召回文档进行精排

        Args:
            query: 查询文本
            documents: 召回的文档列表
            top_k: 返回数量，默认使用初始化时的值

        Returns:
            精排后的文档列表
        """
        if not documents:
            return []

        self._load_model()

        k = top_k or self.top_k
        k = min(k, len(documents))

        # 构造 query-document 对
        pairs = [(query, doc.page_content) for doc in documents]

        # CrossEncoder 打分
        scores = self._model.predict(pairs)

        # 按分数降序排列，取 top_k
        scored_docs = sorted(zip(scores, documents), key=lambda x: x[0], reverse=True)

        results = []
        for score, doc in scored_docs[:k]:
            doc.metadata["rerank_score"] = float(score)
            results.append(doc)

        logger.info(f"Rerank 完成: {len(documents)} -> {len(results)}")
        return results

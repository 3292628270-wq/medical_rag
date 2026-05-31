import logging
from typing import List
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from tqdm import tqdm
from ..config.models import *
from .utils import create_embedding_client
from pymilvus import MilvusClient, DataType, FunctionType, Function, AnnSearchRequest, RRFRanker, WeightedRanker
from pathlib import Path
from ..config.models import AppConfig
from ..embed.sparse import Vocabulary, BM25Vectorizer
from .insert import insert_rows
from copy import deepcopy
from ..embed.bm25 import BM25SparseEmbedding

get_resolve_path = lambda path, file=__file__: (Path(file).parent / Path(path)).resolve()

logger = logging.getLogger(__name__)

AllFields = [
    "pk", "text",
    "summary", "document",
    "source", "source_name",
    "lt_doc_id", "chunk_id",
    "summary_dense", "text_dense", "text_sparse",
]

class MedicalHybridKnowledgeBase:
    """医疗混合知识库 - 支持多向量字段检索"""
    
    def __init__(self, app_config: AppConfig):
        
        self.milvus_config = app_config.milvus
        self.embedding_config = app_config.embedding
        
        # 创建多个嵌入模型实例
        self.summary_embedding = self._create_summary_embedding()
        self.text_embedding = self._create_text_embedding()
        
        # 向量存储实例
        self.client = MilvusClient(uri=self.milvus_config.uri, 
                                   token=self.milvus_config.token
                                   )            # timeout=30.0注意增加超时时间，防止在 CPU 繁忙时连接被判定为失效
        self.EMBEDDERS = {
            "summary_dense": self.summary_embedding,
            "text_dense": self.text_embedding
        }
        
        if self.embedding_config.text_sparse.provider == "self":
            # 如果自己管理词表，则还要创建一个BM25 Embedding
            self._vocab = Vocabulary.load(self.embedding_config.text_sparse.vocab_path_or_name)
            self._bm25 = BM25Vectorizer(
                vocab=self._vocab,
                domain_model=self.embedding_config.text_sparse.domain_model,
                k1=self.embedding_config.text_sparse.k1,
                b=self.embedding_config.text_sparse.b
            )
            self.EMBEDDERS["text_sparse"] = BM25SparseEmbedding(self._vocab, self._bm25)
        
    def _create_summary_embedding(self) -> Embeddings:
        """创建问题嵌入模型（用于summary_dense字段）"""
        return create_embedding_client(self.embedding_config.summary_dense)
    
    def _create_text_embedding(self) -> Embeddings:
        """创建文本嵌入模型（用于text_dense字段）"""
        return create_embedding_client(self.embedding_config.text_dense)
    
    def _create_collection(self):
        """ 使用原生 Milvus 客户端创建Collection"""
        assert self.embedding_config.summary_dense.dimension == self.embedding_config.summary_dense.dimension, "多向量单行存储时，两个嵌入模型嵌入向量维度必须相同"
        dim = self.embedding_config.summary_dense.dimension
        if self.milvus_config.drop_old:
            if self.client.has_collection(collection_name=self.milvus_config.collection_name):
                self.client.drop_collection(collection_name=self.milvus_config.collection_name)
            schema = MilvusClient.create_schema(
                auto_id=self.milvus_config.auto_id,
                enable_dynamic_field=True,
            )
            if self.milvus_config.auto_id:
                schema.add_field(field_name="pk",datatype=DataType.INT64, is_primary=True)
            else:
                schema.add_field(field_name="pk",datatype=DataType.VARCHAR, max_length=65535, is_primary=True)
            schema.add_field(
                field_name="text",
                datatype=DataType.VARCHAR,
                max_length=65535,
                enable_analyzer=True
            )
            schema.add_field(
                field_name="summary",
                datatype=DataType.VARCHAR,
                max_length=65535
            )
            schema.add_field(
                field_name="document",
                datatype=DataType.VARCHAR,
                max_length=65535
            )
            schema.add_field(
                field_name="source",
                datatype=DataType.VARCHAR,
                max_length=65535
            )
            schema.add_field(
                field_name="source_name",
                datatype=DataType.VARCHAR,
                max_length=65535
            )
            schema.add_field(
                field_name="lt_doc_id",
                datatype=DataType.VARCHAR,
                max_length=65535
            )
            schema.add_field(
                field_name="chunk_id",
                datatype=DataType.INT64,
                max_length=65535
            )
            schema.add_field(
                field_name="summary_dense",
                datatype=DataType.FLOAT_VECTOR,
                dim=dim
            )
            schema.add_field(
                field_name="text_dense",
                datatype=DataType.FLOAT_VECTOR,
                dim=dim
            )
            schema.add_field(
                field_name="text_sparse",
                datatype=DataType.SPARSE_FLOAT_VECTOR
            )
            if self.embedding_config.text_sparse.provider == "Milvus":
                bm25_fn = Function(
                    name="bm25_text_to_sparse",
                    function_type=FunctionType.BM25,
                    input_field_names=["text"],
                    output_field_names=["text_sparse"],
                )
                schema.add_function(bm25_fn)
                
            self.client.create_collection(collection_name=self.milvus_config.collection_name, schema=schema)
            
            return self.client
        else:
            return self.client  # 如果不删除老集合，那就直接返回，不要创建
    
    def build_index(self):
        """ 构建合适的索引，构建完成之后load """
        index_params = self.client.prepare_index_params()
        index_params.add_index(
            field_name="summary_dense", 
            index_type="AUTOINDEX",  # <--- 改为 AUTOINDEX
            index_name="summary_dense_index",
            metric_type="COSINE",
            # params={ "M": 32, "efConstruction": 200 }
        )
        index_params.add_index(
            field_name="text_dense",
            index_type="AUTOINDEX",  # <--- 改为 AUTOINDEX
            index_name="text_dense_index",
            metric_type="COSINE",
            # params={ "M": 32, "efConstruction": 200 }
        )
        if self.embedding_config.text_sparse.provider == "self":
            index_params.add_index(
                field_name="text_sparse",
                index_type="SPARSE_INVERTED_INDEX",
                index_name="text_sparse_index",
                metric_type="IP",
                params={ "inverted_index_algo": "DAAT_MAXSCORE" }
            )
        else:
            index_params.add_index(
                field_name="text_sparse",
                index_type="SPARSE_INVERTED_INDEX",
                metric_type="BM25",
                params={
                    "inverted_index_algo": "DAAT_MAXSCORE",
                    "bm25_k1": self.embedding_config.text_sparse.k1,
                    "bm25_b": self.embedding_config.text_sparse.b
                }
            )
        self.client.create_index(
            collection_name=self.milvus_config.collection_name,
            index_params=index_params
        )
        self.client.load_collection(self.milvus_config.collection_name)
    
    @staticmethod
    def _to_text(value) -> str:
        if value is None:
            return ""
        if isinstance(value, str):
            return value
        return str(value)
    
    # def add_documents(self, documents: List[Document]) -> List[str]:
    #     """添加文档，自动处理多向量字段"""
    #     tokenizer_docs = []
        
    #     rows = []
    #     for doc in documents:
    #         # 提取问题和答案
    #         summary = self._to_text(doc.metadata.get("summary", ""))
    #         text = self._to_text(doc.page_content)
    #         doc.metadata["summary"] = summary
    #         doc.metadata["text"] = text
            
    #         # 上线这里要删掉
    #         if len(doc.metadata.get("summary_dense", [])) == 0:
    #             doc.metadata["summary_dense"] = self.EMBEDDERS["summary_dense"].embed_documents([summary])[0]
                
    #         if len(doc.metadata.get("text_dense", [])) == 0:
    #             doc.metadata["text_dense"] = self.EMBEDDERS["text_dense"].embed_documents([text])[0]
            
    #         tokenizer_docs.append(text)  # 需要进行稀疏向量编码的text字段
    #         doc_dict = deepcopy(doc.metadata)
    #         filtered = {k: v for k, v in doc_dict.items() if k in AllFields}
    #         if not self.milvus_config.auto_id:
    #             # 如果不采用自动id，则默认id实现为quesiton的hash值，以便插入时覆盖重复数据
    #             filtered["pk"] = doc.metadata.get("hash_id", "")
    #         filtered["text"] = text
    #         if self.embedding_config.text_sparse.provider == "self":
    #             # 如果自管理词表，则还需要进行稀疏向量的构建
    #             filtered["text_sparse"] = self.EMBEDDERS["text_sparse"].embed_documents([text])[0]
    #         rows.append(filtered)
                
    #     insert_rows(
    #         client=self.client,
    #         collection_name=self.milvus_config.collection_name,
    #         rows=rows,
    #         show_progress=False  # 小批量不显示进度条
    #     )
    #     return len(rows)
    
    def add_documents(self, documents: List[Document]) -> List[str]:
        """添加文档，优化后的批处理版本"""
        # 1. 批量提取这一批次的所有文本
        summaries = [self._to_text(doc.metadata.get("summary", "")) for doc in documents]
        texts = [self._to_text(doc.page_content) for doc in documents]
        
        # 2. 批量调用嵌入模型 (重点：不再写在 for 循环里一条条调)
        # embed_documents 是 LangChain 标准接口，支持一次传入一个 List
        try:
            batch_summary_vectors = self.EMBEDDERS["summary_dense"].embed_documents(summaries)
            batch_text_vectors = self.EMBEDDERS["text_dense"].embed_documents(texts)
        except Exception as e:
            logger.error(f"批量计算向量失败: {e}")
            raise e

        rows = []
        # 3. 组装数据
        for i, doc in enumerate(documents):
            # 将算好的向量回填到元数据
            doc.metadata["summary_dense"] = batch_summary_vectors[i]
            doc.metadata["text_dense"] = batch_text_vectors[i]
            doc.metadata["text"] = texts[i]
            
            doc_dict = deepcopy(doc.metadata)
            filtered = {k: v for k, v in doc_dict.items() if k in AllFields}
            
            if not self.milvus_config.auto_id:
                filtered["pk"] = doc.metadata.get("hash_id", "")
            
            if self.embedding_config.text_sparse.provider == "self":
                # 稀疏向量暂时保持单条处理（通常很快）
                filtered["text_sparse"] = self.EMBEDDERS["text_sparse"].embed_documents([texts[i]])[0]
            
            rows.append(filtered)
                
        # 4. 一次性插入 Milvus
        insert_rows(
            client=self.client,
            collection_name=self.milvus_config.collection_name,
            rows=rows,
            show_progress=False
        )
        return len(rows)
    
    def _encode_query(self, query, anns_field):
        if anns_field != "text_sparse":
            data = self.EMBEDDERS[anns_field].embed_query(query)
        else:
            if self.embedding_config.text_sparse.provider == "self":
                data = self.EMBEDDERS[anns_field].embed_query(query)  # 自己管理的词表
            else:
                data = data  # 自动托管的BM25算法时，传入的查询不需要做任何处理
        return data
    
    def _search(
        self,
        query: str, # 查询的问题
        single_search_request: SingleSearchRequest,
        collection_name: str,
        output_fields: list[str]
    ):
        """ Milvus 原生的查询单个问题 https://milvus.io/docs/zh/filtered-search.md """
        data = self._encode_query(query=query, anns_field=single_search_request.anns_field)
                
        result = self.client.search(
            collection_name=collection_name,
            data=[data],
            filter=single_search_request.expr,
            limit=single_search_request.limit,
            output_fields=output_fields,
            search_params={
                "metric_type": single_search_request.metric_type, 
                "params": single_search_request.search_params
            },
            anns_field=single_search_request.anns_field
        )
        return result
    
    def _build_ann_search_request(
        self,
        query,
        single_search_request: SingleSearchRequest
    ) -> AnnSearchRequest:
        """ 构建子 AnnSearchRequest 请求"""
        data = self._encode_query(query=query, anns_field=single_search_request.anns_field)
        search_param = {
            "data": [data],
            "anns_field": single_search_request.anns_field,
            "param": {
                "metric_type": single_search_request.metric_type, 
                "params": single_search_request.search_params
            },
            "limit": single_search_request.limit,
            "expr": single_search_request.expr
        }
        return AnnSearchRequest(**search_param)
    
    def _hybrid_search(
        self,
        search: SearchRequest
    ):
        """ Milvus 原生混合查询 https://milvus.io/docs/zh/multi-vector-search.md"""
        anns = []
        for item in search.requests:  # 构建子查询
            anns.append(
                self._build_ann_search_request(
                    query=search.query, 
                    single_search_request=item
                )
            )
        if search.fuse.method == "rrf":
            rank = RRFRanker(search.fuse.k)
        elif search.fuse.method == "weighted":
            rank = WeightedRanker(*search.fuse.weights)
        result = self.client.hybrid_search(
            collection_name=search.collection_name,
            reqs=anns,
            ranker=rank,
            limit=search.limit,
            output_fields=search.output_fields
        )
        return result
    
    def search(self, req: SearchRequest) -> List[Document]:
        if len(req.requests) == 1:
            # 只有一个请求搜索，走普通的search
            outputs = self._search(
                req.query, 
                req.requests[0], 
                req.collection_name, 
                req.output_fields
            )[0]  # 批量中的第一条，这里先不支持批量查询
        else:
            # 有多个请求搜索，走混合search
            outputs = self._hybrid_search(req)[0]

        results = []  
        
        for i in range(len(outputs)): # 封装获得 List[Document]
            item = outputs[i]
            results.append(
                Document(
                    page_content=item.get("text", ""),
                    metadata={
                        "pk": item.get("pk", ""),
                        "distance": item.get("distance", 99999),
                        "chunk_id": item.get("chunk_id", -1),
                        "summary": item.get("summary", ""),
                        "document": item.get("document", ""),
                        "source": item.get("source", ""),
                        "source_name": item.get("source_name", ""),
                        "lt_doc_id": item.get("lt_doc_id", ""),
                    },
                )
            )
            
        return results

    def three_stage_search(
        self,
        query: str,
        requests: List[SingleSearchRequest],
        collection_name: str,
        output_fields: list[str],
        weights: List[float],
        recall_limit: int = 50,
        rerank_top_k: int = 10,
        reranker=None,
    ) -> List[Document]:
        """
        三阶段检索：RRF 召回 → Weighted Sum 精排 → CrossEncoder Rerank

        Args:
            query: 查询文本
            requests: 多路检索请求
            collection_name: collection 名称
            output_fields: 输出字段
            weights: 各路归一化加权权重
            recall_limit: Stage 1 RRF 召回数量
            rerank_top_k: Stage 3 精排后返回数量
            reranker: Reranker 实例（可选）
        """
        # === Stage 1: RRF 多路召回 ===
        rrf_search = SearchRequest(
            query=query,
            collection_name=collection_name,
            requests=requests,
            output_fields=output_fields,
            fuse=FusionSpec(method="rrf", k=60),
            limit=recall_limit,
        )
        rrf_results = self._hybrid_search(rrf_search)[0]

        # 转为 dict 列表方便处理
        candidates = []
        for item in rrf_results:
            candidates.append({
                "pk": item.get("pk", ""),
                "text": item.get("text", ""),
                "distance": item.get("distance", 0),
                "chunk_id": item.get("chunk_id", -1),
                "summary": item.get("summary", ""),
                "document": item.get("document", ""),
                "source": item.get("source", ""),
                "source_name": item.get("source_name", ""),
                "lt_doc_id": item.get("lt_doc_id", ""),
                # 保存各路原始分数
                "scores": {ann.anns_field: item.get("distance", 0) for ann in requests},
            })

        # === Stage 2: Weighted Sum 归一化精排 ===
        # 对每路分数做 min-max 归一化，然后加权求和
        for ann_idx, ann in enumerate(requests):
            field = ann.anns_field
            scores = [c["scores"].get(field, 0) for c in candidates]
            if not scores:
                continue
            min_s, max_s = min(scores), max(scores)
            range_s = max_s - min_s if max_s != min_s else 1
            w = weights[ann_idx] if ann_idx < len(weights) else 0
            for c in candidates:
                norm = (c["scores"].get(field, 0) - min_s) / range_s
                c["weighted_score"] = c.get("weighted_score", 0) + norm * w

        # 按加权分数降序排列
        candidates.sort(key=lambda x: x.get("weighted_score", 0), reverse=True)
        stage2_results = candidates[:rerank_top_k]

        # === Stage 3: CrossEncoder Rerank（可选）===
        if reranker is not None:
            docs = [
                Document(
                    page_content=c["text"],
                    metadata={
                        "pk": c["pk"],
                        "distance": c.get("weighted_score", 0),
                        "chunk_id": c["chunk_id"],
                        "summary": c["summary"],
                        "document": c["document"],
                        "source": c["source"],
                        "source_name": c["source_name"],
                        "lt_doc_id": c["lt_doc_id"],
                    },
                )
                for c in stage2_results
            ]
            return reranker.rerank(query, docs, top_k=rerank_top_k)

        # 无 rerank，直接返回 Stage 2 结果
        return [
            Document(
                page_content=c["text"],
                metadata={
                    "pk": c["pk"],
                    "distance": c.get("weighted_score", 0),
                    "chunk_id": c["chunk_id"],
                    "summary": c["summary"],
                    "document": c["document"],
                    "source": c["source"],
                    "source_name": c["source_name"],
                    "lt_doc_id": c["lt_doc_id"],
                },
            )
            for c in stage2_results
        ]


"""
意图 → 检索参数映射

每种意图对应不同的多路召回字段、融合权重和返回数量。
"""
from typing import Dict, List, Any

# 统一为 2 路检索：summary_dense + text_sparse，与 SimpleRAG baseline 一致
# 意图路由的价值在于生成策略（是否追问、judge、prompt），不在于检索参数
_BASE_REQUESTS = [
    {"anns_field": "summary_dense", "metric_type": "COSINE", "search_params": {"ef": 64}, "limit": 50},
    {"anns_field": "text_sparse", "metric_type": "IP", "search_params": {"drop_ratio_search": 0.0}, "limit": 50},
]
_BASE_WEIGHTS = [0.8, 0.2]
_BASE_LIMIT = 30

INTENT_SEARCH_PARAMS: Dict[str, Dict[str, Any]] = {
    "diagnosis":      {"requests": _BASE_REQUESTS, "weights": _BASE_WEIGHTS, "limit": _BASE_LIMIT},
    "drug_inquiry":   {"requests": _BASE_REQUESTS, "weights": _BASE_WEIGHTS, "limit": _BASE_LIMIT},
    "test":           {"requests": _BASE_REQUESTS, "weights": _BASE_WEIGHTS, "limit": _BASE_LIMIT},
    "knowledge":      {"requests": _BASE_REQUESTS, "weights": _BASE_WEIGHTS, "limit": _BASE_LIMIT},
    "emergency":      {"requests": _BASE_REQUESTS, "weights": _BASE_WEIGHTS, "limit": _BASE_LIMIT},
}

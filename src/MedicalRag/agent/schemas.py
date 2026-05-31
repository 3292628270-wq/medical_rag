"""
Agent 数据模型 — Pydantic schemas 和 TypedDict state
"""
from __future__ import annotations
from enum import Enum
from typing import List, Optional, Union

from langchain_core.messages import HumanMessage, AIMessage, BaseMessage
from pydantic import BaseModel, Field


# ===================== 意图识别 =====================

class IntentType(str, Enum):
    DIAGNOSIS = "diagnosis"
    DRUG_INQUIRY = "drug_inquiry"
    TEST_INTERPRETATION = "test"
    HEALTH_KNOWLEDGE = "knowledge"
    EMERGENCY = "emergency"


class IntentResult(BaseModel):
    intent: IntentType = Field(description="用户意图类型")
    confidence: float = Field(default=0.9, ge=0, le=1, description="分类置信度")
    reasoning: str = Field(default="", description="分类理由")


# 意图是否需要追问
INTENT_NEED_ASK = {
    IntentType.DIAGNOSIS: True,
    IntentType.DRUG_INQUIRY: False,
    IntentType.TEST_INTERPRETATION: False,
    IntentType.HEALTH_KNOWLEDGE: False,
    IntentType.EMERGENCY: False,
}


# ===================== 追问 & 查询拆分 =====================

class AskMess(BaseModel):
    need_ask: bool = Field(default=False, description="根据已有信息，是否需要主动询问")
    questions: List[str] = Field(default_factory=list, description="问题列表")


class SplitQuery(BaseModel):
    need_split: bool = Field(default=False, description="是否需要拆分子查询进行检索回答")
    sub_query: List[str] = Field(
        default_factory=list,
        description="子查询列表，每个子查询互不影响，最多生成3个独立子查询"
    )
    rewrite_query: str = Field(default="", description="如果不需要拆分，改写查询为便于检索的句子")


# ===================== 网络搜索 =====================

class NetworkSearchResult(BaseModel):
    need_search: bool = Field(description="是否需要进行网络搜索")
    search_query: str = Field(description="网络搜索查询词", default="")
    remain_doc_index: List[int] = Field(description="保留的文档索引列表", default=[])

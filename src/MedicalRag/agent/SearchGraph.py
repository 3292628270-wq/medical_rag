import logging
import os
import re
import json
from functools import partial
from typing import Any, Dict, List, Optional, Union, TypedDict

from langchain_core.documents import Document
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage, AIMessage, BaseMessage, SystemMessage, ToolMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import (
    RunnablePassthrough, RunnableParallel, RunnableLambda, RunnableMap
)
from langchain.output_parsers import PydanticOutputParser, OutputFixingParser
from langgraph.graph import StateGraph, START, END
from langgraph.prebuilt import ToolNode

from MedicalRag.agent.tools import AgentTools
from MedicalRag.prompts.templates import get_prompt_template
from ..config.models import AppConfig
from ..core.utils import create_llm_client
from .intent_search_params import INTENT_SEARCH_PARAMS
from .schemas import NetworkSearchResult
from .tools import tavily_search
from .utils import del_think

logger = logging.getLogger(__name__)

def json_to_list_document(text: str) -> list:
    if not text or not text.strip():
        logger.warning("工具返回内容为空，跳过文档解析")
        return []
    try:
        return [Document(**d) for d in json.loads(text)]
    except json.JSONDecodeError:
        logger.warning(f"工具返回内容非 JSON，跳过文档解析。内容片段：{text[:200]}")
        return []

def format_document_str(documents: List[Document]) -> str:
    parts = []
    for i, d in enumerate(documents[:6]):
        parts.append(f"## 文档{i+1}：\n{d.page_content}\n")
    return "".join(parts)
    

# ===================== 状态结构 =====================
class SearchMessagesState(TypedDict, total=False):
    query: str
    intent: Optional[str]   # 意图类型，用于路由检索策略
    main_messages: List[Union[HumanMessage, AIMessage]]
    other_messages: List[BaseMessage]
    # db_search 写入（与 kg_search 隔离，避免 LangGraph 并行节点竞态）
    db_docs: List[Document]
    # kg_search 写入
    kg_facts: str                   # KG 三元组格式化文本
    kg_related_docs: List[Document] # 实体匹配的 chunk
    # merge_results 写入
    docs: List[Document]            # 最终合并排序后的 top-N
    summary: str
    retry: int              # 剩余可重试次数
    final: str              # 最终输出
    judge_result: str
    judge_reason: str       # judge 不通过的原因
    judge_suggestion: str   # judge 建议的改进方向
    
    

def _should_call_tool(last_ai: BaseMessage) -> bool:
    """ 判断上一步是否触发了工具 """
    return bool(getattr(last_ai, "tool_calls", None))

def llm_db_search(
    state: SearchMessagesState, 
    llm: BaseChatModel,
    db_tool_node: ToolNode,
    show_debug: bool
) -> SearchMessagesState:
    """ DB 检索节点 可能出发db_tool """
    query = state["query"]
    db_ai = llm.invoke([
        SystemMessage(content=get_prompt_template("call_db")["system"]),
        HumanMessage(content=get_prompt_template("call_db")["user"].format(query=query))
    ])
    other_msgs = list(state.get("other_messages", []))
    other_msgs.append(db_ai)
    new_docs = []
    if _should_call_tool(db_ai):
        if show_debug:
            logger.info(f"开始db检索，检索参数：{db_ai.additional_kwargs['tool_calls'][0]['function']['arguments']}")
        tool_msgs : ToolMessage = db_tool_node.invoke([db_ai])
        other_msgs.append(tool_msgs)
        new_docs = json_to_list_document(tool_msgs[0].content)
        if show_debug:
            if len(new_docs) >= 2:
                logger.info(f"部分示例（共{len(new_docs)}条）：\n\n{new_docs[0].page_content[:200]}...\n\n{new_docs[1].page_content[:200]}...")
            elif len(new_docs) == 1:
                logger.info(f"仅检索一条数据：\n\n{new_docs[0].page_content[:200]}")
    return {"other_messages": other_msgs, "db_docs": new_docs}



def intent_db_search(
    state: SearchMessagesState,
    app_config: AppConfig,
    reranker,
    show_debug: bool,
) -> SearchMessagesState:
    """基于意图的直接检索，通过 MedicalHybridRetriever 统一检索路径。结果写入 db_docs。"""
    from ..core.DBFactory import get_kb
    from ..core.HybridRetriever import MedicalHybridRetriever
    from ..config.models import SearchRequest, SingleSearchRequest, FusionSpec

    query = state["query"]
    intent = state.get("intent", "diagnosis")
    params = INTENT_SEARCH_PARAMS.get(intent, INTENT_SEARCH_PARAMS["diagnosis"])

    # 构建 SearchRequest（用原始 query，不再做 KG 扩展）
    requests = [SingleSearchRequest(**r) for r in params["requests"]]
    search_req = SearchRequest(
        query=query,
        collection_name=app_config.milvus.collection_name,
        requests=requests,
        output_fields=["text", "summary", "document", "source", "source_name", "lt_doc_id", "chunk_id"],
        fuse=FusionSpec(method="weighted", weights=params["weights"]),
        limit=params["limit"],
    )

    kb = get_kb(app_config.model_dump())
    retriever = MedicalHybridRetriever(
        knowledge_base=kb,
        search_config=search_req,
        rerank_config=app_config.rerank,
        intent=intent,
    )
    result = retriever.invoke({"input": query})
    docs = result.get("documents", []) if isinstance(result, dict) else result

    if show_debug:
        logger.info(f"意图检索完成 (intent={intent}): {len(docs)} 条文档")
    # 只返回增量 dict，不修改 state，避免并行节点冲突
    return {"db_docs": docs}


def merge_results(
    state: SearchMessagesState,
    show_debug: bool,
) -> SearchMessagesState:
    """合并 db_search 和 kg_search 的结果，用 KG 实体匹配加分排序"""
    db_docs = state.get("db_docs", [])
    kg_docs = state.get("kg_related_docs", [])
    kg_facts = state.get("kg_facts", "")

    # 从 db_docs 开始（保留原始向量排序），kg_docs 中的新文档追加到末尾
    seen_keys = set()
    merged = []
    for doc in db_docs:
        key = (doc.page_content[:100], doc.metadata.get("source", ""))
        if key not in seen_keys:
            seen_keys.add(key)
            merged.append(doc)
    for doc in kg_docs:
        key = (doc.page_content[:100], doc.metadata.get("source", ""))
        if key not in seen_keys:
            seen_keys.add(key)
            merged.append(doc)

    # 从 kg_facts 提取实体集合
    kg_entity_set = set()
    if kg_facts:
        for line in kg_facts.split("\n"):
            line = line.strip("- ").strip()
            for part in line.split("。"):
                if "：" in part:
                    _, val = part.split("：", 1)
                    for entity in val.split("，"):
                        entity = entity.strip()
                        if entity:
                            kg_entity_set.add(entity)

    # 从 SQLite 加载实体映射
    entity_db_path = os.path.join(os.path.dirname(__file__), "..", "..", "data", "chunk_entities.db")
    pk_to_entities = {}
    if os.path.exists(entity_db_path) and kg_entity_set:
        import sqlite3 as _sqlite3
        import json as _json
        conn = _sqlite3.connect(entity_db_path)
        for pk, ej in conn.execute("SELECT pk, entities FROM chunk_entities"):
            pk_to_entities[pk] = set(_json.loads(ej) if ej else [])
        conn.close()

    # 动态比例加分：final_score = base_score + intersection_count * 0.15
    def final_score(doc):
        doc_entities = doc.metadata.get("entities", [])
        if not doc_entities:
            pk = doc.metadata.get("pk", "")
            doc_entities = pk_to_entities.get(pk, set())
        intersection = len(set(doc_entities) & kg_entity_set) if doc_entities and kg_entity_set else 0
        base_score = doc.metadata.get("distance", 0)
        return base_score + intersection * 0.15

    # 按 final_score 降序排序，取 top-10
    merged.sort(key=lambda d: final_score(d), reverse=True)
    final_docs = merged[:10]

    # 清理临时字段
    for doc in final_docs:
        doc.metadata.pop("_merge_rank", None)

    if show_debug:
        logger.info(f"merge: db={len(db_docs)} + kg={len(kg_docs)} → {len(merged)} 去重 → top-{len(final_docs)}")

    return {"docs": final_docs}


def llm_network_search(
    state: SearchMessagesState,
    judge_llm: BaseChatModel,
    network_search_llm: BaseChatModel,
    network_tool_node: ToolNode,
    show_debug: bool
) -> SearchMessagesState:
    """ 联网检索节点  可能触发web_tool """
    if show_debug:
        logger.info(f"检查是否缺失资料需要网络搜索...")
    # 创建Pydantic解析器
    parser = PydanticOutputParser(pydantic_object=NetworkSearchResult)
    # 可选：创建容错解析器，能自动修复格式错误
    fixing_parser = OutputFixingParser.from_llm(parser=parser, llm=judge_llm)  # 使用不绑定工具的LLM
    
    # 获取格式指令并转义大括号
    format_instructions = parser.get_format_instructions().replace("{", "{{").replace("}", "}}")
    
    # 构建判断消息模板
    judge_messages = ChatPromptTemplate.from_messages([
        ("system", get_prompt_template("web_router")["system"].format(format_instructions=format_instructions)), 
        ("human", get_prompt_template("web_router")["user"])
    ])
    
    # 构建工具调用消息模板
    calling_messages = ChatPromptTemplate.from_messages([
        ("system", get_prompt_template("call_web")["system"]),
        ("human", get_prompt_template("call_web")["user"])
    ])
    
    # 步骤1：判断是否需要搜索
    judge_chain = judge_messages | judge_llm | RunnableLambda(lambda x: del_think(x.content)) | fixing_parser  # 使用不绑定工具的LLM
    
    try:
        # 执行判断链，直接得到解析后的结果
        result: NetworkSearchResult = judge_chain.invoke({
            "query": state['query'],
            "docs": format_document_str(state.get('docs', []))
        })
        if show_debug:
            logger.info(f"判断结果: {'需要网络检索' if result.need_search else '不需要网络检索'}, 检索文本：{result.search_query}")
        
        # 保存判断消息到状态（用于调试）
        judge_ai_content = f"分析结果: {result.model_dump()}"
        judge_ai = AIMessage(content=judge_ai_content)
        state["other_messages"].append(judge_ai)
        
    except Exception as e:
        logger.error(f"JSON解析错误: {e}")
        # 默认值
        result = NetworkSearchResult(need_search=False, search_query="", remain_doc_index=[])
        judge_ai = AIMessage(content=f"解析失败，使用默认值: {result.model_dump()}")
        state["other_messages"].append(judge_ai)
    
    # 步骤2：如果需要搜索，执行工具调用
    if result.need_search and result.search_query.strip():
        
        # 创建搜索链
        search_chain = calling_messages | network_search_llm
        
        # 执行搜索
        search_ai = search_chain.invoke({"search_query": result.search_query})
        state["other_messages"].append(search_ai)
        
        # 检查是否有工具调用
        if _should_call_tool(search_ai):
            tool_msgs: ToolMessage = network_tool_node.invoke([search_ai])
            state["other_messages"].append(tool_msgs)
            
            # 更新文档
            remain_doc = result.remain_doc_index
            if remain_doc:
                # 过滤有效索引，避免越界
                valid_indices = [i-1 for i in remain_doc if 0 < i <= len(state.get("docs", []))]
                state["docs"] = [state["docs"][i] for i in valid_indices]
            else:
                state["docs"] = []  # 如果没有指定保留文档，清空原文档
                
            # 添加新搜索到的文档
            state["docs"].extend(json_to_list_document(tool_msgs[0].content))
            if show_debug:
                logger.info(f"网络检索完毕")
    else:
        if show_debug:
            logger.info(f"信息完整，无需网络搜索...")
    
    return state


def rag(
    state: SearchMessagesState,
    llm: BaseChatModel,
    show_debug: bool
) -> SearchMessagesState:
    if show_debug:
        logger.info(f"开始RAG...")
    sys = get_prompt_template("basic_rag")["system"]
    user = get_prompt_template("basic_rag")["user"]

    # 构建 KG 事实段落
    kg_facts = state.get("kg_facts", "")
    if kg_facts:
        kg_section = (
            "\n# 补充参考（来自知识图谱）\n"
            f"{kg_facts}\n"
            "以上为知识图谱中的关联信息，可作为补充参考。如与教材内容有差异，以教材为准。\n"
        )
    else:
        kg_section = ""

    prompt = [
        SystemMessage(content=sys),
        HumanMessage(content=user.format(
            kg_facts_section=kg_section,
            all_document_str=format_document_str(state.get("docs", [])),
            input=state["query"]
        ))
    ]
    
    # 使用 stream 以支持 astream_events 捕获 on_llm_stream 事件
    full_content = ""
    for chunk in llm.stream(prompt):
        if chunk.content:
            full_content += chunk.content
    rag_ai = AIMessage(content=del_think(full_content))
    if not isinstance(state["main_messages"][-1], AIMessage):
        # 上一轮rag生成合格
        state["main_messages"].append(rag_ai)
    else:
        # 上一轮rag生成不合格，删除上一轮的信息
        state["main_messages"].pop()
        state["main_messages"].append(rag_ai)
    state["summary"] = rag_ai.content
    return state


def judge(
    state: SearchMessagesState,
    llm: BaseChatModel,
    show_debug: bool
) -> SearchMessagesState:
    """判断节点：判断回答是否忠实于文档，输出结构化反馈"""
    if show_debug:
        logger.info(f"开始评估...")

    judge_prompt = get_prompt_template("judge_rag")
    judge_ai = llm.invoke([
        SystemMessage(content=judge_prompt["system"]),
        HumanMessage(content=judge_prompt["user"].format(
            format_document_str=format_document_str(state.get('docs', [])),
            query=state['query'],
            summary=state.get('summary', '')
        ))
    ])
    result = del_think(judge_ai.content or "").strip()
    if show_debug:
        logger.info(f"评估结果: {result[:200]}")
    state["other_messages"].append(AIMessage(content=f"[JUDGE]={result}"))

    # 解析结构化反馈
    result_lower = result.lower()
    try:
        # 尝试解析 JSON 格式的反馈
        feedback = json.loads(result)
        is_pass = feedback.get("pass", False)
        state["judge_reason"] = feedback.get("reason", "")
        state["judge_suggestion"] = feedback.get("suggestion", "")
    except (json.JSONDecodeError, AttributeError):
        # 兼容旧格式：简单 Y/N
        is_pass = 'y' in result_lower and 'n' not in result_lower
        state["judge_reason"] = "" if is_pass else "回答可能不忠实于文档"
        state["judge_suggestion"] = ""

    if is_pass:
        state["judge_result"] = "pass"
    else:
        retries_left = int(state.get("retry", 0))
        if retries_left > 0:
            state["retry"] = retries_left - 1
            state["judge_result"] = "retry"
        else:
            state["judge_result"] = "fail"

    return state


class SearchGraph:
    def __init__(self, config: AppConfig, power_model: BaseChatModel, websearch_func=tavily_search, intent: Optional[str] = None) -> None:
        self.config = config
        self.intent = intent
        self.agent_tools = AgentTools(self.config)
        self.agent_tools.register_websearch(websearch_func)
        self.db_search_tool = self.agent_tools.make_database_search_tool()
        self.network_search_tool = self.agent_tools.make_web_search_tool()

        # bind_tools() 返回新的 RunnableBinding，不修改原模型，无需 deepcopy
        self.db_search_llm = power_model.bind_tools([self.db_search_tool])
        self.network_search_llm = power_model.bind_tools([self.network_search_tool])
        self.llm = create_llm_client(self.config.llm)

        self.db_tool_node = ToolNode([self.db_search_tool])
        self.network_tool_node = ToolNode([self.network_search_tool])

        # 初始化 reranker（如果启用）
        self.reranker = None
        if config.rerank.enabled:
            from ..core.Reranker import Reranker
            self.reranker = Reranker(
                model_name=config.rerank.model_name,
                top_k=config.rerank.top_k,
                device=config.rerank.device,
            )

        self.search_graph = None

    # ---------- 具有重试回路的图式构建 ----------
    def build_search_graph(self):
        """
        构建图。judge 策略：
        - 非诊断意图：跳过 judge，直接返回
        - 诊断意图：judge 一次，不过则加免责声明（不 retry）
        """
        need_judge = self.config.agent.mode == "analysis" and self.intent == "diagnosis"

        def judge_router(state: SearchMessagesState) -> str:
            """诊断意图：judge 一次，不过直接 finish_disclaimer"""
            return state.get("judge_result", "fail")

        def finish_success(state: SearchMessagesState) -> SearchMessagesState:
            state["final"] = (state.get("summary", "") or "").strip() or "（空）"
            return state

        def finish_disclaimer(state: SearchMessagesState) -> SearchMessagesState:
            """judge 未通过，加免责声明，不 retry"""
            base = (state.get("summary", "") or "").strip() or "（空）"
            state["final"] = base + "\n\n（以上内容仅供参考，具体诊疗请咨询专业医生）"
            return state

        def finish_fail(state: SearchMessagesState) -> SearchMessagesState:
            base = (state.get("summary", "") or "").strip() or "（空）"
            state["final"] = base + "\n\n（内容可能不属实）"
            return state

        g = StateGraph(SearchMessagesState)

        # 原子节点 — 有意图时用意图直接检索，否则用 LLM tool calling
        if self.intent:
            db_search_node = partial(
                intent_db_search,
                app_config=self.config,
                reranker=self.reranker,
                show_debug=self.config.multi_dialogue_rag.console_debug,
            )
        else:
            db_search_node = partial(
                llm_db_search,
                llm=self.db_search_llm,
                db_tool_node=self.db_tool_node,
                show_debug=self.config.multi_dialogue_rag.console_debug,
            )
        g.add_node("db_search", db_search_node)

        # KG 并行召回节点
        from .kg_search import kg_search_node
        from .KGClient import KGClient
        kg_node = partial(
            kg_search_node,
            kg_client=KGClient(),
            app_config=self.config,
            show_debug=self.config.multi_dialogue_rag.console_debug,
        )
        g.add_node("kg_search", kg_node)

        # merge_results 节点：合并 db_docs + kg_related_docs
        merge_node = partial(
            merge_results,
            show_debug=self.config.multi_dialogue_rag.console_debug,
        )
        g.add_node("merge_results", merge_node)

        network_search_node = partial(
            llm_network_search,
            judge_llm=self.llm,
            network_search_llm=self.network_search_llm,
            network_tool_node=self.network_tool_node,
            show_debug=self.config.multi_dialogue_rag.console_debug
        )
        g.add_node("web_search", network_search_node)
        rag_node = partial(
            rag,
            llm=self.llm,
            show_debug=self.config.multi_dialogue_rag.console_debug
        )
        g.add_node("rag", rag_node)
        g.add_node("finish_success", finish_success)
        g.add_node("finish_disclaimer", finish_disclaimer)
        g.add_node("finish_fail", finish_fail)
        judge_node = partial(
            judge,
            llm=self.llm,
            show_debug=self.config.multi_dialogue_rag.console_debug
        )
        g.add_node("judge", judge_node)
        # 入口：db_search 和 kg_search 并行执行
        g.add_edge(START, "db_search")
        g.add_edge(START, "kg_search")

        # 两路结果汇入 merge_results
        g.add_edge("db_search", "merge_results")
        g.add_edge("kg_search", "merge_results")

        # merge_results → (web_search) → rag
        if self.config.agent.network_search_enabled:
            g.add_edge("merge_results", "web_search")
            g.add_edge("web_search", "rag")
        else:
            g.add_edge("merge_results", "rag")

        if need_judge:
            # 诊断意图：judge 一次，不过加免责声明（不 retry）
            g.add_edge("rag", "judge")
            g.add_conditional_edges(
                "judge",
                judge_router,
                {
                    "pass": "finish_success",
                    "retry": "finish_disclaimer",  # 不再 retry，直接加免责声明
                    "fail": "finish_disclaimer",
                }
            )
            g.add_edge("finish_success", END)
            g.add_edge("finish_disclaimer", END)
            g.add_edge("finish_fail", END)
        else:
            # 非诊断意图：跳过 judge，直接返回
            g.add_edge("rag", "finish_success")
            g.add_edge("finish_success", END)

        self.search_graph = g.compile()

    # ---------- 对外：跑整张图，返回最终输出 ----------
    def answer(self, query: str) -> str:
        if self.search_graph is None:
            self.build_search_graph()
        init_state: SearchMessagesState = {
            "query": query,
            "main_messages": [HumanMessage(content=query)],
            "other_messages": [],
            "docs": [],
            "summary": "",
            "retry": self.config.agent.max_attempts,
            "final": ""
        }
        # 执行图
        out_state: SearchMessagesState = self.search_graph.invoke(init_state)
        return out_state.get("final", "") or out_state.get("summary", "") or "（空）"
    
    def run(self, init_state: SearchMessagesState) -> SearchMessagesState:
        if self.search_graph is None:
            self.build_search_graph()
        out_state: SearchMessagesState = self.search_graph.invoke(init_state)
        return out_state
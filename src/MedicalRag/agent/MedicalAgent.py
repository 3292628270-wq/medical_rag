from __future__ import annotations

import logging
import re
from functools import partial
from operator import add
from typing import Annotated, Any, List, TypedDict

from langchain.output_parsers import OutputFixingParser, PydanticOutputParser
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables import RunnableLambda
from langgraph.graph import END, START, StateGraph
from langgraph.types import Send

from ..config.models import AppConfig
from ..core.utils import create_llm_client
from .SearchGraph import SearchGraph, SearchMessagesState
from .IntentClassifier import IntentClassifier
from .schemas import IntentType, IntentResult, AskMess, SplitQuery
from .utils import strip_think_get_tokens
from MedicalRag.prompts.templates import get_prompt_template

logger = logging.getLogger(__name__)


# ===================== 顶层图状态 =====================

class MedicalAgentState(TypedDict, total=False):
    # 意图识别
    intent: IntentResult

    # 会话与用户画像
    dialogue_messages: List[BaseMessage]
    asking_messages: List[List[BaseMessage]]  # 二维：每轮对话的追问消息列表
    background_info: str
    ask_obj: AskMess
    multi_summary: List[str]     # 跨轮摘要，供下轮 judge_split_query 参考
    running_summary: str         # 压缩后的历史摘要（超过8条时触发压缩）
    curr_input: str

    # 规划与检索
    sub_query: SplitQuery
    rewritten_query: str         # 最终发送给检索的查询（供前端展示）
    # Annotated[..., add]：使用 operator.add 作为 reducer，
    # 让多个并行 search_one 节点的结果自动聚合到同一个列表。
    sub_query_results: Annotated[List[SearchMessagesState], add]

    # 中间产物
    max_ask_num: int
    curr_ask_num: int

    # 供 UI 消化的输出
    final_answer: str
    performance: List[Any]


# ===================== 节点函数 =====================

def ask_judge(state: MedicalAgentState, llm: BaseChatModel) -> MedicalAgentState:
    """判断是否需要向用户追问，并输出追问问题。"""
    parser = PydanticOutputParser(pydantic_object=AskMess)
    fixing = OutputFixingParser.from_llm(parser=parser, llm=llm)

    prompt = ChatPromptTemplate.from_messages([
        ("system", get_prompt_template("ask_user")["system"].format(
            format_instructions=parser.get_format_instructions()
                .replace("{", "{{").replace("}", "}}")
        )),
        MessagesPlaceholder(variable_name="asking_history"),
        ("human", get_prompt_template("ask_user")["user"]),
    ])

    curr_ask_mess = [] if state["curr_ask_num"] == 0 else state["asking_messages"][-1]
    ai = (prompt | llm | RunnableLambda(strip_think_get_tokens)).invoke({
        "background_info": state["background_info"],
        "question": state["curr_input"],
        "asking_history": curr_ask_mess,
    })

    if state["curr_ask_num"] == 0:
        state["asking_messages"].append([HumanMessage(content=state["curr_input"])])

    patch: AskMess = fixing.parse(ai["msg"])
    state["ask_obj"] = patch

    if patch.need_ask:
        state["asking_messages"][-1].append(
            AIMessage(content="\n".join(patch.questions))
        )
    else:
        state["asking_messages"][-1].append(AIMessage(content="不需要询问任何其他信息"))

    state["performance"].append(("ask", ai))
    state["curr_ask_num"] += 1
    return state


def route_ask_again(state: MedicalAgentState) -> str:
    """
    路由判断：
    - "ask"  → 结束本轮图执行，把追问消息返回给用户，等待下一次输入
    - "pass" → 信息已充分（或达到最大追问次数），继续后续处理
    """
    ask_obj = state.get("ask_obj")
    if ask_obj is None:
        return "pass"
    if ask_obj.need_ask and state["curr_ask_num"] < state["max_ask_num"]:
        return "ask"
    return "pass"


def extract_background_info(state: MedicalAgentState, llm: BaseChatModel) -> MedicalAgentState:
    """抽取追问轮次中的关键用户背景信息。"""
    prompt = ChatPromptTemplate.from_messages([
        ("system", get_prompt_template("extract_user_info")["system"]),
        MessagesPlaceholder(variable_name="asking_history"),
        ("human", get_prompt_template("extract_user_info")["user"]),
    ])
    asking_hist = state["asking_messages"][-1] if state["asking_messages"] else []
    # 保存原始问题，追问结束后恢复
    original_input = asking_hist[0].content if asking_hist else state["curr_input"]
    ai = (prompt | llm | RunnableLambda(strip_think_get_tokens)).invoke({
        "question": original_input,
        "asking_history": asking_hist,
    })
    state["performance"].append(("extract", ai))
    state["background_info"] = ai["msg"]
    # 恢复 curr_input 为原始问题，避免后续节点用追问回答做输入
    state["curr_input"] = original_input
    return state


def check_update_background(state: MedicalAgentState, llm: BaseChatModel) -> MedicalAgentState:
    """第二轮及以后：检查用户输入是否在纠正或补充背景信息，如是则更新。"""
    tmpl = get_prompt_template("update_background")
    result = llm.invoke([
        SystemMessage(content=tmpl["system"]),
        HumanMessage(content=tmpl["user"].format(
            background_info=state.get("background_info", ""),
            question=state["curr_input"],
        )),
    ])
    updated = re.sub(r"<think>.*?</think>\s*", "", result.content, flags=re.DOTALL).strip()
    state["background_info"] = updated
    return state


def intent_classify(state: MedicalAgentState, classifier: IntentClassifier) -> MedicalAgentState:
    """识别用户输入的意图类型"""
    result = classifier.classify(state["curr_input"])
    state["intent"] = result
    return state


def route_after_intent(state: MedicalAgentState) -> str:
    """意图识别后的路由：诊断走追问，其他走直接检索"""
    intent = state.get("intent")
    if intent and intent.intent != IntentType.DIAGNOSIS:
        return "check_update_background"
    return "ask"


def route_entry(state: MedicalAgentState) -> str:
    """
    START 路由：
    - 上一轮追问了（curr_ask_num > 0）→ 直接提取背景
    - 有 background_info → 更新背景并检索
    - 其他 → 进入意图识别
    """
    if state.get("curr_ask_num", 0) > 0:
        return "extract_ask_and_reply"
    if state.get("background_info"):
        return "check_update_background"
    return "intent_classify"


def judge_split_query(state: MedicalAgentState, llm: BaseChatModel) -> MedicalAgentState:
    """判断是否需要拆分成多个子查询，并给出改写后的查询。"""
    parser = PydanticOutputParser(pydantic_object=SplitQuery)
    fixing = OutputFixingParser.from_llm(parser=parser, llm=llm)

    # 合并压缩摘要与近期摘要
    running = state.get("running_summary", "")
    recent = "\n".join(state.get("multi_summary", []))
    summary_context = (running + "\n" + recent).strip() if running else recent

    prompt = ChatPromptTemplate.from_messages([
        ("system", get_prompt_template("handle_query")["system"].format(
            format_instructions=parser.get_format_instructions()
                .replace("{", "{{").replace("}", "}}"),
            summary=summary_context,
        )),
        MessagesPlaceholder(variable_name="dialogue_messages"),
        ("user", get_prompt_template("handle_query")["user"]),
    ])
    ai = (prompt | llm | RunnableLambda(strip_think_get_tokens)).invoke({
        "background_info": state["background_info"],
        "question": state["curr_input"],
        "dialogue_messages": state["dialogue_messages"],
    })
    patch: SplitQuery = fixing.parse(ai["msg"])
    if len(patch.sub_query) > 3:
        patch.sub_query = patch.sub_query[:3]

    state["sub_query"] = patch
    state["performance"].append(("split_query", ai))
    return state


def route_to_subgraphs(state: MedicalAgentState) -> List[Send]:
    """
    使用 LangGraph Send API 进行并行分发。
    返回 List[Send]，LangGraph 会将每个 Send 作为独立任务并行执行 search_one 节点，
    各节点返回的 sub_query_results 通过 add reducer 自动聚合，无需手动线程管理。
    """
    sq: SplitQuery = state.get("sub_query")
    queries: List[str] = []

    if sq and sq.need_split and sq.sub_query:
        queries = sq.sub_query[:3]
    else:
        base_q = (sq.rewrite_query if sq and sq.rewrite_query else "").strip()
        queries = [base_q or state["curr_input"]]

    intent = state.get("intent")
    intent_str = intent.intent.value if intent else None
    logger.info(f"[route] 拆分为 {len(queries)} 个子查询: {queries}, intent={intent_str}")
    return [Send("search_one", {"query": q, "intent": intent_str}) for q in queries]


def search_one(task_input: dict, search_graph: SearchGraph) -> dict:
    """
    单个子查询的执行节点，由 Send 调度，可并行运行多个实例。
    返回值通过 sub_query_results 的 add reducer 自动合并到主状态。
    """
    query = task_input["query"]
    intent = task_input.get("intent")

    # 如果有意图，创建使用意图的 SearchGraph 实例
    if intent and search_graph.intent != intent:
        sg = SearchGraph(
            search_graph.config,
            search_graph.power_model if hasattr(search_graph, 'power_model') else None,
            intent=intent,
        )
    else:
        sg = search_graph

    init_state: SearchMessagesState = {
        "query": query,
        "intent": intent,
        "main_messages": [HumanMessage(content=query)],
        "other_messages": [],
        "db_docs": [],
        "kg_facts": "",
        "kg_related_docs": [],
        "docs": [],
        "summary": "",
        "retry": sg.config.agent.max_attempts,
        "final": "",
    }
    result = sg.run(init_state)
    return {"sub_query_results": [result]}


def gather_answer(state: MedicalAgentState, llm: BaseChatModel) -> MedicalAgentState:
    """
    汇总各子查询答案：
    - 单子查询：直接使用检索结果
    - 多子查询：用 LLM 将多份子答案综合为统一的最终回复
    更新 final_answer、dialogue_messages、multi_summary。
    """
    state["curr_ask_num"] = 0
    sub_results: List[SearchMessagesState] = state.get("sub_query_results", [])

    if not sub_results:
        final_answer = "抱歉，检索未能获取到相关资料，请稍后再试。"

    elif len(sub_results) == 1:
        final_answer = (
            sub_results[0].get("final") or sub_results[0].get("summary") or ""
        ).strip()
        if not final_answer:
            final_answer = "抱歉，根据提供的资料无法回答您的问题。"

    else:
        sub_answers = []
        for i, res in enumerate(sub_results):
            ans = (res.get("final") or res.get("summary") or "").strip()
            if ans:
                sub_answers.append(f"### 子问题 {i + 1} 分析：\n{ans}")

        if not sub_answers:
            final_answer = "抱歉，根据提供的资料无法回答您的问题。"
        else:
            background = state.get("background_info", "")
            running = state.get("running_summary", "")
            bg_text = ""
            if background:
                bg_text += background
            if running:
                bg_text += f"\n历史摘要：{running}"

            sub_answers_text = "\n\n".join(sub_answers)

            synth_tmpl = get_prompt_template("synthesis_rag")
            synthesis_ai = llm.invoke([
                SystemMessage(content=synth_tmpl["system"]),
                HumanMessage(content=synth_tmpl["user"].format(
                    background_info=bg_text or "无",
                    sub_answers=sub_answers_text,
                    input=state["curr_input"],
                )),
            ])
            final_answer = re.sub(
                r"<think>.*?</think>\s*", "", synthesis_ai.content, flags=re.DOTALL
            ).strip()

    state["final_answer"] = final_answer
    state["dialogue_messages"].append(HumanMessage(content=state["curr_input"]))
    state["dialogue_messages"].append(AIMessage(content=final_answer))

    # 更新 rewritten_query 供前端展示
    sq = state.get("sub_query")
    if sq:
        if sq.need_split and sq.sub_query:
            state["rewritten_query"] = sq.sub_query[0]
        elif sq.rewrite_query:
            state["rewritten_query"] = sq.rewrite_query
        else:
            state["rewritten_query"] = state["curr_input"]

    # 更新多轮摘要
    short_summary = f"问：{state['curr_input']}\n答：{final_answer[:300]}"
    state["multi_summary"].append(short_summary)

    # 压缩：当 multi_summary >= 8 条时，将最旧的 4 条压缩进 running_summary
    if len(state["multi_summary"]) >= 8:
        old_entries = state["multi_summary"][:4]
        summary_text = "\n".join(old_entries)
        compressed = llm.invoke([
            SystemMessage(content=get_prompt_template("summary")["system"]),
            HumanMessage(content=summary_text + "\n" + get_prompt_template("summary")["user"]),
        ])
        compressed_text = re.sub(
            r"<think>.*?</think>\s*", "", compressed.content, flags=re.DOTALL
        ).strip()
        prev = state.get("running_summary", "")
        state["running_summary"] = (prev + "\n" + compressed_text).strip() if prev else compressed_text
        state["multi_summary"] = state["multi_summary"][4:]

    # 保留最近 10 条（压缩后通常不超过此数）
    if len(state["multi_summary"]) > 10:
        state["multi_summary"] = state["multi_summary"][-10:]

    # 注意：background_info 刻意保留，不清空，供下一轮 check_update_background 使用
    state["ask_obj"] = None

    return state


# ===================== MedicalAgent 主类 =====================

class MedicalAgent:
    def __init__(self, config: AppConfig, power_model: BaseChatModel) -> None:
        self.config = config
        self.power_model = power_model
        self.normal_llm = create_llm_client(self.config.llm)

        # 意图识别、追问判断、背景更新、查询拆分都用本地 Ollama（~2s/次）
        # 只有最终答案生成用远程 API（质量更高）
        try:
            from langchain_ollama import ChatOllama
            self.fast_llm = ChatOllama(model="qwen2.5:7b", base_url="http://localhost:11435", temperature=0.1)
        except Exception:
            self.fast_llm = self.normal_llm

        self.intent_classifier = IntentClassifier(self.fast_llm)
        self.search_graph = SearchGraph(self.config, power_model)
        self.search_graph.power_model = power_model  # 供 search_one 创建意图专用实例
        self.build_graph()

    def build_graph(self):
        g = StateGraph(MedicalAgentState)

        g.add_node("intent_classify",         partial(intent_classify,         classifier=self.intent_classifier))
        g.add_node("ask",                     partial(ask_judge,               llm=self.normal_llm))
        g.add_node("extract_ask_and_reply",   partial(extract_background_info, llm=self.normal_llm))
        g.add_node("check_update_background", partial(check_update_background, llm=self.fast_llm))
        g.add_node("split_query",             partial(judge_split_query,       llm=self.fast_llm))
        g.add_node("search_one",              partial(search_one,              search_graph=self.search_graph))
        g.add_node("answer",                  partial(gather_answer,           llm=self.normal_llm))

        # START → 条件路由
        g.add_conditional_edges(START, route_entry, {
            "intent_classify": "intent_classify",
            "check_update_background": "check_update_background",
            "extract_ask_and_reply": "extract_ask_and_reply",
        })
        # 意图识别后 → 根据意图决定是否追问
        g.add_conditional_edges("intent_classify", route_after_intent, {
            "ask": "ask",
            "check_update_background": "check_update_background",
        })

        g.add_conditional_edges(
            "ask",
            route_ask_again,
            {
                "ask": END,                       # 需要追问 → 结束本轮，等待用户下一次输入
                "pass": "extract_ask_and_reply",  # 信息已充分 → 继续后续处理
            },
        )
        g.add_edge("extract_ask_and_reply",   "split_query")
        g.add_edge("check_update_background", "split_query")

        # Send API：split_query → 并行分发多个 search_one → answer
        g.add_conditional_edges("split_query", route_to_subgraphs, ["search_one"])
        g.add_edge("search_one", "answer")
        g.add_edge("answer", END)

        self.app = g.compile()
        self._reset_state()

    def _reset_state(self):
        self.state: MedicalAgentState = {
            "intent":             None,
            "dialogue_messages":  [],
            "asking_messages":    [],
            "background_info":    "",
            "ask_obj":            None,
            "multi_summary":      [],
            "running_summary":    "",
            "rewritten_query":    "",
            "curr_input":         "",
            "sub_query":          None,
            "sub_query_results":  [],   # 每轮 invoke 前重置，避免 add reducer 跨轮累积
            "max_ask_num":        2,
            "curr_ask_num":       0,
            "final_answer":       "",
            "performance":        [],
        }

    def answer(self, user_input: str) -> MedicalAgentState:
        # 判断上一轮是否在追问（需要提取背景）
        was_asking = self.state.get("ask_obj") is not None and self.state.get("ask_obj").need_ask

        self.state["curr_input"] = user_input
        # 每轮重置临时状态，保留跨轮记忆（dialogue_messages, background_info, multi_summary）
        self.state["sub_query_results"] = []
        self.state["ask_obj"] = None
        self.state["intent"] = None
        self.state["sub_query"] = None
        self.state["rewritten_query"] = ""
        self.state["final_answer"] = ""
        self.state["performance"] = []

        if was_asking:
            # 追问回答：保留 asking_messages，把用户回答加进去
            if self.state["asking_messages"]:
                self.state["asking_messages"][-1].append(HumanMessage(content=user_input))
        else:
            # 新问题：重置追问状态
            self.state["curr_ask_num"] = 0
            self.state["asking_messages"] = []

        self.state = self.app.invoke(self.state)
        return self.state

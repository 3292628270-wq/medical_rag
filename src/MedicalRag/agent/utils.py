"""
Agent 通用工具函数
"""
from typing import TYPE_CHECKING
if TYPE_CHECKING:
    from .MedicalAgent import MedicalAgentState
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage
import re


def del_think(text: str) -> str:
    """去除 <｜end▁of▁thinking｜>_metadata 中的思考标签"""
    return re.sub(r"<think>.*?</think>\s*", "", text, flags=re.DOTALL).strip()


def strip_think_get_tokens(msg: AIMessage) -> dict:
    """去除思考标签，同时提取 token 和耗时信息"""
    text = msg.content
    msg_len = len(text)
    try:
        msg_token_len = msg.usage_metadata["output_tokens"]
    except Exception as e1:
        print("尝试第一次解析token输出错误...")
        try:
            msg_token_len = msg.response_metadata["token_usage"]["output_tokens"]
        except Exception as e2:
            print("尝试第二次解析token输出错误，初始化为0")
            msg_token_len = 0
    dur = msg.response_metadata.get("total_duration", 0) / 1e9 or \
          msg.response_metadata.get("_elapsed", 0)
    return {
        "msg": del_think(text),
        "msg_len": msg_len,
        "msg_token_len": msg_token_len,
        "generate_time": dur
    }


def get_last_human(state: "MedicalAgentState", stage: str = "asking_messages") -> str:
    mess = "dialogue_messages" if stage == "dialogue" else "asking_messages"
    for m in reversed(state.get(mess, [])):
        if isinstance(m, HumanMessage) and getattr(m, "content", ""):
            return m.content
    return ""

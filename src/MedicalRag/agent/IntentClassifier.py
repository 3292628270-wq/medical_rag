"""
意图识别模块 — 判断用户输入的意图类型，决定是否需要追问和检索策略
"""
import logging
import re
from typing import Optional

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import SystemMessage, HumanMessage
from langchain.output_parsers import PydanticOutputParser, OutputFixingParser

from ..prompts.templates import get_prompt_template
from .schemas import IntentType, IntentResult, INTENT_NEED_ASK

logger = logging.getLogger(__name__)


class IntentClassifier:
    """基于 LLM 的意图识别器"""

    def __init__(self, llm: BaseChatModel):
        self.llm = llm
        self._parser = PydanticOutputParser(pydantic_object=IntentResult)
        self._fixing = OutputFixingParser.from_llm(parser=self._parser, llm=llm)

    def classify(self, user_input: str) -> IntentResult:
        """识别用户输入的意图"""
        format_instructions = self._parser.get_format_instructions()
        prompt = get_prompt_template("intent_classification")

        try:
            result = self.llm.invoke([
                SystemMessage(content=prompt["system"].format(
                    format_instructions=format_instructions
                )),
                HumanMessage(content=prompt["user"].format(query=user_input)),
            ])
            content = re.sub(r"<think>.*?</think>\s*", "", result.content, flags=re.DOTALL).strip()
            parsed: IntentResult = self._fixing.parse(content)
            logger.info(f"意图识别: {parsed.intent.value} (置信度: {parsed.confidence})")
            return parsed
        except Exception as e:
            logger.warning(f"意图识别失败，默认为诊断问诊: {e}")
            return IntentResult(
                intent=IntentType.DIAGNOSIS,
                confidence=0.5,
                reasoning=f"识别失败，回退到诊断: {e}"
            )

    @staticmethod
    def need_ask(intent: IntentType) -> bool:
        """该意图是否需要追问"""
        return INTENT_NEED_ASK.get(intent, True)

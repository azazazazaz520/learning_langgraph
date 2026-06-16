"""Report generation agent using LangGraph."""
import json
import os
import sys
from typing import Literal

from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import StateGraph, END
from typing_extensions import TypedDict

load_dotenv()


class ReportState(TypedDict):
    topic: str
    outline: str
    draft: str
    score: int
    feedback: str
    iteration: int


model = init_chat_model(
    model="deepseek-v4-flash",
    base_url="https://api.deepseek.com",
    api_key=os.getenv("DEEPSEEK_API_KEY"),
)


PLANNER_PROMPT = """你是一位资深的报告策划师。根据用户提供的主题，生成一份详细的报告大纲。
要求：
- 包含 3-5 个主要章节
- 每个章节下列出 2-3 个要点
- 结构清晰，有逻辑递进关系
- 只输出大纲，不要展开内容

主题：{topic}"""


def planner_node(state: ReportState) -> dict:
    """Generate a report outline from the topic."""
    print("\n[Planner] 生成大纲中...")
    prompt = PLANNER_PROMPT.format(topic=state["topic"])
    response = model.invoke(prompt)
    outline = response.content  # langchain AIMessage
    print(outline)
    return {"outline": outline}


WRITER_PROMPT = """你是一位专业的报告撰写人。根据提供的大纲，撰写一份完整的报告。
要求：
- 按照大纲的结构逐章撰写
- 每个章节 150-300 字
- 语言流畅、内容充实
- 如果提供了修改建议，请针对性地修改完善

大纲：
{outline}

{feedback_section}

请撰写完整报告："""


def writer_node(state: ReportState) -> dict:
    """Write the report based on outline, incorporating feedback if present."""
    print("\n[Writer] 撰写报告中...")
    feedback = state.get("feedback", "")
    feedback_section = (
        f"修改建议（请严格对照修改）：\n{feedback}" if feedback
        else ""
    )
    prompt = WRITER_PROMPT.format(
        outline=state["outline"],
        feedback_section=feedback_section,
    )
    response = model.invoke(prompt)
    draft = response.content
    print(draft[:200] + "..." if len(draft) > 200 else draft)
    return {"draft": draft}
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

if __name__ == "__main__":
    topic = input("请输入报告主题: ")
    initial_state: ReportState = {
        "topic": topic,
        "outline": "",
        "draft": "",
        "score": 0,
        "feedback": "",
        "iteration": 0,
    }

    graph = StateGraph(initial_state)
    graph.add_node(planner_node, name="planner", output_keys=["outline"])
    graph.add_edge("planner", END)

    memory_saver = MemorySaver()
    graph.run(memory_saver=memory_saver)

    # Save the final state to a JSON file
    final_state = graph.get_state()
    with open("final_report.json", "w") as f:
        json.dump(final_state, f, indent=4, ensure_ascii=False)

    print("\n报告生成完成！最终状态已保存到 final_report.json")

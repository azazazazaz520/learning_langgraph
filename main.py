"""Report generation agent using LangGraph."""
import json
import os
import sys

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


REVIEWER_PROMPT = """你是一位严格的报告审核员。审核以下报告，给出质量评分和反馈。
评分标准（0-100）：
- 结构完整性（30分）：是否覆盖了大纲所有章节
- 内容深度（30分）：是否有实质内容、见解
- 语言表达（20分）：是否流畅、准确
- 逻辑连贯（20分）：章节之间是否衔接自然

大纲：
{outline}

报告：
{draft}

请严格输出以下JSON格式（不要输出任何其他内容）：
{{"score": <0-100的整数>, "feedback": "<具体修改建议>"}}"""


def reviewer_node(state: ReportState) -> dict:
    """Review the draft and return a score + feedback."""
    print("\n[Reviewer] 审核中...")
    prompt = REVIEWER_PROMPT.format(
        outline=state["outline"],
        draft=state["draft"],
    )
    response = model.invoke(prompt)
    raw = response.content.strip()
    # Handle potential markdown code fences
    if raw.startswith("```"):
        raw = raw.split("\n", 1)[1]
        if raw.endswith("```"):
            raw = raw[:-3]
        raw = raw.strip()
    result = json.loads(raw)
    score = int(result["score"])
    feedback = result["feedback"]
    print(f"得分: {score} {'[通过]' if score >= 70 else '[需修改]'}")
    if score < 70:
        print(f"反馈: {feedback}")
    return {"score": score, "feedback": feedback, "iteration": state.get("iteration", 0) + 1}


PASS_THRESHOLD = 70
MAX_ITERATIONS = 3


def route_after_review(state: ReportState) -> str:
    """Decide whether to revise or finish."""
    if state["score"] >= PASS_THRESHOLD:
        return END
    if state.get("iteration", 0) >= MAX_ITERATIONS:
        print(f"\n[Warning] 已达最大迭代次数 ({MAX_ITERATIONS})，强制输出")
        return END
    return "writer"


def build_graph() -> StateGraph:
    """Construct and compile the report agent graph."""
    graph = StateGraph(ReportState)

    graph.add_node("planner", planner_node)
    graph.add_node("writer", writer_node)
    graph.add_node("reviewer", reviewer_node)

    graph.set_entry_point("planner")
    graph.add_edge("planner", "writer")
    graph.add_edge("writer", "reviewer")
    graph.add_conditional_edges(
        "reviewer",
        route_after_review,
        {"writer": "writer", END: END},
    )

    checkpointer = MemorySaver()
    return graph.compile(checkpointer=checkpointer)


def main():
    """CLI entry point: run the report agent with a topic from command line."""
    if len(sys.argv) < 2:
        print("用法: python main.py <报告主题>")
        print('示例: python main.py "AI 对未来教育的影响"')
        sys.exit(1)

    topic = sys.argv[1]
    app = build_graph()

    initial_state: ReportState = {
        "topic": topic,
        "outline": "",
        "draft": "",
        "score": 0,
        "feedback": "",
        "iteration": 0,
    }

    config = {"configurable": {"thread_id": "report-session"}}
    final_state = app.invoke(initial_state, config)

    print("\n" + "=" * 60)
    print("[最终报告]")
    print("=" * 60)
    print(f"\n迭代次数: {final_state['iteration']}")
    print(f"最终评分: {final_state['score']}")
    print(f"\n{final_state['draft']}")


if __name__ == "__main__":
    main()
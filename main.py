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

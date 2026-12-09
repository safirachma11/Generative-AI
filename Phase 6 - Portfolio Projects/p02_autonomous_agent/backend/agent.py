import json
import operator
import os
from pathlib import Path
from typing import Annotated, TypedDict
from dotenv import find_dotenv, load_dotenv
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from openai import OpenAI
from backend.tools import TOOL_FUNCTIONS, TOOL_SCHEMAS

_PROJECT_DIR = Path(__file__).resolve().parents[1]
load_dotenv(_PROJECT_DIR / ".env")
load_dotenv(find_dotenv(usecwd=True))

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"

SYSTEM_PROMPT = """You are an autonomous AI agent with access to tools: calculator, python_repl, web_search, get_datetime, and save_note.

Use tools whenever they will improve accuracy:
- calculator: for any math
- python_repl: for complex data processing or code generation
- web_search: for current events or facts you are uncertain about
- get_datetime: when the current time is needed
- save_note: to record important findings mid-task

Think step by step. Always verify numerical results with the calculator. When done, give a clear, complete final answer."""

MAX_ITERATIONS = 15


class AgentState(TypedDict):
    messages: Annotated[list, operator.add]
    iteration: int
    session_id: str


def make_agent(model: str = "openai/gpt-4o-mini") -> tuple:
    """Build and compile the LangGraph ReAct agent using OpenRouter."""
    client = OpenAI(
        base_url=OPENROUTER_BASE_URL,
        api_key=os.environ["OPENROUTER_API_KEY"],
    )

    def llm_node(state: AgentState) -> dict:
        api_messages = [{"role": "system", "content": SYSTEM_PROMPT}] + state["messages"]
        response = client.chat.completions.create(
            model=model,
            max_tokens=2048,
            tools=TOOL_SCHEMAS,
            messages=api_messages,
        )

        msg = response.choices[0].message
        assistant_msg: dict = {
            "role": "assistant",
            "content": msg.content or "",
        }

        if msg.tool_calls:
            assistant_msg["tool_calls"] = [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {
                        "name": tc.function.name,
                        "arguments": tc.function.arguments,
                    },
                }
                for tc in msg.tool_calls
            ]

        return {
            "messages": [assistant_msg],
            "iteration": state["iteration"] + 1,
        }

    def tool_node(state: AgentState) -> dict:
        last_msg = state["messages"][-1]
        tool_calls = last_msg.get("tool_calls", [])
        tool_results = []

        for tc in tool_calls:
            fn_name = tc["function"]["name"]
            raw_args = tc["function"]["arguments"] or "{}"
            try:
                fn_args = json.loads(raw_args)
            except json.JSONDecodeError as exc:
                tool_results.append({
                    "role": "tool",
                    "tool_call_id": tc["id"],
                    "content": f"Error parsing tool arguments: {exc}",
                })
                continue

            if fn_name == "save_note":
                fn_args["session_id"] = state.get("session_id", "default")

            fn = TOOL_FUNCTIONS.get(fn_name)
            result = fn(**fn_args) if fn else f"Unknown tool: {fn_name}"

            tool_results.append({
                "role": "tool",
                "tool_call_id": tc["id"],
                "content": str(result),
            })

        return {"messages": tool_results}

    def route(state: AgentState) -> str:
        if state["iteration"] >= MAX_ITERATIONS:
            return END
        last = state["messages"][-1]
        if last.get("tool_calls"):
            return "tools"
        return END

    graph = StateGraph(AgentState)
    graph.add_node("llm", llm_node)
    graph.add_node("tools", tool_node)

    graph.add_edge(START, "llm")
    graph.add_conditional_edges("llm", route, {"tools": "tools", END: END})
    graph.add_edge("tools", "llm")

    checkpointer = MemorySaver()
    app = graph.compile(checkpointer=checkpointer)
    return app, checkpointer


def extract_final_answer(messages: list[dict]) -> str:
    for msg in reversed(messages):
        if msg.get("role") == "assistant" and not msg.get("tool_calls"):
            if msg.get("content"):
                return msg["content"]
    return "No final answer produced."


def extract_tool_calls(messages: list[dict]) -> list[dict]:
    calls = []
    for msg in messages:
        if msg.get("role") == "assistant" and msg.get("tool_calls"):
            for tc in msg["tool_calls"]:
                raw_args = tc["function"]["arguments"] or "{}"
                try:
                    parsed = json.loads(raw_args)
                except json.JSONDecodeError:
                    parsed = {"raw": raw_args}
                calls.append({
                    "tool": tc["function"]["name"],
                    "input": parsed,
                })
    return calls

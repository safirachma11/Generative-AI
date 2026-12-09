import json
import os
import subprocess
import sys
import uuid
from pathlib import Path
import requests
import streamlit as st

if __name__ == "__main__" and not st.runtime.exists():
    raise SystemExit(
        subprocess.call([sys.executable, "-m", "streamlit", "run", str(Path(__file__).resolve()), *sys.argv[1:]])
    )

st.set_page_config(page_title="AI Agent (OpenRouter)", page_icon="🤖", layout="wide")
st.title("🤖 Autonomous AI Agent (OpenRouter)")

BACKEND = os.environ.get("AGENT_BACKEND_URL", "http://localhost:8000")

if "messages" not in st.session_state:
    st.session_state.messages = []
if "session_id" not in st.session_state:
    st.session_state.session_id = str(uuid.uuid4())[:8]

with st.sidebar:
    st.header("Session")
    st.caption(f"Session ID: `{st.session_state.session_id}`")
    if st.button("New session"):
        st.session_state.session_id = str(uuid.uuid4())[:8]
        st.session_state.messages = []
        st.rerun()

    st.divider()
    st.header("Settings")
    model = st.selectbox(
        "OpenRouter Model",
        [
            "openai/gpt-4o-mini",
            "openai/gpt-4o",
            "anthropic/claude-sonnet-4.5",
            "google/gemini-2.5-flash",
            "meta-llama/llama-3.3-70b-instruct",
            "openrouter/free",
        ],
    )

    st.divider()
    st.header("Example Tasks")
    examples = [
        "What is 15% of 47,832? Then write Python code to generate the first 20 Fibonacci numbers and sum them.",
        "Search for information about LangGraph and summarise the key features in bullet points.",
        "Calculate the compound interest on $10,000 at 7% annual rate for 20 years, then save a note with the result.",
        "What is today's date and day of the week? Then calculate how many days until December 31st.",
    ]
    for ex in examples:
        if st.button(ex[:60] + "...", use_container_width=True):
            st.session_state.pending_query = ex

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if "tool_calls" in msg and msg["tool_calls"]:
            with st.expander(f"🔧 {len(msg['tool_calls'])} tool call(s)"):
                for tc in msg["tool_calls"]:
                    st.markdown(f"**{tc['tool']}**")
                    st.json(tc["input"])

query = st.chat_input("Ask the agent anything...")
if not query and hasattr(st.session_state, "pending_query"):
    query = st.session_state.pending_query
    del st.session_state.pending_query

if query:
    st.session_state.messages.append({"role": "user", "content": query})
    with st.chat_message("user"):
        st.markdown(query)

    with st.chat_message("assistant"):
        status = st.empty()
        tools_log = st.container()
        answer_ph = st.empty()
        tool_calls_seen: list[dict] = []
        final_answer = ""

        try:
            with requests.post(
                f"{BACKEND}/agent/query/stream",
                json={
                    "query": query,
                    "session_id": st.session_state.session_id,
                    "model": model,
                },
                stream=True,
                timeout=120,
            ) as resp:
                resp.raise_for_status()
                for line in resp.iter_lines():
                    if not line:
                        continue
                    line = line.decode("utf-8") if isinstance(line, bytes) else line
                    if not line.startswith("data: "):
                        continue

                    data = json.loads(line[6:])
                    event_type = data.get("type")

                    if event_type == "thinking":
                        status.caption(f"💭 Thinking: {data.get('text', '')[:80]}...")
                    elif event_type == "tool_call":
                        tool_name = data.get("tool", "unknown")
                        status.caption(f"🔧 Using tool: `{tool_name}`")
                        tool_calls_seen.append({"tool": tool_name, "input": data.get("input", {})})
                        with tools_log.expander(f"🔧 {tool_name}", expanded=False):
                            st.json(data.get("input", {}))
                    elif event_type == "tool_result":
                        status.caption("✓ Tool completed")
                    elif event_type == "error":
                        final_answer = f"❌ Agent Error: {data.get('message', 'Unknown error')}"
                        status.empty()
                        answer_ph.error(final_answer)
                        break
                    elif event_type == "done":
                        final_answer = data.get("answer", "")
                        status.empty()
                        answer_ph.markdown(final_answer)

        except requests.exceptions.ConnectionError:
            final_answer = "❌ Cannot connect to agent backend. Start it with: `uvicorn backend.main:app --reload` or run `python run.py`"
            answer_ph.error(final_answer)
        except Exception as e:
            final_answer = f"❌ Error: {e}"
            answer_ph.error(final_answer)

        st.session_state.messages.append({
            "role": "assistant",
            "content": final_answer,
            "tool_calls": tool_calls_seen,
        })

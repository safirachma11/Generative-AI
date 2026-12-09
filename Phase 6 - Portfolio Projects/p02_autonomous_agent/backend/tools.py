import json
import math
import os
import subprocess
import sys
import tempfile
from datetime import datetime

TOOL_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "calculator",
            "description": "Evaluate mathematical expressions. Supports Python math syntax including math.sqrt(), math.pi, etc.",
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {"type": "string", "description": "Python math expression to evaluate"}
                },
                "required": ["expression"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "python_repl",
            "description": "Execute Python code and return stdout/stderr. Use for data analysis, string processing, and computations too complex for the calculator.",
            "parameters": {
                "type": "object",
                "properties": {
                    "code": {"type": "string", "description": "Python code to execute"}
                },
                "required": ["code"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "web_search",
            "description": "Search the web for current information. Returns top 3 results with titles and snippets.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Search query"}
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_datetime",
            "description": "Get the current date and time.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "save_note",
            "description": "Save a note or result to the session memory for later reference.",
            "parameters": {
                "type": "object",
                "properties": {
                    "title": {"type": "string", "description": "Short title for the note"},
                    "content": {"type": "string", "description": "Note content"},
                },
                "required": ["title", "content"],
            },
        },
    },
]


def calculator(expression: str) -> str:
    try:
        safe_env = {k: v for k, v in math.__dict__.items() if not k.startswith("_")}
        safe_env.update({"abs": abs, "round": round, "pow": pow, "math": math})
        result = eval(expression, {"__builtins__": {}}, safe_env)
        return str(round(float(result), 8))
    except Exception as e:
        return f"Error: {e}"


def python_repl(code: str) -> str:
    with tempfile.NamedTemporaryFile(mode="w", suffix=".py", delete=False, encoding="utf-8") as f:
        f.write(code)
        fname = f.name
    try:
        result = subprocess.run(
            [sys.executable, fname],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=15,
        )
        output = (result.stdout + result.stderr).strip()
        return output[:3000] if output else "(no output)"
    except subprocess.TimeoutExpired:
        return "Error: execution timed out (15 second limit)"
    except Exception as e:
        return f"Error: {e}"
    finally:
        os.unlink(fname)


def web_search(query: str) -> str:
    mock_results = [
        {
            "title": f"Understanding {query} - Comprehensive Guide",
            "url": f"https://example.com/{query.replace(' ', '-').lower()}",
            "snippet": f"{query} involves several key concepts. Modern approaches use neural networks and attention mechanisms to process information effectively.",
        },
        {
            "title": f"{query} - Latest Research",
            "url": f"https://research.example.com/{query.replace(' ', '-').lower()}",
            "snippet": f"Recent advances in {query} have shown significant improvements in accuracy and efficiency across multiple benchmarks.",
        },
        {
            "title": f"Practical {query} Implementation Guide",
            "url": f"https://docs.example.com/{query.replace(' ', '-').lower()}",
            "snippet": f"This guide covers the practical aspects of implementing {query}, including setup, configuration, and best practices.",
        },
    ]
    return json.dumps(mock_results, indent=2)


def get_datetime() -> str:
    return datetime.now().strftime("%A, %B %d %Y at %H:%M:%S")


_session_notes: dict[str, list[dict]] = {}


def save_note(title: str, content: str, session_id: str = "default") -> str:
    if session_id not in _session_notes:
        _session_notes[session_id] = []
    _session_notes[session_id].append({"title": title, "content": content})
    return f"Note '{title}' saved successfully."


def get_notes(session_id: str = "default") -> list[dict]:
    return _session_notes.get(session_id, [])


TOOL_FUNCTIONS = {
    "calculator": calculator,
    "python_repl": python_repl,
    "web_search": web_search,
    "get_datetime": get_datetime,
    "save_note": save_note,
}

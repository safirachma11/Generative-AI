"""Launcher untuk menjalankan P01 AI Research Assistant (Streamlit)."""
import subprocess
import sys
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent


def main() -> int:
    cmd = [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        str(PROJECT_DIR / "app.py"),
        "--server.port",
        "8501",
    ]
    print("Menjalankan P01 AI Research Assistant di http://localhost:8501 ...")
    return subprocess.call(cmd, cwd=str(PROJECT_DIR))


if __name__ == "__main__":
    raise SystemExit(main())

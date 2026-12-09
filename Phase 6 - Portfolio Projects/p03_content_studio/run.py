"""Launcher untuk menjalankan Backend (FastAPI + CrewAI) & Frontend (Streamlit) P03 Content Studio."""
import os
import socket
import subprocess
import sys
import time
from pathlib import Path
import requests

PROJECT_DIR = Path(__file__).resolve().parent


def pick_port(preferred: int) -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        if s.connect_ex(("127.0.0.1", preferred)) != 0:
            return preferred
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def wait_for_health(url: str, proc: subprocess.Popen, timeout: int = 45) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        if proc.poll() is not None:
            return False
        try:
            r = requests.get(f"{url}/health", timeout=2)
            if r.status_code == 200:
                return True
        except Exception:
            pass
        time.sleep(0.5)
    return False


def main() -> int:
    backend_port = pick_port(int(os.environ.get("PORT", "8002")))
    frontend_port = pick_port(int(os.environ.get("STREAMLIT_PORT", "8503")))
    backend_url = f"http://127.0.0.1:{backend_port}"

    env = os.environ.copy()
    env["PORT"] = str(backend_port)
    env["CONTENT_BACKEND_URL"] = backend_url

    print(f"Menjalankan Backend P03 (CrewAI) di {backend_url} (butuh ~10 detik inisialisasi)...")
    backend_proc = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "backend.main:app", "--host", "127.0.0.1", "--port", str(backend_port)],
        cwd=str(PROJECT_DIR),
        env=env,
    )

    try:
        if not wait_for_health(backend_url, backend_proc, timeout=45):
            print("Backend gagal menyala atau merespons /health.")
            return 1

        print(f"Backend siap! Menjalankan Frontend P03 di http://localhost:{frontend_port} ...")
        return subprocess.call(
            [
                sys.executable,
                "-m",
                "streamlit",
                "run",
                str(PROJECT_DIR / "frontend" / "app.py"),
                "--server.port",
                str(frontend_port),
            ],
            cwd=str(PROJECT_DIR),
            env=env,
        )
    except KeyboardInterrupt:
        return 0
    finally:
        if backend_proc.poll() is None:
            backend_proc.terminate()
            try:
                backend_proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                backend_proc.kill()


if __name__ == "__main__":
    raise SystemExit(main())

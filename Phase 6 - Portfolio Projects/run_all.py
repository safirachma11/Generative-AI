"""Launcher terpadu untuk menjalankan semua proyek Phase 6 (P01, P02, dan P03) sekaligus."""
import subprocess
import sys
import time
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

SCRIPTS = [
    ("P01 Research Assistant (UI: http://localhost:8501)", BASE_DIR / "p01_research_assistant" / "run.py"),
    ("P02 Autonomous Agent   (UI: http://localhost:8502 | API: http://127.0.0.1:8001)", BASE_DIR / "p02_autonomous_agent" / "run.py"),
    ("P03 Content Studio     (UI: http://localhost:8503 | API: http://127.0.0.1:8002)", BASE_DIR / "p03_content_studio" / "run.py"),
]


def main() -> int:
    procs: list[subprocess.Popen] = []
    print("=" * 70)
    print("Menjalankan Phase 6 Portfolio Projects (P01 - P03)...")
    print("=" * 70)

    try:
        for label, script in SCRIPTS:
            print(f"-> Memulai {label}")
            p = subprocess.Popen([sys.executable, str(script)], cwd=str(script.parent))
            procs.append(p)
            time.sleep(1)

        print("\nSemua layanan sedang berjalan. Tekan Ctrl+C untuk menghentikan semua.")
        while True:
            if all(p.poll() is not None for p in procs):
                break
            time.sleep(1)
    except KeyboardInterrupt:
        print("\nMenghentikan semua layanan Phase 6...")
    finally:
        for p in procs:
            if p.poll() is None:
                p.terminate()
        for p in procs:
            try:
                p.wait(timeout=5)
            except subprocess.TimeoutExpired:
                p.kill()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

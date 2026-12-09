# Phase 6 - Portfolio Projects (OpenRouter Edition)

Seluruh 3 proyek pada Phase 6 telah dikonfigurasi agar terhubung langsung ke **OpenRouter** (`https://openrouter.ai/api/v1`) menggunakan `OPENROUTER_API_KEY` (otomatis membaca `.env` di root workspace maupun di folder proyek):

1. **`P01 Research Assistant/`** — AI Research Assistant (Embeddings `openai/text-embedding-3-small` + Chat Streaming via OpenRouter)
2. **`P02 Autonomous Agent/`** — Autonomous AI Agent (LangGraph ReAct + Tool Calling via OpenRouter)
3. **`P03 Content Studio/`** — Multi-Agent Content Studio (CrewAI 4 Agents via OpenRouter)

## Cara Menjalankan (Paling Praktis - Klik Play / 1 Perintah)

Buka salah satu file `run.py` di VS Code lalu klik tombol **Play (Run Python File)**, atau jalankan lewat terminal:

- **Jalankan P01 saja** (`http://localhost:8501`):
  ```powershell
  .\venv\Scripts\python.exe "Phase 6 - Portfolio Projects\P01 Research Assistant\run.py"
  ```
  *(Bisa juga klik Play langsung di `P01 Research Assistant\app.py`)*

- **Jalankan P02 saja** (Backend + Frontend sekaligus, UI di `http://localhost:8502`):
  ```powershell
  .\venv\Scripts\python.exe "Phase 6 - Portfolio Projects\P02 Autonomous Agent\run.py"
  ```

- **Jalankan P03 saja** (Backend + Frontend sekaligus, UI di `http://localhost:8503`):
  ```powershell
  .\venv\Scripts\python.exe "Phase 6 - Portfolio Projects\P03 Content Studio\run.py"
  ```

- **Jalankan P01, P02, & P03 sekaligus**:
  ```powershell
  .\venv\Scripts\python.exe "Phase 6 - Portfolio Projects\run_all.py"
  ```

## Cara Menjalankan Manual (2 Terminal untuk P02 & P03)
- **P01**: `streamlit run app.py`
- **P02 & P03**:
  - Terminal 1: `uvicorn backend.main:app --reload --port 8000`
  - Terminal 2: `streamlit run frontend/app.py`

import json
import os
import subprocess
import sys
from pathlib import Path
import requests
import streamlit as st

if __name__ == "__main__" and not st.runtime.exists():
    raise SystemExit(
        subprocess.call([sys.executable, "-m", "streamlit", "run", str(Path(__file__).resolve()), *sys.argv[1:]])
    )

st.set_page_config(page_title="Content Studio (OpenRouter)", page_icon="✍️", layout="wide")
st.title("✍️ Multi-Agent Content Studio (OpenRouter)")

BACKEND = os.environ.get("CONTENT_BACKEND_URL", "http://localhost:8000")

if "job_id" not in st.session_state:
    st.session_state.job_id = None
if "articles" not in st.session_state:
    st.session_state.articles = []
if "latest_article" not in st.session_state:
    st.session_state.latest_article = None

with st.sidebar:
    try:
        health_resp = requests.get(f"{BACKEND}/health", timeout=2)
        if health_resp.status_code == 200:
            st.success(f"Backend connected ({BACKEND})")
        else:
            st.warning(f"Backend status: {health_resp.status_code}")
    except Exception:
        st.error(f"Backend offline ({BACKEND}). Jalankan via `run.py`.")

    st.header("Content Brief")
    with st.form("content_brief_form"):
        topic = st.text_input("Topic", placeholder="e.g. Building RAG Systems in Production")
        keyword = st.text_input("Primary Keyword", placeholder="e.g. RAG pipeline")
        audience = st.selectbox("Target Audience", [
            "software developers", "data scientists", "product managers",
            "business executives", "technical beginners",
        ])
        tone = st.selectbox("Tone", ["professional", "conversational", "technical", "educational"])
        words = st.slider("Target Word Count", 400, 2000, 800, step=100)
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
        generate = st.form_submit_button(
            "🚀 Generate Article",
            use_container_width=True,
            type="primary",
        )

    if st.session_state.articles:
        st.divider()
        st.header("Past Articles")
        for i, art in enumerate(reversed(st.session_state.articles)):
            if st.button(f"📄 {art['topic'][:35]}", key=f"hist_{i}", use_container_width=True):
                st.session_state.latest_article = art

col_progress, col_article = st.columns([1, 2])

with col_progress:
    st.subheader("Pipeline Progress")
    pipeline_steps = {
        "Researcher": "🔍",
        "Writer": "✍️",
        "Editor": "📝",
        "SEO": "🎯",
    }
    step_placeholders = {name: st.empty() for name in pipeline_steps}
    for name, icon in pipeline_steps.items():
        step_placeholders[name].markdown(f"{icon} **{name}** - waiting...")
    status_placeholder = st.empty()
    log_placeholder = st.empty()

with col_article:
    st.subheader("Generated Article")
    article_placeholder = st.empty()
    download_placeholder = st.empty()
    if st.session_state.latest_article:
        art = st.session_state.latest_article
        article_placeholder.markdown(art["content"])
        download_placeholder.download_button(
            "⬇️ Download Article (.md)",
            data=art["content"],
            file_name=f"{art['topic'].strip().replace(' ', '_').lower()}.md",
            mime="text/markdown",
        )
    else:
        article_placeholder.info("Isi Topic & Primary Keyword di sidebar, lalu klik **Generate Article**.")

if generate:
    clean_topic = topic.strip()
    clean_keyword = keyword.strip()
    if len(clean_topic) < 3 or len(clean_keyword) < 2:
        st.sidebar.warning("Isi **Topic** (minimal 3 karakter) dan **Primary Keyword** (minimal 2 karakter) terlebih dahulu.")
    else:
        st.session_state.job_id = None
        try:
            resp = requests.post(
                f"{BACKEND}/jobs",
                json={
                    "topic": clean_topic,
                    "audience": audience,
                    "tone": tone,
                    "target_words": words,
                    "primary_keyword": clean_keyword,
                    "model": model,
                },
                timeout=10,
            )
            resp.raise_for_status()
            job_id = resp.json()["job_id"]
            st.session_state.job_id = job_id

            logs: list[str] = []
            status_placeholder.info(f"⏳ Memulai pipeline dengan model `{model}`...")

            with requests.get(
                f"{BACKEND}/jobs/{job_id}/stream", stream=True, timeout=120
            ) as stream:
                stream.raise_for_status()
                for line in stream.iter_lines():
                    if not line:
                        continue
                    line = line.decode("utf-8") if isinstance(line, bytes) else line
                    if not line.startswith("data: "):
                        continue

                    data = json.loads(line[6:])
                    etype = data.get("type")

                    if etype == "progress":
                        msg = data.get("message", "")
                        logs.append(msg)
                        log_placeholder.markdown("\n\n".join(f"• {l}" for l in logs[-8:]))

                        for name in pipeline_steps:
                            if name.lower() in msg.lower():
                                if "completed" in msg.lower():
                                    step_placeholders[name].markdown(f"✅ **{name}** - complete")
                                else:
                                    step_placeholders[name].markdown(f"🔄 **{name}** - running...")

                    elif etype == "heartbeat":
                        elapsed = data.get("elapsed_s", 0)
                        status_placeholder.info(f"⏳ Multi-agent sedang bekerja... ({elapsed} detik)")

                    elif etype == "done":
                        for name in pipeline_steps:
                            step_placeholders[name].markdown(f"✅ **{name}** - complete")
                        status_placeholder.success("✅ Artikel selesai dibuat!")

                        result = data.get("result", "")
                        art_obj = {
                            "topic": clean_topic,
                            "keyword": clean_keyword,
                            "content": result,
                        }
                        st.session_state.latest_article = art_obj
                        st.session_state.articles.append(art_obj)

                        article_placeholder.markdown(result)
                        download_placeholder.download_button(
                            "⬇️ Download Article (.md)",
                            data=result,
                            file_name=f"{clean_topic.replace(' ', '_').lower()}.md",
                            mime="text/markdown",
                        )
                        break

                    elif etype == "error":
                        status_placeholder.error(f"Pipeline failed: {data.get('message')}")
                        break

        except requests.exceptions.ConnectionError:
            st.error("❌ Cannot connect to backend. Start it with: `uvicorn backend.main:app --reload` or run `python run.py`")
        except Exception as e:
            st.error(f"❌ Unexpected error: {e}")

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import os
import subprocess
import sys
from pathlib import Path
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

# Ensure Streamlit Cloud secrets are available to os.environ (for edgartools & Gemini)
for key in ("GEMINI_API_KEY", "EDGAR_IDENTITY"):
    if key in st.secrets and not os.environ.get(key):
        os.environ[key] = st.secrets[key]


@st.cache_resource(show_spinner="Initializing DuckDB & 10-K vector index (first boot takes ~2 min)...")
def ensure_data_ready() -> bool:
    data_dir = ROOT / "data"
    data_dir.mkdir(exist_ok=True)

    has_duckdb = any(data_dir.glob("*.duckdb"))
    has_chroma = (data_dir / "chroma_db").exists() and any((data_dir / "chroma_db").iterdir())

    if not has_duckdb:
        subprocess.run([sys.executable, "-m", "ingestion.fetch_financials"], cwd=ROOT, check=True)

    if not has_chroma:
        if not (data_dir / "processed" / "chunks.json").exists():
            subprocess.run([sys.executable, "-m", "ingestion.parse_documents"], cwd=ROOT, check=True)
        subprocess.run([sys.executable, "-m", "ingestion.index_vectors"], cwd=ROOT, check=True)

    return True


ensure_data_ready()
import plotly.io as pio
import streamlit as st
from agent.graph import app

st.set_page_config(page_title="Financial Analyst Agent", layout="wide")
st.title("Financial & Earnings Analyst Agent")
st.caption("Hybrid SQL (DuckDB) + SEC 10-K RAG (ChromaDB/BM25/FlashRank) + Plotly")

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("chart_json"):
            fig = pio.from_json(msg["chart_json"])
            st.plotly_chart(fig, width="stretch")
        if msg.get("audit"):
            with st.expander("Audit Trail", expanded=False):
                st.subheader("Critic Verdict")
                st.json(msg["audit"].get("critic_verdict"))
                st.subheader("SQL Results")
                st.json(msg["audit"].get("sql_results"))
                st.subheader("RAG Chunks")
                st.json(msg["audit"].get("rag_chunks"))

if prompt := st.chat_input("Ask about NVDA, AAPL, MSFT, GOOGL, or AMD..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Running SQL, 10-K RAG, and Critic verification..."):
            res = app.invoke({"user_query": prompt, "retry_count": 0})

        answer = res.get("draft_answer") or "No answer generated."
        chart_json = res.get("chart_json")
        audit = {
            "critic_verdict": res.get("critic_verdict"),
            "sql_results": res.get("sql_results"),
            "rag_chunks": res.get("rag_chunks"),
        }

        st.markdown(answer)
        if chart_json:
            fig = pio.from_json(chart_json)
            st.plotly_chart(fig, width="stretch")

        with st.expander("Audit Trail", expanded=False):
            st.subheader("Critic Verdict")
            st.json(audit["critic_verdict"])
            st.subheader("SQL Results")
            st.json(audit["sql_results"])
            st.subheader("RAG Chunks")
            st.json(audit["rag_chunks"])

        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": answer,
                "chart_json": chart_json,
                "audit": audit,
            }
        )
import os
import subprocess
import sys
from pathlib import Path
import plotly.io as pio
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

st.set_page_config(
    page_title="AI Financial Analyst | SEC 10-K & 10-Q Agent",
    page_icon="📊",
    layout="wide",
)

# Ensure Streamlit Cloud secrets are available to os.environ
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

from agent.graph import app  # noqa: E402

# --- Session State ---
if "messages" not in st.session_state:
    st.session_state.messages = []
if "pending_prompt" not in st.session_state:
    st.session_state.pending_prompt = None

# --- Sidebar ---
with st.sidebar:
    st.header("📊 Fin-Analyst Agent")
    st.caption("Multi-agent SEC filing & quarterly financials analyst.")

    st.subheader("Covered Companies")
    st.markdown("`NVDA` `AAPL` `MSFT` `GOOGL` `AMD`")

    st.subheader("Try an Example Query")
    examples = [
        "Compare NVDA and AMD gross margin over the last 4 quarters and explain the key drivers from their filings.",
        "Compare quarterly revenue growth of AAPL and MSFT over the last 4 quarters.",
        "What are the main AI and export-control risks mentioned in NVDA and AMD's latest 10-K filings?",
        "Compare R&D spending as a percentage of revenue for GOOGL, MSFT, and NVDA.",
    ]
    for ex in examples:
        if st.button(ex, use_container_width=True):
            st.session_state.pending_prompt = ex

    st.divider()
    st.markdown(
        "**How it works:**\n"
        "1. **DuckDB SQL** queries official 10-Q numbers.\n"
        "2. **Hybrid RAG** searches 10-K filings.\n"
        "3. **Plotly Sandbox** builds interactive charts.\n"
        "4. **Critic Agent** verifies every claim."
    )
    if st.button("🗑️ Clear Chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

# --- Main Header ---
st.title("Financial & Earnings Analyst")
st.caption("Ask quantitative, qualitative, or comparison questions backed by SEC 10-Q & 10-K filings.")

# --- Welcome Screen (shown only when chat is empty) ---
if not st.session_state.messages:
    c1, c2, c3 = st.columns(3)
    with c1:
        st.info("**📈 Quarterly Metrics & Charts**\n\nCompare revenue, gross margin, net income, R&D, and cash flow with interactive Plotly charts.")
    with c2:
        st.info("**📄 SEC 10-K Insights**\n\nPull exact business drivers, risks, and management commentary cited directly from official 10-K filings.")
    with c3:
        st.info("**✅ Verified Audit Trail**\n\nEvery response is fact-checked by a Critic agent and includes the exact SQL query and filing chunks used.")

# --- Render Chat History ---
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("chart_json"):
            st.plotly_chart(pio.from_json(msg["chart_json"]), use_container_width=True)
        if msg.get("audit"):
            with st.expander("🔍 Audit Trail (SQL, 10-K Citations & Critic Verdict)"):
                st.json(msg["audit"])

# --- Handle Input (typed or clicked from sidebar) ---
user_input = st.chat_input("Ask about NVDA, AAPL, MSFT, GOOGL, or AMD...")
prompt = st.session_state.pending_prompt or user_input
st.session_state.pending_prompt = None
if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        try:
            with st.spinner("Running SQL, searching 10-K filings, generating chart & verifying..."):
                res = app.invoke({"user_query": prompt, "retry_count": 0})
        except Exception as e:
            st.error(f"Something went wrong while processing your query: {e}")
            st.stop()

        answer = res.get("draft_answer", "No response generated.")
        chart_json = res.get("chart_json")
        audit = {
            "critic_verdict": res.get("critic_verdict"),
            "sql_results": res.get("sql_results"),
            "rag_chunks_count": len(res.get("rag_chunks") or []),
        }
        verdict = res.get("critic_verdict") or {}
        if verdict.get("is_verified") is False:
            st.warning(
                f"⚠️ **Unverified Response:** The Critic agent could not fully verify all claims after retries. "
                f"Feedback: {verdict.get('feedback', 'Check Audit Trail for details.')}"
            )
        st.markdown(answer)
        if chart_json:
            st.plotly_chart(pio.from_json(chart_json), use_container_width=True)
        with st.expander("🔍 Audit Trail (SQL, 10-K Citations & Critic Verdict)"):
            st.json(audit)

    st.session_state.messages.append(
        {"role": "assistant", "content": answer, "chart_json": chart_json, "audit": audit}
    )
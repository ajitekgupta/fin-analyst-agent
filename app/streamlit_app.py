import os
import subprocess
import sys
from pathlib import Path

import pandas as pd
import plotly.io as pio
import streamlit as st
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

st.set_page_config(
    page_title="AI Financial Analyst | SEC 10-K & 10-Q Agent",
    page_icon="📊",
    layout="wide",
)

load_dotenv()

# Ensure Streamlit Cloud secrets are available to os.environ (without crashing locally)
try:
    for key in (
        "GEMINI_API_KEY",
        "EDGAR_IDENTITY",
        "LANGFUSE_PUBLIC_KEY",
        "LANGFUSE_SECRET_KEY",
        "LANGFUSE_HOST",
        "LANGFUSE_BASE_URL",
    ):
        if key in st.secrets and not os.environ.get(key):
            os.environ[key] = st.secrets[key]
except Exception:
    pass

LANGFUSE_ENABLED = bool(
    os.environ.get("LANGFUSE_PUBLIC_KEY") and os.environ.get("LANGFUSE_SECRET_KEY")
)
if LANGFUSE_ENABLED:
    from langfuse import get_client
    from langfuse.langchain import CallbackHandler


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


def render_exports(answer: str, audit: dict | None, key_prefix: str):
    c1, c2 = st.columns(2)
    with c1:
        st.download_button(
            "⬇️ Download Brief (.md)",
            data=answer,
            file_name="financial_analysis.md",
            mime="text/markdown",
            key=f"{key_prefix}_md",
            use_container_width=True,
        )
    rows = ((audit or {}).get("sql_results") or {}).get("result", {}).get("rows") or []
    if rows:
        csv_bytes = pd.DataFrame(rows).to_csv(index=False).encode("utf-8")
        with c2:
            st.download_button(
                "⬇️ Download SQL Data (.csv)",
                data=csv_bytes,
                file_name="financial_data.csv",
                mime="text/csv",
                key=f"{key_prefix}_csv",
                use_container_width=True,
            )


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

NODE_LABELS = {
    "planner": "🧭 Planner routing query...",
    "sql": "🗄️ Executing DuckDB SQL...",
    "rag": "📄 Searching SEC 10-K filings (Hybrid RAG)...",
    "python": "📊 Running sandboxed Plotly analytics...",
    "synthesizer": "✍️ Synthesizing analyst brief...",
    "critic": "✅ Critic verifying claims against evidence...",
}

if prompt:
    # Capture recent history before appending current prompt
    recent_history = [
        {"role": m["role"], "content": m["content"]}
        for m in st.session_state.messages[-4:]
    ]

    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        res = {}
        run_config = {"run_name": "fin-analyst-streamlit"}
        if LANGFUSE_ENABLED:
            run_config["callbacks"] = [CallbackHandler()]

        try:
            with st.status("Running multi-agent analysis...", expanded=True) as status:
                for step in app.stream(
                    {"user_query": prompt, "chat_history": recent_history, "retry_count": 0},
                    config=run_config,
                ):
                    for node_name, node_output in step.items():
                        st.write(NODE_LABELS.get(node_name, f"Running {node_name}..."))
                        if isinstance(node_output, dict):
                            res.update(node_output)
                status.update(label="Analysis complete!", state="complete", expanded=False)
        except Exception as e:
            st.error(f"Something went wrong while processing your query: {e}")
            st.stop()
        finally:
            if LANGFUSE_ENABLED:
                get_client().flush()

        answer = res.get("draft_answer", "No response generated.")
        chart_json = res.get("chart_json")
        audit = {
            "critic_verdict": res.get("critic_verdict"),
            "market_data": res.get("market_data"),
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

        render_exports(answer, audit, key_prefix=f"msg_{len(st.session_state.messages)}")

        with st.expander("🔍 Audit Trail (SQL, 10-K Citations & Critic Verdict)"):
            st.json(audit)

    st.session_state.messages.append(
        {"role": "assistant", "content": answer, "chart_json": chart_json, "audit": audit}
    )
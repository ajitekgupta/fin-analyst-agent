import json
from mcp_server.market_tools import get_live_market_data
from agent.sandbox import run_sandboxed_python
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from agent.schemas import CriticVerdict, QueryPlan
from agent.state import AnalystState
from mcp_server.rag_tools import search_filings
from mcp_server.sql_tools import get_database_schema, run_readonly_sql

load_dotenv()

fast_llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite")
strong_llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite")


def planner_node(state: AnalystState) -> dict:
    planner = fast_llm.with_structured_output(QueryPlan)

    history = state.get("chat_history") or []
    history_text = "\n".join(
        f"{m['role'].upper()}: {m['content'][:300]}" for m in history[-4:]
    )

    prompt = (
        "You are a financial research planner. Break the user's question into "
        "tickers, fiscal years, and whether SQL (numbers) and/or RAG (10-K commentary) are needed. "
        "Use the recent conversation to resolve follow-up references like 'them', 'it', or 'add MSFT'.\n\n"
        f"Recent Conversation:\n{history_text or 'None'}\n\n"
        f"User Question: {state['user_query']}"
    )

    plan = planner.invoke(prompt)
    return {"plan": plan.model_dump()}

def sql_node(state: AnalystState) -> dict:
    plan = state.get("plan") or {}
    if not plan.get("needs_sql"):
        return {"sql_results": None}

    schema = get_database_schema()
    sql_prompt = (
        "You are a DuckDB SQL expert. Write a single valid, read-only SELECT query "
        "to answer the subquestion using ONLY the schema below. Return ONLY raw SQL with no markdown.\n"
        "IMPORTANT: Compute gross margin as "
        "ROUND(gross_profit * 100.0 / NULLIF(revenue, 0), 2) AS gross_margin.\n\n"
        f"Schema:\n{schema}\n\n"
        f"Tickers: {plan.get('tickers')}\n"
        f"Fiscal Years: {plan.get('fiscal_years')}\n"
        f"Subquestion: {plan.get('sql_subquestion') or state['user_query']}"
    )
    query = fast_llm.invoke(sql_prompt).text.strip()
    query = query.removeprefix("```sql").removeprefix("```").removesuffix("```").strip()

    result = run_readonly_sql(query)

    # Self-correct once if DuckDB returns a syntax or binder error
    if not result.get("success") and result.get("error"):
        fix_prompt = (
            f"The following DuckDB SQL query failed:\n{query}\n\n"
            f"Error: {result['error']}\n\n"
            f"Schema:\n{schema}\n\n"
            "Return ONLY the corrected read-only SELECT query with no markdown fences."
        )
        query = fast_llm.invoke(fix_prompt).text.strip()
        query = query.removeprefix("```sql").removeprefix("```").removesuffix("```").strip()
        result = run_readonly_sql(query)

    return {"sql_results": {"query": query, "result": result}}


def rag_node(state: AnalystState) -> dict:
    plan = state.get("plan") or {}
    if not plan.get("needs_rag"):
        return {"rag_chunks": []}

    tickers = plan.get("tickers") or []
    subq = plan.get("rag_subquestion") or state["user_query"]
    fiscal_years = plan.get("fiscal_years") or []
    target_year = fiscal_years[0] if len(fiscal_years) == 1 else None
    all_chunks = []

    for ticker in tickers:
        res = search_filings(query=subq, ticker=ticker, fiscal_year=target_year, top_k=3)
        if res.get("success"):
            all_chunks.extend(res.get("chunks", []))

    return {"rag_chunks": all_chunks}

def python_node(state: AnalystState) -> dict:
    sql_results = state.get("sql_results")
    if not sql_results:
        return {"python_output": None, "chart_json": None}

    raw_res = sql_results.get("result")
    rows = raw_res.get("rows", []) if isinstance(raw_res, dict) else []
    if not rows:
        return {"python_output": json.dumps(raw_res, indent=2), "chart_json": None}

    code_prompt = (
        "You are a Python financial analyst. A pandas DataFrame named `df` is ALREADY loaded "
        "with the SQL rows below. `pd`, `np`, `px` (plotly.express), and `go` (plotly.graph_objects) "
        "are ALREADY imported.\n"
        "Write short Python code that:\n"
        "1. Computes any helpful summary stats and assigns a concise dict or string to `result`.\n"
        "2. Drops rows where the target metric is NaN/None before plotting.\n"
        "3. ONLY assigns a Plotly figure to `fig` if there is at least 1 valid non-null numeric value to plot; "
        "otherwise set `fig = None`.\n"
        "4. ALWAYS make the chart presentation-ready:\n"
        "   - Use `color='ticker'` (if `ticker` is in `df.columns`) and `barmode='group'` for bar charts.\n"
        "   - ALWAYS call `fig.update_layout(title='...', xaxis_title='...', yaxis_title='...', legend_title='Company', showlegend=True, hovermode='x unified')`.\n"
        "   - If plotting percentages already in 0-100 scale, use `fig.update_yaxes(ticksuffix='%')` (never `tickformat='%'`).\n"
        "   - If plotting dollar amounts in billions, divide by 1e9 and label the y-axis '(USD Billions)'.\n"
        "Return ONLY raw Python code with no markdown fences and no forbidden imports.\n\n"
        f"User Question: {state['user_query']}\n"
        f"Columns: {list(rows[0].keys())}\n"
        f"Sample Rows (first 5): {json.dumps(rows[:5])}"
    )
    code = fast_llm.invoke(code_prompt).text.strip()
    code = code.removeprefix("```python").removeprefix("```").removesuffix("```").strip()

    sandbox_res = run_sandboxed_python(code=code, rows=rows)
    if sandbox_res.get("success"):
        output = sandbox_res.get("result")
        return {
            "python_output": json.dumps(output, indent=2, default=str) if output is not None else json.dumps(rows, indent=2),
            "chart_json": sandbox_res.get("chart_json"),
        }

    return {
        "python_output": f"Sandbox fallback (error: {sandbox_res.get('error')})\n" + json.dumps(rows, indent=2),
        "chart_json": None,
    }
def synthesizer_node(state: AnalystState) -> dict:
    feedback = (state.get("critic_verdict") or {}).get("feedback", "")
    retry_note = f"\n\nPrevious Critic Feedback (FIX THIS): {feedback}" if feedback and feedback != "Approved" else ""
    tickers = (state.get("plan") or {}).get("tickers") or []
    market_data = []
    for t in tickers:
        m = get_live_market_data(t)
        if m.get("success"):
            market_data.append(m)

    prompt = (
        "You are an institutional financial analyst. Answer the user's question using ONLY "
        "the provided SQL results, Python output, 10-K RAG chunks, and Live Market Data. "
        "Cite every qualitative claim with [TICKER FYXXXX Section] and never invent numbers.\n"
        "If Live Market Data is non-empty, ALWAYS include a brief **Live Valuation Snapshot** "
        "section at the end listing each ticker's Current Price, Market Cap, and Trailing P/E.\n\n"
        f"User Question: {state['user_query']}\n\n"
        f"SQL Results: {state.get('sql_results')}\n\n"
        f"Python Output: {state.get('python_output')}\n\n"
        f"RAG Chunks: {state.get('rag_chunks')}\n\n"
        f"Live Market Data:\n{market_data}\n\n"
        f"{retry_note}"
    )
    draft = strong_llm.invoke(prompt).text.strip()
    return {"draft_answer": draft, "market_data": market_data}


def critic_node(state: AnalystState) -> dict:
    critic = strong_llm.with_structured_output(CriticVerdict)
    prompt = (
        "You are a strict financial fact-checker. Verify the draft answer against ONLY the provided "
        "SQL results, Python output, RAG chunks, and Live Market Data. Reject if any number is invented or lacks evidence.\n\n"
        f"SQL Results: {state.get('sql_results')}\n"
        f"Python Output: {state.get('python_output')}\n"
        f"RAG Chunks: {state.get('rag_chunks')}\n"
        f"Live Market Data: {state.get('market_data')}\n\n"
        f"Draft Answer:\n{state.get('draft_answer')}"
    )
    verdict = critic.invoke(prompt)
    return {
        "critic_verdict": verdict.model_dump(),
        "retry_count": state.get("retry_count", 0) + (0 if verdict.is_verified else 1),
    }


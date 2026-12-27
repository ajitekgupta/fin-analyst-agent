import time
from agent.graph import app

BENCHMARK_QUERIES = [
    {
        "id": "sql_margin_compare",
        "type": "hybrid",
        "query": "Compare NVDA and AMD gross margin over the last 4 quarters and explain the key drivers.",
        "expect_sql": True,
        "expect_rag": True,
    },
    {
        "id": "sql_revenue_growth",
        "type": "sql",
        "query": "Compare quarterly revenue of AAPL and MSFT over the last 4 quarters.",
        "expect_sql": True,
        "expect_rag": False,
    },
    {
        "id": "rag_risk_factors",
        "type": "rag",
        "query": "What are the main AI and export-control risks mentioned in NVDA and AMD's latest 10-K filings?",
        "expect_sql": False,
        "expect_rag": True,
    },
    {
        "id": "sql_rd_ratio",
        "type": "sql",
        "query": "Compare R&D spending as a percentage of revenue for GOOGL, MSFT, and NVDA.",
        "expect_sql": True,
        "expect_rag": False,
    },
    {
        "id": "rag_aapl_services",
        "type": "rag",
        "query": "What does AAPL's 10-K say about Services revenue growth and macroeconomic risks?",
        "expect_sql": False,
        "expect_rag": True,
    },
    {
        "id": "sql_net_income",
        "type": "sql",
        "query": "Which company had the highest quarterly net income among NVDA, AAPL, and MSFT recently?",
        "expect_sql": True,
        "expect_rag": False,
    },
]


def run_eval():
    total = len(BENCHMARK_QUERIES)
    sql_ok, rag_ok, critic_pass, charts, latencies = 0, 0, 0, 0, []
    sql_expected = sum(1 for q in BENCHMARK_QUERIES if q["expect_sql"])
    rag_expected = sum(1 for q in BENCHMARK_QUERIES if q["expect_rag"])

    print(f"Running {total} benchmark queries...\n")
    for item in BENCHMARK_QUERIES:
        t0 = time.time()
        res = app.invoke({"user_query": item["query"], "chat_history": [], "retry_count": 0})
        elapsed = time.time() - t0
        latencies.append(elapsed)

        sql_res = (res.get("sql_results") or {}).get("result") or {}
        rag_chunks = res.get("rag_chunks") or []
        verdict = res.get("critic_verdict") or {}

        has_sql = bool(sql_res.get("success") and sql_res.get("rows"))
        has_rag = len(rag_chunks) > 0
        is_verified = bool(verdict.get("is_verified"))
        has_chart = bool(res.get("chart_json"))

        if item["expect_sql"] and has_sql:
            sql_ok += 1
        if item["expect_rag"] and has_rag:
            rag_ok += 1
        if is_verified:
            critic_pass += 1
        if has_chart:
            charts += 1

        print(
            f"[{item['id']}] {elapsed:.1f}s | SQL={has_sql} | RAG={len(rag_chunks)} | "
            f"Chart={has_chart} | Verified={is_verified}"
        )

    print("\n--- Eval Summary ---")
    print(f"SQL Success Rate:    {sql_ok}/{sql_expected} ({sql_ok / sql_expected * 100:.0f}%)")
    print(f"RAG Retrieval Rate:  {rag_ok}/{rag_expected} ({rag_ok / rag_expected * 100:.0f}%)")
    print(f"Critic Pass Rate:    {critic_pass}/{total} ({critic_pass / total * 100:.0f}%)")
    print(f"Charts Generated:    {charts}/{total}")
    print(f"Avg Latency:         {sum(latencies) / total:.2f}s")


if __name__ == "__main__":
    run_eval()
    
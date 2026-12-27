from typing import Any, TypedDict


class AnalystState(TypedDict, total=False):
    user_query: str
    chat_history: list[dict[str, str]]  # <-- Add this line
    plan: dict | None
    sql_results: dict | None
    rag_chunks: list[dict]
    python_result: dict | None
    chart_json: str | None
    draft_answer: str | None
    critic_verdict: dict | None
    retry_count: int
    market_data: list[dict] | None
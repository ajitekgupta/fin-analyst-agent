from typing import Any, TypedDict


class AnalystState(TypedDict):
    user_query: str
    plan: dict[str, Any] | None
    sql_results: dict[str, Any] | None
    rag_chunks: list[dict[str, Any]]
    python_output: str | None
    chart_json: str | None
    draft_answer: str | None
    critic_verdict: dict[str, Any] | None
    retry_count: int
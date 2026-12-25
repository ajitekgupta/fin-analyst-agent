from pydantic import BaseModel, Field


class QueryPlan(BaseModel):
    tickers: list[str] = Field(description="List of stock tickers mentioned, e.g. ['NVDA', 'AMD']")
    fiscal_years: list[int] = Field(default_factory=list, description="Fiscal years requested, e.g. [2025, 2026]")
    needs_sql: bool = Field(description="True if numerical financial data is required")
    needs_rag: bool = Field(description="True if qualitative 10-K commentary or risks are required")
    sql_subquestion: str | None = Field(default=None, description="Exact numerical question for the SQL node")
    rag_subquestion: str | None = Field(default=None, description="Exact qualitative question for the RAG node")


class CriticVerdict(BaseModel):
    is_verified: bool = Field(description="True only if every number matches SQL/Python output and every claim has a citation")
    missing_or_unverified: list[str] = Field(default_factory=list, description="List of any unverified claims or missing data")
    feedback: str = Field(description="Actionable instruction for retry, or 'Approved' if verified")    
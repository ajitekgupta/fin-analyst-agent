from typing import Literal
from pydantic import BaseModel

TICKERS = ["NVDA", "AAPL", "MSFT", "GOOGL", "AMD"]
Quarter = Literal["Q1", "Q2", "Q3", "Q4"]

class SQLToolResponse(BaseModel):
    success: bool
    query_executed: str
    columns: list[str]
    rows: list[dict]
    error: str | None = None

class RetrievedChunk(BaseModel):
    chunk_id: str
    ticker: str
    fiscal_year: int
    fiscal_quarter: str
    doc_type: Literal["10-K", "10-Q", "earnings_call"]
    section: str
    text: str
    score: float

class RAGToolResponse(BaseModel):
    success: bool
    chunks: list[RetrievedChunk]
    error: str | None = None

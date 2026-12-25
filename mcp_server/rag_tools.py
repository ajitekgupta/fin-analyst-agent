from fastmcp import FastMCP
from contracts import RAGToolResponse, RetrievedChunk
from ingestion.index_vectors import hybrid_search

mcp = FastMCP(name="FinanceRAGServer")


@mcp.tool
def search_filings(
    query: str,
    ticker: str,
    fiscal_year: int | None = None,
    top_k: int = 5,
) -> dict:
    """Search SEC 10-K filings (Item 1A Risk Factors and Item 7 MD&A) for a specific company ticker and optional fiscal year."""
    try:
        raw_hits = hybrid_search(
            query=query,
            ticker=ticker.upper(),
            fiscal_year=fiscal_year,
            top_k=top_k,
        )
        chunks = [RetrievedChunk(**h) for h in raw_hits]
        return RAGToolResponse(success=True, chunks=chunks).model_dump()
    except Exception as e:
        return RAGToolResponse(success=False, chunks=[], error=str(e)).model_dump()


if __name__ == "__main__":
    mcp.run()
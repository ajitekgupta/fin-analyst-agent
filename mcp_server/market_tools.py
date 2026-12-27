from fastmcp import FastMCP
import yfinance as yf

mcp = FastMCP(name="MarketDataServer")


@mcp.tool
def get_live_market_data(ticker: str) -> dict:
    """Fetch current stock price, market cap, P/E ratio, and 52-week range via yfinance."""
    try:
        info = yf.Ticker(ticker.upper()).info
        return {
            "success": True,
            "ticker": ticker.upper(),
            "current_price": info.get("currentPrice") or info.get("regularMarketPrice"),
            "market_cap_billions": round(info["marketCap"] / 1e9, 2) if info.get("marketCap") else None,
            "trailing_pe": round(info["trailingPE"], 2) if info.get("trailingPE") else None,
            "forward_pe": round(info["forwardPE"], 2) if info.get("forwardPE") else None,
            "52w_high": info.get("fiftyTwoWeekHigh"),
            "52w_low": info.get("fiftyTwoWeekLow"),
            "error": None,
        }
    except Exception as e:
        return {"success": False, "ticker": ticker.upper(), "error": str(e)}
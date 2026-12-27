import os
import duckdb
from dotenv import load_dotenv
from edgar import Company, set_identity
from contracts import TICKERS

load_dotenv()
set_identity(os.getenv("EDGAR_IDENTITY"))

DB_PATH = "data/finance.duckdb"
def extract_gross_profit(fin, revenue: float | None) -> float | None:
    """Extract gross profit from edgartools income statement DataFrame."""
    gp = safe_call(fin, "get_gross_profit")
    if gp is not None:
        return gp

    try:
        df = fin.income_statement().to_dataframe()
        # Period value columns are ISO dates like '2026-10-25'
        date_cols = [c for c in df.columns if str(c).startswith("20")]
        if not date_cols:
            return None
        latest_col = date_cols[0]

        # 1. Match standardized XBRL concept first (most reliable across companies)
        if "standard_concept" in df.columns:
            gp_rows = df[df["standard_concept"] == "GrossProfit"]
            if not gp_rows.empty:
                val = gp_rows.iloc[0][latest_col]
                if val is not None and val == val:
                    return float(val)

        # 2. Match label text ("Gross profit" / "Gross margin")
        if "label" in df.columns:
            labels = df["label"].astype(str).str.lower()
            gp_rows = df[labels.str.contains("gross profit|gross margin", regex=True, na=False)]
            if not gp_rows.empty:
                val = gp_rows.iloc[0][latest_col]
                if val is not None and val == val:
                    return float(val)

            # 3. Fallback: revenue - cost of revenue / cost of sales
            if revenue is not None:
                cor_rows = df[labels.str.contains("cost of revenue|cost of sales|cost of goods", regex=True, na=False)]
                if not cor_rows.empty:
                    cor = cor_rows.iloc[0][latest_col]
                    if cor is not None and cor == cor:
                        return float(revenue) - abs(float(cor))
    except Exception:
        return None

    return None
def safe_call(obj, method_name):
    """Safely call an edgartools financial helper method, returning None if unavailable."""
    try:
        fn = getattr(obj, method_name, None)
        if callable(fn):
            val = fn()
            return float(val) if val is not None else None
    except Exception:
        return None
    return None
FISCAL_YEAR_END_MONTH = {
    "NVDA": 1,   # Ends late January
    "MSFT": 6,   # Ends June 30
    "AAPL": 9,   # Ends late September
    "GOOGL": 12, # Ends December 31
    "AMD": 12,   # Ends late December
}


def extract_quarter_label(ticker: str, period_date: str) -> tuple[int, str]:
    """Compute true fiscal_year and fiscal_quarter (Q1-Q4) using each company's fiscal calendar."""
    year = int(period_date[:4])
    month = int(period_date[5:7])
    fy_end = FISCAL_YEAR_END_MONTH.get(ticker.upper(), 12)

    # Months elapsed since the end of the previous fiscal year (1 to 12)
    months_into_fy = (month - fy_end - 1) % 12 + 1
    quarter_num = (months_into_fy - 1) // 3 + 1

    # If the period is after the fiscal year-end month, it belongs to the NEXT fiscal year
    fiscal_year = year + 1 if (fy_end != 12 and month > fy_end) else year
    return fiscal_year, f"Q{quarter_num}"


def init_db(con: duckdb.DuckDBPyConnection):
    con.execute("""
        CREATE TABLE IF NOT EXISTS companies (
            ticker VARCHAR PRIMARY KEY,
            name VARCHAR,
            cik VARCHAR
        );
    """)
    con.execute("""
        CREATE TABLE IF NOT EXISTS quarterly_financials (
            ticker VARCHAR,
            fiscal_year INTEGER,
            fiscal_quarter VARCHAR,
            period_end_date DATE,
            filing_date DATE,
            revenue DOUBLE,
            gross_profit DOUBLE,
            operating_income DOUBLE,
            net_income DOUBLE,
            rd_expense DOUBLE,
            operating_cash_flow DOUBLE,
            capex DOUBLE,
            total_assets DOUBLE,
            total_liabilities DOUBLE,
            PRIMARY KEY (ticker, period_end_date)
        );
    """)


def ingest():
    con = duckdb.connect(DB_PATH)
    init_db(con)

    for ticker in TICKERS:
        print(f"Fetching {ticker}...")
        company = Company(ticker)
        con.execute(
            "INSERT OR REPLACE INTO companies VALUES (?, ?, ?)",
            [ticker, company.name, str(company.cik)],
        )

        # Pull the latest 8 quarterly 10-Q filings
        filings = company.get_filings(form="10-Q").head(8)
        for filing in filings:
            try:
                fin = filing.obj().financials
                period_end = str(filing.period_of_report or filing.filing_date)
                fiscal_year, fiscal_quarter = extract_quarter_label(ticker, period_end)

                revenue = safe_call(fin, "get_revenue")
                gross_profit = extract_gross_profit(fin, revenue)
                operating_income = safe_call(fin, "get_operating_income")
                net_income = safe_call(fin, "get_net_income")
                rd_expense = safe_call(fin, "get_research_and_development")
                ocf = safe_call(fin, "get_operating_cash_flow")
                capex = safe_call(fin, "get_capital_expenditures")
                assets = safe_call(fin, "get_total_assets")
                liabilities = safe_call(fin, "get_total_liabilities")

                con.execute(
                    """
                    INSERT OR REPLACE INTO quarterly_financials VALUES (
                        ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?
                    )
                    """,
                    [
                        ticker,
                        fiscal_year,
                        fiscal_quarter,
                        period_end,
                        str(filing.filing_date),
                        revenue,
                        gross_profit,
                        operating_income,
                        net_income,
                        rd_expense,
                        ocf,
                        capex,
                        assets,
                        liabilities,
                    ],
                )
            except Exception as e:
                print(f"  Skipped {ticker} {filing.filing_date}: {e}")

    count = con.execute("SELECT COUNT(*) FROM quarterly_financials").fetchone()[0]
    print(f"\nDone! Stored {count} quarterly rows in {DB_PATH}.")
    con.close()


if __name__ == "__main__":
    ingest()
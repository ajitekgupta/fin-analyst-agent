import duckdb

con = duckdb.connect("data/finance.duckdb", read_only=True)

print("--- 1. Rows per Ticker ---")
print(con.execute("""
    SELECT ticker, COUNT(*) AS quarters, MIN(period_end_date) AS earliest, MAX(period_end_date) AS latest
    FROM quarterly_financials
    GROUP BY ticker
    ORDER BY ticker
""").df())

print("\n--- 2. NVDA Recent Revenue & Margins ---")
print(con.execute("""
    SELECT
        ticker,
        fiscal_year,
        fiscal_quarter,
        ROUND(revenue / 1e9, 2) AS rev_billions,
        ROUND((operating_income / NULLIF(revenue, 0)) * 100, 2) AS op_margin_pct,
        ROUND((net_income / NULLIF(revenue, 0)) * 100, 2) AS net_margin_pct
    FROM quarterly_financials
    WHERE ticker = 'NVDA'
    ORDER BY period_end_date DESC
    LIMIT 4
""").df())

con.close()
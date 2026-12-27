from mcp_server.sql_tools import (
    get_database_schema,
    get_metric_definition,
    run_readonly_sql,
)

print("1. Schema:")
print(get_database_schema())

print("\n2. Metric Definition (gross_margin):")
print(get_metric_definition("gross_margin"))

print("\n3. Valid SELECT Query:")
res = run_readonly_sql(
    "SELECT ticker, fiscal_year, fiscal_quarter, revenue FROM quarterly_financials WHERE ticker = 'NVDA' LIMIT 3"
)
print(res)

print("\n4. Guardrail Test (DROP TABLE should be blocked):")
blocked = run_readonly_sql("DROP TABLE quarterly_financials")
print(blocked)
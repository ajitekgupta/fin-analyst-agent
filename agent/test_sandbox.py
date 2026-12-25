from agent.sandbox import run_sandboxed_python

sample_rows = [
    {"fiscal_quarter": "Q2", "revenue": 81615000000.0},
    {"fiscal_quarter": "Q3", "revenue": 96221000000.0},
    {"fiscal_quarter": "Q4", "revenue": 115844000000.0},
]

print("1. Valid Math + Plotly Chart:")
good_code = """
df["qoq_growth_pct"] = df["revenue"].pct_change().mul(100).round(2)
result = df[["fiscal_quarter", "revenue", "qoq_growth_pct"]].to_dict(orient="records")
fig = px.bar(df, x="fiscal_quarter", y="revenue", title="NVDA Quarterly Revenue")
"""
out = run_sandboxed_python(good_code, rows=sample_rows)
print("Success:", out["success"], "| Result:", out["result"])
print("Chart JSON generated:", out["chart_json"] is not None)

print("\n2. Malicious Import Test (should be blocked):")
bad_code = "import os\nresult = os.listdir('.')"
print(run_sandboxed_python(bad_code))

print("\n3. Infinite Loop Timeout Test (should stop in 2s):")
loop_code = "while True:\n    pass"
print(run_sandboxed_python(loop_code, timeout_sec=2))
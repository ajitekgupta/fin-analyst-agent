import duckdb
import pytest
from agent.sandbox import run_sandboxed_python
from ingestion.fetch_financials import extract_quarter_label
from mcp_server import sql_tools


def test_sandbox_blocks_pandas_file_read():
    res = run_sandboxed_python('df = pd.read_csv("/etc/passwd")')
    assert res["success"] is False
    assert "Forbidden I/O method" in res["error"]


def test_sandbox_blocks_os_import():
    res = run_sandboxed_python("import os\nresult = os.environ")
    assert res["success"] is False
    assert "Forbidden import" in res["error"]


def test_sandbox_valid_math():
    res = run_sandboxed_python("result = 2 + 2")
    assert res["success"] is True
    assert res["result"] == 4


def test_sql_blocks_mutation_and_local_file_reads(tmp_path, monkeypatch):
    test_db = tmp_path / "test.duckdb"
    con = duckdb.connect(str(test_db))
    con.execute("CREATE TABLE quarterly_financials (ticker VARCHAR, revenue DOUBLE)")
    con.execute("INSERT INTO quarterly_financials VALUES ('NVDA', 100.0)")
    con.close()

    monkeypatch.setattr(sql_tools, "DB_PATH", str(test_db))

    assert sql_tools.run_readonly_sql("DROP TABLE quarterly_financials")["success"] is False
    assert sql_tools.run_readonly_sql("SELECT * FROM read_text('/etc/passwd')")["success"] is False

    ok_res = sql_tools.run_readonly_sql("SELECT ticker, revenue FROM quarterly_financials")
    assert ok_res["success"] is True
    assert ok_res["rows"][0]["ticker"] == "NVDA"


@pytest.mark.parametrize(
    "ticker,period_end,expected",
    [
        ("NVDA", "2026-10-25", (2027, "Q3")),
        ("MSFT", "2026-09-30", (2027, "Q1")),
        ("AAPL", "2026-06-27", (2026, "Q3")),
        ("AMD", "2026-09-26", (2026, "Q3")),
    ],
)
def test_fiscal_quarter_mapping(ticker, period_end, expected):
    assert extract_quarter_label(ticker, period_end) == expected
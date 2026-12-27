import re
from pathlib import Path
import duckdb
import yaml
from fastmcp import FastMCP
from contracts import SQLToolResponse

mcp = FastMCP("FinanceSQLServer")

DB_PATH = Path("data/finance.duckdb")
METRICS_PATH = Path("config/metrics.yaml")

FORBIDDEN_KEYWORDS = re.compile(
    r"\b(DROP|DELETE|UPDATE|INSERT|ALTER|CREATE|REPLACE|TRUNCATE|ATTACH|DETACH|COPY|EXPORT|IMPORT|PRAGMA|CALL|EXEC)\b",
    re.IGNORECASE,
)


def validate_select_query(query: str) -> tuple[bool, str]:
    """Ensure the query is a single, read-only SELECT or WITH (CTE) statement."""
    cleaned = query.strip().rstrip(";").strip()
    if not cleaned:
        return False, "Query is empty."
    if ";" in cleaned:
        return False, "Multiple SQL statements are not allowed."
    if not re.match(r"^(SELECT|WITH)\b", cleaned, re.IGNORECASE):
        return False, "Only SELECT (or WITH ... SELECT) queries are allowed."
    if FORBIDDEN_KEYWORDS.search(cleaned):
        return False, "Query contains forbidden write/DDL keywords."
    return True, cleaned


@mcp.tool()
def get_database_schema() -> dict:
    """Return all table names and column definitions in finance.duckdb."""
    try:
        con = duckdb.connect(str(DB_PATH), read_only=True)
        tables = con.execute("SHOW TABLES").fetchall()
        schema = {}
        for (table_name,) in tables:
            cols = con.execute(f"DESCRIBE {table_name}").fetchall()
            schema[table_name] = [{"column": c[0], "type": c[1]} for c in cols]
        con.close()
        return {"success": True, "schema": schema}
    except Exception as e:
        return {"success": False, "error": str(e)}


@mcp.tool()
def get_metric_definition(metric_name: str = "all") -> dict:
    """Look up canonical financial formulas from config/metrics.yaml."""
    try:
        with open(METRICS_PATH, "r") as f:
            data = yaml.safe_load(f) or {}
        metrics = data.get("metrics", {})

        if metric_name.lower() == "all":
            return {"success": True, "metrics": metrics}

        key = metric_name.lower().strip()
        if key in metrics:
            return {"success": True, "metric": key, "definition": metrics[key]}

        return {
            "success": False,
            "error": f"Metric '{metric_name}' not found.",
            "available_metrics": list(metrics.keys()),
        }
    except Exception as e:
        return {"success": False, "error": str(e)}


@mcp.tool()
def run_readonly_sql(query: str) -> dict:
    """Execute a strictly read-only SELECT query against finance.duckdb."""
    is_valid, result = validate_select_query(query)
    if not is_valid:
        return SQLToolResponse(
            success=False,
            query_executed=query,
            columns=[],
            rows=[],
            error=f"Blocked by guardrail: {result}",
        ).model_dump()

    try:
        con = duckdb.connect(DB_PATH,read_only=True,config={"enable_external_access": False},
)
        df = con.execute(result).df()
        con.close()

        # Convert dates/NaNs to JSON-safe values
        df = df.astype(object).where(df.notna(), None)
        for col in df.columns:
            df[col] = df[col].apply(lambda x: str(x) if hasattr(x, "isoformat") else x)

        return SQLToolResponse(
            success=True,
            query_executed=result,
            columns=list(df.columns),
            rows=df.to_dict(orient="records"),
        ).model_dump()
    except Exception as e:
        return SQLToolResponse(
            success=False,
            query_executed=result,
            columns=[],
            rows=[],
            error=str(e),
        ).model_dump()


if __name__ == "__main__":
    mcp.run()
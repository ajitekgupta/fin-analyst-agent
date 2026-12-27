import ast
import json
import os
import subprocess
import sys
from typing import Any

ALLOWED_MODULES = {
    "pandas",
    "numpy",
    "plotly",
    "plotly.express",
    "plotly.graph_objects",
    "plotly.io",
    "math",
    "json",
}

FORBIDDEN_CALLS = {"open", "exec", "eval", "compile", "__import__", "input", "breakpoint"}

FORBIDDEN_ATTRS = {
    "read_csv", "read_table", "read_fwf", "read_json", "read_parquet",
    "read_pickle", "read_excel", "read_html", "read_xml", "read_sql",
    "to_csv", "to_json", "to_parquet", "to_pickle", "to_excel",
}


def validate_python_code(code: str) -> tuple[bool, str]:
    """Parse code with AST and block unsafe imports, file I/O, or dangerous calls."""
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        return False, f"SyntaxError: {e}"

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root_pkg = alias.name.split(".")[0]
                if alias.name not in ALLOWED_MODULES and root_pkg not in ALLOWED_MODULES:
                    return False, f"Forbidden import: '{alias.name}'"
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            root_pkg = mod.split(".")[0]
            if mod not in ALLOWED_MODULES and root_pkg not in ALLOWED_MODULES:
                return False, f"Forbidden import from: '{mod}'"
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in FORBIDDEN_CALLS:
                return False, f"Forbidden function call: '{node.func.id}()'"
            if isinstance(node.func, ast.Attribute):
                if node.func.attr.startswith("__"):
                    return False, f"Forbidden dunder attribute access: '{node.func.attr}'"
                if node.func.attr in FORBIDDEN_ATTRS:
                    return False, f"Forbidden I/O method: '.{node.func.attr}()'"

    return True, "OK"


def run_sandboxed_python(
    code: str,
    rows: list[dict[str, Any]] | None = None,
    timeout_sec: int = 5,
) -> dict[str, Any]:
    """Execute AST-validated Python in an isolated subprocess with no secrets."""
    is_valid, reason = validate_python_code(code)
    if not is_valid:
        return {
            "success": False,
            "result": None,
            "chart_json": None,
            "error": f"Blocked by AST guardrail: {reason}",
        }

    runner = f"""
import json, sys
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

payload = json.loads(sys.stdin.read())
df = pd.DataFrame(payload.get("rows") or [])
result = None
fig = None

{code}

chart_json = fig.to_json() if fig is not None and hasattr(fig, "to_json") else None
print("__SANDBOX_OUTPUT__" + json.dumps({{"result": result, "chart_json": chart_json}}, default=str))
"""

    minimal_env = {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "HOME": "/tmp",
    }
    if os.name == "nt" and "SYSTEMROOT" in os.environ:
        minimal_env["SYSTEMROOT"] = os.environ["SYSTEMROOT"]

    try:
        proc = subprocess.run(
            [sys.executable, "-c", runner],
            input=json.dumps({"rows": rows or []}),
            capture_output=True,
            text=True,
            timeout=timeout_sec,
            env=minimal_env,
        )
    except subprocess.TimeoutExpired:
        return {
            "success": False,
            "result": None,
            "chart_json": None,
            "error": f"Execution timed out after {timeout_sec} seconds.",
        }

    if proc.returncode != 0:
        return {
            "success": False,
            "result": None,
            "chart_json": None,
            "error": proc.stderr.strip() or "Unknown execution error.",
        }

    for line in proc.stdout.splitlines():
        if line.startswith("__SANDBOX_OUTPUT__"):
            parsed = json.loads(line.removeprefix("__SANDBOX_OUTPUT__"))
            return {
                "success": True,
                "result": parsed.get("result"),
                "chart_json": parsed.get("chart_json"),
                "error": None,
            }

    return {
        "success": False,
        "result": None,
        "chart_json": None,
        "error": "No structured output returned from sandbox.",
    }
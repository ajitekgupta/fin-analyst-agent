from fastmcp import FastMCP
from mcp_server.sql_tools import mcp as sql_mcp
from mcp_server.rag_tools import mcp as rag_mcp

mcp = FastMCP(name="FinAnalystMCP")
mcp.mount(sql_mcp, namespace="sql")
mcp.mount(rag_mcp, namespace="rag")

if __name__ == "__main__":
    mcp.run()
"""MCP **client**: connects to MCP servers and turns their tools into LangChain tools."""

from __future__ import annotations

import sys

from langchain_core.tools import BaseTool
from langchain_mcp_adapters.client import MultiServerMCPClient

# Launch our own server as a stdio subprocess. Add more entries (HTTP/SSE servers) freely.
SERVERS = {
    "drug_info": {
        "command": sys.executable,
        "args": ["-m", "medical_advisor.mcp_server"],
        "transport": "stdio",
    }
}


def build_client() -> MultiServerMCPClient:
    return MultiServerMCPClient(SERVERS)


async def load_mcp_tools() -> list[BaseTool]:
    """Discover tools from every configured MCP server."""
    return await build_client().get_tools()

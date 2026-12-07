"""Exercises the real MCP server through the real MCP client over stdio (no LLM needed)."""

from medical_advisor.mcp_client import load_mcp_tools
from medical_advisor.mcp_server import check_drug_interaction


def test_interaction_logic_handles_aliases():
    assert "MAJOR" in check_drug_interaction("Advil", "warfarin")
    assert "No data" in check_drug_interaction("ibuprofen", "unobtainium")


async def test_client_discovers_and_calls_server_tools():
    tools = {t.name: t for t in await load_mcp_tools()}
    assert {"check_drug_interaction", "get_drug_info"} <= tools.keys()
    out = await tools["check_drug_interaction"].ainvoke({"drug_a": "warfarin", "drug_b": "aspirin"})
    assert "MAJOR" in str(out)

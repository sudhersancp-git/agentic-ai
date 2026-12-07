"""MCP **server**: exposes a (toy) drug-information database over the Model Context Protocol.

Run standalone over stdio:  `uv run medical-advisor-mcp`
Any MCP client (Claude Desktop, MCP Inspector, our own client in mcp_client.py) can use it.
Demonstrates the three MCP primitives: tools, resources and prompts.
"""

from __future__ import annotations

from mcp.server.fastmcp import FastMCP

mcp = FastMCP("medical-drug-info")

# Toy data – for demonstration only, NOT clinical guidance.
DRUGS: dict[str, dict] = {
    "ibuprofen": {
        "class": "NSAID",
        "adult_otc_max_mg_per_day": 1200,
        "notes": "Take with food. Avoid with kidney disease, ulcers.",
    },
    "paracetamol": {
        "class": "analgesic/antipyretic",
        "adult_otc_max_mg_per_day": 4000,
        "notes": "Liver toxicity risk in overdose; check combination products.",
    },
    "aspirin": {
        "class": "NSAID/antiplatelet",
        "adult_otc_max_mg_per_day": 4000,
        "notes": "Not for children/teenagers (Reye's syndrome).",
    },
    "warfarin": {
        "class": "anticoagulant",
        "adult_otc_max_mg_per_day": None,
        "notes": "Prescription only; dose set by INR monitoring.",
    },
}
ALIASES = {"acetaminophen": "paracetamol", "tylenol": "paracetamol", "advil": "ibuprofen", "motrin": "ibuprofen"}

INTERACTIONS: dict[frozenset[str], str] = {
    frozenset(
        {"ibuprofen", "aspirin"}
    ): "MODERATE: both NSAIDs – higher GI bleeding risk; ibuprofen can blunt aspirin's cardio-protective effect.",
    frozenset({"warfarin", "aspirin"}): "MAJOR: markedly increased bleeding risk. Avoid unless prescribed together.",
    frozenset(
        {"warfarin", "ibuprofen"}
    ): "MAJOR: increased bleeding risk. Use paracetamol instead and ask a clinician.",
    frozenset({"warfarin", "paracetamol"}): "MINOR/MODERATE: regular high-dose paracetamol can raise INR; monitor.",
}


def _norm(name: str) -> str:
    n = name.strip().lower()
    return ALIASES.get(n, n)


@mcp.tool()
def check_drug_interaction(drug_a: str, drug_b: str) -> str:
    """Check for a known interaction between two medicines (generic or brand names)."""
    a, b = _norm(drug_a), _norm(drug_b)
    unknown = [d for d in (a, b) if d not in DRUGS]
    if unknown:
        return f"No data for: {', '.join(unknown)}. Ask a pharmacist."
    if a == b:
        return f"Same drug ({a}) – do not double-dose."
    return INTERACTIONS.get(frozenset({a, b}), f"No known interaction between {a} and {b} in this database.")


@mcp.tool()
def get_drug_info(drug: str) -> dict:
    """Get class, typical adult OTC maximum daily dose and safety notes for a medicine."""
    d = _norm(drug)
    return {"drug": d, **DRUGS[d]} if d in DRUGS else {"drug": d, "error": "not found"}


@mcp.resource("drugs://list")
def list_drugs() -> str:
    """All medicines available in this server."""
    return "\n".join(sorted(DRUGS))


@mcp.prompt()
def medication_review(drugs: str) -> str:
    """Prompt template: review a comma-separated medication list for interactions."""
    return f"Review these medicines for interactions and safety, then advise seeing a pharmacist: {drugs}"


def main() -> None:
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()

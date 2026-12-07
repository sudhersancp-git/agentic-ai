"""Local agent tools (MCP tools are loaded separately by mcp_client.py)."""

from __future__ import annotations

from functools import lru_cache
from typing import Literal

from langchain_core.tools import tool

from .config import get_settings
from .rag import build_retriever


@lru_cache
def _retriever():
    s = get_settings()
    return build_retriever(s.chunking_strategy, s.retrieval_top_k)


@tool
def search_medical_knowledge(query: str) -> str:
    """Search the curated medical knowledge base (RAG). Use for symptoms, self-care, first aid."""
    docs = _retriever().invoke(query)
    if not docs:
        return "No relevant passages found."
    return "\n\n".join(f"[{d.metadata['source']}] {d.page_content}" for d in docs)


@tool
def escalate_to_clinician(reason: str, urgency: Literal["routine", "urgent"] = "routine") -> str:
    """Request a follow-up from a human clinician. Requires human approval before it runs."""
    # Simulated side effect – in a real system this would create a ticket / page on-call staff.
    return f"Escalation recorded ({urgency}): {reason}. A clinician will follow up."


LOCAL_TOOLS = [search_medical_knowledge, escalate_to_clinician]

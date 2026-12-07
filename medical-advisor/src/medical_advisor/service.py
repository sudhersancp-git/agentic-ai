"""Application service: run the agent, handle human-in-the-loop interrupts, store feedback."""

from __future__ import annotations

import json
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from langchain_core.messages import AIMessage
from langgraph.types import Command
from langsmith import traceable

from .guardrails import message_text
from .observability import run_config
from .schemas import Feedback

# An approver receives one pending tool call and returns a HITL decision dict, e.g.
# {"type": "approve"} | {"type": "reject", "message": "..."} | {"type": "edit", "edited_action": {...}}
Approver = Callable[[dict[str, Any]], Awaitable[dict[str, Any]] | dict[str, Any]]


def reject_all(_: dict[str, Any]) -> dict[str, Any]:
    """Safe default for non-interactive runs (e.g. evals): never perform side effects."""
    return {"type": "reject", "message": "Non-interactive run: escalation not approved."}


@dataclass
class AdviceResult:
    answer: str
    decisions: list[dict[str, Any]] = field(default_factory=list)


@traceable(name="medical_advice_request", run_type="chain", tags=["medical-advisor"])
async def advise(agent, question: str, thread_id: str, approver: Approver = reject_all) -> AdviceResult:
    """Run one user turn. Pauses at HITL interrupts and resumes with the human's decision."""
    config = run_config(thread_id)
    result = await agent.ainvoke({"messages": [{"role": "user", "content": question}]}, config)
    decisions: list[dict[str, Any]] = []

    while result.get("__interrupt__"):
        interrupt = result["__interrupt__"][0].value
        turn: list[dict[str, Any]] = []
        for action in interrupt["action_requests"]:
            d = approver(action)
            d = await d if hasattr(d, "__await__") else d
            turn.append(d)
        decisions += turn
        result = await agent.ainvoke(Command(resume={"decisions": turn}), config)

    last_ai = next(m for m in reversed(result["messages"]) if isinstance(m, AIMessage))
    return AdviceResult(answer=message_text(last_ai), decisions=decisions)


@traceable(name="record_feedback", run_type="chain")
def record_feedback(fb: Feedback, path: Path) -> Feedback:
    """Persist human feedback (JSONL). Being @traceable also links it to LangSmith traces."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        f.write(json.dumps(fb.model_dump()) + "\n")
    return fb

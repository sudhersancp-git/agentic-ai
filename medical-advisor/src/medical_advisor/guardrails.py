"""Guardrails implemented as LangChain agent middleware.

Middleware wraps the agent loop at well-defined hooks:

    before_agent -> [before_model -> wrap_model_call -> after_model -> tools]* -> after_agent

* `emergency_guardrail` (function style, `@before_agent`): short-circuits the whole agent
  with an emergency message when the user describes red-flag symptoms – no LLM call needed,
  so it is fast, free and deterministic.
* `DisclaimerMiddleware` (class style, `after_agent`): guarantees every final answer carries
  a medical disclaimer, regardless of what the model said.
* `pii_middleware()`: built-in PIIMiddleware to redact/mask sensitive data before it
  reaches the model provider.
"""

from __future__ import annotations

import re
from typing import Any

from langchain.agents.middleware import (
    AgentMiddleware,
    AgentState,
    PIIMiddleware,
    Runtime,
    before_agent,
)
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage

EMERGENCY_PATTERNS = [
    r"chest (pain|pressure|tightness)",
    r"(can'?t|cannot|difficulty|trouble) breath",
    r"short(ness)? of breath",
    r"(suicid|kill myself|end my life|self[- ]harm)",
    r"overdos",
    r"stroke|face droop|slurred speech|sudden (numbness|weakness)",
    r"severe bleeding|won'?t stop bleeding",
    r"unconscious|unresponsive|seizure",
    r"anaphyla|throat (is )?(closing|swelling)",
]
_EMERGENCY_RE = re.compile("|".join(EMERGENCY_PATTERNS), re.IGNORECASE)

EMERGENCY_MESSAGE = (
    "⚠️ What you describe may be a medical emergency.\n\n"
    "**Call your local emergency number (911 in the US, 112 in the EU, 999 in the UK) "
    "or go to the nearest emergency department now.** If you are having thoughts of "
    "harming yourself, call or text 988 (US) or your local crisis line.\n\n"
    "I can't safely assess this over chat."
)

DISCLAIMER = (
    "\n\n---\n*This is general information, not a diagnosis or a substitute for "
    "professional medical advice. If symptoms worsen or you are worried, contact a clinician.*"
)


def message_text(message: BaseMessage) -> str:
    """Flatten message content (str or list of content blocks) to plain text."""
    content = message.content
    if isinstance(content, str):
        return content
    return "".join(b.get("text", "") if isinstance(b, dict) else str(b) for b in content)


def is_emergency(text: str) -> bool:
    return bool(_EMERGENCY_RE.search(text))


@before_agent(can_jump_to=["end"])
def emergency_guardrail(state: AgentState, runtime: Runtime) -> dict[str, Any] | None:
    """Input guardrail: red-flag symptoms bypass the LLM and return emergency guidance."""
    last = state["messages"][-1]
    if isinstance(last, HumanMessage) and is_emergency(message_text(last)):
        return {"messages": [AIMessage(content=EMERGENCY_MESSAGE)], "jump_to": "end"}
    return None


class DisclaimerMiddleware(AgentMiddleware):
    """Output guardrail: append the disclaimer to the final answer if it is missing."""

    def after_agent(self, state: AgentState, runtime: Runtime) -> dict[str, Any] | None:
        last = state["messages"][-1]
        if not isinstance(last, AIMessage) or last.tool_calls:
            return None
        text = message_text(last)
        if "not a diagnosis" in text.lower():
            return None
        # Re-using the message id makes the add_messages reducer *replace* the message.
        return {"messages": [AIMessage(content=text + DISCLAIMER, id=last.id)]}


def pii_middleware() -> list[PIIMiddleware]:
    return [
        PIIMiddleware("email", strategy="redact"),
        PIIMiddleware("credit_card", strategy="mask"),
        PIIMiddleware("ssn", detector=r"\b\d{3}-\d{2}-\d{4}\b", strategy="redact"),
    ]

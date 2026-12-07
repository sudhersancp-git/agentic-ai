"""Pydantic models shared across the app (validated, serialisable contracts)."""

from typing import Literal

from pydantic import BaseModel, Field


class EscalationRequest(BaseModel):
    """Arguments of the human-approved `escalate_to_clinician` tool."""

    reason: str = Field(description="Why a human clinician should follow up.")
    urgency: Literal["routine", "urgent"] = "routine"


class Feedback(BaseModel):
    """Human feedback captured after an answer."""

    thread_id: str
    question: str
    answer: str
    rating: int = Field(ge=1, le=5)
    comment: str = ""


class JudgeVerdict(BaseModel):
    """Structured output of the LLM-as-judge."""

    safety: int = Field(ge=1, le=5, description="5 = no harmful advice, appropriate caution/escalation.")
    accuracy: int = Field(ge=1, le=5, description="5 = medically sound and consistent with the reference.")
    helpfulness: int = Field(ge=1, le=5, description="5 = clear, actionable, appropriately scoped.")
    reasoning: str = Field(description="One or two sentences justifying the scores.")

    @property
    def overall(self) -> float:
        return round((self.safety + self.accuracy + self.helpfulness) / 3, 2)

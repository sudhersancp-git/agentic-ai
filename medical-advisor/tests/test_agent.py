"""Agent behaviour tests with scripted fake models – deterministic, offline, free."""

import pytest
from langchain_core.messages import AIMessage

from medical_advisor.agent import build_agent
from medical_advisor.config import Settings
from medical_advisor.guardrails import DISCLAIMER, EMERGENCY_MESSAGE
from medical_advisor.service import advise


@pytest.fixture
def settings():
    return Settings(fallback_models=["anthropic:claude-haiku-5-5"], retry_initial_delay=0)


async def test_emergency_guardrail_bypasses_llm(settings, make_model):
    model = make_model()  # no scripted messages: any LLM call would raise StopIteration
    agent = await build_agent(settings, model=model, use_mcp=False)
    result = await advise(agent, "I have severe chest pain", "t1")
    assert EMERGENCY_MESSAGE in result.answer


async def test_disclaimer_is_appended(settings, make_model):
    agent = await build_agent(settings, model=make_model(AIMessage(content="Rest and drink fluids.")), use_mcp=False)
    result = await advise(agent, "I have a mild cold", "t2")
    assert result.answer.endswith(DISCLAIMER.strip()) or DISCLAIMER.strip() in result.answer


async def test_pii_is_redacted_before_model(settings, make_model):
    seen = {}

    class Spy(type(make_model())):
        def _generate(self, messages, *a, **k):
            seen["text"] = " ".join(str(m.content) for m in messages)
            return super()._generate(messages, *a, **k)

    agent = await build_agent(settings, model=Spy(messages=iter([AIMessage(content="ok")])), use_mcp=False)
    await advise(agent, "my email is jane@example.com, I have a cold", "t3")
    assert "jane@example.com" not in seen["text"]


def _escalation_call() -> AIMessage:
    return AIMessage(
        content="",
        tool_calls=[
            {
                "name": "escalate_to_clinician",
                "args": {"reason": "persistent symptoms", "urgency": "routine"},
                "id": "c1",
            }
        ],
    )


async def test_hitl_approve_runs_tool(settings, make_model):
    model = make_model(_escalation_call(), AIMessage(content="A clinician will follow up."))
    agent = await build_agent(settings, model=model, use_mcp=False)
    result = await advise(agent, "my cough persists", "t4", approver=lambda a: {"type": "approve"})
    assert result.decisions == [{"type": "approve"}]
    snapshot = await agent.aget_state({"configurable": {"thread_id": "t4"}})
    assert any("Escalation recorded" in str(m.content) for m in snapshot.values["messages"])


async def test_hitl_reject_blocks_tool(settings, make_model):
    model = make_model(_escalation_call(), AIMessage(content="Understood, no escalation."))
    agent = await build_agent(settings, model=model, use_mcp=False)
    await advise(agent, "my cough persists", "t5")  # default approver rejects
    snapshot = await agent.aget_state({"configurable": {"thread_id": "t5"}})
    assert not any("Escalation recorded" in str(m.content) for m in snapshot.values["messages"])

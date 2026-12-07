"""Retry + fallback: a flaky primary is retried, then the fallback model answers."""

from langchain.agents import create_agent
from langchain.agents.middleware import ModelFallbackMiddleware, ModelRetryMiddleware
from langchain_core.messages import AIMessage

from tests.conftest import FakeToolModel, scripted


class AlwaysFails(FakeToolModel):
    calls: int = 0

    def _generate(self, *args, **kwargs):
        object.__setattr__(self, "calls", self.calls + 1)
        raise ConnectionError("provider down")


async def test_retries_then_falls_back():
    primary = AlwaysFails(messages=iter([]))
    fallback = scripted(AIMessage(content="answer from fallback"))
    agent = create_agent(
        primary,
        middleware=[
            ModelFallbackMiddleware(fallback),
            ModelRetryMiddleware(max_retries=2, initial_delay=0, jitter=False, on_failure="error"),
        ],
    )
    result = await agent.ainvoke({"messages": [{"role": "user", "content": "hi"}]})
    assert result["messages"][-1].content == "answer from fallback"
    assert primary.calls == 3  # 1 attempt + 2 retries

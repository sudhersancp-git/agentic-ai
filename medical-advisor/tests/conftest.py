from typing import Any

import pytest
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage


class FakeToolModel(GenericFakeChatModel):
    """Scripted chat model that tolerates `bind_tools` (needed by create_agent)."""

    def bind_tools(self, tools: Any, **kwargs: Any):
        return self


def scripted(*messages: AIMessage) -> FakeToolModel:
    return FakeToolModel(messages=iter(messages))


@pytest.fixture
def make_model():
    return scripted

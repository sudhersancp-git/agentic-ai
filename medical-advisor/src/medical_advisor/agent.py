"""Agent assembly: LangChain `create_agent` + a production-style middleware stack.

Middleware order matters – the first entry is the OUTERMOST layer:

    pii -> emergency guardrail -> disclaimer -> summarization -> HITL -> fallback -> retry -> model

* Retry (innermost): transient errors (429/5xx/timeouts) are retried with exponential
  backoff + jitter against the *same* model. `on_failure="error"` re-raises once retries
  are exhausted so the layer above can react.
* Fallback (wraps retry): if the primary model still fails, try the next model in the list.
* Summarization: once history passes N messages, older turns are condensed by a cheap model.
* Human-in-the-loop: `escalate_to_clinician` pauses the graph until a human approves,
  edits or rejects the call (state is persisted by the checkpointer).
"""

from __future__ import annotations

from langchain.agents import create_agent
from langchain.agents.middleware import (
    HumanInTheLoopMiddleware,
    ModelFallbackMiddleware,
    ModelRetryMiddleware,
    SummarizationMiddleware,
)
from langchain_core.language_models import BaseChatModel
from langchain_core.tools import BaseTool
from langgraph.checkpoint.memory import InMemorySaver

from .config import Settings, get_settings
from .guardrails import DisclaimerMiddleware, emergency_guardrail, pii_middleware
from .mcp_client import load_mcp_tools
from .tools import LOCAL_TOOLS

SYSTEM_PROMPT = """You are a careful medical information assistant.
- Ground answers in the `search_medical_knowledge` tool; use the drug tools for medicines.
- Give general information and self-care guidance only. Never diagnose or prescribe.
- Always state clear red-flag symptoms that require urgent care.
- If the situation needs a human clinician, call `escalate_to_clinician`.
- Be concise, plain-language, and say when you are unsure."""


def build_middleware(settings: Settings, summarizer: BaseChatModel | str | None = None) -> list:
    return [
        *pii_middleware(),
        emergency_guardrail,
        DisclaimerMiddleware(),
        SummarizationMiddleware(
            model=summarizer or settings.summarizer_model,
            trigger=("messages", settings.summary_trigger_messages),
            keep=("messages", settings.summary_keep_messages),
        ),
        HumanInTheLoopMiddleware(
            interrupt_on={"escalate_to_clinician": {"allowed_decisions": ["approve", "edit", "reject"]}},
            description_prefix="Clinician escalation needs approval",
        ),
        ModelFallbackMiddleware(*settings.fallback_models),
        ModelRetryMiddleware(
            max_retries=settings.max_retries,
            initial_delay=settings.retry_initial_delay,
            backoff_factor=2.0,
            jitter=True,
            on_failure="error",
        ),
    ]


async def build_agent(
    settings: Settings | None = None,
    *,
    model: BaseChatModel | str | None = None,
    extra_tools: list[BaseTool] | None = None,
    use_mcp: bool = True,
    summarizer: BaseChatModel | str | None = None,
):
    """Build the compiled LangGraph agent. Arguments allow injecting fakes for tests."""
    settings = settings or get_settings()
    tools: list = [*LOCAL_TOOLS, *(extra_tools or [])]
    if use_mcp:
        tools += await load_mcp_tools()
    return create_agent(
        model=model or settings.primary_model,
        tools=tools,
        system_prompt=SYSTEM_PROMPT,
        middleware=build_middleware(settings, summarizer),
        checkpointer=InMemorySaver(),  # required for HITL interrupts + multi-turn memory
        name="medical_advisor",
    )

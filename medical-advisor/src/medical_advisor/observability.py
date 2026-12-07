"""Observability: LangSmith tracing + a local structured-telemetry callback.

Two complementary layers:

1. **LangSmith** (hosted traces). Enabled purely through env vars
   (LANGSMITH_TRACING=true, LANGSMITH_API_KEY, LANGSMITH_PROJECT). Every LangChain /
   LangGraph call is traced automatically; `@traceable` (see service.py) adds a
   parent span for our own business logic, and tags/metadata make traces filterable.
2. **TelemetryCallback** (local, vendor-neutral). Emits one JSON log line per LLM/tool
   call with latency, token usage and errors. Pipe it to any log stack (ELK, Datadog...).
"""

from __future__ import annotations

import json
import logging
import os
import time
from typing import Any
from uuid import UUID

from dotenv import load_dotenv
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.outputs import LLMResult

logger = logging.getLogger("medical_advisor.telemetry")


def setup_observability(log_path: str | None = None) -> bool:
    """Load .env, configure logging, and report whether LangSmith tracing is on."""
    load_dotenv()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    if log_path:
        handler = logging.FileHandler(log_path)
        handler.setFormatter(logging.Formatter("%(message)s"))
        logger.addHandler(handler)
    return langsmith_enabled()


def langsmith_enabled() -> bool:
    flag = os.getenv("LANGSMITH_TRACING", os.getenv("LANGCHAIN_TRACING_V2", "")).lower()
    return flag == "true" and bool(os.getenv("LANGSMITH_API_KEY"))


def run_config(thread_id: str, *, user_tier: str = "demo", extra_tags: list[str] | None = None) -> dict:
    """RunnableConfig carrying LangGraph thread id + LangSmith tags/metadata + telemetry."""
    return {
        "configurable": {"thread_id": thread_id},
        "run_name": "medical-advisor-agent",
        "tags": ["medical-advisor", *(extra_tags or [])],
        "metadata": {"thread_id": thread_id, "user_tier": user_tier, "app_version": "0.1.0"},
        "callbacks": [TelemetryCallback()],
    }


class TelemetryCallback(BaseCallbackHandler):
    """Logs latency / token usage / errors for every model and tool call as JSON."""

    def __init__(self) -> None:
        self._starts: dict[UUID, float] = {}

    def _emit(self, event: str, **fields: Any) -> None:
        logger.info(json.dumps({"event": event, **fields}, default=str))

    def _start(self, run_id: UUID) -> None:
        self._starts[run_id] = time.perf_counter()

    def _elapsed_ms(self, run_id: UUID) -> float:
        return round((time.perf_counter() - self._starts.pop(run_id, time.perf_counter())) * 1000, 1)

    # --- LLM ---
    def on_chat_model_start(self, serialized, messages, *, run_id, **kwargs):
        self._start(run_id)

    def on_llm_start(self, serialized, prompts, *, run_id, **kwargs):
        self._start(run_id)

    def on_llm_end(self, response: LLMResult, *, run_id, **kwargs):
        usage: dict = {}
        try:
            msg = response.generations[0][0].message  # type: ignore[attr-defined]
            usage = dict(getattr(msg, "usage_metadata", None) or {})
        except (IndexError, AttributeError):
            pass
        self._emit("llm_call", latency_ms=self._elapsed_ms(run_id), **usage)

    def on_llm_error(self, error, *, run_id, **kwargs):
        self._emit("llm_error", latency_ms=self._elapsed_ms(run_id), error=repr(error))

    # --- Tools ---
    def on_tool_start(self, serialized, input_str, *, run_id, **kwargs):
        self._start(run_id)
        self._emit("tool_start", tool=(serialized or {}).get("name"), input=str(input_str)[:200])

    def on_tool_end(self, output, *, run_id, **kwargs):
        self._emit("tool_end", latency_ms=self._elapsed_ms(run_id))

    def on_tool_error(self, error, *, run_id, **kwargs):
        self._emit("tool_error", latency_ms=self._elapsed_ms(run_id), error=repr(error))

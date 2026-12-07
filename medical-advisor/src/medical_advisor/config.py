"""Typed, environment-driven configuration (pydantic-settings)."""

from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_prefix="MEDADV_", extra="ignore")

    # Models ("provider:model" strings understood by langchain's init_chat_model)
    primary_model: str = "anthropic:claude-sonnet-5-5"
    fallback_models: list[str] = Field(default_factory=lambda: ["anthropic:claude-haiku-5-5"])
    summarizer_model: str = "anthropic:claude-haiku-5-5"
    judge_model: str = "anthropic:claude-haiku-5-5"

    # Resilience
    max_retries: int = 3
    retry_initial_delay: float = 1.0

    # Summarization: compress history once it exceeds N messages, keep the last K verbatim
    summary_trigger_messages: int = 12
    summary_keep_messages: int = 4

    # RAG
    chunking_strategy: str = "recursive"  # fixed | recursive | markdown | semantic
    retrieval_top_k: int = 3

    # Persistence
    feedback_path: Path = Path("data/feedback.jsonl")
    telemetry_log_path: Path | None = None  # also write JSON telemetry events to this file


@lru_cache
def get_settings() -> Settings:
    return Settings()

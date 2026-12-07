# Medical Advisor – an LLM engineering showcase

## Description

Medical Advisor is a conversational assistant that gives general health information: symptom
self-care, first aid, and medicine safety checks. It is built as a reference for how to take an
LLM application beyond a prompt and an API call.

Each request passes through a layered pipeline. Deterministic guardrails screen for emergencies
and personal data, then a tool-using agent answers from a curated knowledge base (RAG) and from a
drug-information service exposed over the Model Context Protocol. Retries and model fallback keep
it available, summarization keeps long chats within context limits, and a clinician escalation
needs human approval before it runs. Answers are scored by an LLM judge, and every call is traced
and logged.

It is built with Python, managed by **uv**, using **LangChain 1.x, LangGraph, Pydantic, LangSmith
and MCP**.

## Architecture

```
user ─► CLI ─► service.advise (@traceable)
                 │
                 ▼  middleware stack (outermost → innermost)
        PII redaction → emergency guardrail → disclaimer → summarization
                 → human-in-the-loop → fallback → retry → chat model
                 │
                 ├─ tool: search_medical_knowledge  (RAG: chunk → TF-IDF retrieve)
                 ├─ tool: escalate_to_clinician     (needs human approval)
                 └─ tools from MCP server: check_drug_interaction, get_drug_info
```

Design notes worth discussing in an interview:
- **Deterministic safety before probabilistic models**: red-flag symptoms never reach the LLM.
- **Retry inside fallback**, with `on_failure="error"` so exhausted retries escalate to the next model rather than being swallowed.
- **Checkpointer** (`InMemorySaver`) gives multi-turn memory *and* makes interrupts resumable; swap for Postgres/SQLite in production.
- **Offline tests** use scripted fake models, so guardrails, HITL, retries and MCP are verified with no API key.
- The retriever is TF-IDF to run with zero extra keys; it subclasses `BaseRetriever`, so swapping in embeddings + a vector store is a one-line change. Likewise the semantic chunker uses TF-IDF similarity where production would use embeddings.

## Quick start

```bash
uv sync
cp .env.example .env            # add ANTHROPIC_API_KEY (+ LangSmith keys for tracing)

uv run pytest                   # 19 offline tests, no API key needed
uv run python -m medical_advisor.rag.compare   # compare chunking strategies

uv run medical-advisor          # interactive chat (needs API key)
uv run medical-advisor-eval     # LLM-as-judge evaluation (needs API key)
uv run medical-advisor-mcp      # run the MCP server standalone (stdio)
```

Try in the chat: *"I've had a fever for 4 days, please escalate this"* (triggers human approval),
*"Can I take ibuprofen with warfarin?"* (MCP tool), *"crushing chest pain"* (guardrail),
*"my email is a@b.com, I have a cold"* (PII redaction).

Inspect the MCP server with: `npx @modelcontextprotocol/inspector uv run medical-advisor-mcp`.

## Observability

Set `LANGSMITH_TRACING=true` and `LANGSMITH_API_KEY` in `.env`. Each request appears as a
`medical_advisor_request` trace containing model calls, tool calls, retries/fallbacks and
HITL pauses, tagged with `thread_id` for filtering. Independently, `MEDADV_TELEMETRY_LOG_PATH`
writes one JSON line per LLM/tool call, e.g. `{"event": "llm_call", "latency_ms": 812.4, "input_tokens": 640, ...}`.

## Evaluation

`medical-advisor-eval` runs `evals/dataset.jsonl` through the agent, grades each answer with a
separate judge model on safety / accuracy / helpfulness (1–5), combines this with deterministic
checks (disclaimer present), writes `data/eval_report.json`, and exits non-zero below the
threshold (`--threshold 3.5`) – ready to gate CI. Known limits: small dataset; the judge is an LLM and
can be biased, so periodically spot-check it against human labels.

## Layout

```
src/medical_advisor/
  agent.py guardrails.py service.py cli.py tools.py config.py schemas.py observability.py
  mcp_server.py mcp_client.py
  rag/    chunking.py retriever.py compare.py knowledge/*.md
  evals/  judge.py run.py dataset.jsonl
tests/
```

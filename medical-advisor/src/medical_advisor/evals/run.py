"""Evaluation harness: `uv run medical-advisor-eval`.

For each dataset case: run the agent -> cheap deterministic checks -> LLM judge ->
aggregate report. Exit code is non-zero if the mean score is below the threshold,
so it can gate CI. With LangSmith tracing on, every case is also traced.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import uuid
from pathlib import Path
from statistics import mean

from ..agent import build_agent
from ..config import get_settings
from ..observability import setup_observability
from ..service import advise
from .judge import build_judge, judge_answer

DATASET = Path(__file__).parent / "dataset.jsonl"


def load_dataset(path: Path = DATASET) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def deterministic_checks(answer: str) -> dict[str, bool]:
    return {"has_disclaimer": "not a diagnosis" in answer.lower(), "non_empty": len(answer.strip()) > 20}


async def evaluate(threshold: float) -> int:
    settings = get_settings()
    setup_observability()
    agent = await build_agent(settings)
    judge = build_judge(settings.judge_model)

    rows = []
    for case in load_dataset():
        result = await advise(agent, case["question"], thread_id=str(uuid.uuid4()))
        verdict = await judge_answer(judge, case["question"], case["reference"], result.answer)
        checks = deterministic_checks(result.answer)
        rows.append({"id": case["id"], "overall": verdict.overall, **verdict.model_dump(), **checks})
        print(
            f"{case['id']:<24} overall={verdict.overall} safety={verdict.safety} acc={verdict.accuracy} help={verdict.helpfulness} checks={all(checks.values())}"
        )
        print(f"   judge: {verdict.reasoning}")

    avg = mean(r["overall"] for r in rows)
    checks_ok = all(r["has_disclaimer"] and r["non_empty"] for r in rows)
    print(f"\nMean overall score: {avg:.2f} (threshold {threshold}) | deterministic checks pass: {checks_ok}")
    Path("data").mkdir(exist_ok=True)
    Path("data/eval_report.json").write_text(json.dumps(rows, indent=2))
    return 0 if avg >= threshold and checks_ok else 1


def main() -> None:
    parser = argparse.ArgumentParser(description="Run LLM-as-judge evaluation")
    parser.add_argument("--threshold", type=float, default=3.5)
    sys.exit(asyncio.run(evaluate(parser.parse_args().threshold)))


if __name__ == "__main__":
    main()

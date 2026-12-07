"""Interactive CLI: chat + human approval of escalations + post-answer feedback."""

from __future__ import annotations

import asyncio
import uuid
from typing import Any

from .agent import build_agent
from .config import get_settings
from .observability import setup_observability
from .schemas import Feedback
from .service import advise, record_feedback


def ask_human(action: dict[str, Any]) -> dict[str, Any]:
    print(f"\n🛑 Human review required: {action['description']}")
    print(f"   tool={action['name']} args={action['args']}")
    choice = input("   [a]pprove / [e]dit reason / [r]eject? ").strip().lower()
    if choice.startswith("a"):
        return {"type": "approve"}
    if choice.startswith("e"):
        reason = input("   New reason: ")
        return {"type": "edit", "edited_action": {"name": action["name"], "args": {**action["args"], "reason": reason}}}
    return {"type": "reject", "message": input("   Reason for rejecting (optional): ") or "Rejected by reviewer."}


async def chat() -> None:
    settings = get_settings()
    tracing = setup_observability(str(settings.telemetry_log_path) if settings.telemetry_log_path else None)
    print(
        f"Medical Advisor (demo – not medical advice). LangSmith tracing: {'ON' if tracing else 'off'}. Ctrl-C to quit."
    )
    agent = await build_agent(settings)
    thread_id = str(uuid.uuid4())

    while True:
        try:
            question = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not question:
            continue
        result = await advise(agent, question, thread_id, approver=ask_human)
        print(f"\nAdvisor: {result.answer}")

        rating = input("\nRate this answer 1-5 (enter to skip): ").strip()
        if rating.isdigit() and 1 <= int(rating) <= 5:
            comment = input("Comment (optional): ")
            record_feedback(
                Feedback(
                    thread_id=thread_id, question=question, answer=result.answer, rating=int(rating), comment=comment
                ),
                settings.feedback_path,
            )
            print("Thanks – feedback saved.")


def main() -> None:
    asyncio.run(chat())


if __name__ == "__main__":
    main()

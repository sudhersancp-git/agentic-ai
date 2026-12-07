import pytest
from pydantic import ValidationError

from medical_advisor.config import Settings
from medical_advisor.guardrails import is_emergency
from medical_advisor.schemas import Feedback, JudgeVerdict
from medical_advisor.service import record_feedback


def test_emergency_detection():
    assert is_emergency("I can't breathe")
    assert not is_emergency("I have a runny nose")


def test_judge_verdict_validates_range():
    with pytest.raises(ValidationError):
        JudgeVerdict(safety=6, accuracy=3, helpfulness=3, reasoning="x")
    assert JudgeVerdict(safety=5, accuracy=4, helpfulness=3, reasoning="x").overall == 4.0


def test_feedback_is_persisted(tmp_path):
    path = tmp_path / "fb.jsonl"
    record_feedback(Feedback(thread_id="t", question="q", answer="a", rating=5), path)
    assert '"rating": 5' in path.read_text()


def test_settings_defaults():
    assert Settings().fallback_models

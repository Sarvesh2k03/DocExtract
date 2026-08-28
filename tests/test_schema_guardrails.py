from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from docextract.guardrails import validate_model_output
from docextract.schema import ResumeExtraction


def test_schema_rejects_extra_fields() -> None:
    raw = json.dumps({"name": "Maya Patel", "favorite_color": "blue"})
    result = validate_model_output(raw, repair=False)
    assert not result.valid


def test_guardrail_repairs_string_lists() -> None:
    raw = json.dumps({"name": "Maya Patel", "skills": "Python, SQL"})
    result = validate_model_output(raw, repair=True)
    assert result.valid
    assert result.repaired
    assert result.data is not None
    assert result.data.skills == ["Python", "SQL"]


def test_empty_resume_is_valid() -> None:
    assert ResumeExtraction().model_dump()["skills"] == []

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any

from pydantic import ValidationError

from docextract.schema import ResumeExtraction


@dataclass(frozen=True)
class ValidationResult:
    valid: bool
    repaired: bool
    data: ResumeExtraction | None
    error: str | None = None


def extract_json_object(text: str) -> str:
    """Return the first plausible JSON object in a model response."""

    stripped = text.strip()
    if stripped.startswith("```"):
        stripped = re.sub(r"^```(?:json)?", "", stripped, flags=re.IGNORECASE).strip()
        stripped = re.sub(r"```$", "", stripped).strip()

    start = stripped.find("{")
    end = stripped.rfind("}")
    if start == -1 or end == -1 or end <= start:
        raise ValueError("no JSON object found")
    return stripped[start : end + 1]


def _coerce_lists(payload: dict[str, Any]) -> dict[str, Any]:
    list_fields = ["links", "skills", "education", "experience", "projects", "certifications"]
    for field in list_fields:
        if field not in payload or payload[field] is None:
            payload[field] = []
        elif isinstance(payload[field], str):
            payload[field] = [item.strip() for item in re.split(r"[,;]", payload[field]) if item.strip()]
    return payload


def repair_payload(payload: dict[str, Any]) -> dict[str, Any]:
    allowed = set(ResumeExtraction.model_fields)
    repaired = {key: value for key, value in payload.items() if key in allowed}
    repaired = _coerce_lists(repaired)
    if "experience" in repaired:
        clean_exp = []
        for item in repaired["experience"]:
            if not isinstance(item, dict):
                continue
            item = dict(item)
            item.setdefault("dates", {"start": None, "end": None})
            item.setdefault("responsibilities", [])
            clean_exp.append(item)
        repaired["experience"] = clean_exp
    return repaired


def validate_model_output(raw_output: str, repair: bool = True) -> ValidationResult:
    try:
        payload = json.loads(extract_json_object(raw_output))
        data = ResumeExtraction.model_validate(payload)
        return ValidationResult(valid=True, repaired=False, data=data)
    except (ValueError, json.JSONDecodeError, ValidationError) as first_error:
        if not repair:
            return ValidationResult(valid=False, repaired=False, data=None, error=str(first_error))

    try:
        payload = json.loads(extract_json_object(raw_output))
        data = ResumeExtraction.model_validate(repair_payload(payload))
        return ValidationResult(valid=True, repaired=True, data=data)
    except Exception as second_error:  # noqa: BLE001 - validation boundary should preserve root cause
        return ValidationResult(valid=False, repaired=False, data=None, error=str(second_error))

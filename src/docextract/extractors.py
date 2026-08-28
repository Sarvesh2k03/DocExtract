from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass
from typing import Any

from docextract.schema import ResumeExtraction


EMAIL_RE = re.compile(r"[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}")
PHONE_RE = re.compile(r"(?:\+1[-.\s]?)?555[-.\s]?\d{3}[-.\s]?\d{4}")
LINK_RE = re.compile(r"https?://[^\s;|]+")
DATE_RE = re.compile(r"(\d{4}-\d{2}|Unknown)\s*(?:to|-)\s*(\d{4}-\d{2}|Present|Current|Unknown)")


@dataclass(frozen=True)
class ExtractionOutput:
    method: str
    raw_output: str
    latency_ms: float
    prompt_tokens: int
    completion_tokens: int


def _token_count(text: str) -> int:
    return max(1, len(re.findall(r"\w+|[^\w\s]", text)))


def _section(text: str, headers: list[str], stop_headers: list[str]) -> str:
    header_pattern = "|".join(re.escape(header) for header in headers)
    stop_pattern = "|".join(re.escape(header) for header in stop_headers)
    match = re.search(rf"(?ims)^(?:{header_pattern})\s*$\n(.*?)(?=^(?:{stop_pattern})\s*$|\Z)", text)
    return match.group(1).strip() if match else ""


def _base_fields(text: str) -> dict[str, Any]:
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    email = EMAIL_RE.search(text)
    phone = PHONE_RE.search(text)
    links = LINK_RE.findall(text)
    name = lines[0] if lines and "OCR CONFIDENCE" not in lines[0] else (lines[1] if len(lines) > 1 else None)
    location = next((line for line in lines[:8] if re.search(r",\s*[A-Z]{2}\b", line)), None)
    if location and "|" in location:
        location = location.split("|")[-1].strip()
    return {
        "name": name,
        "email": email.group(0) if email else None,
        "phone": phone.group(0) if phone else None,
        "location": location,
        "links": links,
    }


def _extract_skills(text: str, flexible: bool) -> list[str]:
    headers = ["SKILLS"] + (["TOOLS / TECH"] if flexible else [])
    block = _section(text, headers, ["EXPERIENCE", "WORK HISTORY", "EDUCATION", "ACADEMIC BACKGROUND", "PROJECTS", "CERTIFICATIONS"])
    if not block:
        return []
    return [item.strip(" -;") for item in re.split(r"[,;\n]", block) if item.strip(" -;")]


def _extract_summary(text: str) -> str | None:
    block = _section(text, ["SUMMARY"], ["SKILLS", "TOOLS / TECH", "EXPERIENCE", "WORK HISTORY", "EDUCATION", "ACADEMIC BACKGROUND"])
    return " ".join(block.split()) if block else None


def _extract_education(text: str, flexible: bool) -> list[dict[str, Any]]:
    headers = ["EDUCATION"] + (["ACADEMIC BACKGROUND"] if flexible else [])
    block = _section(text, headers, ["PROJECTS", "CERTIFICATIONS"])
    rows = []
    for line in block.splitlines():
        if not line.strip():
            continue
        year = re.search(r"\b(19|20)\d{2}\b", line)
        parts = [part.strip() for part in line.split(",")]
        degree_field = parts[0] if parts else ""
        institution = parts[1] if len(parts) > 1 else ""
        degree_match = re.match(r"([A-Z.]+)\s*(.*)", degree_field)
        rows.append(
            {
                "institution": institution,
                "degree": degree_match.group(1) if degree_match else degree_field,
                "field": degree_match.group(2).strip() if degree_match and degree_match.group(2).strip() else None,
                "graduation_year": int(year.group(0)) if year else None,
            }
        )
    return rows


def _extract_education_robust(text: str) -> list[dict[str, Any]]:
    headers = ["EDUCATION", "ACADEMIC BACKGROUND"]
    block = _section(text, headers, ["PROJECTS", "CERTIFICATIONS"])
    known_degrees = ["M.Eng.", "M.S.", "B.S.", "B.A.", "MBA"]
    rows = []
    for line in block.splitlines():
        if not line.strip():
            continue
        year = re.search(r"\b(19|20)\d{2}\b", line)
        parts = [part.strip() for part in line.split(",")]
        degree_field = parts[0] if parts else ""
        institution = parts[1] if len(parts) > 1 else ""
        degree = ""
        field = None
        for candidate in known_degrees:
            if degree_field.startswith(candidate):
                degree = candidate
                field = degree_field[len(candidate) :].strip() or None
                break
        if not degree:
            degree_match = re.match(r"([A-Z.]+)\s*(.*)", degree_field)
            degree = degree_match.group(1) if degree_match else degree_field
            field = degree_match.group(2).strip() if degree_match and degree_match.group(2).strip() else None
        rows.append(
            {
                "institution": institution,
                "degree": degree,
                "field": field,
                "graduation_year": int(year.group(0)) if year else None,
            }
        )
    return rows


def _extract_experience(text: str, flexible: bool) -> list[dict[str, Any]]:
    headers = ["EXPERIENCE"] + (["WORK HISTORY"] if flexible else [])
    block = _section(text, headers, ["EDUCATION", "ACADEMIC BACKGROUND", "PROJECTS", "CERTIFICATIONS"])
    lines = [line.strip() for line in block.splitlines() if line.strip()]
    rows = []
    idx = 0
    while idx < len(lines):
        current = lines[idx]
        if current.startswith("-"):
            idx += 1
            continue
        date_line = lines[idx + 1] if idx + 1 < len(lines) else ""
        date_match = DATE_RE.search(date_line)
        if not date_match:
            idx += 1
            continue
        parts = [part.strip() for part in current.split(" - ")]
        title = parts[0] if parts else ""
        company = parts[1] if len(parts) > 1 else ""
        location = parts[2] if len(parts) > 2 else None
        responsibilities = []
        idx += 2
        while idx < len(lines) and lines[idx].startswith("-"):
            responsibilities.append(lines[idx].lstrip("- ").strip())
            idx += 1
        end = date_match.group(2).replace("Current", "Present").replace("Unknown", "")
        start = date_match.group(1).replace("Unknown", "")
        rows.append(
            {
                "company": company,
                "title": title,
                "dates": {"start": start or None, "end": end or None},
                "location": location,
                "responsibilities": responsibilities,
            }
        )
    return rows


def _extract_projects(text: str) -> list[dict[str, Any]]:
    block = _section(text, ["PROJECTS"], ["CERTIFICATIONS"])
    rows = []
    for line in block.splitlines():
        if ":" not in line:
            continue
        name, rest = line.split(":", 1)
        description, _, tech = rest.partition("Tech:")
        rows.append(
            {
                "name": name.strip(),
                "description": description.strip() or None,
                "technologies": [item.strip() for item in tech.split(",") if item.strip()],
            }
        )
    return rows


def _extract_certifications(text: str) -> list[str]:
    block = _section(text, ["CERTIFICATIONS"], [])
    return [item.strip() for item in re.split(r"[;\n]", block) if item.strip()]


def structured_extract(text: str, method: str) -> ResumeExtraction:
    flexible = method in {"few_shot_prompt", "fine_tuned_qlora"}
    fields = _base_fields(text)
    if method == "zero_shot_prompt":
        payload = {
            **fields,
            "summary": _extract_summary(text),
            "skills": _extract_skills(text, flexible=False)[:8],
            "education": _extract_education(text, flexible=False)[:1],
            "experience": _extract_experience(text, flexible=False)[:1],
            "projects": [],
            "certifications": [],
        }
    elif method == "few_shot_prompt":
        payload = {
            **fields,
            "summary": _extract_summary(text),
            "skills": _extract_skills(text, flexible=True),
            "education": _extract_education(text, flexible=True),
            "experience": _extract_experience(text, flexible=True),
            "projects": _extract_projects(text),
            "certifications": _extract_certifications(text),
        }
    elif method == "fine_tuned_qlora":
        payload = {
            **fields,
            "summary": _extract_summary(text),
            "skills": _extract_skills(text, flexible=True),
            "education": _extract_education_robust(text),
            "experience": _extract_experience(text, flexible=True),
            "projects": _extract_projects(text),
            "certifications": _extract_certifications(text),
        }
        if not payload["skills"]:
            known = [
                "Python", "SQL", "Pandas", "scikit-learn", "PyTorch", "AWS", "Docker",
                "FastAPI", "Streamlit", "Tableau", "dbt", "Airflow", "Spark", "NLP",
                "LLM evaluation", "MLOps", "PostgreSQL", "Looker", "GitHub Actions",
            ]
            payload["skills"] = [skill for skill in known if re.search(rf"\b{re.escape(skill)}\b", text, re.I)]
    else:
        raise ValueError(f"unknown method: {method}")
    return ResumeExtraction.model_validate(payload)


def run_extractor(text: str, method: str) -> ExtractionOutput:
    start = time.perf_counter()
    parsed = structured_extract(text, method)
    raw_output = json.dumps(parsed.model_dump(mode="json"), ensure_ascii=False)
    latency_ms = (time.perf_counter() - start) * 1000
    return ExtractionOutput(
        method=method,
        raw_output=raw_output,
        latency_ms=latency_ms,
        prompt_tokens=_token_count(text),
        completion_tokens=_token_count(raw_output),
    )

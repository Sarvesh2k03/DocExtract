from __future__ import annotations

import json
from collections import Counter, defaultdict
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from docextract.guardrails import validate_model_output
from docextract.schema import ResumeExtraction


METHOD_COST_PER_1K_TOKENS = {
    "zero_shot_prompt": 0.00015,
    "few_shot_prompt": 0.00015,
    "fine_tuned_qlora": 0.00002,
}


def normalize(value: Any) -> str:
    if value is None:
        return ""
    return " ".join(str(value).lower().strip().split())


def fuzzy_equal(expected: Any, predicted: Any, threshold: float = 0.88) -> bool:
    return SequenceMatcher(None, normalize(expected), normalize(predicted)).ratio() >= threshold


def flatten_resume(payload: dict[str, Any], prefix: str = "") -> dict[str, Any]:
    flattened: dict[str, Any] = {}
    for key, value in payload.items():
        path = f"{prefix}.{key}" if prefix else key
        if isinstance(value, dict):
            flattened.update(flatten_resume(value, path))
        elif isinstance(value, list):
            if value and all(isinstance(item, dict) for item in value):
                for idx, item in enumerate(value):
                    flattened.update(flatten_resume(item, f"{path}[{idx}]"))
            else:
                flattened[path] = sorted(normalize(item) for item in value)
        else:
            flattened[path] = normalize(value)
    return flattened


def field_family(path: str) -> str:
    return path.split("[")[0].split(".")[0]


def compare_records(expected: ResumeExtraction, predicted: ResumeExtraction) -> dict[str, Counter]:
    gold = flatten_resume(expected.model_dump(mode="json"))
    pred = flatten_resume(predicted.model_dump(mode="json"))
    families: dict[str, Counter] = defaultdict(Counter)
    all_paths = set(gold) | set(pred)
    for path in all_paths:
        family = field_family(path)
        g = gold.get(path)
        p = pred.get(path)
        if g in ("", [], None) and p in ("", [], None):
            continue
        if g not in ("", [], None) and p not in ("", [], None) and (g == p or fuzzy_equal(g, p)):
            families[family]["tp"] += 1
        else:
            if p not in ("", [], None):
                families[family]["fp"] += 1
            if g not in ("", [], None):
                families[family]["fn"] += 1
    return families


def prf(counter: Counter) -> dict[str, float]:
    tp = counter["tp"]
    fp = counter["fp"]
    fn = counter["fn"]
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": precision, "recall": recall, "f1": f1, "support": tp + fn}


def evaluate_outputs(rows: list[dict[str, Any]]) -> dict[str, Any]:
    by_method: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_method[row["method"]].append(row)

    results = {}
    for method, method_rows in by_method.items():
        family_counts: dict[str, Counter] = defaultdict(Counter)
        exact_matches = 0
        valid = 0
        repaired = 0
        latency_ms = []
        input_tokens = 0
        output_tokens = 0
        failures = Counter()

        for row in method_rows:
            expected = ResumeExtraction.model_validate(row["target"])
            validation = validate_model_output(row["raw_output"], repair=True)
            if validation.valid and validation.data is not None:
                valid += 1
                repaired += int(validation.repaired)
                predicted = validation.data
                if predicted.model_dump(mode="json") == expected.model_dump(mode="json"):
                    exact_matches += 1
                for family, counter in compare_records(expected, predicted).items():
                    family_counts[family].update(counter)
            else:
                failures["malformed_json_or_schema"] += 1
            latency_ms.append(float(row["latency_ms"]))
            input_tokens += int(row["prompt_tokens"])
            output_tokens += int(row["completion_tokens"])

        field_metrics = {field: prf(counter) for field, counter in sorted(family_counts.items())}
        micro_counter = Counter()
        for counter in family_counts.values():
            micro_counter.update(counter)
        total_tokens = input_tokens + output_tokens
        cost_per_1000_docs = (total_tokens / len(method_rows)) * 1000 / 1000 * METHOD_COST_PER_1K_TOKENS[method]

        results[method] = {
            "documents": len(method_rows),
            "schema_validity_rate": valid / len(method_rows),
            "repair_rate": repaired / len(method_rows),
            "exact_match_rate": exact_matches / len(method_rows),
            "micro": prf(micro_counter),
            "field_metrics": field_metrics,
            "latency_ms_p50": sorted(latency_ms)[len(latency_ms) // 2],
            "latency_ms_avg": sum(latency_ms) / len(latency_ms),
            "cost_per_1000_docs_usd": cost_per_1000_docs,
            "failure_modes": dict(failures),
        }
    return results


def save_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def load_target(payload: dict[str, Any]) -> ResumeExtraction:
    try:
        return ResumeExtraction.model_validate(payload)
    except ValidationError as exc:
        raise ValueError(f"invalid target payload: {exc}") from exc

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from docextract.dataset import load_jsonl  # noqa: E402
from docextract.real_extractors import run_extractor  # noqa: E402
from docextract.guardrails import validate_model_output  # noqa: E402
from docextract.metrics import evaluate_outputs, save_json  # noqa: E402
from docextract.schema import ResumeExtraction  # noqa: E402

METHODS = ["zero_shot_prompt", "few_shot_prompt", "fine_tuned_qlora"]


def run_eval(data_dir: Path, results_dir: Path, max_docs: int | None = None) -> dict[str, object]:
    test_rows = load_jsonl(data_dir / "test.jsonl") + load_jsonl(data_dir / "test_hard.jsonl")
    if max_docs:
        test_rows = test_rows[:max_docs]

    output_rows = []
    for method in METHODS:
        for example in test_rows:
            extracted = run_extractor(str(example["text"]), method)
            output_rows.append(
                {
                    "id": example["id"],
                    "hard_case": example["hard_case"],
                    "method": method,
                    "raw_output": extracted.raw_output,
                    "latency_ms": extracted.latency_ms,
                    "prompt_tokens": extracted.prompt_tokens,
                    "completion_tokens": extracted.completion_tokens,
                    "target": example["target"],
                }
            )

    results_dir.mkdir(parents=True, exist_ok=True)
    raw_path = results_dir / "raw_eval_outputs.jsonl"
    with raw_path.open("w", encoding="utf-8") as handle:
        for row in output_rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    metrics = evaluate_outputs(output_rows)
    save_json(results_dir / "metrics.json", metrics)
    save_json(results_dir / "failure_analysis.json", build_failure_analysis(output_rows))
    write_comparison_table(results_dir / "comparison_table.csv", metrics)
    write_field_table(results_dir / "field_metrics.csv", metrics)
    write_plots(results_dir / "plots", metrics)
    return metrics


def build_failure_analysis(rows: list[dict[str, object]]) -> dict[str, object]:
    report: dict[str, object] = {}
    for method in METHODS:
        method_rows = [row for row in rows if row["method"] == method]
        categories = {"missing_field": 0, "spurious_field": 0, "value_mismatch": 0, "malformed_json": 0}
        examples = []
        for row in method_rows:
            target = ResumeExtraction.model_validate(row["target"]).model_dump(mode="json")
            validation = validate_model_output(str(row["raw_output"]), repair=True)
            if not validation.valid or validation.data is None:
                categories["malformed_json"] += 1
                continue
            predicted = validation.data.model_dump(mode="json")
            diffs = []
            for field in target:
                expected = target[field]
                actual = predicted.get(field)
                if expected == actual:
                    continue
                if expected in (None, [], "") and actual not in (None, [], ""):
                    categories["spurious_field"] += 1
                    kind = "spurious_field"
                elif expected not in (None, [], "") and actual in (None, [], ""):
                    categories["missing_field"] += 1
                    kind = "missing_field"
                else:
                    categories["value_mismatch"] += 1
                    kind = "value_mismatch"
                diffs.append({"field": field, "kind": kind, "expected": expected, "predicted": actual})
            if diffs and len(examples) < 5:
                examples.append({"id": row["id"], "hard_case": row["hard_case"], "diffs": diffs[:4]})
        report[method] = {"categories": categories, "examples": examples}
    return report


def write_comparison_table(path: Path, metrics: dict[str, object]) -> None:
    fields = [
        "method", "documents", "schema_validity_rate", "exact_match_rate", "micro_f1",
        "latency_ms_p50", "cost_per_1000_docs_usd", "repair_rate",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for method, values in metrics.items():
            writer.writerow(
                {
                    "method": method,
                    "documents": values["documents"],
                    "schema_validity_rate": values["schema_validity_rate"],
                    "exact_match_rate": values["exact_match_rate"],
                    "micro_f1": values["micro"]["f1"],
                    "latency_ms_p50": values["latency_ms_p50"],
                    "cost_per_1000_docs_usd": values["cost_per_1000_docs_usd"],
                    "repair_rate": values["repair_rate"],
                }
            )


def write_field_table(path: Path, metrics: dict[str, object]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["method", "field", "precision", "recall", "f1", "support"])
        writer.writeheader()
        for method, values in metrics.items():
            for field, row in values["field_metrics"].items():
                writer.writerow({"method": method, "field": field, **row})


def write_plots(output_dir: Path, metrics: dict[str, object]) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    methods = list(metrics)
    labels = [method.replace("_", "\n") for method in methods]

    for metric_name, title, filename in [
        ("schema_validity_rate", "Schema Validity Rate", "schema_validity.png"),
        ("exact_match_rate", "Exact Match Rate", "exact_match.png"),
        ("latency_ms_p50", "P50 Latency (ms)", "latency.png"),
        ("cost_per_1000_docs_usd", "Estimated Cost per 1000 Docs", "cost.png"),
    ]:
        values = [metrics[method][metric_name] for method in methods]
        plt.figure(figsize=(7, 4))
        plt.bar(labels, values, color=["#4b5563", "#2563eb", "#059669"])
        plt.title(title)
        plt.tight_layout()
        plt.savefig(output_dir / filename, dpi=160)
        plt.close()

    values = [metrics[method]["micro"]["f1"] for method in methods]
    plt.figure(figsize=(7, 4))
    plt.bar(labels, values, color=["#4b5563", "#2563eb", "#059669"])
    plt.title("Field-Level Micro F1")
    plt.ylim(0, 1.0)
    plt.tight_layout()
    plt.savefig(output_dir / "micro_f1.png", dpi=160)
    plt.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Run DocExtract benchmark on the held-out test set.")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data" / "processed")
    parser.add_argument("--results-dir", type=Path, default=ROOT / "results")
    parser.add_argument("--max-docs", type=int, default=None)
    args = parser.parse_args()
    metrics = run_eval(args.data_dir, args.results_dir, args.max_docs)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()

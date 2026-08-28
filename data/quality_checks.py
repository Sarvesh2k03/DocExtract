from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from docextract.dataset import load_jsonl  # noqa: E402
from docextract.schema import ResumeExtraction  # noqa: E402


def profile_split(path: Path) -> dict[str, Any]:
    rows = load_jsonl(path)
    fields = Counter()
    skill_counts = Counter()
    hard = 0
    ids = set()
    for row in rows:
        ids.add(row["id"])
        hard += int(bool(row.get("hard_case")))
        target = ResumeExtraction.model_validate(row["target"])
        payload = target.model_dump(mode="json")
        for key, value in payload.items():
            if value not in (None, [], ""):
                fields[key] += 1
        skill_counts.update(target.skills)
    return {
        "rows": len(rows),
        "unique_ids": len(ids),
        "hard_cases": hard,
        "field_coverage": {key: fields[key] / len(rows) for key in ResumeExtraction.model_fields if rows},
        "top_skills": skill_counts.most_common(15),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Profile DocExtract dataset splits.")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data" / "processed")
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "dataset_quality.json")
    args = parser.parse_args()

    report = {}
    split_ids = {}
    for split in ["train", "val", "test", "test_hard"]:
        path = args.data_dir / f"{split}.jsonl"
        report[split] = profile_split(path)
        split_ids[split] = {row["id"] for row in load_jsonl(path)}

    leakage = {}
    for left in split_ids:
        for right in split_ids:
            if left < right:
                leakage[f"{left}__{right}"] = len(split_ids[left] & split_ids[right])
    report["leakage_checks"] = leakage

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()

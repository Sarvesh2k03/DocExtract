from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from docextract.dataset import build_dataset, load_jsonl
from docextract.extractors import run_extractor
from docextract.guardrails import validate_model_output


def test_dataset_split_and_extraction(tmp_path: Path) -> None:
    build_dataset(tmp_path, n_examples=80, seed=7)
    rows = load_jsonl(tmp_path / "test.jsonl")
    assert rows
    output = run_extractor(str(rows[0]["text"]), "fine_tuned_qlora")
    validation = validate_model_output(output.raw_output)
    assert validation.valid
    assert validation.data is not None

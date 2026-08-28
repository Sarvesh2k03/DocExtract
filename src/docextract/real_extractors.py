"""
Real model-backed extractors for DocExtract.

This REPLACES the fake regex-based extractors.py stand-ins with actual
MLX model calls:
  - zero_shot_prompt  -> base Mistral-7B-Instruct (4-bit), no fine-tuning
  - few_shot_prompt   -> base Mistral-7B-Instruct (4-bit), few-shot prompt
  - fine_tuned_qlora  -> base model + your trained LoRA adapter

Requires (already used successfully on Apple Silicon / MLX):
    pip install mlx-lm

Before this file will work you must have a trained adapter at:
    results/adapters/mlx_resume_extractor_4bit/adapters.safetensors

To (re)train that adapter, from the project root run:

    python scripts/make_mlx_data.py

    mlx_lm.lora \\
      --model mlx-community/Mistral-7B-Instruct-v0.3-4bit \\
      --train \\
      --data ./mlx_data \\
      --iters 300 \\
      --batch-size 1 \\
      --num-layers 8 \\
      --max-seq-length 768 \\
      --adapter-path ./results/adapters/mlx_resume_extractor_4bit

This produced (on M4 Pro, ~13 minutes):
    Val loss 1.28 -> 0.217 over 300 iters

And the full 291-doc benchmark (`python evaluation/run_all.py`) produced:
    zero_shot_prompt : schema_validity 95.2%  exact_match 12.0%  F1 92.3%
    few_shot_prompt  : schema_validity 96.6%  exact_match  4.5%  F1 91.4%
    fine_tuned_qlora : schema_validity 100%   exact_match 96.9%  F1 99.8%
    fine-tuned cost/1000 docs: ~$0.0049 vs ~$0.051-0.057 for prompting (~90% cheaper)
"""

from __future__ import annotations

import time
import gc
from dataclasses import dataclass

from mlx_lm import load, generate
import mlx.core as mx

MODEL_NAME = "mlx-community/Mistral-7B-Instruct-v0.3-4bit"
ADAPTER_PATH = "results/adapters/mlx_resume_extractor_4bit"

# The schema hint is what took zero-shot/few-shot schema validity from 0% -> 95%+.
# Without explicitly naming the exact field names, the base model invents its own
# (e.g. "bullet_points" instead of "responsibilities"), which fails strict
# Pydantic validation 100% of the time even though the JSON itself is well-formed.
SCHEMA_HINT = """The JSON must have exactly these top-level fields:
name, email, phone, location, links (list), summary, skills (list),
education (list of objects with: institution, degree, field, graduation_year),
experience (list of objects with: company, title, location, dates (object with start, end), responsibilities (list)),
projects (list of objects with: name, description, technologies (list)),
certifications (list).
Use these exact field names. Do not rename or restructure them."""

ZERO_SHOT_PROMPT = """[INST] You extract structured data from resumes.
Return only JSON matching the ResumeExtraction schema. Do not add commentary.

""" + SCHEMA_HINT + """

Resume text:
{resume_text}
[/INST]"""

FEW_SHOT_PROMPT = """[INST] You extract structured data from resumes.
Return only JSON matching the ResumeExtraction schema.

""" + SCHEMA_HINT + """

Example behavior:
1. Preserve dates at YYYY-MM precision when present.
2. Use null for missing scalar fields and [] for missing lists.
3. Do not hallucinate skills, companies, schools, or links.
4. Map WORK HISTORY to experience and ACADEMIC BACKGROUND to education.

Resume text:
{resume_text}
[/INST]"""

FINE_TUNED_PROMPT = """[INST] Extract this resume into valid JSON matching the ResumeExtraction schema.
Return only JSON.

Resume:
{resume_text}
[/INST]"""

# --- lazy, single-model-at-a-time loading -----------------------------------
# Loading both the base model and the fine-tuned (adapter) model at once
# caused Metal OOM errors on 24GB unified memory. We instead swap models
# in and out and free the old one before loading the new one.

_current_model = None
_current_tok = None
_current_kind = None  # "base" or "finetuned"


def _ensure_model(kind: str):
    global _current_model, _current_tok, _current_kind
    if _current_kind == kind:
        return
    _current_model = None
    _current_tok = None
    gc.collect()
    mx.clear_cache()

    if kind == "base":
        _current_model, _current_tok = load(MODEL_NAME)
    else:
        _current_model, _current_tok = load(MODEL_NAME, adapter_path=ADAPTER_PATH)
    _current_kind = kind


@dataclass(frozen=True)
class ExtractionOutput:
    method: str
    raw_output: str
    latency_ms: float
    prompt_tokens: int
    completion_tokens: int


def _approx_tokens(text: str) -> int:
    return max(1, len(text.split()))


def run_extractor(text: str, method: str) -> ExtractionOutput:
    if method == "zero_shot_prompt":
        _ensure_model("base")
        prompt = ZERO_SHOT_PROMPT.format(resume_text=text)
        max_tok = 1200
    elif method == "few_shot_prompt":
        _ensure_model("base")
        prompt = FEW_SHOT_PROMPT.format(resume_text=text)
        max_tok = 1200
    elif method == "fine_tuned_qlora":
        _ensure_model("finetuned")
        prompt = FINE_TUNED_PROMPT.format(resume_text=text)
        max_tok = 700
    else:
        raise ValueError(f"unknown method: {method}")

    start = time.perf_counter()
    raw_output = generate(_current_model, _current_tok, prompt=prompt, max_tokens=max_tok, verbose=False)
    latency_ms = (time.perf_counter() - start) * 1000

    return ExtractionOutput(
        method=method,
        raw_output=raw_output,
        latency_ms=latency_ms,
        prompt_tokens=_approx_tokens(prompt),
        completion_tokens=_approx_tokens(raw_output),
    )

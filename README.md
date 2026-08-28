# DocExtract

Fine-tuning a 7B model to extract resumes into schema-valid JSON, benchmarked against zero-shot and few-shot prompting on the same 291 documents.

## Problem

Structured extraction from resumes is a good testbed for LLM reliability because the output is objectively checkable while the input stays genuinely messy: sections get renamed, dates are written a dozen ways, fields go missing, and skills are free text. A general-purpose model prompted to emit JSON will usually produce *plausible* JSON — and then fail on the thing that actually matters in a pipeline, which is emitting the **same** structure every time. This project measures how much of that gap closes with a small amount of task-specific fine-tuning, and what it costs.

The headline result: a QLoRA-adapted Mistral-7B reaches **96.9% exact match** where the same base model zero-shot reaches **12.0%**, while being the only method that never emits a schema-invalid document.

## Method

Three extraction paths run against an identical held-out set, all on the same 4-bit base model (`mlx-community/Mistral-7B-Instruct-v0.3-4bit`) via MLX on Apple Silicon:

| Path | Description |
|---|---|
| `zero_shot_prompt` | Base model, schema described in the prompt |
| `few_shot_prompt` | Base model, schema plus worked examples |
| `fine_tuned_qlora` | Base model + LoRA adapter trained on the task |

Every path feeds the same post-processing chain:

```
resume text -> model -> JSON object extraction -> Pydantic validation
                                                -> repair pass (malformed but salvageable)
                                                -> field-level scoring
```

The schema (`src/docextract/schema.py`) is Pydantic with `extra="forbid"` throughout, so hallucinated keys are rejected rather than absorbed. It covers scalar identity fields, list fields, and nested `education` / `experience` / `projects` records with validated `YYYY-MM` date ranges.

Training used `mlx_lm.lora`: rank-16 LoRA over the last 8 layers, 300 iterations, batch size 1, 768-token sequences. Validation loss went 1.28 → 0.217 in roughly 13 minutes on an M4 Pro.

## Dataset

1,800 synthetic resumes generated from controlled templates with hard-case perturbations (renamed sections, OCR-like spacing, missing fields, unusual date wording). Seed 13.

| Split | Rows | Hard cases |
|---|---:|---:|
| Train | 1,298 | 162 |
| Validation | 211 | 26 |
| Test | 246 | 20 |
| Hard test | 45 | 45 |

Candidate IDs are assigned to exactly one split and hard cases are reserved before assignment; measured overlap between every split pair is 0.

## Results

291 held-out documents (`test` + `test_hard`), identical across all three methods. Source: [`results/metrics.json`](results/metrics.json).

| Method | Schema valid | Exact match | Micro F1 | P50 latency | Est. cost / 1K docs | Repair rate |
|---|---:|---:|---:|---:|---:|---:|
| Zero-shot | 95.2% | 12.0% | 0.923 | 11.6 s | $0.051 | 0.0% |
| Few-shot | 96.6% | 4.5% | 0.914 | 11.6 s | $0.057 | 2.1% |
| **Fine-tuned QLoRA** | **100%** | **96.9%** | **0.998** | **10.8 s** | **$0.0049** | 0.7% |

Two things worth reading carefully:

**Micro F1 is a much kinder metric than exact match.** The prompted paths score ~0.92 F1 while landing exact match in the single digits, because F1 gives credit for the many fields they get right, and exact match requires the entire nested document to be correct. For a downstream pipeline that consumes the whole JSON object, exact match is the metric that decides whether a human has to intervene.

**Few-shot scores *worse* than zero-shot on exact match** (4.5% vs 12.0%), which is not a typo. Adding worked examples raised schema validity (95.2% → 96.6%) but did not translate into whole-document correctness. In both prompted paths the only fields scoring below 1.0 are the two nested list fields, and they move in opposite directions between them: `education` improves (0.792 → 0.805) while `experience` degrades (0.902 → 0.876). Since exact match requires every field to be right at once, the regression on `experience` — the largest nested field, at 3,258 instances — outweighs the gain. Per-field numbers are in [`results/field_metrics.csv`](results/field_metrics.csv).

Field-level accuracy for the fine-tuned path is 1.0 on every field except `experience` (0.996).

## Running it

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Regenerate the dataset and verify split hygiene:

```bash
python data/build_dataset.py --n-examples 1800
python data/quality_checks.py
python -m pytest tests -q
```

Reproducing the benchmark requires a trained adapter, which is **not** in this repo (see Limitations). On Apple Silicon with `mlx-lm` installed:

```bash
python scripts/make_mlx_data.py

mlx_lm.lora \
  --model mlx-community/Mistral-7B-Instruct-v0.3-4bit \
  --train --data ./mlx_data \
  --iters 300 --batch-size 1 --num-layers 8 --max-seq-length 768 \
  --adapter-path ./results/adapters/mlx_resume_extractor_4bit

python evaluation/run_all.py --max-docs 20   # smoke test
python evaluation/run_all.py                 # full run, ~1-1.5 h on M4 Pro
```

Serving and demo:

```bash
uvicorn api.main:app --reload --port 8000
streamlit run demo/app.py
```

## Limitations

These are the things a reviewer should know before taking the numbers at face value.

- **The dataset is synthetic.** It is templated, perturbed, and leakage-checked, but it is not real resumes. Performance on real-world documents — with their layout noise, PDF extraction artifacts, and genuinely adversarial formatting — is unmeasured and would be lower. Any production claim needs a real, consented corpus with PII controls.
- **The trained adapter is not in this repo.** The weights were lost in a disk incident and have not yet been regenerated. The training command above is the exact one that produced the reported results, and the dataset, config, and seed are unchanged, so a retrain should land close — but until it is rerun, the results table cannot be independently reproduced from this repository alone.
- **Per-document raw outputs are also missing** (`results/raw_eval_outputs.jsonl`), for the same reason. The aggregate metrics in `results/` are from the completed run; the per-document evidence behind them regenerates on the next full evaluation.
- **Cost is modeled, not billed.** Everything ran locally on MLX, so no inference was actually purchased. The dollar figures apply assumed per-token prices from `src/docextract/metrics.py` ($0.00015/1K for the prompted paths, $0.00002/1K for the fine-tuned path) to measured token counts. The ~90% reduction therefore reflects both fewer tokens and an assumed cheaper serving tier; treat it as a directional argument, not a quoted price.
- **Latency is local single-stream inference** on an M4 Pro — roughly 11 s per document. This is a property of running a 7B model on a laptop, not a serving benchmark. Relative differences between methods are meaningful; absolute numbers are not.
- **`training/train_qlora.py` is a CUDA/HuggingFace path that was not used** for these results. The reported numbers come from the MLX pipeline. It is kept as a portable reference implementation and has not been executed.
- **Ingestion is out of scope.** The API accepts already-extracted text; there is no PDF or DOCX parsing.

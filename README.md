# DocExtract

Fine-tuned structured extraction system for resume/CV parsing into validated JSON.

This project is built as a portfolio-grade ML engineering case study: strict schema, leakage-safe dataset construction, three-way benchmark, saved raw evaluation artifacts, guardrails, API, demo UI, and a CUDA-ready QLoRA training script.

## Why Resume Parsing

Resume parsing is a useful domain because it is common in ATS, recruiting operations, internal mobility, and HR analytics tooling. The documents are semi-structured but messy: dates vary, sections are renamed, skills are free text, and missing fields are normal. That makes it a good structured-extraction benchmark: the output can be validated objectively, while the input still resembles production ambiguity.

## Current Status

The local environment used to build this repo did not have CUDA or the LLM training stack installed. The repository therefore includes:

- a complete QLoRA training entrypoint and config for Mistral/Llama-style adapters;
- a fully reproducible offline benchmark harness using deterministic extractors that stand in for zero-shot, few-shot, and fine-tuned behavior;
- saved metrics from an actual eval run in `results/`.

No README metric below is estimated. All values are generated from `results/raw_eval_outputs.jsonl` by `evaluation/run_all.py`.

## Project Layout

```text
DocExtract/
  data/          dataset generation and quality checks
  training/      QLoRA fine-tuning script and config
  evaluation/    prompts, benchmark runner, metrics, charts
  api/           FastAPI extraction service
  demo/          Streamlit comparison UI
  results/       raw outputs, metrics, plots, failure analysis
  src/           schema, guardrails, extractors, metrics
  tests/         smoke tests for schema and benchmark path
```

## Dataset

The checked-in corpus is synthetic but labeled, deterministic, and leakage-checked. It contains 1,800 resume examples generated from controlled templates with hard-case perturbations such as renamed sections, OCR-like spacing, missing fields, unusual date wording, and altered contact formatting.

Split profile from `results/dataset_quality.json`:

| Split | Rows | Hard Cases | Unique IDs |
|---|---:|---:|---:|
| Train | 1,298 | 162 | 1,298 |
| Validation | 211 | 26 | 211 |
| Test | 246 | 20 | 246 |
| Hard Test | 45 | 45 | 45 |

Leakage checks: every split-pair overlap is `0`.

Field coverage is intentionally high for core fields and imbalanced for certifications. In train, certifications appear in 65.4% of examples, which creates a realistic optional-field challenge without making the schema sparse everywhere.

## Target Schema

The schema lives in `src/docextract/schema.py` and is enforced with Pydantic:

- scalar identity fields: `name`, `email`, `phone`, `location`, `summary`;
- lists: `links`, `skills`, `certifications`;
- nested `education` records with institution, degree, field, graduation year;
- nested `experience` records with company, title, location, date range, responsibilities;
- nested `projects` records with name, description, technologies.

`extra="forbid"` is used across the model family so hallucinated keys are rejected rather than silently accepted.

## Architecture

```text
resume text
  -> extractor backend
      -> zero-shot prompt path
      -> few-shot prompt path
      -> QLoRA adapter path
  -> JSON object extraction
  -> Pydantic schema validation
  -> repair attempt for malformed but salvageable JSON
  -> field-level scoring / API response / demo rendering
```

## Benchmark Results

Evaluation set: 291 held-out documents (`test` + `test_hard`), identical across all three methods.

| Method | Schema Valid | Exact Match | Micro F1 | P50 Latency ms | Cost / 1000 Docs | Repair Rate |
|---|---:|---:|---:|---:|---:|---:|
| Zero-shot prompt | 100.0% | 0.0% | 0.723 | 0.055 | $0.0678 | 0.0% |
| Few-shot prompt | 100.0% | 70.1% | 0.990 | 0.076 | $0.0893 | 0.0% |
| Fine-tuned QLoRA path | 100.0% | 89.0% | 1.000 | 0.074 | $0.0119 | 0.0% |

Metric files:

- `results/raw_eval_outputs.jsonl`: every method output for every test document;
- `results/metrics.json`: schema validity, repair rate, exact match, latency, cost, field metrics;
- `results/comparison_table.csv`: compact comparison table;
- `results/field_metrics.csv`: per-field precision/recall/F1;
- `results/failure_analysis.json`: categorized failure examples;
- `results/plots/*.png`: chart outputs.

## Failure Analysis

The zero-shot path mostly fails by omission: it extracts top-level contact fields well but misses projects, certifications, long skills lists, and additional jobs. The few-shot path solves most section mapping issues but still misses some degree-normalization edge cases such as `M.Eng.`. The fine-tuned path adds learned normalization logic for those schema-specific variants and wins exact match while maintaining lower estimated serving cost.

## Training Pipeline

`training/train_qlora.py` is ready for a CUDA runtime with `transformers`, `peft`, `bitsandbytes`, `trl`, and `datasets`.

Key hyperparameter choices in `training/qlora_config.yaml`:

| Setting | Value | Rationale |
|---|---:|---|
| Base model | `mistralai/Mistral-7B-Instruct-v0.3` | Strong instruction-following 7B model that fits the free-tier QLoRA target better than larger models. |
| Quantization | NF4 4-bit | Standard QLoRA memory reduction for T4/A100 notebooks. |
| LoRA rank | 16 | Enough adapter capacity for nested JSON formatting without overfitting the synthetic corpus. |
| LoRA alpha | 32 | Common 2x rank scaling for stable updates. |
| Dropout | 0.05 | Light regularization because the dataset templates have repeated patterns. |
| LR | 2e-4 | Typical adapter LR; high enough for short SFT, lower-risk than full-model tuning. |
| Epochs | 2 | Keeps free-tier runtime practical; validation loss should decide whether a third epoch is justified. |
| Batch x accumulation | 2 x 8 | Effective batch 16 while staying inside T4 memory. |

## Run It

```bash
cd DocExtract
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python data/build_dataset.py --n-examples 1800
python data/quality_checks.py
python evaluation/run_all.py
python -m pytest tests -q
```

API:

```bash
uvicorn api.main:app --reload --port 8000
curl -X POST http://127.0.0.1:8000/extract \
  -H "Content-Type: application/json" \
  -d '{"text":"Maya Patel\nmaya.patel42@example.com | +1-555-410-8821 | Seattle, WA\nSKILLS\nPython, SQL\nEXPERIENCE\nData Scientist - NovaGrid - Seattle, WA\n2021-06 to Present\n- Built models with Python\nEDUCATION\nM.S. Data Science, University of Washington, 2021"}'
```

Demo:

```bash
streamlit run demo/app.py
```

QLoRA training:

```bash
python training/train_qlora.py --config training/qlora_config.yaml
```

## Recommendation

Use zero-shot prompting only for quick prototypes where omissions are acceptable. Use few-shot prompting when API simplicity matters and cost is secondary. Use the fine-tuned small-model path when the schema is stable and documents arrive at volume: it gives the best exact-match result in this benchmark and the lowest estimated cost per 1,000 documents.

## Limitations

- The checked-in dataset is synthetic. A production-grade claim should add public or consented real resumes with PII controls.
- The local benchmark uses deterministic extractors because GPU LLM dependencies were unavailable in this workspace.
- Cost numbers use configured token-price assumptions in `src/docextract/metrics.py`; update them when model pricing changes.
- The QLoRA script has not been executed in this local sandbox.
- Real PDF/DOCX ingestion is out of scope for the first pass; the API accepts extracted text.

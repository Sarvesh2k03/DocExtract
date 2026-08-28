from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from docextract.extractors import run_extractor  # noqa: E402
from docextract.guardrails import validate_model_output  # noqa: E402

try:
    from fastapi import FastAPI, HTTPException
    from pydantic import BaseModel, Field
except ImportError as exc:  # pragma: no cover - import guard for minimal local envs
    raise SystemExit("Install API dependencies with `pip install -r requirements.txt`.") from exc


logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("docextract.api")

app = FastAPI(title="DocExtract API", version="1.0.0")


class ExtractRequest(BaseModel):
    text: str = Field(min_length=20)
    method: str = Field(default="fine_tuned_qlora")


@app.post("/extract")
def extract_resume(request: ExtractRequest) -> dict[str, object]:
    logger.info("extract request method=%s chars=%s", request.method, len(request.text))
    try:
        output = run_extractor(request.text, request.method)
        validation = validate_model_output(output.raw_output)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if not validation.valid or validation.data is None:
        raise HTTPException(status_code=422, detail=validation.error or "schema validation failed")
    return {
        "method": output.method,
        "latency_ms": output.latency_ms,
        "repaired": validation.repaired,
        "extraction": validation.data.model_dump(mode="json"),
        "raw_output": json.loads(output.raw_output),
    }


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}

"""
Convert data/processed/{train,val}.jsonl into MLX-LM's expected
{"text": "..."} format, saved to ./mlx_data/{train,valid}.jsonl.

Run from the project root:
    python scripts/make_mlx_data.py
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "mlx_data"
OUT.mkdir(exist_ok=True)

PROMPT = """<s>[INST] Extract this resume into valid JSON matching the ResumeExtraction schema.
Return only JSON.

Resume:
{text}
[/INST]
{target}</s>"""


def convert(src_name, dst_name):
    src = ROOT / "data" / "processed" / src_name
    dst = OUT / dst_name
    with src.open() as f_in, dst.open("w") as f_out:
        for line in f_in:
            row = json.loads(line)
            text = PROMPT.format(text=row["text"], target=json.dumps(row["target"], ensure_ascii=False))
            f_out.write(json.dumps({"text": text}) + "\n")


convert("train.jsonl", "train.jsonl")
convert("val.jsonl", "valid.jsonl")
print("done")

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


PROMPT_TEMPLATE = """<s>[INST] Extract this resume into valid JSON matching the ResumeExtraction schema.
Return only JSON.

Resume:
{text}
[/INST]
{target}</s>"""


def load_jsonl(path: Path) -> list[dict[str, object]]:
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def format_rows(rows: list[dict[str, object]]) -> list[dict[str, str]]:
    return [
        {
            "text": PROMPT_TEMPLATE.format(
                text=row["text"],
                target=json.dumps(row["target"], ensure_ascii=False),
            )
        }
        for row in rows
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description="QLoRA fine-tune script for DocExtract.")
    parser.add_argument("--config", type=Path, default=ROOT / "training" / "qlora_config.yaml")
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))

    try:
        from datasets import Dataset
        from peft import LoraConfig, prepare_model_for_kbit_training
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, TrainingArguments
        from trl import SFTTrainer
        import torch
    except ImportError as exc:
        raise SystemExit(
            "Training dependencies are not installed. Run `pip install -r requirements.txt` "
            "in a CUDA-enabled Colab/T4 or A100 runtime, then rerun this script."
        ) from exc

    dataset_dir = ROOT / config["dataset_dir"]
    train_dataset = Dataset.from_list(format_rows(load_jsonl(dataset_dir / "train.jsonl")))
    eval_dataset = Dataset.from_list(format_rows(load_jsonl(dataset_dir / "val.jsonl")))

    quant_cfg = BitsAndBytesConfig(
        load_in_4bit=config["quantization"]["load_in_4bit"],
        bnb_4bit_quant_type=config["quantization"]["bnb_4bit_quant_type"],
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    tokenizer = AutoTokenizer.from_pretrained(config["model_name"], use_fast=True)
    tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        config["model_name"],
        quantization_config=quant_cfg,
        device_map="auto",
    )
    model = prepare_model_for_kbit_training(model)

    lora_cfg = LoraConfig(
        r=config["lora"]["r"],
        lora_alpha=config["lora"]["alpha"],
        lora_dropout=config["lora"]["dropout"],
        target_modules=config["lora"]["target_modules"],
        task_type="CAUSAL_LM",
    )

    training_cfg = config["training"]
    args_out = TrainingArguments(
        output_dir=str(ROOT / config["output_dir"]),
        num_train_epochs=training_cfg["epochs"],
        learning_rate=training_cfg["learning_rate"],
        warmup_ratio=training_cfg["warmup_ratio"],
        per_device_train_batch_size=training_cfg["per_device_train_batch_size"],
        gradient_accumulation_steps=training_cfg["gradient_accumulation_steps"],
        max_grad_norm=training_cfg["max_grad_norm"],
        weight_decay=training_cfg["weight_decay"],
        lr_scheduler_type=training_cfg["lr_scheduler_type"],
        logging_steps=training_cfg["logging_steps"],
        eval_steps=training_cfg["eval_steps"],
        save_steps=training_cfg["save_steps"],
        evaluation_strategy="steps",
        save_strategy="steps",
        bf16=True,
        report_to=["none"],
        seed=training_cfg["seed"],
    )

    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        args=args_out,
        peft_config=lora_cfg,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        dataset_text_field="text",
        max_seq_length=config["max_seq_length"],
        packing=config["packing"],
    )
    trainer.train()
    trainer.save_model(str(ROOT / config["output_dir"]))
    (ROOT / config["output_dir"] / "training_config_resolved.json").write_text(json.dumps(config, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

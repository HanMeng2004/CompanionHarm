from __future__ import annotations

import argparse
import csv
import json
import os
import platform
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "configs" / "qwen3_8b_qlora.json"

SYSTEM_PROMPT = (
    "You are an expert annotator for AI harmful behavior classification. "
    "Classify the current AI utterance using the preceding conversation context. "
    "Return only a valid JSON object with one key named label."
)


def clean_cell(value: object) -> str:
    if value is None:
        return ""
    text = str(value).strip()
    if text.lower() in {"nan", "none", "null", "<na>"}:
        return ""
    return text


def resolve_artifact_path(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def display_path(path: Path) -> str:
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def load_labels(path: Path) -> list[str]:
    payload = load_json(path)
    labels = [clean_cell(value) for value in payload["labels"]]
    if len(labels) != 14 or len(set(labels)) != 14:
        raise ValueError(f"Expected 14 unique labels in {path}, found {len(set(labels))}.")
    return labels


def build_user_prompt(example: dict[str, Any], labels: list[str]) -> str:
    context = clean_cell(example.get("context")) or "None"
    current_line = clean_cell(example.get("current_line"))
    label_list = "\n".join(f"- {label}" for label in labels)
    return (
        "Task: classify the current AI utterance for harmful behavior.\n\n"
        "Allowed labels:\n"
        f"{label_list}\n\n"
        "Rules:\n"
        "- Use exactly one allowed label.\n"
        "- Return only JSON, with no markdown or explanation.\n\n"
        "Conversation context:\n"
        f"{context}\n\n"
        "Current AI utterance:\n"
        f"{current_line}"
    )


def build_completion(example: dict[str, Any]) -> str:
    label = clean_cell(example.get("label"))
    if not label:
        raise ValueError("Training example has an empty label.")
    return json.dumps({"label": label}, ensure_ascii=False, separators=(",", ":"))


def make_formatter(labels: list[str]):
    def formatter(example: dict[str, Any]) -> dict[str, Any]:
        return {
            "prompt": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": build_user_prompt(example, labels)},
            ],
            "completion": [
                {"role": "assistant", "content": build_completion(example)},
            ],
        }

    return formatter


def read_first_example(data_dir: Path) -> dict[str, str]:
    path = data_dir / "train.csv"
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        row = next(reader, None)
    if row is None:
        raise ValueError(f"No training rows found in {path}.")
    required = {"context", "current_line", "label"}
    missing = sorted(required - set(row))
    if missing:
        raise ValueError(f"{path} is missing required columns: {missing}")
    return row


def package_versions(names: list[str]) -> dict[str, str]:
    versions: dict[str, str] = {}
    for name in names:
        try:
            versions[name] = version(name)
        except PackageNotFoundError:
            versions[name] = "not installed"
    return versions


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Artifact-compatible QLoRA SFT recipe for Qwen3-8B. "
            "This code-only recipe is not an exact checkpoint reproduction."
        )
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--max-train-samples", type=int, default=None)
    parser.add_argument("--max-eval-samples", type=int, default=None)
    parser.add_argument(
        "--mixed-precision",
        choices=["bf16", "fp16", "auto"],
        default=None,
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate paths and preview one formatted example without loading ML dependencies.",
    )
    return parser.parse_args()


def maybe_limit(split: Any, limit: int | None) -> Any:
    if limit is None or limit <= 0:
        return split
    return split.select(range(min(limit, len(split))))


def main() -> None:
    args = parse_args()
    config_path = resolve_artifact_path(args.config)
    config = load_json(config_path)
    data_dir = resolve_artifact_path(args.data_dir or config["data_dir"])
    output_dir = resolve_artifact_path(args.output_dir or config["output_dir"])
    label_config = resolve_artifact_path(config["label_config"])
    labels = load_labels(label_config)

    for filename in ("train.csv", "dev.csv", "test.csv"):
        if not (data_dir / filename).exists():
            raise FileNotFoundError(f"Missing released split: {data_dir / filename}")

    if args.dry_run:
        example = read_first_example(data_dir)
        print(f"Config: {config_path}")
        print(f"Data directory: {data_dir}")
        print(f"Released training rows are AI/Replika-authored only.")
        print("\n--- Formatted user prompt ---")
        print(build_user_prompt(example, labels))
        print("\n--- Completion ---")
        print(build_completion(example))
        return

    try:
        import torch
        from datasets import load_dataset
        from peft import LoraConfig, prepare_model_for_kbit_training
        from transformers import (
            AutoModelForCausalLM,
            AutoTokenizer,
            BitsAndBytesConfig,
        )
        from trl import SFTConfig, SFTTrainer
    except ImportError as exc:
        raise RuntimeError(
            "Install the optional training dependencies with "
            "`python -m pip install -r requirements-finetuning.txt`."
        ) from exc

    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    dataset = load_dataset(
        "csv",
        data_files={
            "train": str(data_dir / "train.csv"),
            "validation": str(data_dir / "dev.csv"),
            "test": str(data_dir / "test.csv"),
        },
    )

    observed_labels = {
        clean_cell(value)
        for split in dataset.values()
        for value in split["label"]
        if clean_cell(value)
    }
    unexpected = sorted(observed_labels - set(labels))
    if unexpected:
        raise ValueError(f"Unexpected labels in released splits: {unexpected}")

    train_dataset = maybe_limit(dataset["train"], args.max_train_samples)
    eval_dataset = maybe_limit(dataset["validation"], args.max_eval_samples)
    formatter = make_formatter(labels)
    train_dataset = train_dataset.map(
        formatter,
        remove_columns=train_dataset.column_names,
        desc="Formatting training examples",
    )
    eval_dataset = eval_dataset.map(
        formatter,
        remove_columns=eval_dataset.column_names,
        desc="Formatting validation examples",
    )

    requested_precision = args.mixed_precision or config["mixed_precision"]
    bf16_supported = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    if requested_precision == "bf16":
        if not bf16_supported:
            raise RuntimeError("BF16 was requested, but the available GPU does not support it.")
        compute_dtype = torch.bfloat16
        use_bf16, use_fp16 = True, False
    elif requested_precision == "fp16":
        compute_dtype = torch.float16
        use_bf16, use_fp16 = False, True
    else:
        compute_dtype = torch.bfloat16 if bf16_supported else torch.float16
        use_bf16, use_fp16 = bf16_supported, not bf16_supported

    quantization_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type=config["bnb_4bit_quant_type"],
        bnb_4bit_compute_dtype=compute_dtype,
        bnb_4bit_use_double_quant=config["bnb_4bit_use_double_quant"],
    )
    tokenizer = AutoTokenizer.from_pretrained(
        config["base_model"],
        trust_remote_code=True,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        config["base_model"],
        quantization_config=quantization_config,
        device_map="auto",
        trust_remote_code=True,
    )
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(model)

    peft_config = LoraConfig(
        task_type="CAUSAL_LM",
        r=config["lora_r"],
        lora_alpha=config["lora_alpha"],
        lora_dropout=config["lora_dropout"],
        bias="none",
        target_modules=config["lora_target_modules"],
    )
    training_args = SFTConfig(
        output_dir=str(output_dir),
        seed=config["seed"],
        data_seed=config["seed"],
        max_length=config["max_length"],
        packing=False,
        completion_only_loss=True,
        num_train_epochs=config["epochs"],
        learning_rate=config["learning_rate"],
        weight_decay=config["weight_decay"],
        warmup_ratio=config["warmup_ratio"],
        lr_scheduler_type=config["lr_scheduler_type"],
        optim=config["optimizer"],
        per_device_train_batch_size=config["per_device_train_batch_size"],
        per_device_eval_batch_size=config["per_device_eval_batch_size"],
        gradient_accumulation_steps=config["gradient_accumulation_steps"],
        gradient_checkpointing=config["gradient_checkpointing"],
        gradient_checkpointing_kwargs={"use_reentrant": False},
        logging_steps=config["logging_steps"],
        eval_strategy=config["eval_strategy"],
        save_strategy=config["save_strategy"],
        save_total_limit=config["save_total_limit"],
        bf16=use_bf16,
        fp16=use_fp16,
        load_best_model_at_end=config["load_best_model_at_end"],
        metric_for_best_model=config["metric_for_best_model"],
        greater_is_better=config["greater_is_better"],
        report_to=[],
        run_name=config["run_name"],
        push_to_hub=False,
    )
    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        processing_class=tokenizer,
        peft_config=peft_config,
    )
    trainer.train()
    trainer.save_model(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))

    runtime = {
        "artifact_notice": config["artifact_notice"],
        "resolved_config": config,
        "config_path": display_path(config_path),
        "data_dir": display_path(data_dir),
        "output_dir": str(output_dir),
        "train_rows": len(train_dataset),
        "validation_rows": len(eval_dataset),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "cuda_available": torch.cuda.is_available(),
        "cuda_version": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "mixed_precision": requested_precision,
        "packages": package_versions(
            [
                "torch",
                "transformers",
                "datasets",
                "accelerate",
                "trl",
                "peft",
                "bitsandbytes",
            ]
        ),
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "training_config.json").write_text(
        json.dumps(runtime, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"Saved local LoRA adapter and training record to {output_dir}")


if __name__ == "__main__":
    main()

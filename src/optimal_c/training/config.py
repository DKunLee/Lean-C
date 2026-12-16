"""YAML-backed configuration for Stage 3 supervised fine-tuning and val-split evaluation."""

from __future__ import annotations

from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

import yaml


def _pick(cls: type, raw: dict[str, Any] | None) -> dict[str, Any]:
    """Keep only keys that are fields of dataclass `cls` (unknown YAML keys are ignored)."""
    names = {f.name for f in fields(cls)}
    return {k: v for k, v in (raw or {}).items() if k in names}


@dataclass(frozen=True)
class ModelSection:
    base_model_name: str = "Qwen/Qwen2.5-Coder-1.5B-Instruct"
    load_in_4bit: bool = True
    bnb_4bit_quant_type: str = "nf4"
    bnb_4bit_compute_dtype: str = "float16"


@dataclass(frozen=True)
class LoraSection:
    r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    target_modules: tuple[str, ...] = ("q_proj", "k_proj", "v_proj", "o_proj")


@dataclass(frozen=True)
class TrainingSection:
    train_file: Path = Path("data/teacher_pairs/filtered/data_succeed.jsonl")
    reference_shards_dir: Path = Path("data/teacher_pairs/shards")
    output_dir: Path = Path("checkpoints/sft_run")
    prompt_version: str = "v1"
    holdout_fraction: float = 0.05
    max_seq_length: int = 2048
    num_train_epochs: float = 2.0
    max_steps: int = -1
    per_device_train_batch_size: int = 1
    per_device_eval_batch_size: int = 1
    gradient_accumulation_steps: int = 16
    learning_rate: float = 2.0e-4
    lr_scheduler_type: str = "cosine"
    warmup_ratio: float = 0.03
    weight_decay: float = 0.0
    bf16: bool = False
    fp16: bool = True
    gradient_checkpointing: bool = True
    logging_steps: int = 10
    eval_steps: int = 50
    save_steps: int = 50
    save_total_limit: int = 4
    seed: int = 42


@dataclass(frozen=True)
class ValEvalSection:
    val_files: tuple[Path, ...] = (
        Path("data/processed/exebench_val.jsonl"),
        Path("data/processed/codenet_val.jsonl"),
    )
    compiler_config: Path = Path("configs/compiler.yaml")
    max_new_tokens: int = 1024
    batch_size: int = 4
    output_dir: Path = Path("results/runs/m03_val")


@dataclass(frozen=True)
class SFTConfig:
    model: ModelSection = field(default_factory=ModelSection)
    lora: LoraSection = field(default_factory=LoraSection)
    training: TrainingSection = field(default_factory=TrainingSection)
    val_eval: ValEvalSection = field(default_factory=ValEvalSection)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SFTConfig:
        lora_raw = _pick(LoraSection, data.get("lora"))
        if "target_modules" in lora_raw:
            lora_raw["target_modules"] = tuple(lora_raw["target_modules"])

        train_raw = _pick(TrainingSection, data.get("training"))
        for key in ("train_file", "reference_shards_dir", "output_dir"):
            if key in train_raw:
                train_raw[key] = Path(train_raw[key])
        if "learning_rate" in train_raw:
            train_raw["learning_rate"] = float(train_raw["learning_rate"])
        # Older configs set only bf16: true; never enable fp16 and bf16 together.
        if train_raw.get("bf16") and "fp16" not in train_raw:
            train_raw["fp16"] = False

        val_raw = _pick(ValEvalSection, data.get("val_eval"))
        if "val_files" in val_raw:
            val_raw["val_files"] = tuple(Path(p) for p in val_raw["val_files"])
        for key in ("compiler_config", "output_dir"):
            if key in val_raw:
                val_raw[key] = Path(val_raw[key])

        return cls(
            model=ModelSection(**_pick(ModelSection, data.get("model"))),
            lora=LoraSection(**lora_raw),
            training=TrainingSection(**train_raw),
            val_eval=ValEvalSection(**val_raw),
        )

    @classmethod
    def from_yaml(cls, path: Path) -> SFTConfig:
        with Path(path).open("r", encoding="utf-8") as handle:
            return cls.from_dict(yaml.safe_load(handle) or {})

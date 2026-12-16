"""LoRA / QLoRA supervised fine-tuning with checkpoint resume (GPU deps imported lazily)."""

from __future__ import annotations

import gc
import json
import os
import random
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

from .config import SFTConfig
from .data import load_sft_examples, pad_batch, split_holdout, tokenize_example

# Must be set before torch initializes CUDA. Lets the allocator grow segments instead of
# fragmenting: on a 15 GB T4 a 7B run OOM'd with 2.4 GB reserved-but-unusable.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")


def _torch_dtype(name: str) -> Any:
    import torch

    return {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}[name]


def load_tokenizer(model_name: str, *, revision: str | None = None) -> Any:
    from transformers import AutoTokenizer

    kwargs = {"revision": revision} if revision else {}
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=False, **kwargs)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def load_base_model(config: SFTConfig, *, for_training: bool, revision: str | None = None) -> Any:
    """Load the base causal LM, 4-bit quantized when `load_in_4bit` is set."""
    import torch
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig

    m = config.model
    compute_dtype = _torch_dtype(m.bnb_4bit_compute_dtype)
    import transformers

    # transformers 4.56 renamed torch_dtype -> dtype (old name warns in 5.x).
    major, minor = (int(x) for x in transformers.__version__.split(".")[:2])
    dtype_key = "dtype" if (major, minor) >= (4, 56) else "torch_dtype"
    device_map: Any = "auto" if torch.cuda.is_available() else None
    kwargs: dict[str, Any] = {dtype_key: compute_dtype, "device_map": device_map}
    if revision:
        kwargs["revision"] = revision
    if m.load_in_4bit:
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type=m.bnb_4bit_quant_type,
            bnb_4bit_compute_dtype=compute_dtype,
            bnb_4bit_use_double_quant=True,
        )
    model = AutoModelForCausalLM.from_pretrained(m.base_model_name, **kwargs)
    if for_training:
        model.config.use_cache = False
        if m.load_in_4bit:
            from peft import prepare_model_for_kbit_training

            model = prepare_model_for_kbit_training(
                model, use_gradient_checkpointing=config.training.gradient_checkpointing
            )
        elif config.training.gradient_checkpointing:
            model.gradient_checkpointing_enable()
            model.enable_input_require_grads()
    elif torch.cuda.is_available():
        model.eval()
    return model


class _ListDataset:
    """Minimal map-style dataset (avoids a hard `datasets` dependency on Colab)."""

    def __init__(self, items: list[dict[str, list[int]]]) -> None:
        self.items = items

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> dict[str, list[int]]:
        return self.items[idx]


def _make_collator(pad_token_id: int) -> Any:
    import torch

    def collate(features: list[dict[str, list[int]]]) -> dict[str, Any]:
        padded = pad_batch(features, pad_token_id)
        return {k: torch.tensor(v, dtype=torch.long) for k, v in padded.items()}

    return collate


def prepare_datasets(
    config: SFTConfig, tokenizer: Any, train_files: list[Path] | None = None
) -> tuple[list[dict[str, list[int]]], list[dict[str, list[int]]], dict[str, Any]]:
    """Build tokenized train / holdout-loss sets and a stats dict for logging."""
    t = config.training
    files = train_files or [t.train_file]
    examples, stats = load_sft_examples(
        files, t.reference_shards_dir, prompt_version=t.prompt_version
    )
    train_ex, held_ex = split_holdout(examples, t.holdout_fraction, t.seed)

    def tok(exs: list[Any]) -> tuple[list[dict[str, list[int]]], int]:
        out, dropped = [], 0
        for ex in exs:
            item = tokenize_example(tokenizer, ex.messages, ex.target, t.max_seq_length)
            if item is None:
                dropped += 1
            else:
                out.append(item)
        return out, dropped

    train_tok, train_drop = tok(train_ex)
    held_tok, held_drop = tok(held_ex)
    info = {
        "pair_stats": stats.to_dict(),
        "train_examples": len(train_tok),
        "holdout_examples": len(held_tok),
        "dropped_over_max_seq_length": train_drop + held_drop,
        "holdout_program_ids": sorted(ex.program_id for ex in held_ex),
    }
    return train_tok, held_tok, info


def _free_cuda_cache_callback() -> Any:
    """Release cached eval activations before training resumes (avoids post-eval OOM)."""
    import torch
    from transformers import TrainerCallback

    class FreeCudaCache(TrainerCallback):
        def on_evaluate(self, args: Any, state: Any, control: Any, **kwargs: Any) -> None:
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    return FreeCudaCache()


def find_last_checkpoint(output_dir: Path) -> str | None:
    if not Path(output_dir).is_dir():
        return None
    from transformers.trainer_utils import get_last_checkpoint

    return get_last_checkpoint(str(output_dir))


def _training_arguments(config: SFTConfig, has_eval: bool) -> Any:
    import inspect

    from transformers import TrainingArguments

    t = config.training
    kwargs: dict[str, Any] = {
        "output_dir": str(t.output_dir),
        "num_train_epochs": t.num_train_epochs,
        "max_steps": t.max_steps,
        "per_device_train_batch_size": t.per_device_train_batch_size,
        "per_device_eval_batch_size": t.per_device_eval_batch_size,
        "gradient_accumulation_steps": t.gradient_accumulation_steps,
        "learning_rate": t.learning_rate,
        "lr_scheduler_type": t.lr_scheduler_type,
        "weight_decay": t.weight_decay,
        "bf16": t.bf16,
        "fp16": t.fp16,
        "gradient_checkpointing": t.gradient_checkpointing,
        "logging_steps": t.logging_steps,
        "save_strategy": "steps",
        "save_steps": t.save_steps,
        "save_total_limit": t.save_total_limit,
        "seed": t.seed,
        "report_to": "none",
        "remove_unused_columns": False,
        # Holdout eval only needs the loss; never keep [seq x 152k-vocab] logits around.
        "prediction_loss_only": True,
        "optim": "paged_adamw_8bit" if config.model.load_in_4bit else "adamw_torch",
    }
    params = inspect.signature(TrainingArguments.__init__).parameters
    # transformers 5 dropped warmup_ratio; a float warmup_steps < 1 is read as a ratio there.
    if "warmup_ratio" in params:
        kwargs["warmup_ratio"] = t.warmup_ratio
    else:
        kwargs["warmup_steps"] = t.warmup_ratio
    if has_eval:
        # Name changed from evaluation_strategy -> eval_strategy in transformers 4.41.
        key = "eval_strategy" if "eval_strategy" in params else "evaluation_strategy"
        kwargs[key] = "steps"
        kwargs["eval_steps"] = t.eval_steps
        kwargs["load_best_model_at_end"] = True
        kwargs["metric_for_best_model"] = "eval_loss"
        kwargs["greater_is_better"] = False
    if t.gradient_checkpointing:
        kwargs["gradient_checkpointing_kwargs"] = {"use_reentrant": False}
    return TrainingArguments(**kwargs)


def write_loss_curves(log_history: list[dict[str, Any]], out_dir: Path) -> dict[str, Path]:
    """Dump trainer log history to JSON and (if matplotlib is installed) a loss-curve PNG."""
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "loss_history.json"
    json_path.write_text(json.dumps(log_history, indent=2), encoding="utf-8")
    paths = {"json": json_path}
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return paths
    train = [(r["step"], r["loss"]) for r in log_history if "loss" in r and "step" in r]
    held = [(r["step"], r["eval_loss"]) for r in log_history if "eval_loss" in r]
    fig, ax = plt.subplots(figsize=(7, 4))
    if train:
        ax.plot(*zip(*train, strict=True), label="train loss")
    if held:
        ax.plot(*zip(*held, strict=True), marker="o", label="holdout loss")
    ax.set_xlabel("optimizer step")
    ax.set_ylabel("loss")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    png_path = out_dir / "loss_curve.png"
    fig.savefig(png_path, dpi=150)
    plt.close(fig)
    paths["png"] = png_path
    return paths


def run_sft(
    config: SFTConfig,
    *,
    resume: bool = True,
    train_files: list[Path] | None = None,
    max_steps: int | None = None,
) -> dict[str, Any]:
    """Train a LoRA adapter, resuming from the newest checkpoint in output_dir when present."""
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import Trainer, set_seed

    if max_steps is not None:
        config = replace(config, training=replace(config.training, max_steps=max_steps))
    t = config.training
    set_seed(t.seed)
    random.seed(t.seed)

    tokenizer = load_tokenizer(config.model.base_model_name)
    train_tok, held_tok, info = prepare_datasets(config, tokenizer, train_files)
    if not train_tok:
        raise RuntimeError("No training examples left after filtering/tokenization.")
    print(
        f"[sft] train={info['train_examples']} holdout={info['holdout_examples']} "
        f"dropped_over_len={info['dropped_over_max_seq_length']}"
    )

    t.output_dir.mkdir(parents=True, exist_ok=True)
    (t.output_dir / "sft_config.json").write_text(
        json.dumps(asdict(config), indent=2, default=str), encoding="utf-8"
    )
    (t.output_dir / "dataset_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")

    model = load_base_model(config, for_training=True)
    lora = LoraConfig(
        r=config.lora.r,
        lora_alpha=config.lora.lora_alpha,
        lora_dropout=config.lora.lora_dropout,
        target_modules=list(config.lora.target_modules),
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora)
    model.print_trainable_parameters()

    trainer = Trainer(
        model=model,
        args=_training_arguments(config, has_eval=bool(held_tok)),
        train_dataset=_ListDataset(train_tok),
        eval_dataset=_ListDataset(held_tok) if held_tok else None,
        data_collator=_make_collator(tokenizer.pad_token_id),
        callbacks=[_free_cuda_cache_callback()],
    )

    last_ckpt = find_last_checkpoint(t.output_dir) if resume else None
    if last_ckpt:
        print(f"[sft] resuming from {last_ckpt}")
    result = trainer.train(resume_from_checkpoint=last_ckpt)

    final_dir = t.output_dir / "final_adapter"
    trainer.save_model(str(final_dir))
    tokenizer.save_pretrained(str(final_dir))
    curves = write_loss_curves(trainer.state.log_history, t.output_dir)

    summary = {
        "base_model": config.model.base_model_name,
        "final_adapter": str(final_dir),
        "best_checkpoint": trainer.state.best_model_checkpoint,
        "best_holdout_loss": trainer.state.best_metric,
        "global_step": trainer.state.global_step,
        "train_runtime_s": result.metrics.get("train_runtime"),
        "train_loss": result.metrics.get("train_loss"),
        "resumed_from": last_ckpt,
        "loss_curves": {k: str(v) for k, v in curves.items()},
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        **{k: v for k, v in info.items() if k != "holdout_program_ids"},
    }
    (t.output_dir / "train_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return summary


def load_model_for_inference(
    config: SFTConfig, adapter_path: Path | None = None, *, revision: str | None = None
) -> tuple[Any, Any]:
    """Load the base model (LLM_nft) or base + LoRA adapter (LLM_ft) for generation."""
    kwargs = {"revision": revision} if revision else {}
    tokenizer = load_tokenizer(config.model.base_model_name, **kwargs)
    model = load_base_model(config, for_training=False, **kwargs)
    if adapter_path is not None:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, str(adapter_path))
    model.eval()
    return model, tokenizer

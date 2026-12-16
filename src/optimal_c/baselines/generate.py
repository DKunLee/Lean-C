"""Generate ordered M4 candidates with the M2 and M3 inference paths."""

import gc
import subprocess
import tempfile
from pathlib import Path

from optimal_c.data import PreparedRecord
from optimal_c.evaluator import CompilerConfig
from optimal_c.teacher.backends import EmptyModelResponse, create_teacher_backend
from optimal_c.teacher.prompts import build_teacher_messages
from optimal_c.training import SFTConfig, val_eval
from optimal_c.training.sft import load_model_for_inference

from .storage import Incompatible, freeze_json


def lint(record: PreparedRecord, settings: dict, compiler: CompilerConfig) -> str:
    """Only edit the temporary main file. Keep ExeBench dependencies separate."""
    with tempfile.TemporaryDirectory() as tmp:
        source = Path(tmp) / "program.c"
        source.write_text(record.source_code, encoding="utf-8")
        flags = [f"-std={compiler.standard}", *compiler.common_flags]
        if compiler.target:
            flags.append(f"--target={compiler.target}")
        if record.deps_code:
            deps = Path(tmp) / "deps.h"
            deps.write_text(record.deps_code, encoding="utf-8")
            flags.extend(["-include", str(deps)])
        cmd = [
            settings["tool"],
            "--config={}",
            "--fix",
            f"--checks={settings['checks']}",
            str(source),
            "--",
            *flags,
        ]
        result = subprocess.run(
            cmd, check=False, capture_output=True, text=True, timeout=settings["timeout"]
        )
        if result.returncode:
            raise RuntimeError(f"clang-tidy failed on {record.program_id}: {result.stderr[-500:]}")
        return source.read_text(encoding="utf-8")


def candidates(kind, settings, options, compiler, pending, revision_path):
    """Yield one complete program at a time. Infrastructure errors interrupt the run."""
    if kind in ("original", "lint"):
        for _, record in pending:
            yield [record.source_code if kind == "original" else lint(record, settings, compiler)]
        return

    prompt = options["prompt_version"]
    tokens = options["max_new_tokens"]
    if kind == "teacher":
        backend = create_teacher_backend(**settings)
        for _, record in pending:
            texts = []
            for rank in range(options["k"]):
                try:
                    ((text,),) = backend.generate_candidates(
                        [build_teacher_messages(record, prompt)],
                        num_candidates=1,
                        temperature=options["temperature"] if rank else 0.0,
                        top_p=options["top_p"] if rank else 1.0,
                        max_new_tokens=tokens,
                    )
                except EmptyModelResponse:
                    text = ""
                texts.append(text)
            yield texts
        return

    import torch

    cfg = SFTConfig.from_yaml(Path(settings["config"]))
    adapter = Path(settings["adapter"]) if kind == "ft" else None
    model, tokenizer = load_model_for_inference(cfg, adapter, revision=settings.get("revision"))
    try:
        revision = {
            "model": cfg.model.base_model_name,
            "requested": settings.get("revision"),
            "resolved": getattr(getattr(model, "config", None), "_commit_hash", None),
            "tokenizer": getattr(tokenizer, "init_kwargs", {}).get("_commit_hash"),
        }
        pin = settings.get("revision")
        if (
            pin
            and len(pin) == 40
            and (
                revision["resolved"] not in (None, pin) or revision["tokenizer"] not in (None, pin)
            )
        ):
            raise Incompatible("Loaded model/tokenizer differs from the frozen revision")
        freeze_json(revision_path, revision)
        size = settings.get("batch_size", options.get("batch_size", 1))
        sampling = {
            "do_sample": True,
            "temperature": options["temperature"],
            "top_p": options["top_p"],
        }
        for start in range(0, len(pending), size):
            torch.manual_seed(options["seed"] + pending[start][0])
            batch = [record for _, record in pending[start : start + size]]
            texts = [[] for _ in batch]
            for rank in range(options["k"]):
                decoded = val_eval.decode_batch(
                    model, tokenizer, batch, prompt, tokens, sampling if rank else None
                )
                for row, text in zip(texts, decoded, strict=True):
                    row.append(text)
            yield from texts
    finally:
        del model, tokenizer
        gc.collect()
        torch.cuda.empty_cache()

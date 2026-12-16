"""Val-split generation + pinned-compiler scoring for LLM_nft vs LLM_ft checkpoint selection.

Generation (GPU) and scoring (CPU + clang-19) are separate, resumable steps so a Colab
disconnect never loses finished work and scoring can be re-run without regenerating.
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from optimal_c.data import PreparedRecord
from optimal_c.evaluator import CompilerConfig, EvalResult, FailureReason, evaluate_rewrite
from optimal_c.teacher.extract import extract_and_normalize_c_code
from optimal_c.teacher.prompts import build_teacher_messages

from .data import assert_no_test_records, load_prepared_records, read_jsonl

PRE_COMPILE_OR_COMPILE_FAILURES = frozenset(
    {
        FailureReason.EMPTY_OR_INVALID_SOURCE,
        FailureReason.BANNED_CONSTRUCT,
        FailureReason.MULTI_FUNCTION,
        FailureReason.COMPILE_ERROR_O0,
        FailureReason.COMPILE_ERROR_OZ,
    }
)
TEST_FAILURES = frozenset(
    {
        FailureReason.TEST_TIMEOUT,
        FailureReason.TEST_RUNTIME_ERROR,
        FailureReason.TEST_OUTPUT_MISMATCH,
    }
)


def load_val_records(val_files: Iterable[Path], limit: int = 0) -> list[PreparedRecord]:
    """Load val-split programs, refusing any held-out test file or record."""
    files = list(val_files)
    for path in files:
        if "test" in Path(path).name.lower():
            raise ValueError(f"Refusing to load {path}: M3 is val-only (test is reserved for M4).")
    records = list(load_prepared_records(files).values())
    assert_no_test_records(((r.program_id, r.split) for r in records), "val evaluation")
    records.sort(key=lambda r: r.program_id)
    return records[:limit] if limit > 0 else records


def _done_ids(path: Path) -> set[str]:
    if not path.is_file():
        return set()
    return {row["program_id"] for row in read_jsonl(path)}


def decode_batch(
    model: Any,
    tokenizer: Any,
    batch: list[PreparedRecord],
    prompt_version: str,
    max_new_tokens: int,
    generation: dict[str, Any] | None = None,
) -> list[str]:
    """Shared M3/M4 chat decoding. Default to M3 greedy generation."""
    import torch

    tokenizer.padding_side = "left"
    device = next(model.parameters()).device
    prompts = [
        tokenizer.apply_chat_template(
            build_teacher_messages(r, prompt_version),
            tokenize=False,
            add_generation_prompt=True,
        )
        for r in batch
    ]
    enc = tokenizer(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(device)
    with torch.no_grad():
        out = model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            **(generation or {"do_sample": False}),
            pad_token_id=tokenizer.pad_token_id,
        )
    gen = out[:, enc["input_ids"].shape[1] :]
    return tokenizer.batch_decode(gen, skip_special_tokens=True)


def generate_completions(
    model: Any,
    tokenizer: Any,
    records: list[PreparedRecord],
    out_path: Path,
    *,
    max_new_tokens: int = 1024,
    batch_size: int = 4,
    prompt_version: str = "v1",
    system_tag: str = "",
) -> Path:
    """Greedy-decode one rewrite per program, appending each row to `out_path` (resumable)."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done = _done_ids(out_path)
    todo = [r for r in records if r.program_id not in done]
    print(f"[gen] {len(done)} already done, {len(todo)} to generate -> {out_path}")

    for start in range(0, len(todo), batch_size):
        batch = todo[start : start + batch_size]
        texts = decode_batch(model, tokenizer, batch, prompt_version, max_new_tokens)
        with out_path.open("a", encoding="utf-8") as handle:
            for rec, text in zip(batch, texts, strict=True):
                handle.write(
                    json.dumps(
                        {"program_id": rec.program_id, "system": system_tag, "completion": text}
                    )
                    + "\n"
                )
        print(f"[gen] {min(start + batch_size, len(todo))}/{len(todo)}")
    return out_path


def _score_one(args: tuple[PreparedRecord, str, CompilerConfig]) -> tuple[EvalResult, str]:
    record, completion, cfg = args
    code = extract_and_normalize_c_code(completion)
    return evaluate_rewrite(record.to_program_spec(), code, cfg), code


def score_completions(
    records: list[PreparedRecord],
    completions_path: Path,
    compiler_config: CompilerConfig,
    *,
    workers: int = 4,
) -> list[dict[str, Any]]:
    """Evaluate every generated rewrite with the pinned M1 evaluator.

    Programs with no completion row are scored as empty output (a failure), so success@1
    is always computed over the full val set.
    """
    completions = {
        row["program_id"]: row.get("completion", "") for row in read_jsonl(completions_path)
    }
    jobs = [(r, completions.get(r.program_id, ""), compiler_config) for r in records]
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        results = list(pool.map(_score_one, jobs))
    rows = []
    for (record, completion, _cfg), (res, code) in zip(jobs, results, strict=True):
        row = res.to_dict()
        row["generated"] = record.program_id in completions
        row["candidate_code"] = code
        row["raw_completion"] = completion
        rows.append(row)
    return rows


def summarize_scores(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Headline + secondary M3 metrics (failures count as 0 gap reduction)."""

    def metrics(subset: list[dict[str, Any]]) -> dict[str, Any]:
        n = len(subset)
        if n == 0:
            return {"n": 0}
        reasons = [r.get("failure_reason") for r in subset]
        compile_bad = {f.value for f in PRE_COMPILE_OR_COMPILE_FAILURES}
        test_bad = compile_bad | {f.value for f in TEST_FAILURES}
        succ = sum(1 for r in subset if r.get("succeeded"))
        gap = sum(
            float(r.get("relative_gap_reduction") or 0.0) for r in subset if r.get("succeeded")
        )
        return {
            "n": n,
            "success_at_1": succ / n,
            "mean_relative_gap_reduction": gap / n,
            "compile_pass_rate": sum(1 for x in reasons if x not in compile_bad) / n,
            "test_pass_rate": sum(1 for x in reasons if x not in test_bad) / n,
            "smaller_oz_larger_gap_rate": sum(
                1 for x in reasons if x == FailureReason.SMALLER_OZ_LARGER_GAP.value
            )
            / n,
            "failure_taxonomy": dict(Counter(x for x in reasons if x)),
        }

    by_ds: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        by_ds.setdefault(str(r.get("dataset")), []).append(r)
    return {
        "overall": metrics(rows),
        "by_dataset": {k: metrics(v) for k, v in sorted(by_ds.items())},
    }


def write_scores(
    rows: list[dict[str, Any]], summary: dict[str, Any], out_dir: Path, tag: str
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / f"{tag}_scored.jsonl").open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")
    (out_dir / f"{tag}_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


def render_comparison_markdown(summaries: dict[str, dict[str, Any]]) -> str:
    """Markdown table comparing systems (e.g. 1.5B nft vs ft) on the val split."""
    cols = [
        ("success_at_1", "Success@1"),
        ("mean_relative_gap_reduction", "Mean Rel Gap Red"),
        ("test_pass_rate", "Test Pass"),
        ("compile_pass_rate", "Compile Pass"),
        ("smaller_oz_larger_gap_rate", "Smaller-Oz Larger-Gap"),
    ]
    lines = [
        "# M3 Val-Split Evaluation (`LLM_nft` vs `LLM_ft`)",
        "",
        (
            "All numbers on the `val` split only (held-out `test` untouched), scored by the "
            "pinned Clang 19.1.1 x86-64 ELF evaluator. Failures count as 0 gap reduction."
        ),
        "",
        "| System | Split | N | " + " | ".join(label for _k, label in cols) + " |",
        "| :--- | :--- | ---: | " + " | ".join("---:" for _ in cols) + " |",
    ]
    for system, summary in summaries.items():
        groups = [("all", summary["overall"]), *summary.get("by_dataset", {}).items()]
        for split_name, m in groups:
            if not m.get("n"):
                continue
            vals = []
            for key, _label in cols:
                v = m[key]
                vals.append(f"{v:.4f}" if key == "mean_relative_gap_reduction" else f"{v:.2%}")
            lines.append(f"| `{system}` | {split_name} | {m['n']} | " + " | ".join(vals) + " |")
    return "\n".join(lines) + "\n"

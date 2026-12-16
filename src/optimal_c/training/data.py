"""SFT dataset construction: (P, P'_opt) pairs -> chat examples with prompt-masked labels.

The prompt is the exact Stage 2 teacher prompt (`build_teacher_messages`) so the student
sees the same instructions at train and inference time. The target is the full rewritten
C file inside a single ```c fence, matching what `extract_and_normalize_c_code` parses.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from optimal_c.data import PreparedRecord
from optimal_c.teacher.prompts import build_teacher_messages

IGNORE_INDEX = -100


class HeldOutTestAccessError(RuntimeError):
    """Raised when a held-out `test` record reaches M3 training or val-only evaluation."""


def is_test_record(program_id: str, split: str = "") -> bool:
    """True if a record belongs to a held-out test split (ExeBench `test_real` / CodeNet test)."""
    split_l = split.lower()
    if "test" in split_l:
        return True
    parts = program_id.lower().split(":")
    return len(parts) >= 2 and "test" in parts[1]


def assert_no_test_records(records: Iterable[tuple[str, str]], context: str) -> None:
    """Fail loudly if any (program_id, split) pair belongs to a held-out test split."""
    leaked = [pid for pid, split in records if is_test_record(pid, split)]
    if leaked:
        raise HeldOutTestAccessError(
            f"{context}: {len(leaked)} held-out test record(s) found (e.g. {leaked[0]!r}). "
            "Test splits must not be touched until Milestone 4."
        )


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            stripped = line.strip()
            if stripped:
                rows.append(json.loads(stripped))
    return rows


def load_prepared_records(paths: Iterable[Path]) -> dict[str, PreparedRecord]:
    """Load PreparedRecord JSONLs (shards or processed splits) keyed by program_id."""
    records: dict[str, PreparedRecord] = {}
    for path in paths:
        if not Path(path).is_file():
            raise FileNotFoundError(f"PreparedRecord JSONL not found: {path}")
        for row in read_jsonl(path):
            rec = PreparedRecord.from_dict(row)
            records.setdefault(rec.program_id, rec)
    return records


def load_reference_shards(shards_dir: Path) -> dict[str, PreparedRecord]:
    paths = sorted(Path(shards_dir).glob("shard_*.jsonl"))
    if not paths:
        raise FileNotFoundError(f"No shard_*.jsonl reference files in {shards_dir}")
    return load_prepared_records(paths)


def format_target(code: str) -> str:
    """Assistant target: the full rewritten C file inside one ```c fence."""
    return f"```c\n{code.strip()}\n```"


@dataclass(frozen=True)
class SFTExample:
    program_id: str
    dataset: str
    group_id: str
    messages: tuple[dict[str, str], ...]
    target: str


@dataclass
class PairLoadStats:
    rows_read: int = 0
    skipped_not_succeeded: int = 0
    skipped_empty_code: int = 0
    skipped_duplicate: int = 0
    skipped_missing_reference: int = 0
    examples: int = 0
    by_dataset: dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return dict(self.__dict__)


def build_sft_examples(
    pair_rows: Iterable[dict[str, Any]],
    references: dict[str, PreparedRecord],
    *,
    prompt_version: str = "v1",
) -> tuple[list[SFTExample], PairLoadStats]:
    """Join filtered pairs with their reference PreparedRecord and build chat examples.

    Uses the normalized `candidate_code` (what the evaluator verified) when present.
    Keeps at most one pair per program_id (first occurrence wins).
    """
    stats = PairLoadStats()
    examples: list[SFTExample] = []
    seen: set[str] = set()
    for row in pair_rows:
        stats.rows_read += 1
        if row.get("succeeded") is False:
            stats.skipped_not_succeeded += 1
            continue
        pid = str(row.get("program_id", ""))
        code = (row.get("candidate_code") or row.get("rewritten_code") or "").strip()
        if not pid or not code:
            stats.skipped_empty_code += 1
            continue
        if pid in seen:
            stats.skipped_duplicate += 1
            continue
        record = references.get(pid)
        if record is None:
            stats.skipped_missing_reference += 1
            continue
        seen.add(pid)
        examples.append(
            SFTExample(
                program_id=pid,
                dataset=record.dataset,
                group_id=record.source_group_id or pid,
                messages=tuple(build_teacher_messages(record, prompt_version)),
                target=format_target(code),
            )
        )
        stats.by_dataset[record.dataset] = stats.by_dataset.get(record.dataset, 0) + 1

    assert_no_test_records(
        ((ex.program_id, references[ex.program_id].split) for ex in examples), "SFT training data"
    )
    stats.examples = len(examples)
    return examples, stats


def load_sft_examples(
    train_files: Iterable[Path],
    shards_dir: Path,
    *,
    prompt_version: str = "v1",
) -> tuple[list[SFTExample], PairLoadStats]:
    rows: list[dict[str, Any]] = []
    for path in train_files:
        if not Path(path).is_file():
            raise FileNotFoundError(f"SFT training file not found: {path}")
        rows.extend(read_jsonl(path))
    return build_sft_examples(
        rows, load_reference_shards(shards_dir), prompt_version=prompt_version
    )


def _bucket(key: str, seed: int) -> float:
    digest = hashlib.sha256(f"{seed}:{key}".encode()).hexdigest()
    return int(digest[:12], 16) / float(16**12)


def split_holdout(
    examples: list[SFTExample], fraction: float, seed: int = 42
) -> tuple[list[SFTExample], list[SFTExample]]:
    """Deterministic group-aware holdout (same CodeNet problem never straddles the split)."""
    if fraction <= 0:
        return list(examples), []
    train = [ex for ex in examples if _bucket(ex.group_id, seed) >= fraction]
    held = [ex for ex in examples if _bucket(ex.group_id, seed) < fraction]
    return train, held


def tokenize_example(
    tokenizer: Any,
    messages: Iterable[dict[str, str]],
    target: str,
    max_seq_length: int,
) -> dict[str, list[int]] | None:
    """Tokenize with the chat template, masking every prompt token out of the loss.

    Returns None when the full example exceeds `max_seq_length` (never truncate targets:
    a cut-off C file would teach the model to emit uncompilable code).
    """
    msgs = list(messages)
    prompt_text = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    full_text = tokenizer.apply_chat_template(
        [*msgs, {"role": "assistant", "content": target}], tokenize=False
    )
    if not full_text.startswith(prompt_text):
        raise ValueError("Chat template output does not start with the generation prompt.")

    prompt_ids = tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
    full_ids = tokenizer(full_text, add_special_tokens=False)["input_ids"]
    if full_ids[: len(prompt_ids)] != prompt_ids:
        # Tokenization merged across the boundary; fall back to concatenation.
        completion_ids = tokenizer(full_text[len(prompt_text) :], add_special_tokens=False)[
            "input_ids"
        ]
        full_ids = prompt_ids + completion_ids
    if len(full_ids) > max_seq_length:
        return None

    labels = [IGNORE_INDEX] * len(prompt_ids) + full_ids[len(prompt_ids) :]
    return {"input_ids": full_ids, "attention_mask": [1] * len(full_ids), "labels": labels}


def pad_batch(
    features: list[dict[str, list[int]]], pad_token_id: int
) -> dict[str, list[list[int]]]:
    """Right-pad a batch of tokenized examples (labels padded with IGNORE_INDEX)."""
    width = max(len(f["input_ids"]) for f in features)
    out: dict[str, list[list[int]]] = {"input_ids": [], "attention_mask": [], "labels": []}
    for f in features:
        pad = width - len(f["input_ids"])
        out["input_ids"].append(f["input_ids"] + [pad_token_id] * pad)
        out["attention_mask"].append(f["attention_mask"] + [0] * pad)
        out["labels"].append(f["labels"] + [IGNORE_INDEX] * pad)
    return out

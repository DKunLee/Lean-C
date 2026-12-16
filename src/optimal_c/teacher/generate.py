"""Stratified pilot slicing and crash-safe resumable teacher rewrite generation."""

from __future__ import annotations

import fcntl
import json
import random
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

from optimal_c.data import PreparedRecord
from optimal_c.teacher.extract import extract_and_normalize_c_code
from optimal_c.teacher.prompts import build_teacher_messages
from optimal_c.teacher.types import RawCandidateRow, TeacherBackend, TeacherConfig


def select_stratified_pilot_slice(
    records: list[PreparedRecord],
    pilot_size: int = 200,
    seed: int = 42,
) -> list[PreparedRecord]:
    """Deterministically sample `pilot_size` records balanced across (dataset, gap_bucket) strata."""
    if pilot_size < 0:
        raise ValueError(f"pilot_size must be >= 0, got {pilot_size}.")
    if pilot_size == 0 or not records:
        return []
    if len(records) <= pilot_size:
        return sorted(records, key=lambda r: r.program_id)

    strata: dict[tuple[str, str], list[PreparedRecord]] = defaultdict(list)
    for rec in records:
        strata[(rec.dataset, rec.gap_bucket)].append(rec)

    rng = random.Random(seed)
    ordered_keys = sorted(strata.keys())
    queues: dict[tuple[str, str], list[PreparedRecord]] = {}
    for key in ordered_keys:
        group = sorted(strata[key], key=lambda r: r.program_id)
        rng.shuffle(group)
        queues[key] = group

    selected: list[PreparedRecord] = []
    positions: dict[tuple[str, str], int] = {key: 0 for key in ordered_keys}
    while len(selected) < pilot_size:
        progressed = False
        for key in ordered_keys:
            pos = positions[key]
            group = queues[key]
            if pos < len(group):
                selected.append(group[pos])
                positions[key] = pos + 1
                progressed = True
                if len(selected) >= pilot_size:
                    break
        if not progressed:
            break

    selected.sort(key=lambda r: r.program_id)
    return selected


def _scan_existing_candidates(output_path: Path, num_candidates: int) -> dict[str, set[int]]:
    """Scan existing valid RawCandidateRow lines in `output_path` for crash-safe resume."""
    existing: dict[str, set[int]] = defaultdict(set)
    if not output_path.is_file():
        return existing

    with output_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            stripped = line.strip()
            if not stripped:
                continue
            try:
                parsed = json.loads(stripped)
                row = RawCandidateRow.from_dict(parsed)
            except (json.JSONDecodeError, ValueError, TypeError):
                continue
            if not row.rewritten_code.strip():
                continue
            if 0 <= row.candidate_index < num_candidates:
                existing[row.program_id].add(row.candidate_index)
    return existing


def _append_locked_lines(output_path: Path, lines: list[str]) -> None:
    """Append JSONL lines to `output_path` under an exclusive advisory file lock."""
    if not lines:
        return
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("a+b") as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        try:
            handle.seek(0, 2)
            if handle.tell() > 0:
                handle.seek(-1, 2)
                if handle.read(1) != b"\n":
                    handle.write(b"\n")
            for line in lines:
                handle.write(line.encode("utf-8"))
                handle.write(b"\n")
            handle.flush()
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def generate_shard_rewrites(
    shard_records: list[PreparedRecord],
    shard_id: int,
    backend: TeacherBackend,
    *,
    provider: str,
    model: str,
    teacher_license: str,
    config: TeacherConfig,
    output_path: Path,
    num_candidates: int | None = None,
    batch_size: int = 16,
    resume: bool = True,
) -> dict[str, Any]:
    """Resumably generate normalized raw teacher candidates into `output_path`."""
    if shard_id < 0:
        raise ValueError(f"shard_id must be >= 0, got {shard_id}.")
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}.")

    k = config.num_candidates if num_candidates is None else int(num_candidates)
    if k < 1:
        raise ValueError(f"num_candidates must be >= 1, got {k}.")

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    norm_license = teacher_license.strip().lower()
    started = time.monotonic()

    if resume:
        existing_map = _scan_existing_candidates(out_path, k)
    else:
        existing_map = {}
        out_path.write_text("", encoding="utf-8")

    all_indices = set(range(k))
    skipped_existing = 0
    pending: list[tuple[PreparedRecord, set[int]]] = []
    for rec in shard_records:
        have = existing_map.get(rec.program_id, set())
        missing = all_indices - have
        if not missing:
            skipped_existing += 1
        else:
            pending.append((rec, missing))

    rows_written = 0
    generated_programs = 0

    for offset in range(0, len(pending), batch_size):
        chunk = pending[offset : offset + batch_size]
        messages_batch = [
            build_teacher_messages(rec, prompt_version=config.prompt_version)
            for rec, _missing in chunk
        ]
        batch_t0 = time.monotonic()
        raw_batch = backend.generate_candidates(
            messages_batch,
            num_candidates=k,
            temperature=config.temperature,
            top_p=config.top_p,
            max_new_tokens=config.max_new_tokens,
        )
        batch_elapsed = time.monotonic() - batch_t0
        if len(raw_batch) != len(chunk):
            raise RuntimeError(
                f"Backend returned {len(raw_batch)} response lists for batch of size {len(chunk)}."
            )
        per_cand_seconds = round(batch_elapsed / max(1, len(chunk) * k), 6)

        serialized_lines: list[str] = []
        for (rec, missing_indices), candidates in zip(chunk, raw_batch, strict=True):
            generated_programs += 1
            for cand_idx in sorted(missing_indices):
                raw_text = candidates[cand_idx] if cand_idx < len(candidates) else ""
                cleaned_code = extract_and_normalize_c_code(raw_text)
                row = RawCandidateRow(
                    program_id=rec.program_id,
                    shard_id=shard_id,
                    dataset=rec.dataset,
                    teacher_provider=provider,
                    teacher_model=model,
                    teacher_license=norm_license,
                    prompt_version=config.prompt_version,
                    original_code=rec.source_code,
                    rewritten_code=cleaned_code,
                    candidate_index=cand_idx,
                    generation_seconds=per_cand_seconds,
                )
                serialized_lines.append(json.dumps(row.to_dict(), sort_keys=True))
                rows_written += 1

        _append_locked_lines(out_path, serialized_lines)

    return {
        "shard_id": shard_id,
        "provider": provider,
        "model": model,
        "teacher_license": norm_license,
        "total_shard_records": len(shard_records),
        "skipped_existing_programs": skipped_existing,
        "generated_programs": generated_programs,
        "rows_written": rows_written,
        "num_candidates": k,
        "elapsed_seconds": round(time.monotonic() - started, 4),
        "output_path": str(out_path),
    }

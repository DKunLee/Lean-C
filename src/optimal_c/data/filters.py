"""Normalization, candidate filtering, quartile bucketing, and cross-split deduplication."""

from __future__ import annotations

import hashlib
import re
from collections import defaultdict
from collections.abc import Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from typing import TYPE_CHECKING, Any

from optimal_c.data.models import FilterDropCounts, PreparedRecord

if TYPE_CHECKING:
    from optimal_c.evaluator import CompilerConfig, ProgramSpec

_WHITESPACE_RE = re.compile(r"\s+")


def strip_c_comments(source_code: str) -> str:
    """Strip C /* ... */ and // ... comments while preserving string and char literals."""
    out: list[str] = []
    n = len(source_code)
    i = 0
    while i < n:
        ch = source_code[i]
        if ch in ('"', "'"):
            quote = ch
            out.append(ch)
            i += 1
            while i < n:
                c = source_code[i]
                out.append(c)
                i += 1
                if c == "\\" and i < n:
                    out.append(source_code[i])
                    i += 1
                elif c == quote:
                    break
            continue

        if ch == "/" and i + 1 < n and source_code[i + 1] == "/":
            out.append(" ")
            i += 2
            while i < n and source_code[i] != "\n":
                i += 1
            continue

        if ch == "/" and i + 1 < n and source_code[i + 1] == "*":
            out.append(" ")
            i += 2
            while i + 1 < n and not (source_code[i] == "*" and source_code[i + 1] == "/"):
                i += 1
            i = i + 2 if i + 1 < n else n
            continue

        out.append(ch)
        i += 1

    return "".join(out)


def normalize_c_for_dedup(source_code: str) -> str:
    """Normalize C source code by stripping comments and collapsing whitespace runs."""
    stripped = strip_c_comments(source_code)
    return _WHITESPACE_RE.sub(" ", stripped).strip()


def _dedup_hash(source_code: str) -> str:
    normalized = normalize_c_for_dedup(source_code)
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def estimate_token_count(source_code: str) -> int:
    """Estimate token count conservatively using whitespace words and character length."""
    return max(len(source_code.split()), (len(source_code) + 3) // 4)


def assign_gap_buckets(records: list[PreparedRecord]) -> list[PreparedRecord]:
    """Compute per-dataset gap_bytes quartiles (q0..q3) and populate gap_bucket."""
    if not records:
        return []

    by_dataset: dict[str, list[int]] = defaultdict(list)
    for rec in records:
        by_dataset[rec.dataset].append(rec.gap_bytes)

    thresholds: dict[str, tuple[int, int, int]] = {}
    for dataset, gaps in by_dataset.items():
        sorted_gaps = sorted(gaps)
        n = len(sorted_gaps)
        q1 = sorted_gaps[((n - 1) * 1) // 4]
        q2 = sorted_gaps[((n - 1) * 2) // 4]
        q3 = sorted_gaps[((n - 1) * 3) // 4]
        thresholds[dataset] = (q1, q2, q3)

    updated: list[PreparedRecord] = []
    for rec in records:
        q1, q2, q3 = thresholds[rec.dataset]
        if rec.gap_bytes <= q1:
            bucket = "q0"
        elif rec.gap_bytes <= q2:
            bucket = "q1"
        elif rec.gap_bytes <= q3:
            bucket = "q2"
        else:
            bucket = "q3"
        if rec.gap_bucket == bucket:
            updated.append(rec)
        else:
            updated.append(replace(rec, gap_bucket=bucket))
    return updated


def _split_priority(split_name: str) -> tuple[int, str]:
    lower = split_name.lower()
    if "test" in lower:
        return (0, split_name)
    if "val" in lower:
        return (1, split_name)
    if "train" in lower:
        return (2, split_name)
    return (3, split_name)


def deduplicate_across_splits(
    splits: dict[str, list[PreparedRecord]],
) -> tuple[dict[str, list[PreparedRecord]], dict[str, int]]:
    """Enforce zero exact/normalized overlap across splits with priority test > val > train.

    Preserves surviving PreparedRecord instances without mutating gap_bucket across splits.
    """
    seen_hashes: set[str] = set()
    kept_by_split: dict[str, list[PreparedRecord]] = {}
    dropped_by_split: dict[str, int] = {}

    for split_name in sorted(splits.keys(), key=_split_priority):
        kept: list[PreparedRecord] = []
        dropped = 0
        for rec in splits[split_name]:
            code_hash = _dedup_hash(rec.source_code)
            if code_hash in seen_hashes:
                dropped += 1
                continue
            seen_hashes.add(code_hash)
            kept.append(rec)
        kept_by_split[split_name] = kept
        dropped_by_split[split_name] = dropped

    cleaned_splits = {split_name: kept_by_split[split_name] for split_name in splits}
    ordered_drops = {split_name: dropped_by_split[split_name] for split_name in splits}
    return cleaned_splits, ordered_drops


def _classify_failure_reason(failure_reason: Any) -> str:
    """Map evaluator FailureReason (or enum/string) to a FilterDropCounts bucket name."""
    from optimal_c.evaluator import FailureReason

    mapping = {
        FailureReason.EMPTY_OR_INVALID_SOURCE: "dropped_status_or_missing_io",
        FailureReason.BANNED_CONSTRUCT: "dropped_banned_construct",
        FailureReason.MULTI_FUNCTION: "dropped_not_single_function",
        FailureReason.COMPILE_ERROR_O0: "dropped_compile_fail",
        FailureReason.COMPILE_ERROR_OZ: "dropped_compile_fail",
        FailureReason.TEST_TIMEOUT: "dropped_test_fail_or_nondeterministic",
        FailureReason.TEST_RUNTIME_ERROR: "dropped_test_fail_or_nondeterministic",
        FailureReason.TEST_OUTPUT_MISMATCH: "dropped_test_fail_or_nondeterministic",
    }
    return mapping.get(failure_reason, "dropped_compile_fail")


def _has_valid_harness_and_io(spec: ProgramSpec) -> bool:
    """Validate that spec specifies a supported harness with non-empty test cases."""
    if not spec.source_code or not spec.source_code.strip():
        return False
    if spec.harness_type == "stdio":
        return bool(spec.stdio_tests)
    if spec.harness_type == "exebench":
        return bool(spec.exebench_io_pairs) and bool(
            spec.exe_wrapper_code and spec.exe_wrapper_code.strip()
        )
    return False


def _evaluate_candidate(
    spec: ProgramSpec,
    split: str,
    config: CompilerConfig,
    max_tokens: int,
    source_group_id: str,
) -> tuple[str, PreparedRecord | None, str]:
    """Run all stateless filter checks on a single candidate.

    Returns (outcome, record_or_none, dedup_hash).
    outcome is "accepted" or one of the FilterDropCounts dropped_* field names.
    """
    from optimal_c.evaluator import check_banned_constructs, measure_original_program

    if not _has_valid_harness_and_io(spec):
        return ("dropped_status_or_missing_io", None, "")

    if max_tokens > 0 and estimate_token_count(spec.source_code) > max_tokens:
        return ("dropped_token_cap", None, "")

    if check_banned_constructs(spec.source_code, config) is not None:
        return ("dropped_banned_construct", None, "")

    baseline, failure_reason, _detail = measure_original_program(spec, config)
    if baseline is None:
        return (_classify_failure_reason(failure_reason), None, "")

    if baseline.gap_bytes <= 0:
        return ("dropped_non_positive_gap", None, "")

    code_hash = _dedup_hash(spec.source_code)
    record = PreparedRecord(
        program_id=spec.program_id,
        dataset=spec.dataset,
        split=split,
        source_code=spec.source_code,
        harness_type=spec.harness_type,
        o0_text_bytes=baseline.o0.text_bytes,
        oz_text_bytes=baseline.oz.text_bytes,
        gap_bytes=baseline.gap_bytes,
        gap_bucket="q0",
        o0_rodata_bytes=baseline.o0.rodata_bytes,
        o0_data_bytes=baseline.o0.data_bytes,
        stdio_tests=spec.stdio_tests,
        deps_code=spec.deps_code,
        exe_wrapper_code=spec.exe_wrapper_code,
        exebench_io_pairs=spec.exebench_io_pairs,
        source_group_id=source_group_id,
    )
    return ("accepted", record, code_hash)


def _pull_batch(cand_iter: Iterator[ProgramSpec], limit: int) -> list[ProgramSpec]:
    batch: list[ProgramSpec] = []
    for _ in range(limit):
        try:
            batch.append(next(cand_iter))
        except StopIteration:
            break
    return batch


def filter_split_candidates(
    candidates: Iterable[ProgramSpec],
    split: str,
    config: CompilerConfig,
    max_tokens: int = 2048,
    max_accepted: int = 0,
    workers: int = 1,
    *,
    pre_dropped_missing_io: int = 0,
    source_groups: dict[str, str] | None = None,
    exclude_hashes: set[str] | None = None,
    cross_split_drops_out: list[int] | None = None,
) -> tuple[list[PreparedRecord], FilterDropCounts]:
    """Filter candidate ProgramSpecs with exact stage-by-stage drop accounting.

    Preserves deterministic input order even when ``workers > 1`` and stops early
    as soon as ``max_accepted > 0`` and ``len(accepted) >= max_accepted``.
    """
    if workers < 1:
        raise ValueError(f"workers must be >= 1, got {workers}.")
    if pre_dropped_missing_io < 0:
        raise ValueError(
            f"pre_dropped_missing_io must be >= 0, got {pre_dropped_missing_io}."
        )

    counts: dict[str, int] = {
        "raw_seen": pre_dropped_missing_io,
        "dropped_status_or_missing_io": pre_dropped_missing_io,
        "dropped_token_cap": 0,
        "dropped_banned_construct": 0,
        "dropped_not_single_function": 0,
        "dropped_compile_fail": 0,
        "dropped_test_fail_or_nondeterministic": 0,
        "dropped_non_positive_gap": 0,
        "dropped_duplicate": 0,
        "accepted": 0,
    }
    accepted: list[PreparedRecord] = []
    seen_hashes: set[str] = set()
    excluded = exclude_hashes or set()
    cross_split_drops = 0
    group_map = source_groups or {}

    def _get_group(spec: ProgramSpec) -> str:
        return group_map.get(spec.program_id, getattr(spec, "source_group_id", ""))

    def _record_result(outcome: str, record: PreparedRecord | None, code_hash: str) -> None:
        nonlocal cross_split_drops
        counts["raw_seen"] += 1
        if outcome != "accepted" or record is None:
            counts[outcome] += 1
            return
        if code_hash in excluded:
            counts["dropped_duplicate"] += 1
            cross_split_drops += 1
            return
        if code_hash in seen_hashes:
            counts["dropped_duplicate"] += 1
            return
        seen_hashes.add(code_hash)
        accepted.append(record)
        counts["accepted"] += 1

    def _reached_cap() -> bool:
        return max_accepted > 0 and len(accepted) >= max_accepted

    if workers == 1:
        if not _reached_cap():
            for spec in candidates:
                outcome, record, code_hash = _evaluate_candidate(
                    spec, split, config, max_tokens, _get_group(spec)
                )
                _record_result(outcome, record, code_hash)
                if _reached_cap():
                    break
    else:
        batch_size = max(workers * 2, 8)
        cand_iter = iter(candidates)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            while not _reached_cap():
                cur_batch_size = (
                    min(batch_size, max_accepted - len(accepted))
                    if max_accepted > 0
                    else batch_size
                )
                batch = _pull_batch(cand_iter, cur_batch_size)
                if not batch:
                    break
                futures = [
                    pool.submit(
                        _evaluate_candidate,
                        spec,
                        split,
                        config,
                        max_tokens,
                        _get_group(spec),
                    )
                    for spec in batch
                ]
                for fut in futures:
                    if _reached_cap():
                        break
                    outcome, record, code_hash = fut.result()
                    _record_result(outcome, record, code_hash)

    if cross_split_drops_out is not None:
        cross_split_drops_out.append(cross_split_drops)

    bucketed_accepted = assign_gap_buckets(accepted)
    drop_counts = FilterDropCounts(**counts)
    return bucketed_accepted, drop_counts

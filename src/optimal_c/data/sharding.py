"""Stratified N-way sharding and JSONL/manifest export utilities."""

from __future__ import annotations

import copy
import hashlib
import json
import random
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from optimal_c.data.models import PreparedRecord


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _write_jsonl(records: list[PreparedRecord], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec.to_dict(), sort_keys=True) + "\n")


def _summarize_shard(shard_id: int, records: list[PreparedRecord]) -> dict[str, Any]:
    by_dataset = Counter(r.dataset for r in records)
    by_gap_bucket = Counter(r.gap_bucket for r in records)
    by_stratum = Counter(f"{r.dataset}:{r.gap_bucket}" for r in records)
    gaps = [r.gap_bytes for r in records]
    return {
        "shard_id": shard_id,
        "count": len(records),
        "by_dataset": dict(sorted(by_dataset.items())),
        "by_gap_bucket": dict(sorted(by_gap_bucket.items())),
        "by_stratum": dict(sorted(by_stratum.items())),
        "mean_gap_bytes": round(statistics.mean(gaps), 4) if gaps else 0.0,
        "median_gap_bytes": float(statistics.median(gaps)) if gaps else 0.0,
        "min_gap_bytes": min(gaps) if gaps else 0,
        "max_gap_bytes": max(gaps) if gaps else 0,
    }


def build_stratified_shards(
    train_records: list[PreparedRecord],
    num_shards: int = 5,
    seed: int = 42,
) -> tuple[dict[int, list[PreparedRecord]], dict[str, Any]]:
    """Partition training records into balanced shards stratified by (dataset, gap_bucket).

    Each stratum is sorted by program_id, deterministically shuffled with ``seed``, and
    assigned round-robin with a continuous cursor so per-stratum, per-dataset, and total
    shard counts each differ by at most 1 item across all shards.
    """
    if num_shards < 1:
        raise ValueError(f"num_shards must be >= 1, got {num_shards}.")

    strata: dict[tuple[str, str], list[PreparedRecord]] = defaultdict(list)
    for rec in train_records:
        strata[(rec.dataset, rec.gap_bucket)].append(rec)

    shards: dict[int, list[PreparedRecord]] = {i: [] for i in range(num_shards)}
    rng = random.Random(seed)
    cursor = 0

    for key in sorted(strata.keys()):
        group = sorted(strata[key], key=lambda r: r.program_id)
        rng.shuffle(group)
        for rec in group:
            shards[cursor % num_shards].append(rec)
            cursor += 1

    # Sort each shard deterministically by program_id for stable diffs/reproducibility
    for shard_records in shards.values():
        shard_records.sort(key=lambda r: r.program_id)

    manifest_stats: dict[str, Any] = {
        "num_shards": num_shards,
        "seed": seed,
        "total_records": len(train_records),
        "stratify_by": ["dataset", "gap_bucket"],
        "shards": {
            str(shard_id): _summarize_shard(shard_id, shards[shard_id])
            for shard_id in range(num_shards)
        },
    }
    return shards, manifest_stats


def export_shards_and_splits(
    splits: dict[str, list[PreparedRecord]],
    shards: dict[int, list[PreparedRecord]],
    processed_dir: Path,
    shards_dir: Path,
    filter_report: dict[str, Any],
    shard_manifest: dict[str, Any],
) -> None:
    """Write processed split JSONLs, stratified shard JSONLs, and JSON reports/manifests."""
    processed_dir = Path(processed_dir)
    shards_dir = Path(shards_dir)
    processed_dir.mkdir(parents=True, exist_ok=True)
    shards_dir.mkdir(parents=True, exist_ok=True)

    for split_name in sorted(splits.keys()):
        _write_jsonl(splits[split_name], processed_dir / f"{split_name}.jsonl")

    enriched_manifest = copy.deepcopy(shard_manifest)
    enriched_manifest.setdefault("files", {})
    shards_section = enriched_manifest.setdefault("shards", {})

    for shard_id in sorted(shards.keys()):
        shard_path = shards_dir / f"shard_{shard_id}.jsonl"
        _write_jsonl(shards[shard_id], shard_path)
        sha256 = _sha256_file(shard_path)
        file_entry = {
            "filename": shard_path.name,
            "path": str(shard_path),
            "count": len(shards[shard_id]),
            "sha256": sha256,
        }
        enriched_manifest["files"][f"shard_{shard_id}"] = file_entry
        if str(shard_id) not in shards_section:
            shards_section[str(shard_id)] = _summarize_shard(shard_id, shards[shard_id])
        shards_section[str(shard_id)]["sha256"] = sha256
        shards_section[str(shard_id)]["filename"] = shard_path.name

    filter_report_path = processed_dir / "filter_report.json"
    filter_report_path.write_text(
        json.dumps(filter_report, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    shard_manifest_path = processed_dir / "shard_manifest.json"
    shard_manifest_path.write_text(
        json.dumps(enriched_manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

"""Stage 1 CLI: prepare filtered ExeBench/CodeNet splits and stratified teacher shards."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile
from dataclasses import replace
from pathlib import Path
from typing import Any

import yaml

from optimal_c.data import (
    FilterDropCounts,
    LoaderStats,
    PreparedRecord,
    assign_gap_buckets,
    build_stratified_shards,
    deduplicate_across_splits,
    export_shards_and_splits,
    filter_split_candidates,
    iter_codenet_programs,
    iter_exebench_programs,
    normalize_c_for_dedup,
)

DETERMINISM_FIELDS = ("o0_text", "oz_text", "rodata", "data", "oz_rodata", "oz_data")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/data.yaml"),
        help="Path to data preparation YAML config.",
    )
    parser.add_argument(
        "--compiler-config",
        type=Path,
        default=Path("configs/compiler.yaml"),
        help="Path to fixed-compiler YAML config.",
    )
    parser.add_argument(
        "--num-shards",
        type=int,
        default=None,
        help="Number of stratified training shards to export (overrides config, default 5).",
    )
    parser.add_argument(
        "--max-train-per-dataset",
        type=int,
        default=None,
        help="Maximum accepted training programs per dataset (overrides config, 0 = uncapped).",
    )
    parser.add_argument(
        "--max-eval-per-dataset",
        type=int,
        default=None,
        help="Maximum accepted val/test programs per dataset (overrides config, 0 = uncapped).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=4,
        help="Number of parallel worker threads for compiler/test filtering.",
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        choices=("exebench", "codenet"),
        default=["exebench", "codenet"],
        help="Datasets to include in preparation.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Random seed for stratified sharding (overrides config).",
    )
    parser.add_argument(
        "--no-download",
        action="store_true",
        help="Disable remote downloads and read only from local raw_dir caches.",
    )
    parser.add_argument(
        "--verify-determinism",
        type=int,
        default=0,
        metavar="N",
        help="Measure N programs (>=50 for M01-AC1) and write/compare byte-identical ELF sizes.",
    )
    parser.add_argument(
        "--determinism-out",
        type=Path,
        default=Path("data/processed/determinism_report.json"),
        help="Output JSON path for --verify-determinism measurements.",
    )
    parser.add_argument(
        "--compare-determinism",
        type=Path,
        default=None,
        help="Optional reference determinism JSON report to assert 100%% byte-identical sizes.",
    )
    parser.add_argument(
        "--verify-input",
        type=Path,
        default=None,
        help="Optional JSONL of PreparedRecords to measure during --verify-determinism.",
    )
    return parser.parse_args(argv)


def _load_yaml(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Data config file not found: {path}")
    with path.open("r", encoding="utf-8") as f:
        loaded = yaml.safe_load(f)
    if not isinstance(loaded, dict):
        raise ValueError(f"Data config file {path} must contain a YAML mapping.")  # noqa: TRY004
    return loaded


def _load_compiler_config(path: Path) -> Any:
    from optimal_c.evaluator import CompilerConfig

    if not path.exists():
        raise FileNotFoundError(f"Compiler config file not found: {path}")
    return CompilerConfig.from_yaml(path)


def _load_records_from_jsonl(path: Path) -> list[PreparedRecord]:
    records: list[PreparedRecord] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            stripped = line.strip()
            if not stripped:
                continue
            records.append(PreparedRecord.from_dict(json.loads(stripped)))
    return records


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".tmp_", suffix=".json", dir=path.parent)
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(json.dumps(payload, indent=2, sort_keys=True) + "\n")
        tmp_path.replace(path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def _paths_refer_to_same_file(a: Path, b: Path) -> bool:
    if a.resolve() == b.resolve():
        return True
    if a.exists() and b.exists():
        return os.path.samefile(a, b)
    return False


def _measurement_dict(spec: Any, baseline: Any) -> dict[str, Any]:
    return {
        "program_id": spec.program_id,
        "dataset": spec.dataset,
        "o0_text": baseline.o0.text_bytes,
        "oz_text": baseline.oz.text_bytes,
        "rodata": baseline.o0.rodata_bytes,
        "data": baseline.o0.data_bytes,
        "oz_rodata": baseline.oz.rodata_bytes,
        "oz_data": baseline.oz.data_bytes,
        "gap_bytes": baseline.gap_bytes,
    }


def _collect_local_specs(processed_dir: Path, target_n: int) -> list[Any]:
    specs: list[Any] = []
    if not processed_dir.exists():
        return specs
    for jsonl_path in sorted(processed_dir.glob("*.jsonl")):
        for rec in _load_records_from_jsonl(jsonl_path):
            specs.append(rec.to_program_spec())
            if len(specs) >= target_n:
                return specs
    return specs


def _measure_verify_input(
    verify_input: Path,
    target_n: int,
    compiler_config: Any,
) -> list[dict[str, Any]]:
    from optimal_c.evaluator import measure_original_program

    measurements: list[dict[str, Any]] = []
    seen_pids: set[str] = set()
    for rec in _load_records_from_jsonl(verify_input):
        if len(measurements) >= target_n:
            break
        spec = rec.to_program_spec()
        if spec.program_id in seen_pids:
            continue
        seen_pids.add(spec.program_id)
        baseline, reason, detail = measure_original_program(spec, compiler_config)
        if baseline is None:
            raise RuntimeError(
                f"Failed to measure program '{spec.program_id}' from {verify_input}: "
                f"reason={reason}, detail={detail}"
            )
        measurements.append(_measurement_dict(spec, baseline))

    if len(measurements) < target_n:
        raise RuntimeError(
            f"Determinism verification requested {target_n} programs from {verify_input}, "
            f"but only {len(measurements)} succeeded."
        )
    return measurements


def _resolve_loader_split(ds_cfg: dict[str, Any], split: str) -> str:
    ds_splits_cfg = ds_cfg.get("splits", {})
    if isinstance(ds_splits_cfg, dict):
        return str(ds_splits_cfg.get(split, split))
    return split


def _measure_from_processed_or_streams(
    args: argparse.Namespace,
    data_cfg: dict[str, Any],
    compiler_config: Any,
    target_n: int,
) -> list[dict[str, Any]]:
    from optimal_c.evaluator import measure_original_program

    processed_dir = Path(data_cfg.get("splits", {}).get("output_dir", "data/processed"))
    measurements: list[dict[str, Any]] = []
    seen_pids: set[str] = set()

    def _try_measure(spec: Any) -> None:
        if spec.program_id in seen_pids:
            return
        seen_pids.add(spec.program_id)
        baseline, _reason, _detail = measure_original_program(spec, compiler_config)
        if baseline is not None:
            measurements.append(_measurement_dict(spec, baseline))

    for spec in _collect_local_specs(processed_dir, target_n):
        if len(measurements) >= target_n:
            break
        _try_measure(spec)

    if len(measurements) < target_n:
        datasets_cfg = data_cfg.get("datasets", {})
        download = not args.no_download
        for ds_name in args.datasets:
            if len(measurements) >= target_n:
                break
            ds_cfg = datasets_cfg.get(ds_name, {})
            raw_dir = Path(ds_cfg.get("raw_dir", f"data/raw/{ds_name}"))
            loader_split = _resolve_loader_split(ds_cfg, "train")
            stream = (
                iter_codenet_programs(loader_split, raw_dir=raw_dir, download=download)
                if ds_name == "codenet"
                else iter_exebench_programs(loader_split, raw_dir=raw_dir, download=download)
            )
            for spec in stream:
                if len(measurements) >= target_n:
                    break
                _try_measure(spec)

    if len(measurements) < target_n:
        raise RuntimeError(
            f"Determinism verification requested {target_n} programs, "
            f"but only {len(measurements)} measurable programs were found."
        )
    return measurements


def _compare_determinism_reports(
    measurements: list[dict[str, Any]],
    reference: dict[str, Any],
    reference_path: Path,
) -> None:
    other_map = {p["program_id"]: p for p in reference.get("programs", [])}
    mismatches: list[str] = []
    for cur in measurements:
        pid = cur["program_id"]
        if pid not in other_map:
            mismatches.append(f"{pid}: missing in {reference_path}")
            continue
        ref = other_map[pid]
        for field in DETERMINISM_FIELDS:
            if cur[field] != ref.get(field):
                mismatches.append(
                    f"{pid}.{field}: current={cur[field]} != reference={ref.get(field)}"
                )
    if mismatches:
        for msg in mismatches[:20]:
            print(f"MISMATCH: {msg}", file=sys.stderr)
        raise AssertionError(
            f"Determinism check failed with {len(mismatches)} mismatch(es) "
            f"across {len(measurements)} programs."
        )


def _run_verify_determinism(
    args: argparse.Namespace,
    data_cfg: dict[str, Any],
    compiler_config: Any,
) -> int:
    target_n = args.verify_determinism
    if target_n < 1:
        raise ValueError(f"--verify-determinism must be >= 1, got {target_n}.")

    reference_report: dict[str, Any] | None = None
    if args.compare_determinism is not None:
        if _paths_refer_to_same_file(args.compare_determinism, args.determinism_out):
            raise ValueError(
                "--compare-determinism and --determinism-out must not refer to the same file: "
                f"{args.determinism_out}"
            )
        reference_report = json.loads(args.compare_determinism.read_text(encoding="utf-8"))

    if args.verify_input is not None:
        measurements = _measure_verify_input(args.verify_input, target_n, compiler_config)
    else:
        measurements = _measure_from_processed_or_streams(args, data_cfg, compiler_config, target_n)

    report = {
        "count": len(measurements),
        "compiler": {
            "binary": compiler_config.binary,
            "target": compiler_config.target,
            "unoptimized_flag": compiler_config.unoptimized_flag,
            "size_optimized_flag": compiler_config.size_optimized_flag,
        },
        "programs": measurements,
    }
    _atomic_write_json(args.determinism_out, report)

    if reference_report is not None and args.compare_determinism is not None:
        _compare_determinism_reports(measurements, reference_report, args.compare_determinism)
        print(
            "Determinism check PASSED: 100% byte-identical "
            f"{', '.join(DETERMINISM_FIELDS)} across {len(measurements)} programs."
        )
    else:
        print(
            f"Wrote determinism measurements for {len(measurements)} programs "
            f"to {args.determinism_out}."
        )
    return 0


def _merge_loader_drops(counts: FilterDropCounts, loader_drops: int) -> FilterDropCounts:
    if loader_drops <= 0:
        return counts
    return replace(
        counts,
        raw_seen=counts.raw_seen + loader_drops,
        dropped_status_or_missing_io=counts.dropped_status_or_missing_io + loader_drops,
    )


def _prepare_all_splits(
    datasets: list[str],
    datasets_cfg: dict[str, Any],
    compiler_config: Any,
    *,
    max_tokens: int,
    max_train_per_dataset: int,
    max_eval_per_dataset: int,
    workers: int,
    download: bool,
    dedup_across: bool,
    cache_dir: Path | None = None,
) -> tuple[dict[str, list[PreparedRecord]], dict[str, dict[str, int]], dict[str, int]]:
    raw_splits: dict[str, list[PreparedRecord]] = {}
    per_split_drops: dict[str, dict[str, int]] = {}
    pre_cross_drops_by_split: dict[str, int] = {}
    global_seen_hashes: set[str] = set()

    total_splits = len(datasets) * 3
    split_idx = 0

    for split in ("test", "val", "train"):
        max_accepted = max_train_per_dataset if split == "train" else max_eval_per_dataset
        for ds_name in datasets:
            split_idx += 1
            split_key = f"{ds_name}_{split}"
            ds_cfg = datasets_cfg.get(ds_name, {})
            raw_dir = Path(ds_cfg.get("raw_dir", f"data/raw/{ds_name}"))
            loader_split = _resolve_loader_split(ds_cfg, split)

            cache_tag = hashlib.sha256(
                json.dumps(
                    {
                        "ds": ds_name,
                        "split": split,
                        "loader_split": loader_split,
                        "max_tokens": max_tokens,
                        "max_accepted": max_accepted,
                        "dedup_across": dedup_across,
                        "binary": getattr(compiler_config, "binary", ""),
                        "target": getattr(compiler_config, "target", ""),
                        "common_flags": list(getattr(compiler_config, "common_flags", ())),
                    },
                    sort_keys=True,
                ).encode("utf-8")
            ).hexdigest()[:12]
            cache_file = cache_dir / f"{split_key}_{cache_tag}.json" if cache_dir is not None else None

            if cache_file is not None and cache_file.is_file():
                cached_payload = json.loads(cache_file.read_text(encoding="utf-8"))
                accepted = [PreparedRecord.from_dict(r) for r in cached_payload["records"]]
                drop_dict = dict(cached_payload["drop_dict"])
                pre_cross = int(cached_payload["pre_cross"])
                if dedup_across:
                    for rec in accepted:
                        norm = normalize_c_for_dedup(rec.source_code)
                        global_seen_hashes.add(hashlib.sha256(norm.encode("utf-8")).hexdigest())
                raw_splits[split_key] = accepted
                per_split_drops[split_key] = drop_dict
                pre_cross_drops_by_split[split_key] = pre_cross
                print(
                    f"[{split_idx}/{total_splits}] Loaded cached {split_key}: accepted={len(accepted)}",
                    flush=True,
                )
                continue

            print(
                f"[{split_idx}/{total_splits}] Preparing {split_key} (target={max_accepted})...",
                flush=True,
            )
            stats = LoaderStats()
            source_groups: dict[str, str] = {}
            candidates = (
                iter_exebench_programs(
                    loader_split,
                    raw_dir=raw_dir,
                    download=download,
                    stats=stats,
                    source_groups=source_groups,
                )
                if ds_name == "exebench"
                else iter_codenet_programs(
                    loader_split,
                    raw_dir=raw_dir,
                    download=download,
                    stats=stats,
                    source_groups=source_groups,
                )
            )

            pre_cross_out: list[int] = []
            accepted, drop_counts = filter_split_candidates(
                candidates=candidates,
                split=split,
                config=compiler_config,
                max_tokens=max_tokens,
                max_accepted=max_accepted,
                workers=workers,
                source_groups=source_groups,
                exclude_hashes=global_seen_hashes if dedup_across else None,
                cross_split_drops_out=pre_cross_out,
            )
            pre_cross = pre_cross_out[0] if pre_cross_out else 0
            if dedup_across:
                for rec in accepted:
                    norm = normalize_c_for_dedup(rec.source_code)
                    global_seen_hashes.add(hashlib.sha256(norm.encode("utf-8")).hexdigest())

            combined = _merge_loader_drops(drop_counts, stats.dropped_status_or_missing_io)
            drop_dict = combined.to_dict()
            # Separate intra-split duplicate count from pre-cap cross-split duplicates
            drop_dict["dropped_duplicate"] -= pre_cross

            if cache_file is not None:
                _atomic_write_json(
                    cache_file,
                    {
                        "records": [r.to_dict() for r in accepted],
                        "drop_dict": drop_dict,
                        "pre_cross": pre_cross,
                    },
                )

            raw_splits[split_key] = accepted
            per_split_drops[split_key] = drop_dict
            pre_cross_drops_by_split[split_key] = pre_cross
            print(
                f"[{split_idx}/{total_splits}] Finished {split_key}: "
                f"accepted={len(accepted)}, raw_seen={drop_dict['raw_seen']}",
                flush=True,
            )

    if dedup_across:
        cleaned_splits, post_cross_dropped = deduplicate_across_splits(raw_splits)
    else:
        cleaned_splits = raw_splits
        post_cross_dropped = {k: 0 for k in raw_splits}

    total_cross_dropped = {
        k: pre_cross_drops_by_split[k] + post_cross_dropped[k] for k in cleaned_splits
    }
    return cleaned_splits, per_split_drops, total_cross_dropped


def main(argv: list[str] | None = None) -> int:
    """Entrypoint for Stage 1 data preparation."""
    args = parse_args(argv)
    if args.workers < 1:
        raise ValueError(f"--workers must be >= 1, got {args.workers}.")

    data_cfg = _load_yaml(args.config)
    compiler_config = _load_compiler_config(args.compiler_config)

    if args.verify_determinism > 0:
        return _run_verify_determinism(args, data_cfg, compiler_config)

    filtering_cfg = data_cfg.get("filtering", {})
    splits_cfg = data_cfg.get("splits", {})
    sharding_cfg = data_cfg.get("sharding", {})
    datasets_cfg = data_cfg.get("datasets", {})

    num_shards = (
        args.num_shards if args.num_shards is not None else int(sharding_cfg.get("num_shards", 5))
    )
    max_train_per_dataset = (
        args.max_train_per_dataset
        if args.max_train_per_dataset is not None
        else int(filtering_cfg.get("max_train_per_dataset", 2500))
    )
    max_eval_per_dataset = (
        args.max_eval_per_dataset
        if args.max_eval_per_dataset is not None
        else int(filtering_cfg.get("max_eval_per_dataset", 250))
    )
    if num_shards < 1:
        raise ValueError(f"--num-shards must be >= 1, got {num_shards}.")
    if max_train_per_dataset < 0:
        raise ValueError(f"--max-train-per-dataset must be >= 0, got {max_train_per_dataset}.")
    if max_eval_per_dataset < 0:
        raise ValueError(f"--max-eval-per-dataset must be >= 0, got {max_eval_per_dataset}.")

    max_tokens = int(filtering_cfg.get("max_tokens", 2048))
    dedup_across = bool(filtering_cfg.get("deduplicate_across_splits", True))
    seed = int(args.seed if args.seed is not None else splits_cfg.get("seed", 42))
    processed_dir = Path(splits_cfg.get("output_dir", "data/processed"))
    shards_dir = Path(sharding_cfg.get("shards_dir", "data/teacher_pairs/shards"))

    cleaned_splits, per_split_drops, cross_split_dropped = _prepare_all_splits(
        datasets=list(args.datasets),
        datasets_cfg=datasets_cfg,
        compiler_config=compiler_config,
        max_tokens=max_tokens,
        max_train_per_dataset=max_train_per_dataset,
        max_eval_per_dataset=max_eval_per_dataset,
        workers=args.workers,
        download=not args.no_download,
        dedup_across=dedup_across,
        cache_dir=processed_dir / ".split_cache",
    )

    # Recompute per-dataset gap_bytes quartiles independently per split (no cross-split leakage)
    cleaned_splits = {
        split_key: assign_gap_buckets(recs) for split_key, recs in cleaned_splits.items()
    }

    for split_key, dropped_count in cross_split_dropped.items():
        per_split_drops[split_key]["dropped_cross_split_duplicate"] = dropped_count
        per_split_drops[split_key]["final_accepted"] = len(cleaned_splits[split_key])

    empty_splits = [k for k, v in cleaned_splits.items() if not v]
    if empty_splits:
        details = {k: per_split_drops.get(k) for k in empty_splits}
        raise RuntimeError(
            f"Data preparation produced empty split(s) {empty_splits}; drop ledger: {details}"
        )

    train_records = [
        rec
        for split_key in sorted(cleaned_splits.keys())
        if split_key.endswith("_train") or split_key == "train"
        for rec in cleaned_splits[split_key]
    ]

    shards, shard_manifest = build_stratified_shards(
        train_records,
        num_shards=num_shards,
        seed=seed,
    )

    filter_report: dict[str, Any] = {
        "config": {
            "max_tokens": max_tokens,
            "max_train_per_dataset": max_train_per_dataset,
            "max_eval_per_dataset": max_eval_per_dataset,
            "num_shards": num_shards,
            "seed": seed,
            "datasets": list(args.datasets),
        },
        "per_split": per_split_drops,
        "cross_split_dedup_dropped": cross_split_dropped,
        "final_split_counts": {k: len(v) for k, v in sorted(cleaned_splits.items())},
    }

    export_shards_and_splits(
        splits=cleaned_splits,
        shards=shards,
        processed_dir=processed_dir,
        shards_dir=shards_dir,
        filter_report=filter_report,
        shard_manifest=shard_manifest,
    )

    print(
        f"Prepared {sum(len(v) for v in cleaned_splits.values())} total programs "
        f"across {len(cleaned_splits)} splits and {num_shards} stratified shards "
        f"(train={len(train_records)})."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

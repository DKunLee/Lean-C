"""Stage 2 CLI: merge raw teacher shards, re-verify with pinned compiler, and export audit reports."""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

from optimal_c.data import PreparedRecord
from optimal_c.evaluator import CompilerConfig
from optimal_c.teacher import TeacherConfig, filter_and_merge_shards


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--teacher-config",
        type=Path,
        default=Path("configs/teacher.yaml"),
        help="Path to Stage 2 teacher YAML config.",
    )
    parser.add_argument(
        "--compiler-config",
        type=Path,
        default=Path("configs/compiler.yaml"),
        help="Path to fixed-compiler YAML config.",
    )
    parser.add_argument(
        "--shards-dir",
        type=Path,
        default=None,
        help="Directory containing shard_*.jsonl reference PreparedRecords (overrides config).",
    )
    parser.add_argument(
        "--reference-jsonl",
        type=Path,
        action="append",
        default=None,
        help="Additional PreparedRecord JSONL file(s) for reference lookup (repeatable).",
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=None,
        help="Directory containing raw teacher shard JSONL files (overrides config).",
    )
    parser.add_argument(
        "--raw-file",
        type=Path,
        action="append",
        default=None,
        help="Explicit raw teacher JSONL file(s) to ingest (repeatable).",
    )
    parser.add_argument(
        "--succeed-out",
        type=Path,
        default=None,
        help="Output JSONL path for deduplicated accepted pairs (overrides config).",
    )
    parser.add_argument(
        "--failed-out",
        type=Path,
        default=None,
        help="Output JSONL path for failed rewrite attempts (overrides config).",
    )
    parser.add_argument(
        "--open-weight-only",
        action="store_true",
        help="Filter to rows whose teacher_license is in open_weight_licenses.",
    )
    parser.add_argument(
        "--no-readability-gate",
        action="store_true",
        help="Disable the anti-obfuscation readability gate (still logs metrics).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Number of parallel worker processes for compiler/test verification.",
    )
    parser.add_argument(
        "--report-json",
        "--report-out",
        dest="report_json",
        type=Path,
        default=None,
        help="Optional output path for JSON yield & failure taxonomy report.",
    )
    parser.add_argument(
        "--report-md",
        type=Path,
        default=None,
        help="Optional output path for Markdown yield & failure taxonomy report.",
    )
    parser.add_argument(
        "--readability-audit-out",
        type=Path,
        default=None,
        help="Optional output path for stratified side-by-side readability audit Markdown.",
    )
    parser.add_argument(
        "--audit-sample-size",
        type=int,
        default=None,
        help="Maximum number of accepted pairs included in readability audit (overrides config).",
    )
    return parser.parse_args(argv)


def _load_reference_records(
    shards_dir: Path | None,
    reference_jsonls: list[Path],
) -> dict[str, PreparedRecord]:
    paths: list[Path] = []
    if shards_dir is not None and shards_dir.is_dir():
        paths.extend(sorted(shards_dir.glob("shard_*.jsonl")))
    paths.extend(reference_jsonls)

    records: dict[str, PreparedRecord] = {}
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(f"Reference JSONL file not found: {path}")
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                stripped = line.strip()
                if not stripped:
                    continue
                rec = PreparedRecord.from_dict(json.loads(stripped))
                records.setdefault(rec.program_id, rec)
    return records


def _collect_raw_paths(
    raw_dir_arg: Path | None,
    raw_files_arg: list[Path] | None,
    default_raw_dir: Path,
) -> list[Path]:
    paths: list[Path] = []
    if raw_files_arg:
        paths.extend(raw_files_arg)
    if raw_dir_arg is not None:
        if not raw_dir_arg.is_dir():
            raise FileNotFoundError(f"Raw teacher directory not found: {raw_dir_arg}")
        paths.extend(sorted(raw_dir_arg.glob("*.jsonl")))
    elif not raw_files_arg and default_raw_dir.is_dir():
        paths.extend(sorted(default_raw_dir.glob("*.jsonl")))

    unique: list[Path] = []
    seen: set[Path] = set()
    for p in paths:
        if not p.is_file():
            raise FileNotFoundError(f"Raw teacher JSONL file not found: {p}")
        resolved = p.resolve()
        if resolved not in seen:
            seen.add(resolved)
            unique.append(p)
    return sorted(unique)


def main(argv: list[str] | None = None) -> int:
    """Entrypoint for Stage 2 pair filtering and audit report generation."""
    args = parse_args(argv)
    if args.workers < 1:
        raise ValueError(f"--workers must be >= 1, got {args.workers}.")

    teacher_config = TeacherConfig.from_yaml(args.teacher_config)
    if args.no_readability_gate:
        teacher_config = replace(teacher_config, enforce_readability_gate=False)
    compiler_config = CompilerConfig.from_yaml(args.compiler_config)

    if args.shards_dir is not None and not args.shards_dir.is_dir():
        raise FileNotFoundError(f"Shards directory not found: {args.shards_dir}")
    shards_dir = args.shards_dir if args.shards_dir is not None else teacher_config.shards_dir
    reference_records = _load_reference_records(shards_dir, list(args.reference_jsonl or []))
    raw_paths = _collect_raw_paths(args.raw_dir, args.raw_file, teacher_config.raw_dir)

    succeed_out = (
        args.succeed_out if args.succeed_out is not None else teacher_config.accepted_pairs_path
    )
    failed_out = (
        args.failed_out if args.failed_out is not None else teacher_config.failed_rewrites_path
    )
    audit_sample_size = (
        args.audit_sample_size
        if args.audit_sample_size is not None
        else teacher_config.audit_sample_size
    )

    report = filter_and_merge_shards(
        raw_paths=raw_paths,
        reference_records=reference_records,
        teacher_config=teacher_config,
        compiler_config=compiler_config,
        succeed_out=succeed_out,
        failed_out=failed_out,
        open_weight_only=args.open_weight_only,
        workers=args.workers,
        report_json_out=args.report_json,
        report_md_out=args.report_md,
        readability_audit_out=args.readability_audit_out,
        audit_sample_size=audit_sample_size,
    )

    print(
        f"Filtered {report['evaluated_candidates']} candidates across "
        f"{report['unique_programs_evaluated']} unique programs: "
        f"accepted={report['accepted_programs']} "
        f"(yield={report['overall_acceptance_yield']:.2%}), "
        f"failed={report['failed_rows_logged']}."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

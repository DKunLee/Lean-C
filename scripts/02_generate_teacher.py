"""Stage 2 CLI: generate candidate C rewrites for one assigned shard."""

from __future__ import annotations

import argparse
import json
import os
import re
import tempfile
from pathlib import Path
from typing import Any

from optimal_c.data import PreparedRecord
from optimal_c.teacher import (
    TeacherConfig,
    create_teacher_backend,
    generate_shard_rewrites,
    select_stratified_pilot_slice,
)
from optimal_c.teacher.generate import _scan_existing_candidates

_SLUG_RE = re.compile(r"[^a-zA-Z0-9._-]+")


def _sanitize_model_slug(model: str) -> str:
    slug = _SLUG_RE.sub("_", model.strip()).strip("_.")
    return slug.lower() or "teacher"


def _load_dotenv_if_present(dotenv_path: Path) -> None:
    """Load unset KEY=VALUE pairs from a local .env file without logging values."""
    if not dotenv_path.is_file():
        return
    with dotenv_path.open("r", encoding="utf-8") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith("export "):
                line = line[len("export ") :].strip()
            if "=" not in line:
                continue
            key, val = line.split("=", 1)
            key = key.strip()
            val = val.strip()
            if not key:
                continue
            if len(val) >= 2 and val[0] == val[-1] and val[0] in {"'", '"'}:
                val = val[1:-1]
            elif " #" in val:
                val = val.split(" #", 1)[0].rstrip()
            if val:
                os.environ.setdefault(key, val)


def _load_shard_records(path: Path) -> list[PreparedRecord]:
    if not path.is_file():
        raise FileNotFoundError(f"Shard JSONL file not found: {path}")
    records: list[PreparedRecord] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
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
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(json.dumps(payload, indent=2, sort_keys=True) + "\n")
        tmp_path.replace(path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/teacher.yaml"),
        help="Path to teacher generation YAML config.",
    )
    parser.add_argument(
        "--shard",
        type=int,
        required=True,
        help="Assigned shard index (e.g., 0..4) reading shards/shard_<k>.jsonl.",
    )
    parser.add_argument(
        "--shard-path",
        type=Path,
        default=None,
        help="Optional explicit path to input shard JSONL (overrides <shards_dir>/shard_<k>.jsonl).",
    )
    parser.add_argument(
        "--provider",
        type=str,
        default="vllm",
        help=(
            "Teacher backend provider (vllm, vllm_server, openrouter, deepinfra, "
            "openai, anthropic, gemini, openai_compat, mock)."
        ),
    )
    parser.add_argument(
        "--model",
        type=str,
        default="Qwen/Qwen3-Coder-30B-A3B-Instruct",
        help="Teacher model identifier to run on this shard.",
    )
    parser.add_argument(
        "--license",
        dest="teacher_license",
        type=str,
        default="apache-2.0",
        help="Provenance license tag recorded on each JSONL row (e.g., apache-2.0, mit, proprietary).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional output JSONL path (defaults to <raw_dir>/shard_<k>_<model>.jsonl).",
    )
    parser.add_argument(
        "--pilot",
        action="store_true",
        help="Run only on the deterministic stratified pilot slice of the shard.",
    )
    parser.add_argument(
        "--pilot-size",
        type=int,
        default=None,
        help="Number of records for --pilot mode (overrides config.pilot_size).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Optional cap on number of records to process after pilot slicing (0 = uncapped).",
    )
    parser.add_argument(
        "--num-candidates",
        type=int,
        default=None,
        help="Number of rewrite candidates per program (overrides config.num_candidates).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=16,
        help="Number of programs to send per backend batch.",
    )
    parser.add_argument(
        "--api-base",
        type=str,
        default=None,
        help="Optional custom base URL for HTTP providers (e.g., vllm_server or openai_compat).",
    )
    parser.add_argument(
        "--max-model-len",
        type=int,
        default=None,
        help="Max context length for offline vLLM (overrides config.max_model_len).",
    )
    parser.add_argument(
        "--tensor-parallel-size",
        type=int,
        default=1,
        help="Tensor parallel degree for offline vLLM.",
    )
    parser.add_argument(
        "--quantization",
        type=str,
        default=None,
        help="Optional vLLM quantization method (e.g., awq, fp8, bitsandbytes).",
    )
    parser.add_argument(
        "--dtype",
        type=str,
        default="auto",
        help="Weight dtype for offline vLLM (default: auto).",
    )
    parser.add_argument(
        "--no-resume",
        action="store_true",
        help="Overwrite any existing output JSONL instead of resuming from completed programs.",
    )
    parser.add_argument(
        "--stats-out",
        type=Path,
        default=None,
        help="Optional path to write generation summary JSON.",
    )
    parser.add_argument(
        "--env-file",
        type=Path,
        default=Path(".env"),
        help="Optional .env file to load unset API keys from (default: .env).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Entrypoint for Stage 2 sharded teacher rewrite generation."""
    args = parse_args(argv)
    _load_dotenv_if_present(args.env_file)
    if args.shard < 0:
        raise ValueError(f"--shard must be >= 0, got {args.shard}.")
    if args.batch_size < 1:
        raise ValueError(f"--batch-size must be >= 1, got {args.batch_size}.")
    if args.limit < 0:
        raise ValueError(f"--limit must be >= 0, got {args.limit}.")
    if args.tensor_parallel_size < 1:
        raise ValueError(
            f"--tensor-parallel-size must be >= 1, got {args.tensor_parallel_size}."
        )

    config = TeacherConfig.from_yaml(args.config)
    shard_path = (
        args.shard_path
        if args.shard_path is not None
        else config.shards_dir / f"shard_{args.shard}.jsonl"
    )
    records = _load_shard_records(shard_path)

    if args.pilot:
        pilot_size = config.pilot_size if args.pilot_size is None else args.pilot_size
        records = select_stratified_pilot_slice(records, pilot_size=pilot_size, seed=42)
    if args.limit > 0:
        records = records[: args.limit]

    if args.output is not None:
        output_path = args.output
    else:
        slug = _sanitize_model_slug(args.model)
        prefix = "pilot_shard" if args.pilot else "shard"
        output_path = config.raw_dir / f"{prefix}_{args.shard}_{slug}.jsonl"

    resume = not args.no_resume
    k = config.num_candidates if args.num_candidates is None else args.num_candidates
    if k < 1:
        raise ValueError(f"--num-candidates must be >= 1, got {k}.")

    # Preflight pending programs before initializing heavy backends (e.g., 30B vLLM on Colab).
    pending_count = len(records)
    if resume and records and output_path.is_file():
        existing_map = _scan_existing_candidates(output_path, k)
        all_indices = set(range(k))
        pending_count = sum(
            1 for rec in records if (all_indices - existing_map.get(rec.program_id, set()))
        )

    if pending_count == 0:
        summary = {
            "shard_id": args.shard,
            "provider": args.provider,
            "model": args.model,
            "teacher_license": args.teacher_license.strip().lower(),
            "total_shard_records": len(records),
            "skipped_existing_programs": len(records),
            "generated_programs": 0,
            "rows_written": 0,
            "num_candidates": k,
            "elapsed_seconds": 0.0,
            "output_path": str(output_path),
        }
    else:
        max_model_len = config.max_model_len if args.max_model_len is None else args.max_model_len
        backend = create_teacher_backend(
            provider=args.provider,
            model=args.model,
            api_base=args.api_base,
            max_model_len=max_model_len,
            tensor_parallel_size=args.tensor_parallel_size,
            quantization=args.quantization,
            dtype=args.dtype,
        )

        summary = generate_shard_rewrites(
            shard_records=records,
            shard_id=args.shard,
            backend=backend,
            provider=args.provider,
            model=args.model,
            teacher_license=args.teacher_license,
            config=config,
            output_path=output_path,
            num_candidates=k,
            batch_size=args.batch_size,
            resume=resume,
        )

    if args.stats_out is not None:
        _atomic_write_json(args.stats_out, summary)

    print(
        f"Shard {summary['shard_id']} ({summary['provider']}:{summary['model']}): "
        f"generated={summary['generated_programs']}, skipped={summary['skipped_existing_programs']}, "
        f"rows_written={summary['rows_written']}, elapsed={summary['elapsed_seconds']}s "
        f"-> {summary['output_path']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Stage 3 CLI: SFT on filtered (P, P'_opt) pairs + val-only LLM_nft vs LLM_ft evaluation.

Subcommands:
  prepare   Build/tokenize-free dataset stats (no GPU) to sanity-check inputs.
  train     LoRA/QLoRA SFT; resumes from the newest checkpoint in output_dir.
  eval-val  Generate rewrites on the val split (base or base+adapter) and score them.
  report    Merge *_summary.json files into results/tables/m03_val_metrics.{json,md}.

`python scripts/04_train_sft.py --config X` (no subcommand) runs `train`.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from optimal_c.evaluator import CompilerConfig
from optimal_c.training import SFTConfig, load_sft_examples, split_holdout

SUBCOMMANDS = ("prepare", "train", "eval-val", "report")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] not in (*SUBCOMMANDS, "-h", "--help"):
        argv.insert(0, "train")

    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    sub = parser.add_subparsers(dest="command", required=True)

    def add_common(p: argparse.ArgumentParser) -> None:
        p.add_argument("--config", type=Path, default=Path("configs/sft_t4.yaml"))
        p.add_argument(
            "--train-file",
            type=Path,
            action="append",
            default=None,
            help="Override training.train_file (repeatable, e.g. shard_*_succeed.jsonl).",
        )
        p.add_argument(
            "--output-dir", type=Path, default=None, help="Override training.output_dir."
        )

    p_prep = sub.add_parser("prepare", help="Dataset sanity check, no GPU.")
    add_common(p_prep)

    p_train = sub.add_parser("train", help="Run LoRA SFT.")
    add_common(p_train)
    p_train.add_argument("--no-resume", action="store_true", help="Ignore existing checkpoints.")
    p_train.add_argument(
        "--max-steps", type=int, default=None, help="Cap optimizer steps (smoke test)."
    )

    p_eval = sub.add_parser("eval-val", help="Generate + score on val split.")
    add_common(p_eval)
    p_eval.add_argument(
        "--adapter", type=Path, default=None, help="LoRA adapter dir (omit = LLM_nft)."
    )
    p_eval.add_argument(
        "--tag", required=True, help="System name, e.g. qwen1.5b_nft or qwen1.5b_ft."
    )
    p_eval.add_argument(
        "--limit", type=int, default=0, help="Only first N val programs (smoke test)."
    )
    p_eval.add_argument("--workers", type=int, default=4)
    p_eval.add_argument(
        "--skip-generate", action="store_true", help="Only (re)score existing completions."
    )
    p_eval.add_argument(
        "--val-out-dir", type=Path, default=None, help="Override val_eval.output_dir."
    )

    p_rep = sub.add_parser("report", help="Write m03_val_metrics tables.")
    p_rep.add_argument("--val-out-dir", type=Path, default=Path("results/runs/m03_val"))
    p_rep.add_argument("--tables-dir", type=Path, default=Path("results/tables"))
    p_rep.add_argument("--tags", nargs="*", default=None, help="Systems to include (default: all).")
    return parser.parse_args(argv)


def _load_config(args: argparse.Namespace) -> SFTConfig:
    from dataclasses import replace

    cfg = SFTConfig.from_yaml(args.config)
    if args.output_dir is not None:
        cfg = replace(cfg, training=replace(cfg.training, output_dir=args.output_dir))
    if getattr(args, "val_out_dir", None) is not None:
        cfg = replace(cfg, val_eval=replace(cfg.val_eval, output_dir=args.val_out_dir))
    return cfg


def cmd_prepare(args: argparse.Namespace) -> int:
    cfg = _load_config(args)
    t = cfg.training
    files = args.train_file or [t.train_file]
    examples, stats = load_sft_examples(
        files, t.reference_shards_dir, prompt_version=t.prompt_version
    )
    train, held = split_holdout(examples, t.holdout_fraction, t.seed)
    print(json.dumps({**stats.to_dict(), "train": len(train), "holdout": len(held)}, indent=2))
    return 0


def cmd_train(args: argparse.Namespace) -> int:
    from optimal_c.training.sft import run_sft

    summary = run_sft(
        _load_config(args),
        resume=not args.no_resume,
        train_files=args.train_file,
        max_steps=args.max_steps,
    )
    print(json.dumps(summary, indent=2))
    return 0


def cmd_eval_val(args: argparse.Namespace) -> int:
    from optimal_c.training import val_eval

    cfg = _load_config(args)
    v = cfg.val_eval
    records = val_eval.load_val_records(v.val_files, args.limit)
    completions = v.output_dir / f"{args.tag}_completions.jsonl"

    if not args.skip_generate:
        from optimal_c.training.sft import load_model_for_inference

        model, tokenizer = load_model_for_inference(cfg, args.adapter)
        val_eval.generate_completions(
            model,
            tokenizer,
            records,
            completions,
            max_new_tokens=v.max_new_tokens,
            batch_size=v.batch_size,
            prompt_version=cfg.training.prompt_version,
            system_tag=args.tag,
        )
        del model

    compiler = CompilerConfig.from_yaml(v.compiler_config)
    rows = val_eval.score_completions(records, completions, compiler, workers=args.workers)
    summary = val_eval.summarize_scores(rows)
    summary["system"] = args.tag
    summary["base_model"] = cfg.model.base_model_name
    summary["adapter"] = str(args.adapter) if args.adapter else None
    summary["val_files"] = [str(p) for p in v.val_files]
    val_eval.write_scores(rows, summary, v.output_dir, args.tag)
    print(json.dumps(summary["overall"], indent=2))
    return 0


def cmd_report(args: argparse.Namespace) -> int:
    from optimal_c.training.val_eval import render_comparison_markdown

    summaries = {}
    for path in sorted(args.val_out_dir.glob("*_summary.json")):
        tag = path.name[: -len("_summary.json")]
        if args.tags is None or tag in args.tags:
            summaries[tag] = json.loads(path.read_text(encoding="utf-8"))
    if not summaries:
        raise FileNotFoundError(f"No *_summary.json files in {args.val_out_dir}")
    args.tables_dir.mkdir(parents=True, exist_ok=True)
    (args.tables_dir / "m03_val_metrics.json").write_text(
        json.dumps(summaries, indent=2), encoding="utf-8"
    )
    md = render_comparison_markdown(summaries)
    (args.tables_dir / "m03_val_metrics.md").write_text(md, encoding="utf-8")
    print(md)
    return 0


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    return {
        "prepare": cmd_prepare,
        "train": cmd_train,
        "eval-val": cmd_eval_val,
        "report": cmd_report,
    }[args.command](args)


if __name__ == "__main__":
    raise SystemExit(main())

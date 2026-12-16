"""Stage 4 CLI: run comparator baselines (LLM_nft, commercial LLMs, C linter)."""

from __future__ import annotations

import argparse
from pathlib import Path

from optimal_c.baselines.run import run


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--system", help="Generate only this named system, including ft.")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/eval.yaml"),
        help="Path to evaluation YAML config.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Entrypoint for Stage 4 baseline runs."""
    args = parse_args(argv)
    run(args.config, system=args.system)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

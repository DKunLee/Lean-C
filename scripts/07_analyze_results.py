"""Stage 4/5 CLI: aggregate metrics, failure taxonomy, and export report tables/figures."""

from __future__ import annotations

import argparse
from pathlib import Path

from optimal_c.analysis.report import analyze


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--combine", action="store_true", help="Require all distributed system folders."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/eval.yaml"),
        help="Path to evaluation YAML config.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Entrypoint for Stage 4/5 results analysis."""
    args = parse_args(argv)
    analyze(args.config, combine=args.combine)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

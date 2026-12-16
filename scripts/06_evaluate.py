"""Stage 4 CLI: evaluate fine-tuned LLM_ft and baselines on held-out test splits."""

from __future__ import annotations

import argparse
from pathlib import Path

from optimal_c.baselines.run import run


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--system", help="Score one sealed script 05 system without loading models.")
    mode.add_argument("--smoke", action="store_true", help="Run isolated synthetic M4 tests only.")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/eval.yaml"),
        help="Path to evaluation YAML config.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Entrypoint for Stage 4 held-out evaluation."""
    args = parse_args(argv)
    if args.smoke:
        import pytest

        tests = Path(__file__).resolve().parents[1] / "tests/test_m4.py"
        return int(pytest.main(["-q", str(tests)]))
    run(args.config, evaluate=True, system=args.system)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

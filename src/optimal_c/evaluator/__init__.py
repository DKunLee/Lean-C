"""Fixed-compiler -O0/-Oz builder, .text size measurement, test runner, and failure logger."""

from .core import append_eval_log, evaluate_rewrite, measure_original_program
from .elf import parse_elf64_sections
from .guardrails import check_banned_constructs
from .types import (
    CompilerConfig,
    EvalResult,
    FailureReason,
    OriginalBaseline,
    ProgramSpec,
    SectionSizes,
)

__all__ = [
    "CompilerConfig",
    "EvalResult",
    "FailureReason",
    "OriginalBaseline",
    "ProgramSpec",
    "SectionSizes",
    "append_eval_log",
    "check_banned_constructs",
    "evaluate_rewrite",
    "measure_original_program",
    "parse_elf64_sections",
]

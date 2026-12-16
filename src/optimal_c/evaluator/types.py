"""Core data types and configuration for the C rewrite evaluator."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any

import yaml


def _default_exebench_clib_dir() -> Path | None:
    candidate = Path(__file__).resolve().parents[3] / "env" / "exebench_clib"
    return candidate if candidate.is_dir() else None


class FailureReason(str, Enum):
    EMPTY_OR_INVALID_SOURCE = "empty_or_invalid_source"
    BANNED_CONSTRUCT = "banned_construct"
    MULTI_FUNCTION = "multi_function"
    COMPILE_ERROR_O0 = "compile_error_o0"
    COMPILE_ERROR_OZ = "compile_error_oz"
    TEST_TIMEOUT = "test_timeout"
    TEST_RUNTIME_ERROR = "test_runtime_error"
    TEST_OUTPUT_MISMATCH = "test_output_mismatch"
    SMALLER_OZ_LARGER_GAP = "smaller_oz_larger_gap"
    OZ_SIZE_REGRESSION = "oz_size_regression"
    GAP_NOT_REDUCED = "gap_not_reduced"


@dataclass(frozen=True)
class SectionSizes:
    text_bytes: int
    rodata_bytes: int
    data_bytes: int
    defined_func_count: int = 0


@dataclass(frozen=True)
class CompilerConfig:
    binary: str = "clang-19"
    cxx_binary: str = "clang++-19"
    target: str | None = "x86_64-pc-linux-gnu"
    standard: str = "gnu11"
    common_flags: tuple[str, ...] = ()
    unoptimized_flag: str = "-O0"
    size_optimized_flag: str = "-Oz"
    compile_timeout_seconds: float = 15.0
    run_timeout_seconds: float = 5.0
    reject_inline_asm: bool = True
    reject_compiler_pragmas: bool = True
    reject_codegen_attributes: bool = True
    reject_builtins: bool = True
    require_single_function: bool = True
    exebench_clib_dir: Path | None = None
    # M4 diagnostic binaries only. Never passed to compile_object_sizes.
    diagnostic_asan: bool = False

    def __post_init__(self) -> None:
        if self.exebench_clib_dir is None:
            default_dir = _default_exebench_clib_dir()
            if default_dir is not None:
                object.__setattr__(self, "exebench_clib_dir", default_dir)
        elif isinstance(self.exebench_clib_dir, str):
            object.__setattr__(self, "exebench_clib_dir", Path(self.exebench_clib_dir))

    @classmethod
    def from_yaml(cls, path: Path) -> CompilerConfig:
        yaml_path = Path(path)
        if not yaml_path.is_file():
            raise FileNotFoundError(f"Compiler config file not found: {yaml_path}")
        raw = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            msg = f"Expected YAML mapping in {yaml_path}, got {type(raw).__name__}"
            raise ValueError(msg)  # noqa: TRY004
        compiler = raw.get("compiler", {}) or {}
        measurement = raw.get("measurement", {}) or {}
        guardrails = raw.get("guardrails", {}) or {}

        compile_timeout = compiler.get(
            "compile_timeout_seconds",
            compiler.get("timeout_seconds", cls.compile_timeout_seconds),
        )
        run_timeout = compiler.get("run_timeout_seconds", cls.run_timeout_seconds)

        clib_raw = compiler.get("exebench_clib_dir")
        clib_dir: Path | None = None
        if clib_raw is not None:
            clib_path = Path(clib_raw)
            if not clib_path.is_absolute():
                clib_path = (Path(path).resolve().parent.parent / clib_path).resolve()
            clib_dir = clib_path

        binary_name = str(compiler.get("binary", cls.binary))
        default_cxx = binary_name.replace("clang", "clang++", 1) if "clang" in binary_name else cls.cxx_binary
        raw_common = compiler.get("common_flags") or ()
        common_flags = tuple(str(f) for f in raw_common) if isinstance(raw_common, (list, tuple)) else ()

        return cls(
            binary=binary_name,
            cxx_binary=str(compiler.get("cxx_binary", default_cxx)),
            target=compiler.get("target", cls.target),
            standard=str(compiler.get("standard", cls.standard)),
            common_flags=common_flags,
            unoptimized_flag=str(compiler.get("unoptimized_flag", cls.unoptimized_flag)),
            size_optimized_flag=str(
                compiler.get("size_optimized_flag", cls.size_optimized_flag)
            ),
            compile_timeout_seconds=float(compile_timeout),
            run_timeout_seconds=float(run_timeout),
            reject_inline_asm=bool(guardrails.get("reject_inline_asm", cls.reject_inline_asm)),
            reject_compiler_pragmas=bool(
                guardrails.get("reject_compiler_pragmas", cls.reject_compiler_pragmas)
            ),
            reject_codegen_attributes=bool(
                guardrails.get("reject_codegen_attributes", cls.reject_codegen_attributes)
            ),
            reject_builtins=bool(guardrails.get("reject_builtins", cls.reject_builtins)),
            require_single_function=bool(
                measurement.get("require_single_function", cls.require_single_function)
            ),
            exebench_clib_dir=clib_dir,
        )


@dataclass(frozen=True)
class ProgramSpec:
    program_id: str
    dataset: str
    source_code: str
    harness_type: str = "stdio"
    stdio_tests: tuple[tuple[str, str], ...] = ()
    deps_code: str = ""
    exe_wrapper_code: str = ""
    exebench_io_pairs: tuple[dict[str, Any], ...] = ()


@dataclass(frozen=True)
class OriginalBaseline:
    program_id: str
    o0: SectionSizes
    oz: SectionSizes
    gap_bytes: int


@dataclass(frozen=True)
class EvalResult:
    program_id: str
    dataset: str
    succeeded: bool
    failure_reason: FailureReason | None
    failure_detail: str
    orig_o0_text: int
    orig_oz_text: int
    orig_gap: int
    cand_o0_text: int | None
    cand_oz_text: int | None
    cand_gap: int | None
    cand_rodata: int | None
    cand_data: int | None
    relative_gap_reduction: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "program_id": self.program_id,
            "dataset": self.dataset,
            "succeeded": self.succeeded,
            "failure_reason": self.failure_reason.value if self.failure_reason is not None else None,
            "failure_detail": self.failure_detail,
            "orig_o0_text": self.orig_o0_text,
            "orig_oz_text": self.orig_oz_text,
            "orig_gap": self.orig_gap,
            "cand_o0_text": self.cand_o0_text,
            "cand_oz_text": self.cand_oz_text,
            "cand_gap": self.cand_gap,
            "cand_rodata": self.cand_rodata,
            "cand_data": self.cand_data,
            "relative_gap_reduction": self.relative_gap_reduction,
        }

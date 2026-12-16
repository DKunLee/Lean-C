from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any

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

    @classmethod
    def from_yaml(cls, path: Path) -> CompilerConfig: ...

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

    def to_dict(self) -> dict[str, Any]: ...

def parse_elf64_sections(elf_bytes: bytes) -> SectionSizes: ...
def check_banned_constructs(source_code: str, config: CompilerConfig) -> str | None: ...
def measure_original_program(
    spec: ProgramSpec, config: CompilerConfig
) -> tuple[OriginalBaseline | None, FailureReason | None, str]: ...
def evaluate_rewrite(
    spec: ProgramSpec,
    candidate_code: str,
    config: CompilerConfig,
    baseline: OriginalBaseline | None = None,
) -> EvalResult: ...
def append_eval_log(
    result: EvalResult,
    original_code: str,
    candidate_code: str,
    succeed_path: Path,
    failed_path: Path,
    metadata: dict[str, Any] | None = None,
) -> None: ...

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from optimal_c.data import PreparedRecord
from optimal_c.evaluator import CompilerConfig

REQUIRED_RAW_FIELDS: tuple[str, ...]
PERMISSIVE_OPEN_LICENSES: frozenset[str]

@dataclass(frozen=True)
class TeacherConfig:
    prompt_version: str = "v1"
    pilot_size: int = 200
    temperature: float = 0.2
    top_p: float = 0.95
    max_new_tokens: int = 1024
    num_candidates: int = 1
    max_model_len: int = 4096
    shards_dir: Path = ...
    raw_dir: Path = ...
    filtered_dir: Path = ...
    accepted_pairs_path: Path = ...
    failed_rewrites_path: Path = ...
    open_weight_licenses: tuple[str, ...] = (
        "apache-2.0",
        "mit",
        "bsd-3-clause",
        "bsd-2-clause",
    )
    enforce_readability_gate: bool = True
    max_line_length: int = 240
    min_line_ratio_for_multiline: float = 0.15
    audit_sample_size: int = 30

    @classmethod
    def from_yaml(cls, path: Path) -> TeacherConfig: ...

@dataclass(frozen=True)
class RawCandidateRow:
    program_id: str
    shard_id: int
    dataset: str
    teacher_provider: str
    teacher_model: str
    teacher_license: str
    prompt_version: str
    original_code: str
    rewritten_code: str
    candidate_index: int = 0
    generation_seconds: float | None = None

    def to_dict(self) -> dict[str, Any]: ...
    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> RawCandidateRow: ...

@dataclass(frozen=True)
class ReadabilityMetrics:
    orig_loc: int
    cand_loc: int
    orig_max_line_len: int
    cand_max_line_len: int
    orig_avg_line_len: float
    cand_avg_line_len: float
    orig_avg_ident_len: float
    cand_avg_ident_len: float
    orig_max_nesting: int
    cand_max_nesting: int
    passed_readability_gate: bool
    readability_reason: str = ""

    def to_dict(self) -> dict[str, Any]: ...

class TeacherBackend(Protocol):
    def generate_candidates(
        self,
        messages_batch: list[list[dict[str, str]]],
        *,
        num_candidates: int = 1,
        temperature: float = 0.2,
        top_p: float = 0.95,
        max_new_tokens: int = 1024,
    ) -> list[list[str]]: ...

# Build [system, user] chat messages instructing C size-gap reduction without banned constructs.
def build_teacher_messages(
    record: PreparedRecord,
    prompt_version: str = "v1",
) -> list[dict[str, str]]: ...

# Strip <think> blocks and markdown fences, returning normalized C source text.
def extract_and_normalize_c_code(raw_text: str) -> str: ...

# Deterministically sample `pilot_size` records balanced across (dataset, gap_bucket) strata.
def select_stratified_pilot_slice(
    records: list[PreparedRecord],
    pilot_size: int = 200,
    seed: int = 42,
) -> list[PreparedRecord]: ...

# Instantiate a teacher backend ('vllm', 'vllm_server', 'openrouter', 'deepinfra', 'openai', 'anthropic', 'gemini', 'openai_compat', 'mock').
def create_teacher_backend(
    provider: str,
    model: str,
    *,
    api_base: str | None = None,
    max_model_len: int = 4096,
    tensor_parallel_size: int = 1,
    quantization: str | None = None,
    dtype: str = "auto",
) -> TeacherBackend: ...

# Resumably generate normalized raw teacher candidates into `output_path`.
# Returns summary dict with keys: shard_id, provider, model, teacher_license,
# total_shard_records, skipped_existing_programs, generated_programs, rows_written,
# num_candidates, elapsed_seconds, output_path.
def generate_shard_rewrites(
    shard_records: list[PreparedRecord],
    shard_id: int,
    backend: TeacherBackend,
    *,
    provider: str,
    model: str,
    teacher_license: str,
    config: TeacherConfig,
    output_path: Path,
    num_candidates: int | None = None,
    batch_size: int = 16,
    resume: bool = True,
) -> dict[str, Any]: ...

# Compute static C readability metrics and anti-obfuscation gate verdict.
def assess_c_readability(
    original_code: str,
    candidate_code: str,
    *,
    max_line_length: int = 240,
    min_line_ratio_for_multiline: float = 0.15,
    enforce_gate: bool = True,
) -> ReadabilityMetrics: ...

# Normalize, re-verify via compiler evaluator, apply readability gate, deduplicate by program_id, and write JSONL + audit reports.
# Returns report dict with keys: total_raw_rows, malformed_or_schema_invalid, filtered_out_license,
# missing_reference_program, evaluated_candidates, unique_programs_evaluated, accepted_programs,
# failed_rows_logged, overall_acceptance_yield, calibrated_raw_target_1500, calibrated_raw_target_3000,
# by_teacher (keyed by f"{provider}:{model}"), failure_taxonomy, readability_summary.
# Each JSONL row in succeed_out / failed_out includes all EvalResult.to_dict() keys plus:
# shard_id, teacher_provider, teacher_model, teacher_license, prompt_version, candidate_index,
# original_code, rewritten_code, candidate_code, orig_rodata, orig_data, readability.
# Readability gate rejections record failure_reason="readability_gate_failed".
def filter_and_merge_shards(
    raw_paths: list[Path],
    reference_records: dict[str, PreparedRecord],
    teacher_config: TeacherConfig,
    compiler_config: CompilerConfig,
    *,
    succeed_out: Path,
    failed_out: Path,
    open_weight_only: bool = False,
    workers: int = 1,
    report_json_out: Path | None = None,
    report_md_out: Path | None = None,
    readability_audit_out: Path | None = None,
    audit_sample_size: int = 30,
) -> dict[str, Any]: ...

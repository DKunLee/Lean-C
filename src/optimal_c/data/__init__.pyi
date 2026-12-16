from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from optimal_c.evaluator import CompilerConfig, ProgramSpec

@dataclass(frozen=True)
class PreparedRecord:
    program_id: str
    dataset: str
    split: str
    source_code: str
    harness_type: str
    o0_text_bytes: int
    oz_text_bytes: int
    gap_bytes: int
    gap_bucket: str
    o0_rodata_bytes: int
    o0_data_bytes: int
    stdio_tests: tuple[tuple[str, str], ...] = ()
    deps_code: str = ""
    exe_wrapper_code: str = ""
    exebench_io_pairs: tuple[dict[str, Any], ...] = ()
    source_group_id: str = ""

    def to_dict(self) -> dict[str, Any]: ...
    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> PreparedRecord: ...
    def to_program_spec(self) -> ProgramSpec: ...

@dataclass(frozen=True)
class FilterDropCounts:
    raw_seen: int
    dropped_status_or_missing_io: int
    dropped_token_cap: int
    dropped_banned_construct: int
    dropped_not_single_function: int
    dropped_compile_fail: int
    dropped_test_fail_or_nondeterministic: int
    dropped_non_positive_gap: int
    dropped_duplicate: int
    accepted: int

    def to_dict(self) -> dict[str, int]: ...

@dataclass
class LoaderStats:
    raw_rows: int = 0
    dropped_status_or_missing_io: int = 0
    yielded: int = 0

def strip_c_comments(source_code: str) -> str: ...
def estimate_token_count(source_code: str) -> int: ...
def assign_gap_buckets(records: list[PreparedRecord]) -> list[PreparedRecord]: ...
def normalize_c_for_dedup(source_code: str) -> str: ...
def deduplicate_across_splits(
    splits: dict[str, list[PreparedRecord]],
) -> tuple[dict[str, list[PreparedRecord]], dict[str, int]]: ...
def filter_split_candidates(
    candidates: Iterable[ProgramSpec],
    split: str,
    config: CompilerConfig,
    max_tokens: int = 2048,
    max_accepted: int = 0,
    workers: int = 1,
    *,
    pre_dropped_missing_io: int = 0,
    source_groups: dict[str, str] | None = None,
    exclude_hashes: set[str] | None = None,
    cross_split_drops_out: list[int] | None = None,
) -> tuple[list[PreparedRecord], FilterDropCounts]: ...
def build_stratified_shards(
    train_records: list[PreparedRecord],
    num_shards: int = 5,
    seed: int = 42,
) -> tuple[dict[int, list[PreparedRecord]], dict[str, Any]]: ...
def export_shards_and_splits(
    splits: dict[str, list[PreparedRecord]],
    shards: dict[int, list[PreparedRecord]],
    processed_dir: Path,
    shards_dir: Path,
    filter_report: dict[str, Any],
    shard_manifest: dict[str, Any],
) -> None: ...
def iter_exebench_programs(
    split: str,
    raw_dir: Path = ...,
    *,
    download: bool = True,
    stats: LoaderStats | None = None,
    source_groups: dict[str, str] | None = None,
) -> Iterator[ProgramSpec]: ...
def iter_codenet_programs(
    split: str,
    raw_dir: Path = ...,
    *,
    download: bool = True,
    stats: LoaderStats | None = None,
    source_groups: dict[str, str] | None = None,
) -> Iterator[ProgramSpec]: ...

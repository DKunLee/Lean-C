"""Core data structures for prepared C programs and filter drop accounting."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from optimal_c.evaluator import ProgramSpec


@dataclass(frozen=True)
class PreparedRecord:
    """A single filtered and measured C program record ready for training or evaluation."""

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

    def to_dict(self) -> dict[str, Any]:
        """Serialize record to a JSON-compatible dictionary."""
        return {
            "program_id": self.program_id,
            "dataset": self.dataset,
            "split": self.split,
            "source_code": self.source_code,
            "harness_type": self.harness_type,
            "o0_text_bytes": self.o0_text_bytes,
            "oz_text_bytes": self.oz_text_bytes,
            "gap_bytes": self.gap_bytes,
            "gap_bucket": self.gap_bucket,
            "o0_rodata_bytes": self.o0_rodata_bytes,
            "o0_data_bytes": self.o0_data_bytes,
            "stdio_tests": [[inp, out] for inp, out in self.stdio_tests],
            "deps_code": self.deps_code,
            "exe_wrapper_code": self.exe_wrapper_code,
            "exebench_io_pairs": list(self.exebench_io_pairs),
            "source_group_id": self.source_group_id,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> PreparedRecord:
        """Deserialize a record from a dictionary."""
        raw_stdio = data.get("stdio_tests") or ()
        stdio_tests = tuple((str(pair[0]), str(pair[1])) for pair in raw_stdio)
        raw_io = data.get("exebench_io_pairs") or ()
        exebench_io_pairs = tuple(dict(item) for item in raw_io)
        return cls(
            program_id=str(data["program_id"]),
            dataset=str(data["dataset"]),
            split=str(data["split"]),
            source_code=str(data["source_code"]),
            harness_type=str(data["harness_type"]),
            o0_text_bytes=int(data["o0_text_bytes"]),
            oz_text_bytes=int(data["oz_text_bytes"]),
            gap_bytes=int(data["gap_bytes"]),
            gap_bucket=str(data["gap_bucket"]),
            o0_rodata_bytes=int(data["o0_rodata_bytes"]),
            o0_data_bytes=int(data["o0_data_bytes"]),
            stdio_tests=stdio_tests,
            deps_code=str(data.get("deps_code") or ""),
            exe_wrapper_code=str(data.get("exe_wrapper_code") or ""),
            exebench_io_pairs=exebench_io_pairs,
            source_group_id=str(data.get("source_group_id") or ""),
        )

    def to_program_spec(self) -> ProgramSpec:
        """Convert this prepared record into an evaluator ProgramSpec."""
        from optimal_c.evaluator import ProgramSpec

        return ProgramSpec(
            program_id=self.program_id,
            dataset=self.dataset,
            source_code=self.source_code,
            harness_type=self.harness_type,
            stdio_tests=self.stdio_tests,
            deps_code=self.deps_code,
            exe_wrapper_code=self.exe_wrapper_code,
            exebench_io_pairs=self.exebench_io_pairs,
        )


@dataclass(frozen=True)
class FilterDropCounts:
    """Exact stage-by-stage drop ledger for candidate program filtering."""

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

    def to_dict(self) -> dict[str, int]:
        """Serialize drop counts to a JSON-compatible dictionary."""
        return {
            "raw_seen": self.raw_seen,
            "dropped_status_or_missing_io": self.dropped_status_or_missing_io,
            "dropped_token_cap": self.dropped_token_cap,
            "dropped_banned_construct": self.dropped_banned_construct,
            "dropped_not_single_function": self.dropped_not_single_function,
            "dropped_compile_fail": self.dropped_compile_fail,
            "dropped_test_fail_or_nondeterministic": self.dropped_test_fail_or_nondeterministic,
            "dropped_non_positive_gap": self.dropped_non_positive_gap,
            "dropped_duplicate": self.dropped_duplicate,
            "accepted": self.accepted,
        }

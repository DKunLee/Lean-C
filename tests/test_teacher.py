"""Blind contract, unit, readability, and live C-evaluator tests for Stage 2 teacher pipeline."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

from optimal_c.data import PreparedRecord
from optimal_c.evaluator import (
    CompilerConfig,
    FailureReason,
    ProgramSpec,
    measure_original_program,
)
from optimal_c.teacher import (
    PERMISSIVE_OPEN_LICENSES,
    REQUIRED_RAW_FIELDS,
    RawCandidateRow,
    ReadabilityMetrics,
    TeacherConfig,
    assess_c_readability,
    build_teacher_messages,
    create_teacher_backend,
    extract_and_normalize_c_code,
    filter_and_merge_shards,
    generate_shard_rewrites,
    select_stratified_pilot_slice,
)

REPO_ROOT = Path(__file__).resolve().parents[1]

# Verbose single-function C program with dead branches and redundant temporaries
# that -O0 emits verbosely while -Oz folds aggressively.
VERBOSE_SUM_PROGRAM = """\
#include <stdio.h>

int main(void) {
    int n = 0;
    if (scanf("%d", &n) != 1) {
        return 0;
    }
    int acc = 0;
    int dead_a = 17;
    int dead_b = 29;
    int dead_c = dead_a * dead_b + 101;
    if (dead_c < 0) {
        acc += dead_a * 3 + dead_b * 5 + 999;
    }
    for (int i = 1; i <= n; i++) {
        int t1 = i + 0;
        int t2 = t1 * 1;
        int t3 = (t2 + 7) - 7;
        int t4 = (t3 ^ 0) | 0;
        int t5 = t4 + (dead_a - dead_a);
        acc += t5;
    }
    printf("%d\\n", acc);
    return 0;
}
"""

# Partially simplified rewrite: removes dead branches and redundant arithmetic,
# keeping a clean loop so gap shrinks moderately relative to VERBOSE_SUM_PROGRAM.
MODERATE_SUM_PROGRAM = """\
#include <stdio.h>

int main(void) {
    int n = 0;
    if (scanf("%d", &n) != 1) {
        return 0;
    }
    int acc = 0;
    for (int i = 1; i <= n; i++) {
        int v = i;
        acc += v;
    }
    printf("%d\\n", acc);
    return 0;
}
"""

# Strongly simplified closed-form rewrite: much smaller -O0 and smaller gap than MODERATE_SUM_PROGRAM.
COMPACT_SUM_PROGRAM = """\
#include <stdio.h>

int main(void) {
    int n = 0;
    if (scanf("%d", &n) != 1) {
        return 0;
    }
    printf("%d\\n", n * (n + 1) / 2);
    return 0;
}
"""

# Equivalent single-line minified rewrite (valid C, passes evaluator, fails readability gate).
MINIFIED_SUM_PROGRAM = (
    'int scanf(const char *, ...); int printf(const char *, ...); '
    'int main(void){int n=0;if(scanf("%d",&n)!=1)return 0;'
    'printf("%d\\n",n*(n+1)/2);return 0;}\n'
)

STDIO_SUM_TESTS: tuple[tuple[str, str], ...] = (
    ("1\n", "1\n"),
    ("5\n", "15\n"),
    ("10\n", "55\n"),
)

# Original program with an extra branch/volatile sink at -Oz but compact -O0, paired
# with a candidate that has smaller -Oz yet larger (-O0 - -Oz) gap (smaller_oz_larger_gap).
BRANCHY_DOUBLE_PROGRAM = """\
#include <stdio.h>

int main(void) {
    int n = 0;
    if (scanf("%d", &n) != 1) {
        return 0;
    }
    if (n == 1) {
        printf("%d\\n", 2);
    } else if (n == 2) {
        printf("%d\\n", 4);
    } else if (n == 3) {
        printf("%d\\n", 6);
    } else if (n == 4) {
        printf("%d\\n", 8);
    } else if (n == 5) {
        printf("%d\\n", 10);
    } else {
        printf("%d\\n", n * 2);
    }
    return 0;
}
"""

LARGER_GAP_SMALLER_OZ_DOUBLE = """\
#include <stdio.h>

int main(void) {
    int n = 0;
    if (scanf("%d", &n) != 1) {
        return 0;
    }
    int a1 = n + 0;
    int a2 = a1 * 1;
    int a3 = (a2 + 13) - 13;
    int a4 = (a3 ^ 0) | 0;
    int a5 = (a4 + 19) - 19;
    int a6 = a5 * 1 + (a4 - a4);
    int a7 = (a6 + 23) - 23;
    int a8 = a7 * 1 + (a3 - a3);
    int a9 = (a8 + 31) - 31;
    int a10 = a9 * 1 + (a2 - a2);
    int a11 = (a10 + 37) - 37;
    int a12 = a11 * 1 + (a1 - a1);
    int a13 = (a12 + 41) - 41;
    int a14 = a13 * 1 + (a5 - a5);
    int a15 = (a14 + 43) - 43;
    int a16 = a15 * 1 + (a6 - a6);
    int a17 = (a16 + 47) - 47;
    int a18 = a17 * 1 + (a7 - a7);
    int a19 = (a18 + 53) - 53;
    int a20 = a19 * 1 + (a8 - a8);
    int a21 = (a20 + 59) - 59;
    int a22 = a21 * 1 + (a9 - a9);
    int a23 = (a22 + 61) - 61;
    int a24 = a23 * 1 + (a10 - a10);
    int dead = 7 * 11 + 13;
    if (dead < 0) {
        a24 += dead * 5 + 100;
    }
    printf("%d\\n", a24 * 2);
    return 0;
}
"""

STDIO_DOUBLE_TESTS: tuple[tuple[str, str], ...] = (
    ("1\n", "2\n"),
    ("3\n", "6\n"),
    ("7\n", "14\n"),
)


def _load_script_module(script_name: str) -> ModuleType:
    """Load a CLI script module from scripts/ via importlib without touching package internals."""
    script_path = REPO_ROOT / "scripts" / script_name
    spec = importlib.util.spec_from_file_location(f"cli_{script_path.stem}", script_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _make_record(
    program_id: str,
    *,
    dataset: str = "codenet",
    split: str = "train",
    source_code: str = VERBOSE_SUM_PROGRAM,
    harness_type: str = "stdio",
    o0_text_bytes: int = 240,
    oz_text_bytes: int = 80,
    gap_bucket: str = "q2",
    stdio_tests: tuple[tuple[str, str], ...] = STDIO_SUM_TESTS,
    deps_code: str = "",
) -> PreparedRecord:
    return PreparedRecord(
        program_id=program_id,
        dataset=dataset,
        split=split,
        source_code=source_code,
        harness_type=harness_type,
        o0_text_bytes=o0_text_bytes,
        oz_text_bytes=oz_text_bytes,
        gap_bytes=o0_text_bytes - oz_text_bytes,
        gap_bucket=gap_bucket,
        o0_rodata_bytes=16,
        o0_data_bytes=0,
        stdio_tests=stdio_tests,
        deps_code=deps_code,
    )


def _measure_prepared_record(
    program_id: str,
    source_code: str,
    stdio_tests: tuple[tuple[str, str], ...],
    compiler_config: CompilerConfig,
    *,
    dataset: str = "codenet",
    gap_bucket: str = "q2",
) -> PreparedRecord:
    spec = ProgramSpec(
        program_id=program_id,
        dataset=dataset,
        source_code=source_code,
        harness_type="stdio",
        stdio_tests=stdio_tests,
    )
    baseline, err, detail = measure_original_program(spec, compiler_config)
    assert baseline is not None and err is None, f"Baseline failed for {program_id}: {err} {detail}"
    return PreparedRecord(
        program_id=program_id,
        dataset=dataset,
        split="train",
        source_code=source_code,
        harness_type="stdio",
        o0_text_bytes=baseline.o0.text_bytes,
        oz_text_bytes=baseline.oz.text_bytes,
        gap_bytes=baseline.gap_bytes,
        gap_bucket=gap_bucket,
        o0_rodata_bytes=baseline.o0.rodata_bytes,
        o0_data_bytes=baseline.o0.data_bytes,
        stdio_tests=stdio_tests,
    )


def _write_jsonl(path: Path, rows: list[dict[str, Any] | str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [row if isinstance(row, str) else json.dumps(row) for row in rows]
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


# ---------------------------------------------------------------------------
# 1. TeacherConfig & RawCandidateRow contract tests
# ---------------------------------------------------------------------------


def test_teacher_config_from_yaml_and_overrides(tmp_path: Path) -> None:
    """TeacherConfig.from_yaml loads repository config and respects custom YAML overrides."""
    cfg = TeacherConfig.from_yaml(REPO_ROOT / "configs" / "teacher.yaml")
    assert cfg.prompt_version == "v1"
    assert cfg.pilot_size == 200
    assert cfg.temperature == pytest.approx(0.2)
    assert cfg.top_p == pytest.approx(0.95)
    assert cfg.max_new_tokens == 1024
    assert cfg.num_candidates == 1
    assert cfg.max_model_len == 4096
    assert cfg.enforce_readability_gate is True
    assert cfg.max_line_length == 240
    assert cfg.min_line_ratio_for_multiline == pytest.approx(0.15)
    assert cfg.audit_sample_size == 30
    assert isinstance(cfg.shards_dir, Path)
    assert isinstance(cfg.raw_dir, Path)
    assert isinstance(cfg.filtered_dir, Path)
    assert isinstance(cfg.accepted_pairs_path, Path)
    assert isinstance(cfg.failed_rewrites_path, Path)
    assert set(cfg.open_weight_licenses) == set(PERMISSIVE_OPEN_LICENSES)

    custom_yaml = tmp_path / "custom_teacher.yaml"
    custom_yaml.write_text(
        """\
teacher:
  prompt_version: v1
  pilot_size: 40
  temperature: 0.4
  top_p: 0.9
  max_new_tokens: 512
  num_candidates: 3
  max_model_len: 2048
readability:
  enforce_gate: false
  max_line_length: 180
  min_line_ratio_for_multiline: 0.25
  audit_sample_size: 12
paths:
  shards_dir: custom/shards
  raw_dir: custom/raw
  filtered_dir: custom/filtered
  accepted_pairs_path: custom/filtered/ok.jsonl
  failed_rewrites_path: custom/filtered/bad.jsonl
schema:
  open_weight_licenses:
    - apache-2.0
    - mit
""",
        encoding="utf-8",
    )
    custom = TeacherConfig.from_yaml(custom_yaml)
    assert custom.pilot_size == 40
    assert custom.temperature == pytest.approx(0.4)
    assert custom.top_p == pytest.approx(0.9)
    assert custom.max_new_tokens == 512
    assert custom.num_candidates == 3
    assert custom.max_model_len == 2048
    assert custom.enforce_readability_gate is False
    assert custom.max_line_length == 180
    assert custom.min_line_ratio_for_multiline == pytest.approx(0.25)
    assert custom.audit_sample_size == 12
    assert custom.shards_dir == Path("custom/shards")
    assert custom.open_weight_licenses == ("apache-2.0", "mit")


def test_raw_candidate_row_round_trip() -> None:
    """RawCandidateRow serializes all 9 required fields plus optional metadata and round-trips."""
    row = RawCandidateRow(
        program_id="codenet_p001",
        shard_id=0,
        dataset="codenet",
        teacher_provider="vllm",
        teacher_model="Qwen/Qwen3-Coder-30B-A3B-Instruct",
        teacher_license="apache-2.0",
        prompt_version="v1",
        original_code=VERBOSE_SUM_PROGRAM,
        rewritten_code=COMPACT_SUM_PROGRAM,
        candidate_index=2,
        generation_seconds=1.75,
    )
    as_dict = row.to_dict()
    assert len(REQUIRED_RAW_FIELDS) == 9
    for field in REQUIRED_RAW_FIELDS:
        assert field in as_dict
    assert json.dumps(as_dict)

    reconstructed = RawCandidateRow.from_dict(as_dict)
    assert reconstructed == row

    # Optional fields default cleanly when omitted from raw dict
    minimal_dict = {k: v for k, v in as_dict.items() if k in REQUIRED_RAW_FIELDS}
    minimal_row = RawCandidateRow.from_dict(minimal_dict)
    assert minimal_row.candidate_index == 0
    assert minimal_row.generation_seconds is None


@pytest.mark.parametrize(
    "missing_field",
    [
        "program_id",
        "shard_id",
        "dataset",
        "teacher_provider",
        "teacher_model",
        "teacher_license",
        "prompt_version",
        "original_code",
        "rewritten_code",
    ],
)
def test_raw_candidate_row_rejects_missing_required_field(missing_field: str) -> None:
    """Missing any of the 9 required provenance fields must fail validation."""
    valid_payload: dict[str, Any] = {
        "program_id": "p1",
        "shard_id": 0,
        "dataset": "codenet",
        "teacher_provider": "mock",
        "teacher_model": "mock-v1",
        "teacher_license": "apache-2.0",
        "prompt_version": "v1",
        "original_code": "int main(void) { return 0; }",
        "rewritten_code": "int main(void) { return 0; }",
    }
    del valid_payload[missing_field]
    with pytest.raises((ValueError, KeyError)):
        RawCandidateRow.from_dict(valid_payload)


@pytest.mark.parametrize("bad_shard_id", [True, False, -1, -5, "not_an_int", None])
def test_raw_candidate_row_rejects_invalid_shard_id(bad_shard_id: Any) -> None:
    """Boolean, negative, or non-numeric shard_id values must raise ValueError."""
    payload: dict[str, Any] = {
        "program_id": "p1",
        "shard_id": bad_shard_id,
        "dataset": "codenet",
        "teacher_provider": "mock",
        "teacher_model": "mock-v1",
        "teacher_license": "apache-2.0",
        "prompt_version": "v1",
        "original_code": "int main(void) { return 0; }",
        "rewritten_code": "int main(void) { return 0; }",
    }
    with pytest.raises((ValueError, TypeError)):
        RawCandidateRow.from_dict(payload)


@pytest.mark.parametrize(
    "empty_field",
    [
        "program_id",
        "dataset",
        "teacher_provider",
        "teacher_model",
        "teacher_license",
        "prompt_version",
    ],
)
@pytest.mark.parametrize("empty_value", ["", "   "])
def test_raw_candidate_row_rejects_empty_string_fields(
    empty_field: str,
    empty_value: str,
) -> None:
    """Empty or whitespace-only provenance string fields must raise ValueError."""
    payload: dict[str, Any] = {
        "program_id": "p1",
        "shard_id": 1,
        "dataset": "exebench",
        "teacher_provider": "vllm",
        "teacher_model": "qwen",
        "teacher_license": "apache-2.0",
        "prompt_version": "v1",
        "original_code": "int f(int x) { return x; }",
        "rewritten_code": "int f(int x) { return x; }",
    }
    payload[empty_field] = empty_value
    with pytest.raises(ValueError):
        RawCandidateRow.from_dict(payload)


# ---------------------------------------------------------------------------
# 2. Prompt construction (build_teacher_messages)
# ---------------------------------------------------------------------------


def test_build_teacher_messages_stdio_and_banned_warnings() -> None:
    """Stdio prompts return [system, user] messages with banned-construct and I/O guidance."""
    rec = _make_record("cn_1", dataset="codenet", harness_type="stdio")
    messages = build_teacher_messages(rec, prompt_version="v1")
    assert len(messages) == 2
    assert [m["role"] for m in messages] == ["system", "user"]

    combined = (messages[0]["content"] + "\n" + messages[1]["content"]).lower()
    assert VERBOSE_SUM_PROGRAM.strip() in messages[1]["content"]
    # Mentions optimization gap and banned constructs
    assert "-o0" in combined and "-oz" in combined
    assert "asm" in combined
    assert "pragma" in combined
    assert "__attribute__" in combined
    assert "__builtin_" in combined
    # Stdio guidance (stdin/stdout or main)
    assert "stdin" in combined or "stdout" in combined or "main" in combined


def test_build_teacher_messages_exebench_deps_strips_linemarkers() -> None:
    """ExeBench prompts include read-only deps_code while stripping # <line> linemarkers."""
    deps_with_markers = (
        '# 1 "deps.h"\n'
        '# 14 "/usr/include/stdio.h" 3 4\n'
        "typedef struct { int left; int right; } Pair;\n"
        '# 22 "deps.h" 2\n'
        "extern int helper_add(Pair p);\n"
    )
    target_fn = (
        "int compute_pair(Pair p) {\n"
        "    int a = p.left + 0;\n"
        "    int b = p.right * 1;\n"
        "    return a + b;\n"
        "}\n"
    )
    rec = _make_record(
        "eb_1",
        dataset="exebench",
        harness_type="exebench",
        source_code=target_fn,
        deps_code=deps_with_markers,
        stdio_tests=(),
    )
    messages = build_teacher_messages(rec, prompt_version="v1")
    assert [m["role"] for m in messages] == ["system", "user"]
    user_msg = messages[1]["content"]

    assert "typedef struct { int left; int right; } Pair;" in user_msg
    assert "extern int helper_add(Pair p);" in user_msg
    assert "int compute_pair(Pair p)" in user_msg
    # Preprocessor linemarkers in deps_code must be stripped
    assert '# 1 "deps.h"' not in user_msg
    assert '# 14 "/usr/include/stdio.h"' not in user_msg
    assert '# 22 "deps.h"' not in user_msg
    # Read-only guidance should instruct not to redefine deps_code symbols
    assert "deps_code" in user_msg or "read-only" in user_msg.lower()


def test_build_teacher_messages_unsupported_version_raises() -> None:
    """Unsupported prompt_version raises ValueError."""
    rec = _make_record("cn_bad_ver")
    with pytest.raises(ValueError):
        build_teacher_messages(rec, prompt_version="v999")


# ---------------------------------------------------------------------------
# 3. Extraction & normalization (extract_and_normalize_c_code)
# ---------------------------------------------------------------------------


def test_extract_and_normalize_c_code_think_tags_and_fences() -> None:
    """Strip <think> blocks (closed and unclosed), prefer C fences, and normalize line endings."""
    # Closed <think> + ```c fence with CRLF and linemarkers
    raw_closed = (
        "<think>\r\nLet's remove redundant temps and dead branches.\r\n"
        "```c\r\nint wrong_in_think(void) { return -1; }\r\n```\r\n"
        "</think>\r\n"
        "Here is the simplified rewrite:\r\n"
        "```c\r\n"
        '# 1 "prog.c"\r\n'
        '# 9 "<built-in>" 2\r\n'
        "int add(int a, int b) {\r\n"
        "    return a + b;\r\n"
        "}\r\n"
        "```\r\n"
    )
    extracted = extract_and_normalize_c_code(raw_closed)
    assert "\r" not in extracted
    assert "<think>" not in extracted
    assert "wrong_in_think" not in extracted
    assert '# 1 "prog.c"' not in extracted
    assert '# 9 "<built-in>"' not in extracted
    assert "int add(int a, int b)" in extracted
    assert "return a + b;" in extracted

    # Unclosed <think> followed by ```c fence
    raw_unclosed = (
        "<think>Analyzing loop overhead and constant folding...\n"
        "```c\n"
        "int square(int x) {\n"
        "    return x * x;\n"
        "}\n"
        "```\n"
    )
    extracted_unclosed = extract_and_normalize_c_code(raw_unclosed)
    assert "<think>" not in extracted_unclosed
    assert "int square(int x)" in extracted_unclosed
    assert "return x * x;" in extracted_unclosed

    # Multi-fence output: ignore non-C blocks and pick the C code block
    raw_multi = (
        "Summary of changes:\n"
        "```text\n"
        "- Removed unused variables\n"
        "- Folded arithmetic\n"
        "```\n"
        "Final code:\n"
        "```c\n"
        "#include <stdio.h>\n"
        "int main(void) {\n"
        '    puts("ok");\n'
        "    return 0;\n"
        "}\n"
        "```\n"
    )
    extracted_multi = extract_and_normalize_c_code(raw_multi)
    assert "Removed unused variables" not in extracted_multi
    assert "#include <stdio.h>" in extracted_multi
    assert 'puts("ok");' in extracted_multi


def test_extract_and_normalize_c_code_unfenced_and_non_c_prose() -> None:
    """Unfenced C function is preserved, while pure prose or empty text returns ''."""
    unfenced = (
        '# 1 "foo.c"\r\n'
        "int triple(int x) {\r\n"
        "    return x * 3;\r\n"
        "}\r\n"
    )
    out = extract_and_normalize_c_code(unfenced)
    assert "\r" not in out
    assert '# 1 "foo.c"' not in out
    assert "int triple(int x)" in out
    assert "return x * 3;" in out

    assert extract_and_normalize_c_code("") == ""
    assert extract_and_normalize_c_code("   \n\t  ") == ""
    assert (
        extract_and_normalize_c_code(
            "This program is already compact and cannot be rewritten further."
        )
        == ""
    )


# ---------------------------------------------------------------------------
# 4. Stratified pilot slice selection
# ---------------------------------------------------------------------------


def test_select_stratified_pilot_slice_deterministic_and_balanced() -> None:
    """Stratified pilot sampling is deterministic per seed and balanced across (dataset, gap_bucket)."""
    records: list[PreparedRecord] = []
    idx = 0
    for dataset in ("exebench", "codenet"):
        for bucket in ("q0", "q1", "q2", "q3"):
            for k in range(10):
                idx += 1
                records.append(
                    _make_record(
                        f"{dataset}_{bucket}_{k:02d}",
                        dataset=dataset,
                        gap_bucket=bucket,
                        o0_text_bytes=120 + idx,
                        oz_text_bytes=40,
                    )
                )

    slice_a = select_stratified_pilot_slice(records, pilot_size=32, seed=42)
    slice_b = select_stratified_pilot_slice(records, pilot_size=32, seed=42)
    slice_c = select_stratified_pilot_slice(records, pilot_size=32, seed=99)

    assert len(slice_a) == 32
    assert [r.program_id for r in slice_a] == [r.program_id for r in slice_b]
    assert len({r.program_id for r in slice_a}) == 32
    assert [r.program_id for r in slice_a] != [r.program_id for r in slice_c]

    # Exactly 4 records from each of the 8 (dataset, gap_bucket) strata
    counts: dict[tuple[str, str], int] = {}
    for rec in slice_a:
        key = (rec.dataset, rec.gap_bucket)
        counts[key] = counts.get(key, 0) + 1
    assert len(counts) == 8
    assert all(count == 4 for count in counts.values())

    # Requesting >= len(records) returns all unique records
    full_slice = select_stratified_pilot_slice(records, pilot_size=200, seed=42)
    assert len(full_slice) == len(records)
    assert len({r.program_id for r in full_slice}) == len(records)


# ---------------------------------------------------------------------------
# 5. Shard generation, mock backend, and crash-safe resume
# ---------------------------------------------------------------------------


class _CountingMockBackend:
    """Deterministic test backend that records call counts and returns clean C candidates."""

    def __init__(self) -> None:
        self.batch_calls: int = 0
        self.total_prompts_sent: int = 0

    def generate_candidates(
        self,
        messages_batch: list[list[dict[str, str]]],
        *,
        num_candidates: int = 1,
        temperature: float = 0.2,
        top_p: float = 0.95,
        max_new_tokens: int = 1024,
    ) -> list[list[str]]:
        self.batch_calls += 1
        self.total_prompts_sent += len(messages_batch)
        outputs: list[list[str]] = []
        for _ in messages_batch:
            cands = [
                f"```c\n/* cand {i} */\n{COMPACT_SUM_PROGRAM}```"
                for i in range(num_candidates)
            ]
            outputs.append(cands)
        return outputs


def test_create_mock_backend_and_generate_shard_rewrites_with_resume(tmp_path: Path) -> None:
    """Mock backend generates k=2 rows with 9 required fields and crash-safe resume."""
    with pytest.raises(ValueError):
        create_teacher_backend("nonexistent_provider_xyz", "some-model")

    mock_backend = create_teacher_backend("mock", "mock-v1")
    cfg = TeacherConfig(num_candidates=2)
    records = [_make_record(f"prog_{i}") for i in range(4)]
    out_path = tmp_path / "raw" / "shard_0_mock.jsonl"

    summary = generate_shard_rewrites(
        records,
        shard_id=0,
        backend=mock_backend,
        provider="mock",
        model="mock-v1",
        teacher_license="apache-2.0",
        config=cfg,
        output_path=out_path,
        num_candidates=2,
        batch_size=2,
        resume=True,
    )

    expected_summary_keys = {
        "shard_id",
        "provider",
        "model",
        "teacher_license",
        "total_shard_records",
        "skipped_existing_programs",
        "generated_programs",
        "rows_written",
        "num_candidates",
        "elapsed_seconds",
        "output_path",
    }
    assert expected_summary_keys.issubset(summary.keys())
    assert summary["shard_id"] == 0
    assert summary["total_shard_records"] == 4
    assert summary["skipped_existing_programs"] == 0
    assert summary["generated_programs"] == 4
    assert summary["rows_written"] == 8
    assert summary["num_candidates"] == 2

    lines = out_path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 8
    for line in lines:
        raw_obj = json.loads(line)
        for field in REQUIRED_RAW_FIELDS:
            assert field in raw_obj
        parsed = RawCandidateRow.from_dict(raw_obj)
        assert parsed.shard_id == 0
        assert parsed.teacher_provider == "mock"
        assert parsed.teacher_model == "mock-v1"
        assert parsed.teacher_license == "apache-2.0"
        assert parsed.candidate_index in (0, 1)
        assert parsed.rewritten_code.strip() != ""

    # Full skip on second run with resume=True
    counting_backend = _CountingMockBackend()
    summary_rerun = generate_shard_rewrites(
        records,
        shard_id=0,
        backend=counting_backend,
        provider="mock",
        model="mock-v1",
        teacher_license="apache-2.0",
        config=cfg,
        output_path=out_path,
        num_candidates=2,
        batch_size=2,
        resume=True,
    )
    assert summary_rerun["skipped_existing_programs"] == 4
    assert summary_rerun["generated_programs"] == 0
    assert summary_rerun["rows_written"] == 0
    assert counting_backend.total_prompts_sent == 0
    assert len(out_path.read_text(encoding="utf-8").splitlines()) == 8

    # Partial candidate fill & ignoring empty rewritten_code rows
    partial_path = tmp_path / "raw" / "shard_0_partial.jsonl"
    base_row = {
        "shard_id": 0,
        "dataset": "codenet",
        "teacher_provider": "mock",
        "teacher_model": "mock-v1",
        "teacher_license": "apache-2.0",
        "prompt_version": "v1",
        "original_code": VERBOSE_SUM_PROGRAM,
    }
    _write_jsonl(
        partial_path,
        [
            # prog_0: 2 valid candidates -> completely done
            {**base_row, "program_id": "prog_0", "candidate_index": 0, "rewritten_code": COMPACT_SUM_PROGRAM},
            {**base_row, "program_id": "prog_0", "candidate_index": 1, "rewritten_code": MODERATE_SUM_PROGRAM},
            # prog_1: 1 valid candidate + 1 empty candidate (must be ignored) -> needs 1 more
            {**base_row, "program_id": "prog_1", "candidate_index": 0, "rewritten_code": COMPACT_SUM_PROGRAM},
            {**base_row, "program_id": "prog_1", "candidate_index": 1, "rewritten_code": ""},
            # prog_2: only whitespace rewritten_code -> treated as 0 completed -> needs 2
            {**base_row, "program_id": "prog_2", "candidate_index": 0, "rewritten_code": "   \n"},
            # prog_3: absent -> needs 2
        ],
    )
    resume_backend = _CountingMockBackend()
    summary_partial = generate_shard_rewrites(
        records,
        shard_id=0,
        backend=resume_backend,
        provider="mock",
        model="mock-v1",
        teacher_license="apache-2.0",
        config=cfg,
        output_path=partial_path,
        num_candidates=2,
        batch_size=2,
        resume=True,
    )
    assert summary_partial["skipped_existing_programs"] == 1
    assert summary_partial["generated_programs"] == 3
    assert summary_partial["rows_written"] == 5
    assert resume_backend.total_prompts_sent == 3

    valid_by_prog: dict[str, list[dict[str, Any]]] = {}
    for line in partial_path.read_text(encoding="utf-8").splitlines():
        row_obj = json.loads(line)
        if str(row_obj.get("rewritten_code", "")).strip():
            valid_by_prog.setdefault(row_obj["program_id"], []).append(row_obj)
    for rec in records:
        assert len(valid_by_prog[rec.program_id]) == 2


# ---------------------------------------------------------------------------
# 6. Static readability metrics & anti-obfuscation gate
# ---------------------------------------------------------------------------


def test_assess_c_readability_clean_minified_packed_and_literals() -> None:
    """Readability gate passes clean C & tricky literals, rejects minified/packed code."""
    clean = assess_c_readability(VERBOSE_SUM_PROGRAM, COMPACT_SUM_PROGRAM)
    assert isinstance(clean, ReadabilityMetrics)
    assert clean.passed_readability_gate is True
    assert clean.readability_reason == ""
    assert clean.orig_loc >= 10
    assert clean.cand_loc >= 5
    assert clean.cand_max_line_len <= 240
    assert clean.orig_avg_ident_len > 0
    assert clean.cand_avg_ident_len > 0
    assert clean.orig_max_nesting >= 2
    assert clean.cand_max_nesting >= 1
    assert json.dumps(clean.to_dict())

    # Single-line collapse from multi-line original (orig_loc >= 6 -> cand_loc == 1)
    minified = assess_c_readability(VERBOSE_SUM_PROGRAM, MINIFIED_SUM_PROGRAM)
    assert minified.cand_loc == 1
    assert minified.passed_readability_gate is False
    assert minified.readability_reason != ""

    # >240-char packed code line inside a multi-line program
    packed_line = "    int total = " + " + ".join(f"v_{i}" for i in range(45)) + ";"
    assert len(packed_line) > 240
    packed_program = (
        "#include <stdio.h>\n"
        "int main(void) {\n"
        "    int x = 1;\n"
        f"{packed_line}\n"
        '    printf("%d\\n", total + x);\n'
        "    return 0;\n"
        "}\n"
    )
    packed_res = assess_c_readability(VERBOSE_SUM_PROGRAM, packed_program)
    assert packed_res.cand_max_line_len > 240
    assert packed_res.passed_readability_gate is False
    assert packed_res.readability_reason != ""

    # Semicolons and braces inside string literals / comments must not cause false positives
    tricky_literals = """\
#include <stdio.h>

int main(void) {
    /* comment with packed syntax: {{{ a; b; c; d; e; f; g; }}} */
    // line comment: {{{ x; y; z; w; u; v; }}}
    const char *fmt = "{a; b; c; d; e; f; g; {h; i; j;}}\\n";
    int n = 0;
    if (scanf("%d", &n) != 1) {
        return 0;
    }
    printf("%s%d\\n", fmt, n * (n + 1) / 2);
    return 0;
}
"""
    literal_res = assess_c_readability(VERBOSE_SUM_PROGRAM, tricky_literals)
    assert literal_res.passed_readability_gate is True
    assert literal_res.readability_reason == ""
    assert literal_res.cand_max_nesting == 2

    # enforce_gate=False records metrics without rejecting minified/packed code
    unenforced_min = assess_c_readability(
        VERBOSE_SUM_PROGRAM,
        MINIFIED_SUM_PROGRAM,
        enforce_gate=False,
    )
    assert unenforced_min.passed_readability_gate is True
    assert unenforced_min.cand_loc == 1

    unenforced_packed = assess_c_readability(
        VERBOSE_SUM_PROGRAM,
        packed_program,
        enforce_gate=False,
    )
    assert unenforced_packed.passed_readability_gate is True
    assert unenforced_packed.cand_max_line_len > 240


# ---------------------------------------------------------------------------
# 7. Live C-evaluator filter_and_merge_shards integration tests
# ---------------------------------------------------------------------------


def test_filter_and_merge_shards_dedup_readability_taxonomy_and_license(tmp_path: Path) -> None:
    """Live compiler filter tests dedup, pre-dedup teacher stats, readability, taxonomy, and licensing."""
    compiler_cfg = CompilerConfig()
    teacher_cfg = TeacherConfig(enforce_readability_gate=True, audit_sample_size=10)

    rec_sum = _measure_prepared_record("prog_sum", VERBOSE_SUM_PROGRAM, STDIO_SUM_TESTS, compiler_cfg)
    rec_min = _measure_prepared_record("prog_minified", VERBOSE_SUM_PROGRAM, STDIO_SUM_TESTS, compiler_cfg)
    rec_err = _measure_prepared_record("prog_errors", VERBOSE_SUM_PROGRAM, STDIO_SUM_TESTS, compiler_cfg)
    rec_d001 = _measure_prepared_record(
        "prog_smaller_oz",
        BRANCHY_DOUBLE_PROGRAM,
        STDIO_DOUBLE_TESTS,
        compiler_cfg,
        gap_bucket="q1",
    )
    rec_prop = _measure_prepared_record(
        "prog_prop",
        VERBOSE_SUM_PROGRAM,
        STDIO_SUM_TESTS,
        compiler_cfg,
        gap_bucket="q3",
    )
    reference_records = {
        rec.program_id: rec
        for rec in (rec_sum, rec_min, rec_err, rec_d001, rec_prop)
    }

    # Shard A (apache-2.0):
    # - prog_sum cand 0: compile error; cand 1: MODERATE_SUM_PROGRAM (succeeds -> success@k=1, success@1=0 on prog_sum)
    # - prog_minified cand 0: MINIFIED_SUM_PROGRAM (passes clang/tests, rejected by readability gate)
    # - prog_errors cand 0: compile error; cand 1: wrong output
    # - prog_smaller_oz cand 0: LARGER_GAP_SMALLER_OZ_DOUBLE -> smaller_oz_larger_gap
    # - plus one malformed JSON line and one missing reference program
    shard_a = tmp_path / "raw" / "shard_0_teacher_a.jsonl"
    _write_jsonl(
        shard_a,
        [
            "{not valid json",
            {
                "program_id": "unknown_prog",
                "shard_id": 0,
                "dataset": "codenet",
                "teacher_provider": "vllm",
                "teacher_model": "teacher-a",
                "teacher_license": "apache-2.0",
                "prompt_version": "v1",
                "original_code": VERBOSE_SUM_PROGRAM,
                "rewritten_code": COMPACT_SUM_PROGRAM,
                "candidate_index": 0,
            },
            {
                "program_id": "prog_sum",
                "shard_id": 0,
                "dataset": "codenet",
                "teacher_provider": "vllm",
                "teacher_model": "teacher-a",
                "teacher_license": "apache-2.0",
                "prompt_version": "v1",
                "original_code": VERBOSE_SUM_PROGRAM,
                "rewritten_code": "int main(void) { return undef_var_abc; }",
                "candidate_index": 0,
            },
            {
                "program_id": "prog_sum",
                "shard_id": 0,
                "dataset": "codenet",
                "teacher_provider": "vllm",
                "teacher_model": "teacher-a",
                "teacher_license": "apache-2.0",
                "prompt_version": "v1",
                "original_code": VERBOSE_SUM_PROGRAM,
                "rewritten_code": f"<think>simplify</think>\n```c\n{MODERATE_SUM_PROGRAM}```",
                "candidate_index": 1,
            },
            {
                "program_id": "prog_minified",
                "shard_id": 0,
                "dataset": "codenet",
                "teacher_provider": "vllm",
                "teacher_model": "teacher-a",
                "teacher_license": "apache-2.0",
                "prompt_version": "v1",
                "original_code": VERBOSE_SUM_PROGRAM,
                "rewritten_code": MINIFIED_SUM_PROGRAM,
                "candidate_index": 0,
            },
            {
                "program_id": "prog_errors",
                "shard_id": 0,
                "dataset": "codenet",
                "teacher_provider": "vllm",
                "teacher_model": "teacher-a",
                "teacher_license": "apache-2.0",
                "prompt_version": "v1",
                "original_code": VERBOSE_SUM_PROGRAM,
                "rewritten_code": "int main(void) { return bad_symbol_xyz; }",
                "candidate_index": 0,
            },
            {
                "program_id": "prog_errors",
                "shard_id": 0,
                "dataset": "codenet",
                "teacher_provider": "vllm",
                "teacher_model": "teacher-a",
                "teacher_license": "apache-2.0",
                "prompt_version": "v1",
                "original_code": VERBOSE_SUM_PROGRAM,
                "rewritten_code": (
                    "#include <stdio.h>\n"
                    "int main(void) {\n"
                    "    int n = 0;\n"
                    '    if (scanf("%d", &n) != 1) return 0;\n'
                    '    printf("%d\\n", n + 999);\n'
                    "    return 0;\n"
                    "}\n"
                ),
                "candidate_index": 1,
            },
            {
                "program_id": "prog_smaller_oz",
                "shard_id": 0,
                "dataset": "codenet",
                "teacher_provider": "vllm",
                "teacher_model": "teacher-a",
                "teacher_license": "apache-2.0",
                "prompt_version": "v1",
                "original_code": BRANCHY_DOUBLE_PROGRAM,
                "rewritten_code": LARGER_GAP_SMALLER_OZ_DOUBLE,
                "candidate_index": 0,
            },
        ],
    )

    # Shard B (mit): competes on prog_sum with strictly better COMPACT_SUM_PROGRAM (cand 0)
    # and MODERATE_SUM_PROGRAM (cand 1) to test best-of-k + cross-teacher dedup.
    shard_b = tmp_path / "raw" / "shard_1_teacher_b.jsonl"
    _write_jsonl(
        shard_b,
        [
            {
                "program_id": "prog_sum",
                "shard_id": 1,
                "dataset": "codenet",
                "teacher_provider": "openrouter",
                "teacher_model": "teacher-b",
                "teacher_license": "mit",
                "prompt_version": "v1",
                "original_code": VERBOSE_SUM_PROGRAM,
                "rewritten_code": COMPACT_SUM_PROGRAM,
                "candidate_index": 0,
            },
            {
                "program_id": "prog_sum",
                "shard_id": 1,
                "dataset": "codenet",
                "teacher_provider": "openrouter",
                "teacher_model": "teacher-b",
                "teacher_license": "mit",
                "prompt_version": "v1",
                "original_code": VERBOSE_SUM_PROGRAM,
                "rewritten_code": MODERATE_SUM_PROGRAM,
                "candidate_index": 1,
            },
        ],
    )

    # Shard C (proprietary): only teacher rewriting prog_prop
    shard_c = tmp_path / "raw" / "shard_2_prop.jsonl"
    _write_jsonl(
        shard_c,
        [
            {
                "program_id": "prog_prop",
                "shard_id": 2,
                "dataset": "codenet",
                "teacher_provider": "openai",
                "teacher_model": "gpt-prop",
                "teacher_license": "proprietary",
                "prompt_version": "v1",
                "original_code": VERBOSE_SUM_PROGRAM,
                "rewritten_code": COMPACT_SUM_PROGRAM,
                "candidate_index": 0,
            },
        ],
    )

    out_all = tmp_path / "out_all"
    succeed_all = out_all / "data_succeed.jsonl"
    failed_all = out_all / "data_failed.jsonl"
    report_json = out_all / "report.json"
    report_md = out_all / "report.md"
    audit_md = out_all / "readability_audit.md"

    report = filter_and_merge_shards(
        [shard_a, shard_b, shard_c],
        reference_records,
        teacher_cfg,
        compiler_cfg,
        succeed_out=succeed_all,
        failed_out=failed_all,
        open_weight_only=False,
        workers=1,
        report_json_out=report_json,
        report_md_out=report_md,
        readability_audit_out=audit_md,
        audit_sample_size=10,
    )

    expected_report_keys = {
        "total_raw_rows",
        "malformed_or_schema_invalid",
        "filtered_out_license",
        "missing_reference_program",
        "evaluated_candidates",
        "unique_programs_evaluated",
        "accepted_programs",
        "failed_rows_logged",
        "overall_acceptance_yield",
        "calibrated_raw_target_1500",
        "calibrated_raw_target_3000",
        "by_teacher",
        "failure_taxonomy",
        "readability_summary",
    }
    assert expected_report_keys.issubset(report.keys())
    assert report["malformed_or_schema_invalid"] == 1
    assert report["missing_reference_program"] == 1
    assert report["filtered_out_license"] == 0
    assert report["accepted_programs"] == 2  # prog_sum + prog_prop
    assert report["calibrated_raw_target_1500"] > 0
    assert report["calibrated_raw_target_3000"] >= report["calibrated_raw_target_1500"]

    # Check output files written and parseable
    assert report_json.is_file()
    assert json.loads(report_json.read_text(encoding="utf-8")) == report
    assert report_md.is_file() and len(report_md.read_text(encoding="utf-8").strip()) > 0
    assert audit_md.is_file() and "prog_sum" in audit_md.read_text(encoding="utf-8")

    # Deduplication: <= 1 row per program_id in succeed_out, picking highest relative_gap_reduction
    succeed_rows = [json.loads(line) for line in succeed_all.read_text(encoding="utf-8").splitlines()]
    assert len(succeed_rows) == 2
    succeed_by_id = {row["program_id"]: row for row in succeed_rows}
    assert set(succeed_by_id.keys()) == {"prog_sum", "prog_prop"}

    sum_winner = succeed_by_id["prog_sum"]
    assert sum_winner["succeeded"] is True
    assert sum_winner["teacher_provider"] == "openrouter"
    assert sum_winner["teacher_model"] == "teacher-b"
    assert sum_winner["candidate_index"] == 0
    assert "n * (n + 1) / 2" in sum_winner["candidate_code"]
    for extra_key in (
        "shard_id",
        "teacher_provider",
        "teacher_model",
        "teacher_license",
        "prompt_version",
        "candidate_index",
        "original_code",
        "rewritten_code",
        "candidate_code",
        "orig_rodata",
        "orig_data",
        "readability",
    ):
        assert extra_key in sum_winner

    # Crucial contract: by_teacher keeps full pre-dedup success@1 and success@k for BOTH teachers
    by_teacher = report["by_teacher"]
    assert "vllm:teacher-a" in by_teacher
    assert "openrouter:teacher-b" in by_teacher
    assert "openai:gpt-prop" in by_teacher

    stats_a = by_teacher["vllm:teacher-a"]
    stats_b = by_teacher["openrouter:teacher-b"]
    assert stats_a["success_at_1_programs"] == 0
    assert stats_a["success_at_k_programs"] == 1
    assert stats_b["success_at_1_programs"] == 1
    assert stats_b["success_at_k_programs"] == 1

    # Failed rows & failure_taxonomy checks
    failed_rows = [json.loads(line) for line in failed_all.read_text(encoding="utf-8").splitlines()]
    failed_reasons = {row["failure_reason"] for row in failed_rows}
    assert "readability_gate_failed" in failed_reasons
    assert FailureReason.COMPILE_ERROR_O0.value in failed_reasons
    assert FailureReason.TEST_OUTPUT_MISMATCH.value in failed_reasons
    assert FailureReason.SMALLER_OZ_LARGER_GAP.value in failed_reasons

    min_fail_rows = [r for r in failed_rows if r["program_id"] == "prog_minified"]
    assert len(min_fail_rows) == 1
    assert min_fail_rows[0]["succeeded"] is False
    assert min_fail_rows[0]["failure_reason"] == "readability_gate_failed"
    assert min_fail_rows[0]["readability"]["passed_readability_gate"] is False

    taxonomy = report["failure_taxonomy"]
    assert taxonomy.get("readability_gate_failed", 0) >= 1
    assert taxonomy.get(FailureReason.COMPILE_ERROR_O0.value, 0) >= 1
    assert taxonomy.get(FailureReason.TEST_OUTPUT_MISMATCH.value, 0) >= 1
    assert taxonomy.get(FailureReason.SMALLER_OZ_LARGER_GAP.value, 0) >= 1

    # Now re-run with open_weight_only=True: proprietary row must be filtered out
    out_open = tmp_path / "out_open"
    report_open = filter_and_merge_shards(
        [shard_a, shard_b, shard_c],
        reference_records,
        teacher_cfg,
        compiler_cfg,
        succeed_out=out_open / "data_succeed.jsonl",
        failed_out=out_open / "data_failed.jsonl",
        open_weight_only=True,
        workers=1,
    )
    assert report_open["filtered_out_license"] == 1
    assert "openai:gpt-prop" not in report_open["by_teacher"]
    assert "vllm:teacher-a" in report_open["by_teacher"]
    assert "openrouter:teacher-b" in report_open["by_teacher"]
    open_succeed = [
        json.loads(line)
        for line in (out_open / "data_succeed.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert [row["program_id"] for row in open_succeed] == ["prog_sum"]


# ---------------------------------------------------------------------------
# 8. End-to-end CLI pipeline test (02_generate_teacher.py -> 03_filter_pairs.py)
# ---------------------------------------------------------------------------


def test_cli_pipeline_generate_then_filter_end_to_end(tmp_path: Path) -> None:
    """In-process CLI pipeline runs 02_generate_teacher.py (mock, k=2) -> 03_filter_pairs.py."""
    compiler_cfg = CompilerConfig()
    rec_0 = _measure_prepared_record("cli_prog_0", VERBOSE_SUM_PROGRAM, STDIO_SUM_TESTS, compiler_cfg)
    rec_1 = _measure_prepared_record(
        "cli_prog_1",
        BRANCHY_DOUBLE_PROGRAM,
        STDIO_DOUBLE_TESTS,
        compiler_cfg,
        gap_bucket="q1",
    )

    shards_dir = tmp_path / "shards"
    raw_dir = tmp_path / "raw"
    filtered_dir = tmp_path / "filtered"
    reports_dir = tmp_path / "reports"

    shard_0_path = shards_dir / "shard_0.jsonl"
    _write_jsonl(shard_0_path, [rec_0.to_dict(), rec_1.to_dict()])

    raw_out = raw_dir / "shard_0_mock-v1.jsonl"
    gen_stats = reports_dir / "gen_stats.json"

    gen_mod = _load_script_module("02_generate_teacher.py")
    gen_rc = gen_mod.main(
        [
            "--config",
            str(REPO_ROOT / "configs" / "teacher.yaml"),
            "--shard",
            "0",
            "--shard-path",
            str(shard_0_path),
            "--provider",
            "mock",
            "--model",
            "mock-v1",
            "--license",
            "apache-2.0",
            "--num-candidates",
            "2",
            "--batch-size",
            "2",
            "--output",
            str(raw_out),
            "--stats-out",
            str(gen_stats),
        ]
    )
    assert gen_rc == 0
    assert raw_out.is_file()
    assert gen_stats.is_file()

    raw_lines = raw_out.read_text(encoding="utf-8").splitlines()
    assert len(raw_lines) == 4
    stats_payload = json.loads(gen_stats.read_text(encoding="utf-8"))
    assert stats_payload["rows_written"] == 4
    assert stats_payload["num_candidates"] == 2

    succeed_out = filtered_dir / "data_succeed.jsonl"
    failed_out = filtered_dir / "data_failed.jsonl"
    report_json = reports_dir / "yield.json"
    report_md = reports_dir / "yield.md"
    audit_md = reports_dir / "readability_audit.md"

    filter_mod = _load_script_module("03_filter_pairs.py")
    filter_rc = filter_mod.main(
        [
            "--teacher-config",
            str(REPO_ROOT / "configs" / "teacher.yaml"),
            "--compiler-config",
            str(REPO_ROOT / "configs" / "compiler.yaml"),
            "--shards-dir",
            str(shards_dir),
            "--raw-dir",
            str(raw_dir),
            "--succeed-out",
            str(succeed_out),
            "--failed-out",
            str(failed_out),
            "--open-weight-only",
            "--workers",
            "1",
            "--report-json",
            str(report_json),
            "--report-md",
            str(report_md),
            "--readability-audit-out",
            str(audit_md),
        ]
    )
    assert filter_rc == 0
    assert report_json.is_file()
    assert report_md.is_file()
    assert audit_md.is_file()
    assert succeed_out.is_file()
    assert failed_out.is_file()

    report_payload = json.loads(report_json.read_text(encoding="utf-8"))
    assert report_payload["total_raw_rows"] == 4
    assert report_payload["evaluated_candidates"] == 4
    assert report_payload["unique_programs_evaluated"] == 2
    assert report_payload["filtered_out_license"] == 0
    assert "mock:mock-v1" in report_payload["by_teacher"]


def test_dotenv_loader_populates_unset_env_vars(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """02_generate_teacher.py loads unset keys from --env-file without overriding shell vars."""
    gen_mod = _load_script_module("02_generate_teacher.py")
    env_cfg = tmp_path / "sample.cfg"
    env_cfg.write_text(
        "# Comment line\n"
        "export OPENROUTER_API_KEY='test_secret_not_real'\n"
        'DEEPINFRA_API_KEY="test_secret_not_real" # inline comment\n',
        encoding="utf-8",
    )
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.setenv("DEEPINFRA_API_KEY", "already_set_value")

    gen_mod._load_dotenv_if_present(env_cfg)
    assert gen_mod.os.environ.get("OPENROUTER_API_KEY") == "test_secret_not_real"
    assert gen_mod.os.environ.get("DEEPINFRA_API_KEY") == "already_set_value"


def test_run_shard_sh_one_command_mock_smoke(tmp_path: Path) -> None:
    """One-command scripts/run_shard.sh executes end-to-end with mock preset."""
    import os
    import subprocess

    compiler_cfg = CompilerConfig()
    rec = _measure_prepared_record("one_cmd_0", VERBOSE_SUM_PROGRAM, STDIO_SUM_TESTS, compiler_cfg)
    shard_override = tmp_path / "shard_1.jsonl"
    _write_jsonl(shard_override, [rec.to_dict()])

    raw_expected = REPO_ROOT / "data" / "teacher_pairs" / "raw" / "shard_1_mock-smoke.jsonl"
    stats_expected = REPO_ROOT / "results" / "tables" / "shard_1_mock-smoke_stats.json"
    raw_expected.unlink(missing_ok=True)
    stats_expected.unlink(missing_ok=True)

    env = dict(os.environ)
    env["SHARD_FILE_OVERRIDE"] = str(shard_override)
    env["RUN_SHARD_LIMIT"] = "1"
    env["SKIP_FILTER"] = "1"

    try:
        proc = subprocess.run(
            ["bash", str(REPO_ROOT / "scripts" / "run_shard.sh"), "1", "mock", "mock-smoke", "2"],
            cwd=REPO_ROOT,
            env=env,
            capture_output=True,
            text=True,
            timeout=60,
            check=True,
        )
        assert "Shard 1 generation complete!" in proc.stdout
        assert raw_expected.is_file()
        lines = [ln for ln in raw_expected.read_text(encoding="utf-8").splitlines() if ln.strip()]
        assert len(lines) == 2
    finally:
        raw_expected.unlink(missing_ok=True)
        stats_expected.unlink(missing_ok=True)

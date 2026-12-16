"""Behavioral tests for the C code-size evaluator, ELF64 parser, and JSONL logger."""

from __future__ import annotations

import json
import struct
from pathlib import Path

import pytest

from optimal_c.evaluator import (
    CompilerConfig,
    EvalResult,
    FailureReason,
    OriginalBaseline,
    ProgramSpec,
    SectionSizes,
    append_eval_log,
    check_banned_constructs,
    evaluate_rewrite,
    measure_original_program,
    parse_elf64_sections,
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

# Equivalent simplified rewrite using closed-form formula: drastically smaller -O0
# and at least as small at -Oz.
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

STDIO_SUM_TESTS: tuple[tuple[str, str], ...] = (
    ("1\n", "1\n"),
    ("5\n", "15\n"),
    ("10\n", "55\n"),
)


def _build_synthetic_elf64(
    text_size: int = 128,
    rodata_size: int = 37,
    data_size: int = 24,
    symbols: list[tuple[int, int]] | None = None,
) -> bytes:
    """Construct a minimal valid 64-bit little-endian ELF64 relocatable object.

    Args:
        text_size: Byte length of the .text section.
        rodata_size: Byte length of the .rodata section.
        data_size: Byte length of the .data section.
        symbols: List of (st_info, st_shndx) tuples for .symtab entries after
            the mandatory null symbol.
    """
    if symbols is None:
        # 2 defined STT_FUNC (global & local), 1 undefined STT_FUNC, 1 defined STT_OBJECT
        symbols = [
            ((1 << 4) | 2, 1),  # STB_GLOBAL, STT_FUNC, defined in .text (shndx=1)
            ((0 << 4) | 2, 1),  # STB_LOCAL,  STT_FUNC, defined in .text (shndx=1)
            ((1 << 4) | 2, 0),  # STB_GLOBAL, STT_FUNC, SHN_UNDEF (shndx=0)
            ((1 << 4) | 1, 3),  # STB_GLOBAL, STT_OBJECT, defined in .data (shndx=3)
        ]

    section_names = ["", ".text", ".rodata", ".data", ".symtab", ".shstrtab"]
    shstrtab = bytearray()
    name_offsets: dict[str, int] = {}
    for name in section_names:
        name_offsets[name] = len(shstrtab)
        shstrtab.extend(name.encode("ascii") + b"\x00")

    text_payload = b"\x90" * text_size
    rodata_payload = b"A" * rodata_size
    data_payload = b"\x01" * data_size

    # Elf64_Sym: st_name(I), st_info(B), st_other(B), st_shndx(H), st_value(Q), st_size(Q)
    symtab_entries = [struct.pack("<IBBHQQ", 0, 0, 0, 0, 0, 0)]
    for st_info, st_shndx in symbols:
        symtab_entries.append(struct.pack("<IBBHQQ", 0, st_info, 0, st_shndx, 0, 0))
    symtab_payload = b"".join(symtab_entries)
    shstrtab_payload = bytes(shstrtab)

    ehdr_size = 64
    shdr_size = 64

    offset = ehdr_size
    text_off = offset
    offset += len(text_payload)
    rodata_off = offset
    offset += len(rodata_payload)
    data_off = offset
    offset += len(data_payload)
    symtab_off = offset
    offset += len(symtab_payload)
    shstrtab_off = offset
    offset += len(shstrtab_payload)
    shoff = offset

    # Section header struct:
    # sh_name(I), sh_type(I), sh_flags(Q), sh_addr(Q), sh_offset(Q),
    # sh_size(Q), sh_link(I), sh_info(I), sh_addralign(Q), sh_entsize(Q)
    shdrs = [
        # 0: SHT_NULL
        struct.pack("<IIQQQQIIQQ", 0, 0, 0, 0, 0, 0, 0, 0, 0, 0),
        # 1: .text (SHT_PROGBITS=1, SHF_ALLOC|SHF_EXECINSTR=6)
        struct.pack(
            "<IIQQQQIIQQ",
            name_offsets[".text"],
            1,
            6,
            0,
            text_off,
            len(text_payload),
            0,
            0,
            16,
            0,
        ),
        # 2: .rodata (SHT_PROGBITS=1, SHF_ALLOC=2)
        struct.pack(
            "<IIQQQQIIQQ",
            name_offsets[".rodata"],
            1,
            2,
            0,
            rodata_off,
            len(rodata_payload),
            0,
            0,
            1,
            0,
        ),
        # 3: .data (SHT_PROGBITS=1, SHF_WRITE|SHF_ALLOC=3)
        struct.pack(
            "<IIQQQQIIQQ",
            name_offsets[".data"],
            1,
            3,
            0,
            data_off,
            len(data_payload),
            0,
            0,
            8,
            0,
        ),
        # 4: .symtab (SHT_SYMTAB=2, sh_entsize=24)
        struct.pack(
            "<IIQQQQIIQQ",
            name_offsets[".symtab"],
            2,
            0,
            0,
            symtab_off,
            len(symtab_payload),
            5,
            1,
            8,
            24,
        ),
        # 5: .shstrtab (SHT_STRTAB=3)
        struct.pack(
            "<IIQQQQIIQQ",
            name_offsets[".shstrtab"],
            3,
            0,
            0,
            shstrtab_off,
            len(shstrtab_payload),
            0,
            0,
            1,
            0,
        ),
    ]

    e_ident = b"\x7fELF" + bytes([2, 1, 1]) + bytes(9)
    ehdr = struct.pack(
        "<16sHHIQQQIHHHHHH",
        e_ident,
        1,  # ET_REL
        62,  # EM_X86_64
        1,  # EV_CURRENT
        0,  # e_entry
        0,  # e_phoff
        shoff,  # e_shoff
        0,  # e_flags
        ehdr_size,
        0,  # e_phentsize
        0,  # e_phnum
        shdr_size,
        len(shdrs),
        5,  # e_shstrndx -> .shstrtab
    )

    return (
        ehdr
        + text_payload
        + rodata_payload
        + data_payload
        + symtab_payload
        + shstrtab_payload
        + b"".join(shdrs)
    )


def test_parse_elf64_sections_valid_synthetic_object() -> None:
    """Synthetic ELF64 object reports exact section sizes and defined STT_FUNC count."""
    elf_bytes = _build_synthetic_elf64(
        text_size=144,
        rodata_size=53,
        data_size=32,
        symbols=[
            ((1 << 4) | 2, 1),  # global defined STT_FUNC
            ((0 << 4) | 2, 1),  # local defined STT_FUNC
            ((1 << 4) | 2, 0),  # undefined STT_FUNC (extern) -> ignored
            ((1 << 4) | 1, 3),  # global defined STT_OBJECT -> ignored
            ((0 << 4) | 0, 1),  # local STT_NOTYPE -> ignored
        ],
    )
    sizes = parse_elf64_sections(elf_bytes)
    assert sizes == SectionSizes(
        text_bytes=144,
        rodata_bytes=53,
        data_bytes=32,
        defined_func_count=2,
    )


def test_parse_elf64_sections_rejects_malformed_inputs() -> None:
    """Truncated, bad-magic, or non-ELF64 buffers raise ValueError."""
    with pytest.raises(ValueError):
        parse_elf64_sections(b"")

    with pytest.raises(ValueError):
        parse_elf64_sections(b"\x7fELF\x02\x01\x01" + b"\x00" * 10)

    bad_magic = b"NOTELF" + b"\x00" * 128
    with pytest.raises(ValueError):
        parse_elf64_sections(bad_magic)

    # ELF32 class (byte 4 == 1 instead of 2)
    elf32_hdr = b"\x7fELF" + bytes([1, 1, 1]) + bytes(57)
    with pytest.raises(ValueError):
        parse_elf64_sections(elf32_hdr)

    # Valid ELF64 header pointing e_shoff past EOF
    valid_elf = _build_synthetic_elf64()
    with pytest.raises(ValueError):
        parse_elf64_sections(valid_elf[:80])


def test_compiler_config_from_yaml() -> None:
    """CompilerConfig.from_yaml parses configs/compiler.yaml fields."""
    cfg = CompilerConfig.from_yaml(REPO_ROOT / "configs" / "compiler.yaml")
    assert cfg.binary == "clang-19"
    assert cfg.cxx_binary == "clang++-19"
    assert cfg.target == "x86_64-pc-linux-gnu"
    assert cfg.common_flags == ("-march=x86-64", "-fno-ident")
    assert cfg.unoptimized_flag == "-O0"
    assert cfg.size_optimized_flag == "-Oz"
    assert cfg.compile_timeout_seconds == 15
    assert cfg.run_timeout_seconds == 5
    assert cfg.require_single_function is True
    assert cfg.reject_inline_asm is True
    assert cfg.reject_compiler_pragmas is True
    assert cfg.reject_codegen_attributes is True
    assert cfg.reject_builtins is True


@pytest.mark.parametrize(
    "c_code",
    [
        'int main(void) { asm("nop"); return 0; }',
        'int main(void) { __asm__ volatile ("nop"); return 0; }',
        "#pragma clang optimize off\nint main(void) { return 0; }",
        '#pragma GCC optimize("O3")\nint main(void) { return 0; }',
        '_Pragma("GCC optimize(\\"O3\\")")\nint main(void) { return 0; }',
        "__attribute__((always_inline)) int main(void) { return 0; }",
        "__attribute__((minsize)) int main(void) { return 0; }",
        '__attribute__((optimize("Os"))) int main(void) { return 0; }',
        "int main(void) { return __builtin_popcount(7); }",
    ],
)
def test_check_banned_constructs_rejects_disallowed_code(c_code: str) -> None:
    """Guardrail rejects inline asm, pragmas, codegen attributes, and builtins."""
    cfg = CompilerConfig()
    reason = check_banned_constructs(c_code, cfg)
    assert reason is not None and len(reason) > 0


def test_check_banned_constructs_ignores_comments_and_strings() -> None:
    """Banned tokens inside C comments and string literals must be allowed."""
    c_code = r"""
#include <stdio.h>
/*
 * Multi-line block comment containing banned words:
 * asm("nop"); __asm__ volatile("nop");
 * #pragma clang optimize off
 * #pragma GCC optimize("O3")
 * _Pragma("clang loop unroll(disable)")
 * __attribute__((always_inline)) __attribute__((minsize)) __attribute__((optimize("O3")))
 * __builtin_popcount(42)
 */
int main(void) {
    // Line comment: asm("nop") __asm__ #pragma GCC _Pragma("x") __attribute__((minsize)) __builtin_popcount(1)
    const char *msg1 = "asm(\"nop\") __asm__ __builtin_popcount(3)";
    const char *msg2 = "#pragma clang #pragma GCC _Pragma(\"O3\") __attribute__((always_inline)) __attribute__((minsize)) __attribute__((optimize(\"O3\")))";
    puts(msg1);
    puts(msg2);
    return 0;
}
"""
    cfg = CompilerConfig()
    assert check_banned_constructs(c_code, cfg) is None


def test_check_banned_constructs_respects_disabled_flags() -> None:
    """Disabling individual guardrail flags allows those specific constructs."""
    assert (
        check_banned_constructs(
            'int main(void) { asm("nop"); return 0; }',
            CompilerConfig(reject_inline_asm=False),
        )
        is None
    )
    assert (
        check_banned_constructs(
            "#pragma clang optimize off\nint main(void) { return 0; }",
            CompilerConfig(reject_compiler_pragmas=False),
        )
        is None
    )
    assert (
        check_banned_constructs(
            "__attribute__((always_inline)) int main(void) { return 0; }",
            CompilerConfig(reject_codegen_attributes=False),
        )
        is None
    )
    assert (
        check_banned_constructs(
            "int main(void) { return __builtin_popcount(3); }",
            CompilerConfig(reject_builtins=False),
        )
        is None
    )


def _sum_spec(program_id: str = "fixture_sum") -> ProgramSpec:
    return ProgramSpec(
        program_id=program_id,
        dataset="fixture",
        source_code=VERBOSE_SUM_PROGRAM,
        harness_type="stdio",
        stdio_tests=STDIO_SUM_TESTS,
    )


def test_evaluate_rewrite_empty_and_banned_failures() -> None:
    """Empty sources and banned constructs fail before compilation."""
    cfg = CompilerConfig()
    spec = _sum_spec()
    baseline, err, detail = measure_original_program(spec, cfg)
    assert baseline is not None and err is None, detail

    res_empty = evaluate_rewrite(spec, "   \n\t  ", cfg, baseline=baseline)
    assert res_empty.succeeded is False
    assert res_empty.failure_reason == FailureReason.EMPTY_OR_INVALID_SOURCE

    banned_cand = (
        "#include <stdio.h>\n"
        "int main(void) { printf(\"%d\\n\", __builtin_popcount(3)); return 0; }\n"
    )
    res_banned = evaluate_rewrite(spec, banned_cand, cfg, baseline=baseline)
    assert res_banned.succeeded is False
    assert res_banned.failure_reason == FailureReason.BANNED_CONSTRUCT


def test_evaluate_rewrite_compile_error() -> None:
    """Syntax/type errors produce FailureReason.COMPILE_ERROR_O0."""
    cfg = CompilerConfig()
    spec = _sum_spec("fixture_compile_err")
    baseline, err, detail = measure_original_program(spec, cfg)
    assert baseline is not None and err is None, detail

    broken_code = """\
#include <stdio.h>
int main(void) {
    return nonexistent_identifier_xyz;
}
"""
    res = evaluate_rewrite(spec, broken_code, cfg, baseline=baseline)
    assert res.succeeded is False
    assert res.failure_reason == FailureReason.COMPILE_ERROR_O0


def test_evaluate_rewrite_multi_function_rejected() -> None:
    """Candidate defining a helper function plus main fails with MULTI_FUNCTION."""
    cfg = CompilerConfig(require_single_function=True)
    spec = _sum_spec("fixture_multifunc")
    baseline, err, detail = measure_original_program(spec, cfg)
    assert baseline is not None and err is None, detail

    multi_func_code = """\
#include <stdio.h>

int triangle_sum(int n) {
    return n * (n + 1) / 2;
}

int main(void) {
    int n = 0;
    if (scanf("%d", &n) != 1) {
        return 0;
    }
    printf("%d\\n", triangle_sum(n));
    return 0;
}
"""
    res = evaluate_rewrite(spec, multi_func_code, cfg, baseline=baseline)
    assert res.succeeded is False
    assert res.failure_reason == FailureReason.MULTI_FUNCTION


def test_evaluate_rewrite_test_output_mismatch() -> None:
    """Candidate producing wrong stdout fails with TEST_OUTPUT_MISMATCH."""
    cfg = CompilerConfig()
    spec = _sum_spec("fixture_wrong_out")
    baseline, err, detail = measure_original_program(spec, cfg)
    assert baseline is not None and err is None, detail

    wrong_output_code = """\
#include <stdio.h>

int main(void) {
    int n = 0;
    if (scanf("%d", &n) != 1) {
        return 0;
    }
    printf("%d\\n", n + 999);
    return 0;
}
"""
    res = evaluate_rewrite(spec, wrong_output_code, cfg, baseline=baseline)
    assert res.succeeded is False
    assert res.failure_reason == FailureReason.TEST_OUTPUT_MISMATCH


def test_evaluate_rewrite_runtime_error() -> None:
    """Candidate exiting with non-zero status fails with TEST_RUNTIME_ERROR."""
    cfg = CompilerConfig()
    spec = _sum_spec("fixture_runtime_err")
    baseline, err, detail = measure_original_program(spec, cfg)
    assert baseline is not None and err is None, detail

    nonzero_exit_code = """\
#include <stdio.h>

int main(void) {
    int n = 0;
    if (scanf("%d", &n) == 1) {
        printf("%d\\n", n * (n + 1) / 2);
    }
    return 2;
}
"""
    res = evaluate_rewrite(spec, nonzero_exit_code, cfg, baseline=baseline)
    assert res.succeeded is False
    assert res.failure_reason == FailureReason.TEST_RUNTIME_ERROR


def test_evaluate_rewrite_infinite_loop_timeout() -> None:
    """Infinite-loop candidate fails with TEST_TIMEOUT under short timeout."""
    spec = _sum_spec("fixture_timeout")
    baseline, err, detail = measure_original_program(spec, CompilerConfig())
    assert baseline is not None and err is None, detail
    cfg = CompilerConfig(run_timeout_seconds=0.8)

    hang_code = """\
#include <stdio.h>

int main(void) {
    volatile int spin = 1;
    while (spin) {
    }
    return 0;
}
"""
    res = evaluate_rewrite(spec, hang_code, cfg, baseline=baseline)
    assert res.succeeded is False
    assert res.failure_reason == FailureReason.TEST_TIMEOUT


def test_evaluate_rewrite_size_failure_taxonomy() -> None:
    """Distinguish SMALLER_OZ_LARGER_GAP, OZ_SIZE_REGRESSION, and GAP_NOT_REDUCED."""
    cfg = CompilerConfig()
    spec = _sum_spec("fixture_size_taxonomy")

    cand_spec = ProgramSpec(
        program_id="cand_probe",
        dataset="fixture",
        source_code=COMPACT_SUM_PROGRAM,
        harness_type="stdio",
        stdio_tests=STDIO_SUM_TESTS,
    )
    cand_measured, err, detail = measure_original_program(cand_spec, cfg)
    assert cand_measured is not None and err is None, detail

    cand_o0 = cand_measured.o0.text_bytes
    cand_oz = cand_measured.oz.text_bytes
    cand_gap = cand_measured.gap_bytes

    # Case 1: cand_oz < orig_oz AND cand_gap >= orig_gap -> SMALLER_OZ_LARGER_GAP
    orig_oz_larger = cand_oz + 24
    orig_gap_smaller = max(1, cand_gap - 4) if cand_gap > 1 else cand_gap
    orig_o0_case1 = orig_oz_larger + orig_gap_smaller
    baseline_d001 = OriginalBaseline(
        program_id=spec.program_id,
        o0=SectionSizes(text_bytes=orig_o0_case1, rodata_bytes=0, data_bytes=0, defined_func_count=1),
        oz=SectionSizes(text_bytes=orig_oz_larger, rodata_bytes=0, data_bytes=0, defined_func_count=1),
        gap_bytes=orig_gap_smaller,
    )
    res_d001 = evaluate_rewrite(spec, COMPACT_SUM_PROGRAM, cfg, baseline=baseline_d001)
    assert res_d001.succeeded is False
    assert res_d001.failure_reason == FailureReason.SMALLER_OZ_LARGER_GAP
    assert res_d001.cand_oz_text is not None and res_d001.cand_oz_text < res_d001.orig_oz_text
    assert res_d001.cand_gap is not None and res_d001.cand_gap >= res_d001.orig_gap

    # Case 2: cand_oz > orig_oz (even when cand_gap < orig_gap) -> OZ_SIZE_REGRESSION
    orig_oz_smaller = max(1, cand_oz - 12)
    orig_gap_huge = cand_gap + 100
    orig_o0_case2 = orig_oz_smaller + orig_gap_huge
    baseline_oz_reg = OriginalBaseline(
        program_id=spec.program_id,
        o0=SectionSizes(text_bytes=orig_o0_case2, rodata_bytes=0, data_bytes=0, defined_func_count=1),
        oz=SectionSizes(text_bytes=orig_oz_smaller, rodata_bytes=0, data_bytes=0, defined_func_count=1),
        gap_bytes=orig_gap_huge,
    )
    res_oz_reg = evaluate_rewrite(spec, COMPACT_SUM_PROGRAM, cfg, baseline=baseline_oz_reg)
    assert res_oz_reg.succeeded is False
    assert res_oz_reg.failure_reason == FailureReason.OZ_SIZE_REGRESSION
    assert res_oz_reg.cand_oz_text is not None and res_oz_reg.cand_oz_text > res_oz_reg.orig_oz_text

    # Case 3: cand_oz == orig_oz and cand_gap >= orig_gap -> GAP_NOT_REDUCED
    baseline_same = OriginalBaseline(
        program_id=spec.program_id,
        o0=SectionSizes(text_bytes=cand_o0, rodata_bytes=0, data_bytes=0, defined_func_count=1),
        oz=SectionSizes(text_bytes=cand_oz, rodata_bytes=0, data_bytes=0, defined_func_count=1),
        gap_bytes=cand_gap,
    )
    res_not_reduced = evaluate_rewrite(spec, COMPACT_SUM_PROGRAM, cfg, baseline=baseline_same)
    assert res_not_reduced.succeeded is False
    assert res_not_reduced.failure_reason == FailureReason.GAP_NOT_REDUCED


def test_evaluate_rewrite_valid_gap_reduction_and_logging(tmp_path: Path) -> None:
    """Valid equivalent rewrite reduces -O0/-Oz gap and logs JSONL rows cleanly."""
    cfg = CompilerConfig()
    spec = _sum_spec("fixture_valid_rewrite")

    res_ok = evaluate_rewrite(spec, COMPACT_SUM_PROGRAM, cfg)
    assert res_ok.succeeded is True, f"Expected success, got {res_ok.failure_reason}: {res_ok.failure_detail}"
    assert res_ok.failure_reason is None
    assert res_ok.cand_o0_text is not None
    assert res_ok.cand_oz_text is not None
    assert res_ok.cand_gap is not None
    assert res_ok.cand_rodata is not None
    assert res_ok.cand_data is not None
    assert res_ok.cand_gap < res_ok.orig_gap
    assert res_ok.cand_oz_text <= res_ok.orig_oz_text
    assert 0.0 < res_ok.relative_gap_reduction <= 1.0

    as_dict = res_ok.to_dict()
    assert as_dict["program_id"] == "fixture_valid_rewrite"
    assert as_dict["succeeded"] is True
    assert json.dumps(as_dict)

    # Also create a failed EvalResult to verify routing between succeed_path and failed_path
    res_fail = EvalResult(
        program_id="fixture_failed_row",
        dataset="fixture",
        succeeded=False,
        failure_reason=FailureReason.TEST_OUTPUT_MISMATCH,
        failure_detail="stdout differed on case 0",
        orig_o0_text=res_ok.orig_o0_text,
        orig_oz_text=res_ok.orig_oz_text,
        orig_gap=res_ok.orig_gap,
        cand_o0_text=res_ok.cand_o0_text,
        cand_oz_text=res_ok.cand_oz_text,
        cand_gap=res_ok.cand_gap,
        cand_rodata=res_ok.cand_rodata,
        cand_data=res_ok.cand_data,
        relative_gap_reduction=0.0,
    )

    succeed_path = tmp_path / "logs" / "data_succeed.jsonl"
    failed_path = tmp_path / "logs" / "data_failed.jsonl"

    append_eval_log(
        res_ok,
        original_code=VERBOSE_SUM_PROGRAM,
        candidate_code=COMPACT_SUM_PROGRAM,
        succeed_path=succeed_path,
        failed_path=failed_path,
        metadata={"round": 1, "teacher": "mock"},
    )
    append_eval_log(
        res_fail,
        original_code=VERBOSE_SUM_PROGRAM,
        candidate_code="int main(void){return 0;}",
        succeed_path=succeed_path,
        failed_path=failed_path,
        metadata={"round": 1},
    )
    append_eval_log(
        res_ok,
        original_code=VERBOSE_SUM_PROGRAM,
        candidate_code=COMPACT_SUM_PROGRAM,
        succeed_path=succeed_path,
        failed_path=failed_path,
        metadata={"round": 2},
    )

    succeed_lines = succeed_path.read_text(encoding="utf-8").splitlines()
    failed_lines = failed_path.read_text(encoding="utf-8").splitlines()
    assert len(succeed_lines) == 2
    assert len(failed_lines) == 1

    row_ok = json.loads(succeed_lines[0])
    assert row_ok["program_id"] == "fixture_valid_rewrite"
    assert row_ok["succeeded"] is True
    assert row_ok["failure_reason"] is None
    assert row_ok["original_code"] == VERBOSE_SUM_PROGRAM
    assert row_ok["candidate_code"] == COMPACT_SUM_PROGRAM
    assert row_ok["metadata"] == {"round": 1, "teacher": "mock"}

    row_fail = json.loads(failed_lines[0])
    assert row_fail["program_id"] == "fixture_failed_row"
    assert row_fail["succeeded"] is False
    assert row_fail["failure_reason"] == FailureReason.TEST_OUTPUT_MISMATCH.value
    assert row_fail["metadata"] == {"round": 1}

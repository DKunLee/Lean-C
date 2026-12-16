"""Original program measurement, D001/D034 rewrite evaluation, and JSONL logging."""

from __future__ import annotations

import contextlib
import errno
import fcntl
import json
import os
from pathlib import Path
from typing import Any

from .guardrails import check_banned_constructs
from .harness import compile_object_sizes, run_behavioral_tests, strip_top_level_static_inline
from .types import (
    CompilerConfig,
    EvalResult,
    FailureReason,
    OriginalBaseline,
    ProgramSpec,
    SectionSizes,
)

_FLOCK_UNSUPPORTED_ERRNOS = frozenset(
    {errno.ENOSYS, errno.ENOTSUP, errno.EOPNOTSUPP, errno.ENOLCK}
)


def measure_original_program(
    spec: ProgramSpec,
    config: CompilerConfig,
) -> tuple[OriginalBaseline | None, FailureReason | None, str]:
    """Compile, gate, and test an original C program to establish its -O0/-Oz baseline."""
    if not spec.source_code or not spec.source_code.strip():
        return None, FailureReason.EMPTY_OR_INVALID_SOURCE, "Source code is empty"

    banned = check_banned_constructs(spec.source_code, config)
    if banned is not None:
        return None, FailureReason.BANNED_CONSTRUCT, banned

    is_exebench = spec.harness_type == "exebench"
    eval_src = spec.source_code
    if is_exebench:
        eval_src, _ = strip_top_level_static_inline(spec.source_code)

    o0_sizes, o0_err = compile_object_sizes(
        eval_src, spec.deps_code, config.unoptimized_flag, config, fcommon=is_exebench
    )
    if o0_sizes is None:
        return None, FailureReason.COMPILE_ERROR_O0, o0_err

    if config.require_single_function and o0_sizes.defined_func_count != 1:
        return (
            None,
            FailureReason.MULTI_FUNCTION,
            f"Expected 1 defined function at -O0, found {o0_sizes.defined_func_count}",
        )

    oz_sizes, oz_err = compile_object_sizes(
        eval_src, spec.deps_code, config.size_optimized_flag, config, fcommon=is_exebench
    )
    if oz_sizes is None:
        return None, FailureReason.COMPILE_ERROR_OZ, oz_err

    if config.require_single_function and oz_sizes.defined_func_count != 1:
        return (
            None,
            FailureReason.MULTI_FUNCTION,
            f"Expected 1 defined function at -Oz, found {oz_sizes.defined_func_count}",
        )

    test_err_reason, test_err_detail = run_behavioral_tests(spec, eval_src, config)
    if test_err_reason is not None:
        return None, test_err_reason, test_err_detail

    baseline = OriginalBaseline(
        program_id=spec.program_id,
        o0=o0_sizes,
        oz=oz_sizes,
        gap_bytes=o0_sizes.text_bytes - oz_sizes.text_bytes,
    )
    return baseline, None, ""


def _failed_result(
    spec: ProgramSpec,
    baseline: OriginalBaseline | None,
    reason: FailureReason,
    detail: str,
    cand_o0: SectionSizes | None = None,
    cand_oz: SectionSizes | None = None,
) -> EvalResult:
    orig_o0 = baseline.o0.text_bytes if baseline is not None else 0
    orig_oz = baseline.oz.text_bytes if baseline is not None else 0
    orig_gap = baseline.gap_bytes if baseline is not None else 0

    cand_o0_text = cand_o0.text_bytes if cand_o0 is not None else None
    cand_oz_text = cand_oz.text_bytes if cand_oz is not None else None
    cand_gap = (
        cand_o0.text_bytes - cand_oz.text_bytes
        if (cand_o0 is not None and cand_oz is not None)
        else None
    )
    cand_rodata = cand_o0.rodata_bytes if cand_o0 is not None else None
    cand_data = cand_o0.data_bytes if cand_o0 is not None else None

    return EvalResult(
        program_id=spec.program_id,
        dataset=spec.dataset,
        succeeded=False,
        failure_reason=reason,
        failure_detail=detail,
        orig_o0_text=orig_o0,
        orig_oz_text=orig_oz,
        orig_gap=orig_gap,
        cand_o0_text=cand_o0_text,
        cand_oz_text=cand_oz_text,
        cand_gap=cand_gap,
        cand_rodata=cand_rodata,
        cand_data=cand_data,
        relative_gap_reduction=0.0,
    )


def _verdict_from_sizes(
    spec: ProgramSpec,
    baseline: OriginalBaseline,
    cand_o0: SectionSizes,
    cand_oz: SectionSizes,
) -> EvalResult:
    orig_gap = baseline.o0.text_bytes - baseline.oz.text_bytes
    cand_gap = cand_o0.text_bytes - cand_oz.text_bytes

    if cand_gap >= orig_gap and cand_oz.text_bytes < baseline.oz.text_bytes:
        return _failed_result(
            spec,
            baseline,
            FailureReason.SMALLER_OZ_LARGER_GAP,
            (
                f"Smaller -Oz ({cand_oz.text_bytes} < {baseline.oz.text_bytes}) "
                f"but gap did not shrink ({cand_gap} >= {orig_gap})"
            ),
            cand_o0=cand_o0,
            cand_oz=cand_oz,
        )

    if cand_oz.text_bytes > baseline.oz.text_bytes:
        return _failed_result(
            spec,
            baseline,
            FailureReason.OZ_SIZE_REGRESSION,
            f"-Oz size regressed ({cand_oz.text_bytes} > {baseline.oz.text_bytes})",
            cand_o0=cand_o0,
            cand_oz=cand_oz,
        )

    if cand_gap >= orig_gap:
        return _failed_result(
            spec,
            baseline,
            FailureReason.GAP_NOT_REDUCED,
            f"Gap not reduced ({cand_gap} >= {orig_gap})",
            cand_o0=cand_o0,
            cand_oz=cand_oz,
        )

    rel_reduction = (orig_gap - cand_gap) / orig_gap if orig_gap > 0 else 0.0
    return EvalResult(
        program_id=spec.program_id,
        dataset=spec.dataset,
        succeeded=True,
        failure_reason=None,
        failure_detail="",
        orig_o0_text=baseline.o0.text_bytes,
        orig_oz_text=baseline.oz.text_bytes,
        orig_gap=orig_gap,
        cand_o0_text=cand_o0.text_bytes,
        cand_oz_text=cand_oz.text_bytes,
        cand_gap=cand_gap,
        cand_rodata=cand_o0.rodata_bytes,
        cand_data=cand_o0.data_bytes,
        relative_gap_reduction=rel_reduction,
    )


def _compile_and_check_candidate(
    spec: ProgramSpec,
    eval_cand: str,
    config: CompilerConfig,
    baseline: OriginalBaseline,
) -> tuple[SectionSizes | None, SectionSizes | None, EvalResult | None]:
    is_exebench = spec.harness_type == "exebench"
    cand_o0, o0_err = compile_object_sizes(
        eval_cand, spec.deps_code, config.unoptimized_flag, config, fcommon=is_exebench
    )
    if cand_o0 is None:
        return None, None, _failed_result(spec, baseline, FailureReason.COMPILE_ERROR_O0, o0_err)

    if config.require_single_function and cand_o0.defined_func_count != 1:
        return (
            cand_o0,
            None,
            _failed_result(
                spec,
                baseline,
                FailureReason.MULTI_FUNCTION,
                f"Expected 1 defined function at -O0, found {cand_o0.defined_func_count}",
                cand_o0=cand_o0,
            ),
        )

    cand_oz, oz_err = compile_object_sizes(
        eval_cand, spec.deps_code, config.size_optimized_flag, config, fcommon=is_exebench
    )
    if cand_oz is None:
        return (
            cand_o0,
            None,
            _failed_result(
                spec, baseline, FailureReason.COMPILE_ERROR_OZ, oz_err, cand_o0=cand_o0
            ),
        )

    if config.require_single_function and cand_oz.defined_func_count != 1:
        return (
            cand_o0,
            cand_oz,
            _failed_result(
                spec,
                baseline,
                FailureReason.MULTI_FUNCTION,
                f"Expected 1 defined function at -Oz, found {cand_oz.defined_func_count}",
                cand_o0=cand_o0,
                cand_oz=cand_oz,
            ),
        )

    return cand_o0, cand_oz, None


def evaluate_rewrite(
    spec: ProgramSpec,
    candidate_code: str,
    config: CompilerConfig,
    baseline: OriginalBaseline | None = None,
) -> EvalResult:
    """Evaluate a candidate C rewrite against spec using D001/D012/D034 criteria."""
    if baseline is None:
        baseline, orig_reason, orig_detail = measure_original_program(spec, config)
        if baseline is None:
            reason = orig_reason or FailureReason.EMPTY_OR_INVALID_SOURCE
            return _failed_result(spec, None, reason, f"Baseline failed: {orig_detail}")

    if not candidate_code or not candidate_code.strip():
        return _failed_result(
            spec, baseline, FailureReason.EMPTY_OR_INVALID_SOURCE, "Candidate source code is empty"
        )

    banned = check_banned_constructs(candidate_code, config)
    if banned is not None:
        return _failed_result(spec, baseline, FailureReason.BANNED_CONSTRUCT, banned)

    eval_cand = candidate_code
    if spec.harness_type == "exebench":
        _, orig_had_static = strip_top_level_static_inline(spec.source_code)
        if orig_had_static:
            eval_cand, _ = strip_top_level_static_inline(candidate_code)

    cand_o0, cand_oz, compile_fail = _compile_and_check_candidate(spec, eval_cand, config, baseline)
    if compile_fail is not None or cand_o0 is None or cand_oz is None:
        assert compile_fail is not None
        return compile_fail

    test_reason, test_detail = run_behavioral_tests(spec, eval_cand, config)
    if test_reason is not None:
        return _failed_result(
            spec, baseline, test_reason, test_detail, cand_o0=cand_o0, cand_oz=cand_oz
        )

    return _verdict_from_sizes(spec, baseline, cand_o0, cand_oz)


def append_eval_log(
    result: EvalResult,
    original_code: str,
    candidate_code: str,
    succeed_path: Path,
    failed_path: Path,
    metadata: dict[str, Any] | None = None,
) -> None:
    """Append an evaluation record as a JSON line to succeed_path or failed_path safely."""
    target = Path(succeed_path) if result.succeeded else Path(failed_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    record = result.to_dict()
    record["original_code"] = original_code
    record["candidate_code"] = candidate_code
    if metadata is not None:
        record["metadata"] = metadata
    payload = (json.dumps(record, ensure_ascii=False) + "\n").encode("utf-8")

    fd = os.open(str(target), os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
    locked = False
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            locked = True
        except OSError as exc:
            if exc.errno not in _FLOCK_UNSUPPORTED_ERRNOS:
                raise
        view = memoryview(payload)
        written = 0
        while written < len(payload):
            written += os.write(fd, view[written:])
    finally:
        if locked:
            with contextlib.suppress(OSError):
                fcntl.flock(fd, fcntl.LOCK_UN)
        os.close(fd)

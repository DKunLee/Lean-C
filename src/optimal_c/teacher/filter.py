"""Multi-shard teacher pair normalization, evaluator re-verification, deduplication, and audit."""

from __future__ import annotations

import json
import math
import re
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

from optimal_c.data import PreparedRecord
from optimal_c.evaluator import (
    CompilerConfig,
    EvalResult,
    FailureReason,
    OriginalBaseline,
    ProgramSpec,
    evaluate_rewrite,
    measure_original_program,
)

from .readability import assess_c_readability
from .types import RawCandidateRow, TeacherConfig

try:
    from .extract import extract_and_normalize_c_code
except ImportError:
    _THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.IGNORECASE | re.DOTALL)
    _FENCED_BLOCK_RE = re.compile(r"```(?:c|cpp|c\+\+|h)?\s*\n(.*?)```", re.IGNORECASE | re.DOTALL)

    def extract_and_normalize_c_code(raw_text: str) -> str:
        """Fallback normalizer stripping <think> blocks and markdown code fences."""
        cleaned = _THINK_BLOCK_RE.sub("", raw_text)
        cleaned = cleaned.replace("\r\n", "\n").replace("\r", "\n").strip()
        matches = _FENCED_BLOCK_RE.findall(cleaned)
        if matches:
            cleaned = max(matches, key=len).strip()
        elif cleaned.startswith("```"):
            lines = cleaned.splitlines()
            if lines and lines[0].startswith("```"):
                lines = lines[1:]
            if lines and lines[-1].strip() == "```":
                lines = lines[:-1]
            cleaned = "\n".join(lines).strip()
        return cleaned


_COMPILE_FAIL_REASONS: frozenset[str] = frozenset(
    {
        FailureReason.EMPTY_OR_INVALID_SOURCE.value,
        FailureReason.BANNED_CONSTRUCT.value,
        FailureReason.COMPILE_ERROR_O0.value,
        FailureReason.COMPILE_ERROR_OZ.value,
        FailureReason.MULTI_FUNCTION.value,
    }
)

_TEST_FAIL_REASONS: frozenset[str] = frozenset(
    {
        FailureReason.TEST_TIMEOUT.value,
        FailureReason.TEST_RUNTIME_ERROR.value,
        FailureReason.TEST_OUTPUT_MISMATCH.value,
    }
)


def _measure_baseline_worker(
    args: tuple[str, ProgramSpec, CompilerConfig],
) -> tuple[str, OriginalBaseline | None, FailureReason | None, str]:
    program_id, spec, compiler_config = args
    baseline, reason, detail = measure_original_program(spec, compiler_config)
    return program_id, baseline, reason, detail


def _evaluate_candidate_worker(
    args: tuple[
        int,
        RawCandidateRow,
        PreparedRecord,
        str,
        OriginalBaseline | None,
        FailureReason | None,
        str,
        TeacherConfig,
        CompilerConfig,
    ],
) -> tuple[int, dict[str, Any]]:
    (
        idx,
        row,
        ref,
        normalized_code,
        baseline,
        orig_reason,
        orig_detail,
        teacher_config,
        compiler_config,
    ) = args

    spec = ref.to_program_spec()
    if baseline is None:
        reason = orig_reason or FailureReason.EMPTY_OR_INVALID_SOURCE
        eval_res = EvalResult(
            program_id=spec.program_id,
            dataset=spec.dataset,
            succeeded=False,
            failure_reason=reason,
            failure_detail=f"Baseline failed: {orig_detail}",
            orig_o0_text=0,
            orig_oz_text=0,
            orig_gap=0,
            cand_o0_text=None,
            cand_oz_text=None,
            cand_gap=None,
            cand_rodata=None,
            cand_data=None,
            relative_gap_reduction=0.0,
        )
    else:
        eval_res = evaluate_rewrite(spec, normalized_code, compiler_config, baseline=baseline)

    readability = assess_c_readability(
        ref.source_code,
        normalized_code,
        max_line_length=teacher_config.max_line_length,
        min_line_ratio_for_multiline=teacher_config.min_line_ratio_for_multiline,
        enforce_gate=teacher_config.enforce_readability_gate,
    )

    record = eval_res.to_dict()
    if eval_res.succeeded and not readability.passed_readability_gate:
        record["succeeded"] = False
        record["failure_reason"] = "readability_gate_failed"
        record["failure_detail"] = readability.readability_reason
        record["relative_gap_reduction"] = 0.0

    orig_rodata = baseline.o0.rodata_bytes if baseline is not None else ref.o0_rodata_bytes
    orig_data = baseline.o0.data_bytes if baseline is not None else ref.o0_data_bytes

    record.update(
        {
            "shard_id": row.shard_id,
            "teacher_provider": row.teacher_provider,
            "teacher_model": row.teacher_model,
            "teacher_license": row.teacher_license,
            "prompt_version": row.prompt_version,
            "candidate_index": row.candidate_index,
            "original_code": ref.source_code,
            "rewritten_code": normalized_code,
            "candidate_code": normalized_code,
            "orig_rodata": orig_rodata,
            "orig_data": orig_data,
            "readability": readability.to_dict(),
        }
    )
    return idx, record


def _has_rodata_or_data_growth(rec: dict[str, Any]) -> bool:
    cand_rodata = rec.get("cand_rodata")
    orig_rodata = rec.get("orig_rodata")
    cand_data = rec.get("cand_data")
    orig_data = rec.get("orig_data")
    rodata_grew = (
        cand_rodata is not None and orig_rodata is not None and int(cand_rodata) > int(orig_rodata)
    )
    data_grew = cand_data is not None and orig_data is not None and int(cand_data) > int(orig_data)
    return rodata_grew or data_grew


def _winner_rank_key(
    rec: dict[str, Any], allowed_open_licenses: set[str]
) -> tuple[float, int, int, int, int]:
    return (
        float(rec["relative_gap_reduction"]),
        -(int(rec["cand_oz_text"]) if rec["cand_oz_text"] is not None else 0),
        int(str(rec["teacher_license"]).lower() in allowed_open_licenses),
        -(int(rec["cand_o0_text"]) if rec["cand_o0_text"] is not None else 0),
        -int(rec["candidate_index"]),
    )


def _compute_teacher_metrics(
    records: list[dict[str, Any]],
    allowed_open_licenses: set[str],
) -> dict[str, dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in records:
        key = f"{rec['teacher_provider']}:{rec['teacher_model']}"
        grouped[key].append(rec)

    by_teacher: dict[str, dict[str, Any]] = {}
    for teacher_key in sorted(grouped.keys()):
        items = grouped[teacher_key]
        first = items[0]
        candidates_evaluated = len(items)

        compile_pass_candidates = 0
        test_pass_candidates = 0
        readability_rejected_candidates = 0
        smaller_oz_larger_gap_candidates = 0
        teacher_failures: Counter[str] = Counter()
        by_program: dict[str, list[dict[str, Any]]] = defaultdict(list)

        for rec in items:
            by_program[str(rec["program_id"])].append(rec)
            reason = rec.get("failure_reason")
            compile_passed = (
                rec.get("cand_o0_text") is not None
                and rec.get("cand_oz_text") is not None
                and reason not in _COMPILE_FAIL_REASONS
            )
            test_passed = compile_passed and reason not in _TEST_FAIL_REASONS
            if compile_passed:
                compile_pass_candidates += 1
            if test_passed:
                test_pass_candidates += 1
            if reason == "readability_gate_failed":
                readability_rejected_candidates += 1
            if reason == FailureReason.SMALLER_OZ_LARGER_GAP.value:
                smaller_oz_larger_gap_candidates += 1
            if not rec["succeeded"]:
                teacher_failures[str(reason or "unknown")] += 1

        programs_evaluated = len(by_program)
        success_at_1_programs = 0
        success_at_k_programs = 0
        rel_gap_sum = 0.0
        rodata_or_data_growth_accepted = 0

        for prog_items in by_program.values():
            first_cand = min(prog_items, key=lambda r: int(r["candidate_index"]))
            if first_cand["succeeded"]:
                success_at_1_programs += 1

            passing = [r for r in prog_items if r["succeeded"]]
            if passing:
                success_at_k_programs += 1
                best = max(passing, key=lambda r: _winner_rank_key(r, allowed_open_licenses))
                rel_gap_sum += float(best["relative_gap_reduction"])
                if _has_rodata_or_data_growth(best):
                    rodata_or_data_growth_accepted += 1

        by_teacher[teacher_key] = {
            "teacher_provider": first["teacher_provider"],
            "teacher_model": first["teacher_model"],
            "teacher_license": first["teacher_license"],
            "candidates_evaluated": candidates_evaluated,
            "programs_evaluated": programs_evaluated,
            "compile_pass_candidates": compile_pass_candidates,
            "compile_pass_rate": (
                round(compile_pass_candidates / candidates_evaluated, 6)
                if candidates_evaluated > 0
                else 0.0
            ),
            "test_pass_candidates": test_pass_candidates,
            "test_pass_rate": (
                round(test_pass_candidates / candidates_evaluated, 6)
                if candidates_evaluated > 0
                else 0.0
            ),
            "readability_rejected_candidates": readability_rejected_candidates,
            "smaller_oz_larger_gap_candidates": smaller_oz_larger_gap_candidates,
            "smaller_oz_larger_gap_rate": (
                round(smaller_oz_larger_gap_candidates / candidates_evaluated, 6)
                if candidates_evaluated > 0
                else 0.0
            ),
            "success_at_1_programs": success_at_1_programs,
            "success_at_1_rate": (
                round(success_at_1_programs / programs_evaluated, 6)
                if programs_evaluated > 0
                else 0.0
            ),
            "success_at_k_programs": success_at_k_programs,
            "success_at_k_rate": (
                round(success_at_k_programs / programs_evaluated, 6)
                if programs_evaluated > 0
                else 0.0
            ),
            "mean_relative_gap_reduction": (
                round(rel_gap_sum / programs_evaluated, 6) if programs_evaluated > 0 else 0.0
            ),
            "rodata_or_data_growth_accepted": rodata_or_data_growth_accepted,
            "failure_taxonomy": dict(sorted(teacher_failures.items())),
        }

    return by_teacher


def _compute_readability_summary(
    evaluated_records: list[dict[str, Any]],
    winners: list[dict[str, Any]],
    enforce_gate: bool,
) -> dict[str, Any]:
    total_eval = len(evaluated_records)
    gate_passed = sum(
        1 for rec in evaluated_records if rec["readability"]["passed_readability_gate"]
    )
    gate_failed = total_eval - gate_passed
    rejected_after_eval_pass = sum(
        1 for rec in evaluated_records if rec.get("failure_reason") == "readability_gate_failed"
    )

    def _mean_metric(items: list[dict[str, Any]], key: str) -> float:
        if not items:
            return 0.0
        return round(sum(float(r["readability"][key]) for r in items) / len(items), 4)

    return {
        "enforce_readability_gate": enforce_gate,
        "evaluated_candidates": total_eval,
        "gate_passed_candidates": gate_passed,
        "gate_failed_candidates": gate_failed,
        "readability_rejected_after_eval_pass": rejected_after_eval_pass,
        "accepted_programs": len(winners),
        "accepted_mean_orig_loc": _mean_metric(winners, "orig_loc"),
        "accepted_mean_cand_loc": _mean_metric(winners, "cand_loc"),
        "accepted_mean_orig_max_line_len": _mean_metric(winners, "orig_max_line_len"),
        "accepted_mean_cand_max_line_len": _mean_metric(winners, "cand_max_line_len"),
        "accepted_mean_orig_avg_ident_len": _mean_metric(winners, "orig_avg_ident_len"),
        "accepted_mean_cand_avg_ident_len": _mean_metric(winners, "cand_avg_ident_len"),
        "accepted_mean_orig_max_nesting": _mean_metric(winners, "orig_max_nesting"),
        "accepted_mean_cand_max_nesting": _mean_metric(winners, "cand_max_nesting"),
        "rodata_or_data_growth_accepted": sum(
            1 for rec in winners if _has_rodata_or_data_growth(rec)
        ),
    }


def _write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for rec in records:
            handle.write(json.dumps(rec, ensure_ascii=False) + "\n")


def _render_report_markdown(report: dict[str, Any]) -> str:
    lines: list[str] = [
        "# Stage 2 Teacher Distillation Yield & Failure Taxonomy Report",
        "",
        "## Overall Summary",
        "",
        "| Metric | Value |",
        "| :--- | ---: |",
        f"| Total Raw Rows | {report['total_raw_rows']} |",
        f"| Malformed / Schema Invalid | {report['malformed_or_schema_invalid']} |",
        f"| Filtered Out (License) | {report['filtered_out_license']} |",
        f"| Missing Reference Program | {report['missing_reference_program']} |",
        f"| Evaluated Candidates | {report['evaluated_candidates']} |",
        f"| Unique Programs Evaluated | {report['unique_programs_evaluated']} |",
        f"| Accepted Programs (Deduplicated) | {report['accepted_programs']} |",
        f"| Failed Rows Logged | {report['failed_rows_logged']} |",
        f"| Overall Acceptance Yield | {report['overall_acceptance_yield']:.4%} |",
        f"| Calibrated Raw Target (1,500 Accepted) | {report['calibrated_raw_target_1500']} |",
        f"| Calibrated Raw Target (3,000 Accepted) | {report['calibrated_raw_target_3000']} |",
        "",
        "## Per-Teacher Yield (Pre-Deduplication)",
        "",
        (
            "| Teacher | License | Candidates | Programs | Compile % | Test % | "
            "Success@1 | Success@k | Mean Rel Gap Red | Readability Rej | "
            "Smaller-Oz Larger-Gap | .rodata/.data Growth |"
        ),
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    by_teacher = report.get("by_teacher", {})
    if by_teacher:
        for teacher_key, stats in by_teacher.items():
            lines.append(
                f"| `{teacher_key}` | `{stats['teacher_license']}` | "
                f"{stats['candidates_evaluated']} | {stats['programs_evaluated']} | "
                f"{stats['compile_pass_rate']:.2%} | {stats['test_pass_rate']:.2%} | "
                f"{stats['success_at_1_programs']} ({stats['success_at_1_rate']:.2%}) | "
                f"{stats['success_at_k_programs']} ({stats['success_at_k_rate']:.2%}) | "
                f"{stats['mean_relative_gap_reduction']:.4f} | "
                f"{stats['readability_rejected_candidates']} | "
                f"{stats['smaller_oz_larger_gap_candidates']} "
                f"({stats['smaller_oz_larger_gap_rate']:.2%}) | "
                f"{stats['rodata_or_data_growth_accepted']} |"
            )
    else:
        lines.append("| _(none)_ | - | 0 | 0 | 0.00% | 0.00% | 0 | 0 | 0.0000 | 0 | 0 | 0 |")

    lines.extend(
        [
            "",
            "## Failure Taxonomy",
            "",
            "| Failure Reason | Count | Share of Failures |",
            "| :--- | ---: | ---: |",
        ]
    )

    taxonomy = report.get("failure_taxonomy", {})
    total_failed = sum(taxonomy.values())
    if taxonomy:
        for reason, count in sorted(taxonomy.items(), key=lambda kv: (-kv[1], kv[0])):
            share = count / total_failed if total_failed > 0 else 0.0
            lines.append(f"| `{reason}` | {count} | {share:.2%} |")
    else:
        lines.append("| _(none)_ | 0 | 0.00% |")

    rs = report.get("readability_summary", {})
    lines.extend(
        [
            "",
            "## Readability Summary",
            "",
            "| Metric | Value |",
            "| :--- | ---: |",
            f"| Readability Gate Enforced | {rs.get('enforce_readability_gate', True)} |",
            f"| Gate Passed Candidates | {rs.get('gate_passed_candidates', 0)} |",
            f"| Gate Failed Candidates | {rs.get('gate_failed_candidates', 0)} |",
            f"| Rejected After Eval Pass | {rs.get('readability_rejected_after_eval_pass', 0)} |",
            (
                f"| Accepted Mean LOC (Orig -> Cand) | "
                f"{rs.get('accepted_mean_orig_loc', 0.0):.2f} -> "
                f"{rs.get('accepted_mean_cand_loc', 0.0):.2f} |"
            ),
            (
                f"| Accepted Mean Max Line Len (Orig -> Cand) | "
                f"{rs.get('accepted_mean_orig_max_line_len', 0.0):.2f} -> "
                f"{rs.get('accepted_mean_cand_max_line_len', 0.0):.2f} |"
            ),
            (
                f"| Accepted Mean Ident Len (Orig -> Cand) | "
                f"{rs.get('accepted_mean_orig_avg_ident_len', 0.0):.2f} -> "
                f"{rs.get('accepted_mean_cand_avg_ident_len', 0.0):.2f} |"
            ),
            (
                f"| Accepted Mean Max Nesting (Orig -> Cand) | "
                f"{rs.get('accepted_mean_orig_max_nesting', 0.0):.2f} -> "
                f"{rs.get('accepted_mean_cand_max_nesting', 0.0):.2f} |"
            ),
            "",
        ]
    )
    return "\n".join(lines)


def _select_stratified_audit_sample(
    winners: list[dict[str, Any]],
    sample_size: int,
) -> list[dict[str, Any]]:
    if sample_size <= 0 or not winners:
        return []
    if len(winners) <= sample_size:
        return sorted(winners, key=lambda r: str(r["program_id"]))

    strata: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for rec in winners:
        stratum = (str(rec["dataset"]), f"{rec['teacher_provider']}:{rec['teacher_model']}")
        strata[stratum].append(rec)

    for items in strata.values():
        items.sort(key=lambda r: (-float(r["relative_gap_reduction"]), str(r["program_id"])))

    selected: list[dict[str, Any]] = []
    stratum_keys = sorted(strata.keys())
    offsets = {k: 0 for k in stratum_keys}
    while len(selected) < sample_size:
        progressed = False
        for key in stratum_keys:
            idx = offsets[key]
            bucket = strata[key]
            if idx < len(bucket):
                selected.append(bucket[idx])
                offsets[key] = idx + 1
                progressed = True
                if len(selected) >= sample_size:
                    break
        if not progressed:
            break
    return selected


def _render_readability_audit_markdown(
    winners: list[dict[str, Any]],
    readability_summary: dict[str, Any],
    audit_sample_size: int,
) -> str:
    sample = _select_stratified_audit_sample(winners, audit_sample_size)
    lines: list[str] = [
        "# Stage 2 Readability & Anti-Obfuscation Audit",
        "",
        f"- **Accepted Programs Total**: {len(winners)}",
        f"- **Audit Sample Size**: {len(sample)} (requested up to {audit_sample_size})",
        f"- **Readability Gate Enforced**: {readability_summary['enforce_readability_gate']}",
        f"- **Rejected After Eval Pass**: {readability_summary['readability_rejected_after_eval_pass']}",
        (
            f"- **Mean LOC (Orig -> Cand)**: "
            f"{readability_summary['accepted_mean_orig_loc']:.2f} -> "
            f"{readability_summary['accepted_mean_cand_loc']:.2f}"
        ),
        (
            f"- **Mean Max Line Length (Orig -> Cand)**: "
            f"{readability_summary['accepted_mean_orig_max_line_len']:.2f} -> "
            f"{readability_summary['accepted_mean_cand_max_line_len']:.2f}"
        ),
        (
            f"- **Mean Identifier Length (Orig -> Cand)**: "
            f"{readability_summary['accepted_mean_orig_avg_ident_len']:.2f} -> "
            f"{readability_summary['accepted_mean_cand_avg_ident_len']:.2f}"
        ),
        (
            f"- **Mean Max Brace Nesting (Orig -> Cand)**: "
            f"{readability_summary['accepted_mean_orig_max_nesting']:.2f} -> "
            f"{readability_summary['accepted_mean_cand_max_nesting']:.2f}"
        ),
        "",
    ]

    if not sample:
        lines.append("_No accepted pairs available for readability audit._\n")
        return "\n".join(lines)

    for idx, rec in enumerate(sample, start=1):
        rb = rec["readability"]
        lines.extend(
            [
                f"## {idx}. `{rec['program_id']}` ({rec['dataset']})",
                "",
                (
                    f"- **Teacher**: `{rec['teacher_provider']}:{rec['teacher_model']}` "
                    f"(`{rec['teacher_license']}`, shard `{rec['shard_id']}`, "
                    f"cand `{rec['candidate_index']}`)"
                ),
                (
                    f"- **Sizes**: `-O0` {rec['orig_o0_text']} -> {rec['cand_o0_text']} B, "
                    f"`-Oz` {rec['orig_oz_text']} -> {rec['cand_oz_text']} B, "
                    f"gap {rec['orig_gap']} -> {rec['cand_gap']} B "
                    f"(`rel_reduction={rec['relative_gap_reduction']:.4f}`)"
                ),
                (
                    f"- **Readability**: LOC {rb['orig_loc']} -> {rb['cand_loc']}, "
                    f"max_line {rb['orig_max_line_len']} -> {rb['cand_max_line_len']}, "
                    f"avg_ident {rb['orig_avg_ident_len']:.2f} -> {rb['cand_avg_ident_len']:.2f}, "
                    f"nesting {rb['orig_max_nesting']} -> {rb['cand_max_nesting']}"
                ),
                "",
                "### Original (`P`)",
                "",
                "```c",
                str(rec["original_code"]).rstrip(),
                "```",
                "",
                "### Rewritten (`P'`)",
                "",
                "```c",
                str(rec["rewritten_code"]).rstrip(),
                "```",
                "",
            ]
        )

    return "\n".join(lines)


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
) -> dict[str, Any]:
    """Normalize, re-verify via compiler evaluator, apply readability gate, dedup, and report."""
    allowed_open_licenses = {
        lic.strip().lower() for lic in teacher_config.open_weight_licenses if lic.strip()
    }

    total_raw_rows = 0
    malformed_or_schema_invalid = 0
    filtered_out_license = 0
    missing_reference_program = 0
    valid_items: list[tuple[RawCandidateRow, PreparedRecord, str]] = []

    for raw_path in sorted(Path(p) for p in raw_paths):
        with raw_path.open("r", encoding="utf-8") as handle:
            for line in handle:
                stripped = line.strip()
                if not stripped:
                    continue
                total_raw_rows += 1
                try:
                    payload = json.loads(stripped)
                    row = RawCandidateRow.from_dict(payload)
                except (json.JSONDecodeError, ValueError, TypeError, KeyError):
                    malformed_or_schema_invalid += 1
                    continue

                if open_weight_only and row.teacher_license.lower() not in allowed_open_licenses:
                    filtered_out_license += 1
                    continue

                ref = reference_records.get(row.program_id)
                if ref is None:
                    missing_reference_program += 1
                    continue

                normalized_code = extract_and_normalize_c_code(row.rewritten_code)
                valid_items.append((row, ref, normalized_code))

    unique_refs: dict[str, PreparedRecord] = {}
    for _row, ref, _norm in valid_items:
        unique_refs.setdefault(ref.program_id, ref)

    baseline_tasks = [
        (pid, ref.to_program_spec(), compiler_config)
        for pid, ref in sorted(unique_refs.items())
    ]
    baselines: dict[str, tuple[OriginalBaseline | None, FailureReason | None, str]] = {}
    if workers > 1 and len(baseline_tasks) > 1:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for pid, baseline, reason, detail in pool.map(_measure_baseline_worker, baseline_tasks):
                baselines[pid] = (baseline, reason, detail)
    else:
        for task in baseline_tasks:
            pid, baseline, reason, detail = _measure_baseline_worker(task)
            baselines[pid] = (baseline, reason, detail)

    eval_tasks = [
        (
            idx,
            row,
            ref,
            normalized_code,
            baselines[ref.program_id][0],
            baselines[ref.program_id][1],
            baselines[ref.program_id][2],
            teacher_config,
            compiler_config,
        )
        for idx, (row, ref, normalized_code) in enumerate(valid_items)
    ]

    evaluated_pairs: list[tuple[int, dict[str, Any]]] = []
    if workers > 1 and len(eval_tasks) > 1:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            evaluated_pairs = list(pool.map(_evaluate_candidate_worker, eval_tasks))
    else:
        evaluated_pairs = [_evaluate_candidate_worker(task) for task in eval_tasks]

    evaluated_pairs.sort(key=lambda pair: pair[0])
    evaluated_records = [rec for _idx, rec in evaluated_pairs]

    by_teacher = _compute_teacher_metrics(evaluated_records, allowed_open_licenses)

    passing_by_program: dict[str, list[dict[str, Any]]] = defaultdict(list)
    failed_records: list[dict[str, Any]] = []
    failure_counter: Counter[str] = Counter()

    for rec in evaluated_records:
        if rec["succeeded"]:
            passing_by_program[str(rec["program_id"])].append(rec)
        else:
            failed_records.append(rec)
            failure_counter[str(rec.get("failure_reason") or "unknown")] += 1

    winners: list[dict[str, Any]] = []
    for pid in sorted(passing_by_program.keys()):
        best = max(
            passing_by_program[pid],
            key=lambda r: _winner_rank_key(r, allowed_open_licenses),
        )
        winners.append(best)

    _write_jsonl(Path(succeed_out), winners)
    _write_jsonl(Path(failed_out), failed_records)

    unique_programs_evaluated = len(unique_refs)
    accepted_programs = len(winners)
    overall_yield = (
        accepted_programs / unique_programs_evaluated if unique_programs_evaluated > 0 else 0.0
    )
    calibrated_1500 = math.ceil(1500 / overall_yield) if overall_yield > 0 else None
    calibrated_3000 = math.ceil(3000 / overall_yield) if overall_yield > 0 else None

    readability_summary = _compute_readability_summary(
        evaluated_records,
        winners,
        enforce_gate=teacher_config.enforce_readability_gate,
    )

    report: dict[str, Any] = {
        "total_raw_rows": total_raw_rows,
        "malformed_or_schema_invalid": malformed_or_schema_invalid,
        "filtered_out_license": filtered_out_license,
        "missing_reference_program": missing_reference_program,
        "evaluated_candidates": len(evaluated_records),
        "unique_programs_evaluated": unique_programs_evaluated,
        "accepted_programs": accepted_programs,
        "failed_rows_logged": len(failed_records),
        "overall_acceptance_yield": round(overall_yield, 6),
        "calibrated_raw_target_1500": calibrated_1500,
        "calibrated_raw_target_3000": calibrated_3000,
        "by_teacher": by_teacher,
        "failure_taxonomy": dict(sorted(failure_counter.items())),
        "readability_summary": readability_summary,
    }

    if report_json_out is not None:
        json_path = Path(report_json_out)
        json_path.parent.mkdir(parents=True, exist_ok=True)
        json_path.write_text(
            json.dumps(report, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )

    if report_md_out is not None:
        md_path = Path(report_md_out)
        md_path.parent.mkdir(parents=True, exist_ok=True)
        md_path.write_text(_render_report_markdown(report), encoding="utf-8")

    if readability_audit_out is not None:
        audit_path = Path(readability_audit_out)
        audit_path.parent.mkdir(parents=True, exist_ok=True)
        audit_path.write_text(
            _render_readability_audit_markdown(winners, readability_summary, audit_sample_size),
            encoding="utf-8",
        )

    return report

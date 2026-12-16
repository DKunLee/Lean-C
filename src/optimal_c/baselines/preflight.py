"""Model-blind M4 original verification and immutable prepared-record subsets."""

import json
import platform
import re
import shutil
from collections import Counter
from dataclasses import asdict, replace
from pathlib import Path
from statistics import mean

from optimal_c.evaluator import (
    CompilerConfig,
    FailureReason,
    OriginalBaseline,
    SectionSizes,
    harness,
    measure_original_program,
)
from optimal_c.training.data import read_jsonl

from .storage import (
    Incompatible,
    Journal,
    SharedFailure,
    atomic,
    digest,
    encoded,
    freeze_json,
    ordered_jobs,
    read_json,
    retry_io,
    save,
    writer,
)

# M1 returns some tool failures through the same channel as invalid C. These
# cannot justify either a dataset exclusion or a model failure.
_INFRA = re.compile(
    r"no space left|disk quota|out of memory|cannot allocate memory|permission denied|"
    r"too many open files|resource temporarily unavailable|input/output error|"
    r"nlohmann/json.hpp.*not found|clib/synthesizer.h.*not found|synthesizer.c compile failed|"
    r"unable to execute command|[Cc]ompiler exited with code -|failed to parse object sections|"
    r"not a valid ELF|error while loading shared libraries|killed signal|"
    r"unable to find library|cannot find -l|cannot open output file|"
    r"fatal error:.*precompiled header|[Ee]rrno 2\]|rc=-9\b|exited with code -9\b",
    re.IGNORECASE,
)


def infrastructure(detail):
    if _INFRA.search(detail):
        raise SharedFailure(f"Evaluator infrastructure failure: {detail[:1000]}")


def directory(config):
    opts = config["evaluation"]
    return Path(opts["results_dir"]) / "runs" / opts["run_id"] / "validated"


def identity(config, compiler):
    from .run import environment, tool_versions

    opt = config["evaluation"]
    tools = tool_versions(config, compiler, lint=False)
    root = Path(__file__).resolve().parents[1]
    clib = compiler.exebench_clib_dir
    if not clib or not (clib / "synthesizer.c").is_file():
        raise SharedFailure(f"Missing ExeBench clib: {clib}")
    return {
        "schema": 1,
        "run_id": opt["run_id"],
        "commit": environment()["git_commit"],
        "host": [platform.machine(), *platform.libc_ver()],
        "harness_headers": {
            str(path): digest(path)
            for path in [Path("/usr/include/nlohmann/json.hpp"), Path("/usr/include/stdio.h")]
            if path.exists()
        },
        "original_sha256": {ds: digest(Path(p)) for ds, p in opt["test_splits"].items()},
        "compiler": digest(Path(opt["compiler_config"])),
        "tools": tools,
        "binaries": {key: digest(Path(shutil.which(key) or key)) for key in tools},
        "evaluator": {p.name: digest(p) for p in sorted((root / "evaluator").glob("*.py"))},
        "clib": {
            str(p.relative_to(clib)): digest(p) for p in sorted(clib.rglob("*")) if p.is_file()
        },
        "policy": opt.get("preflight", {}),
    }


def array_lengths(record):
    lengths = {}
    for pair in record.exebench_io_pairs:
        for key, value in harness._normalize_exebench_mapping(pair.get("input")).items():
            if isinstance(value, list):
                lengths.setdefault(key, []).append(len(value))
    return lengths


def check_original(record, compiler, asan):
    spec = record.to_program_spec()
    row = {
        "program_id": record.program_id,
        "dataset": record.dataset,
        "gap_bucket": record.gap_bucket,
        "gap": record.gap_bytes,
        "array_lengths": array_lengths(record),
        "diagnostic": None,
    }
    if (record.dataset, record.harness_type) not in {
        ("exebench", "exebench"),
        ("codenet", "stdio"),
    }:
        raise SharedFailure(f"Unexpected harness for {record.program_id}")
    baseline, reason, detail = measure_original_program(spec, compiler)
    infrastructure(detail)
    if baseline is None and reason is None:
        raise SharedFailure(f"No M1 verdict for {record.program_id}")
    failure = reason.value if reason else None
    if baseline:
        actual = (baseline.o0.text_bytes, baseline.oz.text_bytes, baseline.gap_bytes)
        expected = (record.o0_text_bytes, record.oz_text_bytes, record.gap_bytes)
        if actual != expected or actual[2] <= 0:
            failure, detail = "invalid_sizes", f"Prepared {expected}, measured {actual}"
    # An OOB read can produce the expected value by accident on BOTH official builds.
    if (
        asan
        and record.harness_type == "exebench"
        and (
            baseline
            or reason in {FailureReason.TEST_RUNTIME_ERROR, FailureReason.TEST_OUTPUT_MISMATCH}
        )
    ):
        source, _ = harness.strip_top_level_static_inline(spec.source_code)
        err, diagnostic = harness.run_behavioral_tests(
            spec, source, replace(compiler, diagnostic_asan=True)
        )
        infrastructure(diagnostic)
        row["diagnostic"] = {"asan": err.value if err else "passed", "detail": diagnostic}
        if "ERROR: AddressSanitizer:" in diagnostic:
            failure, detail = "asan_memory_error", f"{detail}\n{diagnostic}".strip()
        elif err in (FailureReason.COMPILE_ERROR_O0, FailureReason.COMPILE_ERROR_OZ):
            raise SharedFailure(f"ASan probe build failed for {record.program_id}: {diagnostic}")
        elif err and not failure:
            # A diagnostic-only timeout or output change is not proof of a bad record.
            row["diagnostic"]["inconclusive"] = True
    return dict(
        row,
        failure=failure,
        detail=detail,
        baseline=asdict(baseline) if baseline and not failure else None,
    )


def distribution(rows):
    return {
        "n": len(rows),
        "buckets": dict(Counter(r["gap_bucket"] for r in rows)),
        "mean_gap_bytes": mean(r["gap"] for r in rows) if rows else None,
    }


def summarize(rows):
    result = {}
    for ds in sorted({r["dataset"] for r in rows}):
        group = [r for r in rows if r["dataset"] == ds]
        included = [r for r in group if not r["failure"]]
        excluded = [r for r in group if r["failure"]]
        result[ds] = {
            "original": distribution(group),
            "validated": distribution(included),
            "excluded": distribution(excluded),
            "reasons": dict(Counter(r["failure"] for r in excluded)),
            "inconclusive": sum(bool((r["diagnostic"] or {}).get("inconclusive")) for r in group),
        }
    return result


def restore(item):
    return OriginalBaseline(
        item["program_id"],
        SectionSizes(**item["o0"]),
        SectionSizes(**item["oz"]),
        item["gap_bytes"],
    )


def prepare(config):
    from .run import load_test_records

    opts = config["evaluation"]
    folder = directory(config)
    compiler = CompilerConfig.from_yaml(Path(opts["compiler_config"]))
    with writer(folder, "preflight"):
        if (folder / "manifest.json").exists():
            return verified(config, compiler)[2]
        if (folder.parent / "systems").exists() or (folder.parent / "manifest.json").exists():
            raise Incompatible("Existing unvalidated run. Use a new run ID.")
        inputs = identity(config, compiler)
        freeze_json(folder / "inputs.json", inputs)
        records = load_test_records(opts["test_splits"])
        policy = inputs["policy"]
        counts = dict(Counter(r.dataset for r in records))
        if policy.get("expected_original_counts", counts) != counts:
            raise Incompatible(f"Unexpected original counts: {counts}")
        journal = Journal(folder / "preflight.jsonl", inputs)
        if [r["program_id"] for r in journal.rows] != [
            r.program_id for r in records[: len(journal.rows)]
        ]:
            raise Incompatible("Invalid preflight journal order")

        def verify(record):
            return check_original(record, compiler, policy.get("asan_exebench", True))

        for row in ordered_jobs(verify, records[len(journal.rows) :], opts["workers"]):
            journal.append(row)
            print(
                f"preflight {len(journal.rows)}/{len(records)} {row['program_id']} "
                f"{row['failure'] or 'ok'} {row['detail'][:350]}",
                flush=True,
            )
        rows = journal.rows
        report = summarize(rows)
        save(folder / "distribution.json", report)
        save(folder / "exclusions.json", [r for r in rows if r["failure"]])
        print(json.dumps(report, indent=2), flush=True)
        if any(ds["validated"]["n"] == 0 for ds in report.values()):
            raise SharedFailure(
                "Entire split failed preflight. Inspect the harness and environment."
            )
        if any(r["failure"] == "invalid_sizes" for r in rows):
            raise SharedFailure(
                "Original size drift. Inspect compiler and prepared files before freezing."
            )
        if inputs != identity(config, compiler):
            raise Incompatible("Inputs changed during preflight")
        accepted = {r["program_id"] for r in rows if not r["failure"]}
        files = ["preflight.jsonl", "distribution.json", "exclusions.json", "inputs.json"]
        for ds, original in opts["test_splits"].items():
            # Keep even metadata unknown to PreparedRecord, in original relative order.
            name = f"{ds}_test.jsonl"
            target = folder / name
            if target.resolve() == Path(original).resolve():
                raise Incompatible("Refusing to overwrite prepared data")
            data = retry_io(lambda original=original: read_jsonl(Path(original)))
            atomic(
                target, b"".join(encoded(r) + b"\n" for r in data if r["program_id"] in accepted)
            )
            files.append(name)
        manifest = {
            "inputs": inputs,
            "distribution": report,
            "sha256": {name: digest(folder / name) for name in files},
        }
        freeze_json(folder / "manifest.json", manifest)
        return manifest


def verified(config, compiler=None):
    """Verify immutable artifacts before using a cached M1 verdict or publishing."""
    from .run import environment, load_test_records

    folder = directory(config)
    path = folder / "manifest.json"
    if not path.exists():
        raise Incompatible(
            "Missing validated dataset. Run scripts/00_preflight.py with a fresh run ID."
        )
    manifest = read_json(path)
    opts = config["evaluation"]
    if (
        manifest["inputs"]["commit"] != environment()["git_commit"]
        or manifest["inputs"]["policy"] != opts.get("preflight", {})
        or manifest["inputs"]["run_id"] != opts["run_id"]
        or manifest["inputs"]["compiler"] != digest(Path(opts["compiler_config"]))
        or set(manifest["sha256"])
        != {
            "codenet_test.jsonl",
            "exebench_test.jsonl",
            "preflight.jsonl",
            "inputs.json",
            "exclusions.json",
            "distribution.json",
        }
    ):
        raise Incompatible("Frozen preflight configuration differs. Use a new run ID.")
    if compiler is None and manifest["inputs"]["original_sha256"] != {
        ds: digest(Path(p)) for ds, p in config["evaluation"]["test_splits"].items()
    }:
        raise Incompatible("Prepared datasets changed since preflight")
    if compiler is not None and manifest["inputs"] != identity(config, compiler):
        raise Incompatible("Preflight inputs changed. Restore them or start a new run ID.")
    for name, expected in manifest["sha256"].items():
        if digest(folder / name) != expected:
            raise Incompatible(f"Changed preflight artifact: {name}")
    rows = read_jsonl(folder / "preflight.jsonl")
    # The sealed file includes the per-line checksum. The exclusion ledger
    # contains the scientific record only, exactly as passed to Journal.append.
    for row in rows:
        row.pop("_sha256")
    if (
        summarize(rows) != manifest["distribution"]
        or manifest["inputs"] != read_json(folder / "inputs.json")
        or [row for row in rows if row["failure"]] != read_json(folder / "exclusions.json")
    ):
        raise Incompatible("Incorrect preflight counts")
    records = load_test_records(
        {ds: folder / f"{ds}_test.jsonl" for ds in config["evaluation"]["test_splits"]}
    )
    cache = {r["program_id"]: restore(r["baseline"]) for r in rows if not r["failure"]}
    if list(cache) != [r.program_id for r in records]:
        raise Incompatible("Validated membership differs from preflight")
    return records, cache, manifest

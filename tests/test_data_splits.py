"""Behavioral tests for C dedup normalization, split filtering, and 5-way sharding."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path

from optimal_c.data import (
    FilterDropCounts,
    PreparedRecord,
    assign_gap_buckets,
    build_stratified_shards,
    deduplicate_across_splits,
    estimate_token_count,
    export_shards_and_splits,
    filter_split_candidates,
    normalize_c_for_dedup,
    strip_c_comments,
)
from optimal_c.evaluator import CompilerConfig, ProgramSpec

VALID_PROGRAM_A = """\
#include <stdio.h>

int main(void) {
    int x = 0;
    if (scanf("%d", &x) != 1) {
        return 0;
    }
    int a = x + 3;
    int b = a * 2 - 6;
    int c = b + (x - x) + 10 - 10;
    printf("%d\\n", c);
    return 0;
}
"""

VALID_PROGRAM_A_COMMENT_VARIANT = """\
#include <stdio.h>
/* Whitespace and comment variant of program A */
int   main(void)
{
    int x = 0; // input value
    if (scanf("%d", &x) != 1) { return 0; }
    int a = x + 3;
    int b = a * 2 - 6;
    int c = b + (x - x) + 10 - 10;
    printf("%d\\n", c);
    return 0;
}
"""

VALID_PROGRAM_B = """\
#include <stdio.h>

int main(void) {
    int n = 0;
    if (scanf("%d", &n) != 1) {
        return 0;
    }
    int total = 0;
    for (int i = 0; i < n; i++) {
        int tmp = i + 1;
        total += tmp * 1;
    }
    printf("%d\\n", total);
    return 0;
}
"""

VALID_PROGRAM_C = """\
#include <stdio.h>

int main(void) {
    int k = 0;
    if (scanf("%d", &k) != 1) {
        return 0;
    }
    int p = k * k;
    int q = p + 5 - 5;
    int r = q * 1 + 0;
    printf("%d\\n", r);
    return 0;
}
"""


def _make_prepared_record(
    program_id: str,
    dataset: str,
    split: str,
    source_code: str,
    *,
    gap_bytes: int = 40,
    gap_bucket: str = "q0",
    o0_text_bytes: int = 120,
    oz_text_bytes: int = 80,
    source_group_id: str = "",
) -> PreparedRecord:
    return PreparedRecord(
        program_id=program_id,
        dataset=dataset,
        split=split,
        source_code=source_code,
        harness_type="stdio",
        o0_text_bytes=o0_text_bytes,
        oz_text_bytes=oz_text_bytes,
        gap_bytes=gap_bytes,
        gap_bucket=gap_bucket,
        o0_rodata_bytes=16,
        o0_data_bytes=8,
        stdio_tests=(("2\n", "4\n"),),
        deps_code="",
        exe_wrapper_code="",
        exebench_io_pairs=(),
        source_group_id=source_group_id,
    )


def test_normalize_c_for_dedup_comments_whitespace_and_strings() -> None:
    """Comments are stripped and whitespace collapsed while string literals stay intact."""
    variant_1 = """\
#include <stdio.h>
/* leading block comment */
int main(void) {
    // inline comment
    const char *s = "hello   /* not a comment */   // still string";
    printf("%s\\n", s);
    return 0;
}
"""
    variant_2 = """\
#include <stdio.h>
int   main(void)   {
    const char *s = "hello   /* not a comment */   // still string";
    printf("%s\\n",   s);
    return   0;
}
"""
    different_string = """\
#include <stdio.h>
int main(void) {
    const char *s = "goodbye /* not a comment */ // still string";
    printf("%s\\n", s);
    return 0;
}
"""
    escaped_quote_code = r"""
int main(void) {
    const char *q = "quote \" // not comment \" end"; // trailing comment
    return q[0];
}
"""

    stripped_1 = strip_c_comments(variant_1)
    assert "leading block comment" not in stripped_1
    assert "inline comment" not in stripped_1
    assert '"hello   /* not a comment */   // still string"' in stripped_1

    norm_1 = normalize_c_for_dedup(variant_1)
    norm_2 = normalize_c_for_dedup(variant_2)
    norm_diff = normalize_c_for_dedup(different_string)
    norm_escaped = normalize_c_for_dedup(escaped_quote_code)

    assert norm_1 == norm_2
    assert "leading block comment" not in norm_1
    assert "inline comment" not in norm_1
    assert "/* not a comment */" in norm_1
    assert "// still string" in norm_1
    assert norm_1 != norm_diff
    assert "trailing comment" not in norm_escaped
    assert r'"quote \" // not comment \" end"' in norm_escaped
    assert estimate_token_count(variant_1) > 0
    assert estimate_token_count("") == 0


def test_deduplicate_across_splits_priority_and_immutability() -> None:
    """Enforce zero overlap across splits with test > val > train priority and no mutation."""
    shared_all_raw = "int main(void) { /* shared */ return 1; }"
    shared_all_ws = "int   main(void)\n{\n    return   1;\n}"
    shared_val_train_raw = "int main(void) { // val wins\n return 2; }"
    shared_val_train_ws = "int main(void) { return 2; }"
    train_intra_1 = "int main(void) { return 3; }"
    train_intra_2 = "int   main(void) { /* dup */ return 3; }"

    test_recs = [
        _make_prepared_record("test_shared_all", "codenet", "test", shared_all_raw),
        _make_prepared_record("test_unique", "codenet", "test", "int main(void) { return 10; }"),
    ]
    val_recs = [
        _make_prepared_record("val_dup_of_test", "codenet", "val", shared_all_ws),
        _make_prepared_record("val_shared_train", "exebench", "val", shared_val_train_raw),
        _make_prepared_record("val_unique", "exebench", "val", "int main(void) { return 20; }"),
    ]
    train_recs = [
        _make_prepared_record("train_dup_of_test", "codenet", "train", shared_all_raw),
        _make_prepared_record("train_dup_of_val", "exebench", "train", shared_val_train_ws),
        _make_prepared_record("train_intra_first", "codenet", "train", train_intra_1),
        _make_prepared_record("train_intra_second", "codenet", "train", train_intra_2),
        _make_prepared_record("train_unique", "exebench", "train", "int main(void) { return 30; }"),
    ]

    orig_test_source = test_recs[0].source_code
    orig_val_source = val_recs[1].source_code

    cleaned, dropped_counts = deduplicate_across_splits(
        {"train": train_recs, "val": val_recs, "test": test_recs}
    )

    assert [r.program_id for r in cleaned["test"]] == ["test_shared_all", "test_unique"]
    assert [r.program_id for r in cleaned["val"]] == ["val_shared_train", "val_unique"]
    assert [r.program_id for r in cleaned["train"]] == ["train_intra_first", "train_unique"]

    assert dropped_counts["test"] == 0
    assert dropped_counts["val"] == 1
    assert dropped_counts["train"] == 3

    # Verify zero exact or normalized overlap across any pair of splits
    norm_sets = {
        split_name: {normalize_c_for_dedup(r.source_code) for r in recs}
        for split_name, recs in cleaned.items()
    }
    assert norm_sets["test"].isdisjoint(norm_sets["val"])
    assert norm_sets["test"].isdisjoint(norm_sets["train"])
    assert norm_sets["val"].isdisjoint(norm_sets["train"])

    # Surviving records keep their original un-normalized source_code untouched
    assert cleaned["test"][0].source_code == orig_test_source
    assert cleaned["val"][0].source_code == orig_val_source


def _assert_drop_ledger_conservation(counts: FilterDropCounts) -> None:
    total_accounted = (
        counts.accepted
        + counts.dropped_status_or_missing_io
        + counts.dropped_token_cap
        + counts.dropped_banned_construct
        + counts.dropped_not_single_function
        + counts.dropped_compile_fail
        + counts.dropped_test_fail_or_nondeterministic
        + counts.dropped_non_positive_gap
        + counts.dropped_duplicate
    )
    assert counts.raw_seen == total_accounted


def test_filter_split_candidates_drop_ledger_and_exclude_hashes() -> None:
    """Every filtering stage records exact drop counts and conserves raw_seen."""
    cfg = CompilerConfig()

    # Build a long valid program that exceeds max_tokens=80
    long_lines = ["#include <stdio.h>", "int main(void) {", "int s = 0;"]
    for i in range(50):
        long_lines.append(f"int v_{i} = {i} + 1; s += v_{i};")
    long_lines.append('printf("%d\\n", s); return 0; }')
    over_token_cap_code = "\n".join(long_lines)

    banned_code = '#include <stdio.h>\nint main(void) { asm("nop"); puts("1"); return 0; }\n'
    multi_func_code = (
        "#include <stdio.h>\n"
        "int helper(int v) { return v + 1; }\n"
        'int main(void) { printf("%d\\n", helper(1)); return 0; }\n'
    )
    compile_fail_code = "int main(void) { return missing_symbol_abc; }"
    test_fail_code = (
        '#include <stdio.h>\nint main(void) { printf("wrong\\n"); return 0; }\n'
    )

    # Pre-compute cross-split hash for VALID_PROGRAM_C
    norm_c = normalize_c_for_dedup(VALID_PROGRAM_C)
    hash_c = hashlib.sha256(norm_c.encode("utf-8")).hexdigest()
    cross_split_drops: list[int] = []

    candidates = [
        # 1. Missing IO (empty stdio_tests)
        ProgramSpec(
            program_id="drop_missing_io",
            dataset="codenet",
            source_code=VALID_PROGRAM_A,
            harness_type="stdio",
            stdio_tests=(),
        ),
        # 2. Empty source
        ProgramSpec(
            program_id="drop_empty_code",
            dataset="codenet",
            source_code="   ",
            harness_type="stdio",
            stdio_tests=(("1\n", "1\n"),),
        ),
        # 3. Over token cap
        ProgramSpec(
            program_id="drop_token_cap",
            dataset="codenet",
            source_code=over_token_cap_code,
            harness_type="stdio",
            stdio_tests=(("", "1275\n"),),
        ),
        # 4. Banned construct
        ProgramSpec(
            program_id="drop_banned",
            dataset="codenet",
            source_code=banned_code,
            harness_type="stdio",
            stdio_tests=(("", "1\n"),),
        ),
        # 5. Multi-function
        ProgramSpec(
            program_id="drop_multifunc",
            dataset="codenet",
            source_code=multi_func_code,
            harness_type="stdio",
            stdio_tests=(("", "2\n"),),
        ),
        # 6. Compile error
        ProgramSpec(
            program_id="drop_compile_fail",
            dataset="codenet",
            source_code=compile_fail_code,
            harness_type="stdio",
            stdio_tests=(("", "0\n"),),
        ),
        # 7. Test output failure
        ProgramSpec(
            program_id="drop_test_fail",
            dataset="codenet",
            source_code=test_fail_code,
            harness_type="stdio",
            stdio_tests=(("", "expected\n"),),
        ),
        # 8. Valid accepted #1
        ProgramSpec(
            program_id="accept_a",
            dataset="codenet",
            source_code=VALID_PROGRAM_A,
            harness_type="stdio",
            stdio_tests=(("4\n", "8\n"), ("7\n", "14\n")),
        ),
        # 9. Intra-split whitespace/comment duplicate of #1
        ProgramSpec(
            program_id="drop_intra_dup",
            dataset="codenet",
            source_code=VALID_PROGRAM_A_COMMENT_VARIANT,
            harness_type="stdio",
            stdio_tests=(("4\n", "8\n"),),
        ),
        # 10. Cross-split excluded via exclude_hashes
        ProgramSpec(
            program_id="drop_cross_split",
            dataset="codenet",
            source_code=VALID_PROGRAM_C,
            harness_type="stdio",
            stdio_tests=(("3\n", "9\n"),),
        ),
        # 11. Valid accepted #2
        ProgramSpec(
            program_id="accept_b",
            dataset="codenet",
            source_code=VALID_PROGRAM_B,
            harness_type="stdio",
            stdio_tests=(("4\n", "10\n"), ("5\n", "15\n")),
        ),
    ]

    records, counts = filter_split_candidates(
        candidates,
        split="train",
        config=cfg,
        max_tokens=80,
        max_accepted=0,
        workers=1,
        pre_dropped_missing_io=2,
        source_groups={"accept_a": "grp_a", "accept_b": "grp_b"},
        exclude_hashes={hash_c},
        cross_split_drops_out=cross_split_drops,
    )

    _assert_drop_ledger_conservation(counts)
    assert counts.raw_seen == len(candidates) + 2
    assert counts.dropped_status_or_missing_io == 4  # 2 pre-dropped + missing_io + empty_code
    assert counts.dropped_token_cap == 1
    assert counts.dropped_banned_construct == 1
    assert counts.dropped_not_single_function == 1
    assert counts.dropped_compile_fail == 1
    assert counts.dropped_test_fail_or_nondeterministic == 1
    assert counts.dropped_non_positive_gap == 0
    assert counts.dropped_duplicate == 2  # 1 intra-split + 1 cross-split
    assert counts.accepted == 2
    assert sum(cross_split_drops) == 1

    assert [r.program_id for r in records] == ["accept_a", "accept_b"]
    assert records[0].source_group_id == "grp_a"
    assert records[1].source_group_id == "grp_b"
    assert all(r.gap_bytes > 0 for r in records)
    assert all(r.split == "train" for r in records)


def test_filter_split_candidates_non_positive_gap_and_max_accepted() -> None:
    """Non-positive gap programs are dropped and max_accepted caps accepted records."""
    # Force identical O0 and Oz flags so gap_bytes == 0 deterministically
    zero_gap_cfg = CompilerConfig(unoptimized_flag="-Oz", size_optimized_flag="-Oz")
    zero_gap_spec = ProgramSpec(
        program_id="zero_gap_prog",
        dataset="codenet",
        source_code=VALID_PROGRAM_A,
        harness_type="stdio",
        stdio_tests=(("4\n", "8\n"),),
    )
    recs_zero, counts_zero = filter_split_candidates(
        [zero_gap_spec],
        split="val",
        config=zero_gap_cfg,
        workers=1,
    )
    _assert_drop_ledger_conservation(counts_zero)
    assert recs_zero == []
    assert counts_zero.dropped_non_positive_gap == 1
    assert counts_zero.accepted == 0

    # Verify max_accepted stops once target count is reached
    normal_cfg = CompilerConfig()
    two_valid = [
        ProgramSpec(
            program_id="cap_1",
            dataset="codenet",
            source_code=VALID_PROGRAM_A,
            harness_type="stdio",
            stdio_tests=(("4\n", "8\n"),),
        ),
        ProgramSpec(
            program_id="cap_2",
            dataset="codenet",
            source_code=VALID_PROGRAM_B,
            harness_type="stdio",
            stdio_tests=(("4\n", "10\n"),),
        ),
    ]
    capped_recs, capped_counts = filter_split_candidates(
        two_valid,
        split="train",
        config=normal_cfg,
        max_accepted=1,
        workers=1,
    )
    _assert_drop_ledger_conservation(capped_counts)
    assert len(capped_recs) == 1
    assert capped_counts.accepted == 1


def test_build_stratified_shards_and_export_roundtrip(tmp_path: Path) -> None:
    """5-way sharding balances overall & per-stratum counts (<=1 diff) and exports valid SHA-256 manifest."""
    # Construct 43 train records across 2 datasets and 4 gap buckets with uneven stratum sizes
    raw_train: list[PreparedRecord] = []
    idx = 0
    for dataset in ("exebench", "codenet"):
        stratum_sizes = (5, 6, 5, 6) if dataset == "exebench" else (6, 5, 5, 5)
        for bucket_idx, count in enumerate(stratum_sizes):
            for k in range(count):
                gap_val = (bucket_idx + 1) * 20 + k
                raw_train.append(
                    _make_prepared_record(
                        program_id=f"{dataset}_train_{idx:03d}",
                        dataset=dataset,
                        split="train",
                        source_code=f"int main(void) {{ return {idx}; }}",
                        gap_bytes=gap_val,
                        gap_bucket=f"q{bucket_idx}",
                        o0_text_bytes=100 + gap_val,
                        oz_text_bytes=100,
                        source_group_id=f"grp_{idx % 7}",
                    )
                )
                idx += 1

    # Re-assign gap buckets through public helper and verify valid quartile labels
    bucketed_train = assign_gap_buckets(raw_train)
    assert len(bucketed_train) == len(raw_train)
    assert {r.gap_bucket for r in bucketed_train} == {"q0", "q1", "q2", "q3"}

    shards, manifest = build_stratified_shards(bucketed_train, num_shards=5, seed=42)
    shards_repeat, _ = build_stratified_shards(bucketed_train, num_shards=5, seed=42)

    assert sorted(shards.keys()) == [0, 1, 2, 3, 4]
    # Determinism for identical seed
    for shard_idx in range(5):
        assert [r.program_id for r in shards[shard_idx]] == [
            r.program_id for r in shards_repeat[shard_idx]
        ]

    # Exact partition of all train records
    all_sharded_ids = [r.program_id for s in shards.values() for r in s]
    assert len(all_sharded_ids) == len(bucketed_train)
    assert set(all_sharded_ids) == {r.program_id for r in bucketed_train}

    # Overall per-shard balance <= 1
    shard_sizes = [len(shards[i]) for i in range(5)]
    assert max(shard_sizes) - min(shard_sizes) <= 1

    # Per-(dataset, gap_bucket) stratum balance <= 1 across all 5 shards
    all_strata = {(r.dataset, r.gap_bucket) for r in bucketed_train}
    for stratum in all_strata:
        per_shard_stratum_counts = [
            sum(1 for r in shards[i] if (r.dataset, r.gap_bucket) == stratum)
            for i in range(5)
        ]
        assert max(per_shard_stratum_counts) - min(per_shard_stratum_counts) <= 1, (
            f"Unbalanced stratum {stratum}: {per_shard_stratum_counts}"
        )

    # Export splits and shards to disk and verify manifest SHA-256 digests + JSONL round-trip
    val_records = [
        _make_prepared_record(
            "codenet_val_0",
            "codenet",
            "val",
            "int main(void) { return 101; }",
            gap_bytes=30,
            gap_bucket="q1",
            source_group_id="val_grp",
        )
    ]
    test_records = [
        _make_prepared_record(
            "exebench_test_0",
            "exebench",
            "test",
            "int main(void) { return 202; }",
            gap_bytes=50,
            gap_bucket="q2",
            source_group_id="test_grp",
        )
    ]

    processed_dir = tmp_path / "processed"
    shards_dir = tmp_path / "shards"
    filter_report = {"splits": {"train": {"accepted": len(bucketed_train)}}}

    export_shards_and_splits(
        splits={"train": bucketed_train, "val": val_records, "test": test_records},
        shards=shards,
        processed_dir=processed_dir,
        shards_dir=shards_dir,
        filter_report=filter_report,
        shard_manifest=manifest,
    )

    assert (processed_dir / "train.jsonl").is_file()
    assert (processed_dir / "val.jsonl").is_file()
    assert (processed_dir / "test.jsonl").is_file()
    assert (processed_dir / "filter_report.json").is_file()
    manifest_path = processed_dir / "shard_manifest.json"
    assert manifest_path.is_file()

    saved_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest_shards = saved_manifest.get("shards")
    assert manifest_shards is not None

    # Verify each shard_0..4.jsonl file exists, round-trips PreparedRecord, and matches manifest SHA-256
    roundtrip_ids: Counter[str] = Counter()
    for shard_idx in range(5):
        shard_file = shards_dir / f"shard_{shard_idx}.jsonl"
        assert shard_file.is_file()
        actual_sha256 = hashlib.sha256(shard_file.read_bytes()).hexdigest()

        # Locate this shard's manifest entry (supports either list or dict keyed by shard index/name)
        if isinstance(manifest_shards, list):
            entry = manifest_shards[shard_idx]
        else:
            entry = (
                manifest_shards.get(str(shard_idx))
                or manifest_shards.get(f"shard_{shard_idx}")
                or manifest_shards.get(f"shard_{shard_idx}.jsonl")
            )
        assert entry is not None, f"Missing manifest entry for shard {shard_idx}"
        manifest_sha = entry.get("sha256")
        assert manifest_sha == actual_sha256

        loaded_records = [
            PreparedRecord.from_dict(json.loads(line))
            for line in shard_file.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        assert loaded_records == shards[shard_idx]
        for rec in loaded_records:
            roundtrip_ids[rec.program_id] += 1
            spec = rec.to_program_spec()
            assert spec.program_id == rec.program_id
            assert spec.dataset == rec.dataset
            assert spec.source_code == rec.source_code
            assert spec.harness_type == rec.harness_type
            assert spec.stdio_tests == rec.stdio_tests

    assert sum(roundtrip_ids.values()) == len(bucketed_train)
    assert all(cnt == 1 for cnt in roundtrip_ids.values())

    # Round-trip val and test split JSONL files
    loaded_val = [
        PreparedRecord.from_dict(json.loads(line))
        for line in (processed_dir / "val.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    loaded_test = [
        PreparedRecord.from_dict(json.loads(line))
        for line in (processed_dir / "test.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert loaded_val == val_records
    assert loaded_test == test_records

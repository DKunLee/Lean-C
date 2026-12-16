"""Dataset loaders, single-function C filters, and train/val/test splitters."""

from optimal_c.data.filters import (
    assign_gap_buckets,
    deduplicate_across_splits,
    estimate_token_count,
    filter_split_candidates,
    normalize_c_for_dedup,
    strip_c_comments,
)
from optimal_c.data.loaders import (
    LoaderStats,
    iter_codenet_programs,
    iter_exebench_programs,
)
from optimal_c.data.models import FilterDropCounts, PreparedRecord
from optimal_c.data.sharding import build_stratified_shards, export_shards_and_splits

__all__ = [
    "FilterDropCounts",
    "LoaderStats",
    "PreparedRecord",
    "assign_gap_buckets",
    "build_stratified_shards",
    "deduplicate_across_splits",
    "estimate_token_count",
    "export_shards_and_splits",
    "filter_split_candidates",
    "iter_codenet_programs",
    "iter_exebench_programs",
    "normalize_c_for_dedup",
    "strip_c_comments",
]

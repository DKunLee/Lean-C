"""Teacher LLM prompt templates, candidate rewrite generation, and pair filtering."""

from __future__ import annotations

import importlib
from typing import Any

from .types import (
    PERMISSIVE_OPEN_LICENSES,
    REQUIRED_RAW_FIELDS,
    RawCandidateRow,
    ReadabilityMetrics,
    TeacherBackend,
    TeacherConfig,
)

_LAZY_SUBMODULES: dict[str, str] = {
    "build_teacher_messages": ".prompts",
    "extract_and_normalize_c_code": ".extract",
    "create_teacher_backend": ".backends",
    "select_stratified_pilot_slice": ".generate",
    "generate_shard_rewrites": ".generate",
    "assess_c_readability": ".readability",
    "filter_and_merge_shards": ".filter",
}

__all__ = [
    "PERMISSIVE_OPEN_LICENSES",
    "REQUIRED_RAW_FIELDS",
    "RawCandidateRow",
    "ReadabilityMetrics",
    "TeacherBackend",
    "TeacherConfig",
    "assess_c_readability",
    "build_teacher_messages",
    "create_teacher_backend",
    "extract_and_normalize_c_code",
    "filter_and_merge_shards",
    "generate_shard_rewrites",
    "select_stratified_pilot_slice",
]


def __getattr__(name: str) -> Any:
    module_rel = _LAZY_SUBMODULES.get(name)
    if module_rel is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module = importlib.import_module(module_rel, __name__)
    value = getattr(module, name)
    globals()[name] = value
    return value

"""Stage 3 supervised fine-tuning (LoRA/QLoRA) and val-split evaluation utilities.

Only the light-weight data/config helpers are imported eagerly; torch / transformers /
peft are imported inside the GPU functions so `pytest` runs without the `[train]` extras.
"""

from __future__ import annotations

from .config import SFTConfig
from .data import (
    IGNORE_INDEX,
    HeldOutTestAccessError,
    SFTExample,
    assert_no_test_records,
    build_sft_examples,
    format_target,
    is_test_record,
    load_sft_examples,
    pad_batch,
    split_holdout,
    tokenize_example,
)

__all__ = [
    "IGNORE_INDEX",
    "HeldOutTestAccessError",
    "SFTConfig",
    "SFTExample",
    "assert_no_test_records",
    "build_sft_examples",
    "format_target",
    "is_test_record",
    "load_sft_examples",
    "pad_batch",
    "split_holdout",
    "tokenize_example",
]

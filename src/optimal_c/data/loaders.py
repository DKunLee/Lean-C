"""Streaming loaders for ExeBench (jordiae/exebench) and CodeNet (Samsoup/CodeNet)."""

from __future__ import annotations

import contextlib
import http.client
import io
import json
import tarfile
import urllib.request
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from optimal_c.evaluator import ProgramSpec

EXEBENCH_BASE_URL = "https://huggingface.co/datasets/jordiae/exebench/resolve/main"
CODENET_BASE_URL = "https://huggingface.co/datasets/Samsoup/CodeNet/resolve/main/languages/c"

EXEBENCH_SPLIT_MAP: dict[str, str] = {
    "train": "train_real_simple_io",
    "val": "valid_real",
    "valid": "valid_real",
    "test": "test_real",
}

CODENET_SPLIT_MAP: dict[str, str] = {
    "train": "train.jsonl",
    "val": "validation.jsonl",
    "valid": "validation.jsonl",
    "test": "test_in_distribution.jsonl",
}

CODENET_CANONICAL_SPLIT: dict[str, str] = {
    "train": "train",
    "train.jsonl": "train",
    "train.jsonl.zst": "train",
    "val": "val",
    "valid": "val",
    "validation.jsonl": "val",
    "validation.jsonl.zst": "val",
    "test": "test",
    "test_in_distribution.jsonl": "test",
    "test_in_distribution.jsonl.zst": "test",
}


@dataclass
class LoaderStats:
    """Mutable counters populated while streaming raw dataset rows."""

    raw_rows: int = 0
    dropped_status_or_missing_io: int = 0
    yielded: int = 0


def _download_file(url: str, dest: Path, timeout: float = 120.0) -> Path:
    """Download a remote URL to dest atomically via a .part temporary file."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    part_path = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "optimal-c-data-loader/0.1"})
    try:
        bytes_written = 0
        with urllib.request.urlopen(req, timeout=timeout) as resp, part_path.open("wb") as out_f:
            content_length_hdr = resp.headers.get("Content-Length") if resp.headers else None
            expected_len = int(content_length_hdr) if content_length_hdr is not None else None
            while True:
                chunk = resp.read(1024 * 1024)
                if not chunk:
                    break
                out_f.write(chunk)
                bytes_written += len(chunk)
            remaining = getattr(resp, "length", None)
            if remaining not in (None, 0) or (
                expected_len is not None and bytes_written != expected_len
            ):
                missing = (
                    expected_len - bytes_written
                    if expected_len is not None
                    else remaining
                )
                raise http.client.IncompleteRead(partial=b"", expected=missing)
        part_path.replace(dest)
    except Exception:
        if part_path.exists():
            part_path.unlink(missing_ok=True)
        raise
    return dest


def _iter_zst_lines(binary_stream: Any) -> Iterator[str]:
    """Stream UTF-8 lines from a zstandard-compressed binary stream."""
    import zstandard

    dctx = zstandard.ZstdDecompressor()
    with dctx.stream_reader(binary_stream) as reader:
        text_stream = io.TextIOWrapper(reader, encoding="utf-8", errors="replace")
        try:
            yield from text_stream
        finally:
            with contextlib.suppress(ValueError):
                text_stream.detach()


def _iter_tar_member_lines(tar: tarfile.TarFile, member: tarfile.TarInfo) -> Iterator[str]:
    """Yield lines from a single .jsonl.zst or .jsonl tar member."""
    if not member.isfile() or not member.name.endswith((".jsonl.zst", ".jsonl")):
        return
    extracted = tar.extractfile(member)
    if extracted is None:
        return
    with extracted:
        if member.name.endswith(".jsonl.zst"):
            yield from _iter_zst_lines(extracted)
        else:
            text_stream = io.TextIOWrapper(extracted, encoding="utf-8", errors="replace")
            try:
                yield from text_stream
            finally:
                with contextlib.suppress(ValueError):
                    text_stream.detach()


def _iter_exebench_lines(source_path: Path) -> Iterator[str]:
    """Yield raw JSONL lines from a .tar.gz, .jsonl.zst, or .jsonl ExeBench file."""
    name = source_path.name
    if name.endswith((".tar.gz", ".tgz")):
        with tarfile.open(source_path, mode="r:gz") as tar:
            for member in tar:
                yield from _iter_tar_member_lines(tar, member)
    elif name.endswith((".jsonl.zst", ".zst")):
        with source_path.open("rb") as raw_f:
            yield from _iter_zst_lines(raw_f)
    else:
        with source_path.open("r", encoding="utf-8", errors="replace") as text_f:
            yield from text_f


def _is_var_value_list(obj: Any) -> bool:
    """Return True if obj is a non-empty ExeBench [{'var': str, 'value': ...}, ...] list."""
    return (
        isinstance(obj, list)
        and len(obj) > 0
        and all(
            isinstance(el, dict) and isinstance(el.get("var"), str) and "value" in el
            for el in obj
        )
    )


def _is_empty_io_value(val: Any) -> bool:
    return val in ({}, [], "")


def _is_valid_io_pair_dict(item: Any) -> bool:
    """Return True if item is a dict with non-None input/output and not both empty."""
    if not isinstance(item, dict):
        return False
    inp = item.get("input")
    out = item.get("output")
    if inp is None or out is None:
        return False
    return not (_is_empty_io_value(inp) and _is_empty_io_value(out))


def _normalize_exebench_io_pairs(raw_io: Any) -> tuple[dict[str, Any], ...]:
    """Normalize ExeBench real_io_pairs into a tuple of valid non-empty pair dicts."""
    if raw_io is None:
        return ()
    if isinstance(raw_io, (list, tuple)):
        return tuple(dict(item) for item in raw_io if _is_valid_io_pair_dict(item))
    if isinstance(raw_io, dict):
        inputs = raw_io.get("input")
        outputs = raw_io.get("output")
        if inputs is None or outputs is None:
            return ()
        # Single pair dict whose input/output are ExeBench var-value lists
        # (including inputs == [] for void-parameter functions when outputs is var-value list)
        if (
            (_is_var_value_list(inputs) or _is_var_value_list(outputs))
            and isinstance(inputs, list)
            and isinstance(outputs, list)
            and (_is_var_value_list(inputs) or inputs == [])
            and (_is_var_value_list(outputs) or outputs == [])
        ):
            return (dict(raw_io),)
        # Columnar multi-example lists: {"input": [in0, in1, ...], "output": [out0, out1, ...]}
        if isinstance(inputs, list) and isinstance(outputs, list):
            if len(inputs) == 0 or len(inputs) != len(outputs):
                return ()
            pairs = [
                {"input": inp, "output": out}
                for inp, out in zip(inputs, outputs)
                if _is_valid_io_pair_dict({"input": inp, "output": out})
            ]
            return tuple(pairs)
        if _is_valid_io_pair_dict(raw_io):
            return (dict(raw_io),)
    return ()


def _resolve_exebench_source(split: str, raw_dir: Path, download: bool) -> Path:
    """Find or download the local ExeBench split file."""
    if raw_dir.is_file():
        return raw_dir

    archive_stem = EXEBENCH_SPLIT_MAP.get(split, split)
    candidates = [
        raw_dir / f"{archive_stem}.tar.gz",
        raw_dir / f"{archive_stem}.jsonl.zst",
        raw_dir / f"{archive_stem}.jsonl",
    ]
    for path in candidates:
        if path.exists():
            return path

    if not download:
        raise FileNotFoundError(
            f"ExeBench split '{archive_stem}' not found in {raw_dir} and download=False."
        )

    url = f"{EXEBENCH_BASE_URL}/{archive_stem}.tar.gz"
    return _download_file(url, raw_dir / f"{archive_stem}.tar.gz")


def iter_exebench_programs(
    split: str,
    raw_dir: Path = Path("data/raw/exebench"),
    *,
    download: bool = True,
    stats: LoaderStats | None = None,
    source_groups: dict[str, str] | None = None,
) -> Iterator[ProgramSpec]:
    """Stream ExeBench rows as ProgramSpec objects, tracking missing-IO drops."""
    from optimal_c.evaluator import ProgramSpec

    source_path = _resolve_exebench_source(split, raw_dir, download=download)
    counter = stats if stats is not None else LoaderStats()
    split_label = EXEBENCH_SPLIT_MAP.get(split, split)

    for idx, raw_line in enumerate(_iter_exebench_lines(source_path)):
        line = raw_line.strip()
        if not line:
            continue
        counter.raw_rows += 1
        try:
            outer = json.loads(line)
        except json.JSONDecodeError:
            counter.dropped_status_or_missing_io += 1
            continue

        if isinstance(outer, dict) and "text" in outer:
            inner = outer["text"]
            if isinstance(inner, str):
                try:
                    row = json.loads(inner)
                except json.JSONDecodeError:
                    counter.dropped_status_or_missing_io += 1
                    continue
            elif isinstance(inner, dict):
                row = inner
            else:
                counter.dropped_status_or_missing_io += 1
                continue
        elif isinstance(outer, dict):
            row = outer
        else:
            counter.dropped_status_or_missing_io += 1
            continue

        func_def = row.get("func_def")
        real_exe_wrapper = row.get("real_exe_wrapper")
        io_pairs = _normalize_exebench_io_pairs(row.get("real_io_pairs"))
        if (
            not isinstance(func_def, str)
            or not func_def.strip()
            or not isinstance(real_exe_wrapper, str)
            or not real_exe_wrapper.strip()
            or not io_pairs
        ):
            counter.dropped_status_or_missing_io += 1
            continue

        real_deps = row.get("real_deps")
        deps_code = real_deps if isinstance(real_deps, str) else ""
        path_val = row.get("path")
        repo_group = (
            "/".join(path_val.split("/")[:2]) if isinstance(path_val, str) and path_val else ""
        )
        program_id = f"exebench:{split_label}:{idx:07d}"

        if source_groups is not None:
            source_groups[program_id] = repo_group

        counter.yielded += 1
        yield ProgramSpec(
            program_id=program_id,
            dataset="exebench",
            source_code=func_def,
            harness_type="exebench",
            deps_code=deps_code,
            exe_wrapper_code=real_exe_wrapper,
            exebench_io_pairs=io_pairs,
        )


def _iter_codenet_lines(
    split: str,
    raw_dir: Path,
    *,
    download: bool,
    timeout: float = 60.0,
) -> Iterator[str]:
    """Stream CodeNet JSONL lines from a local cache file or directly over HTTP."""
    if raw_dir.is_file():
        if raw_dir.name.endswith(".zst"):
            with raw_dir.open("rb") as raw_f:
                yield from _iter_zst_lines(raw_f)
        else:
            with raw_dir.open("r", encoding="utf-8", errors="replace") as text_f:
                yield from text_f
        return

    filename = CODENET_SPLIT_MAP.get(split, split)
    if not filename.endswith((".jsonl", ".jsonl.zst")):
        filename = f"{filename}.jsonl"

    local_jsonl = raw_dir / filename
    if local_jsonl.exists():
        with local_jsonl.open("r", encoding="utf-8", errors="replace") as text_f:
            yield from text_f
        return

    local_zst = raw_dir / f"{filename}.zst"
    if local_zst.exists():
        with local_zst.open("rb") as raw_f:
            yield from _iter_zst_lines(raw_f)
        return

    if not download:
        raise FileNotFoundError(
            f"CodeNet split '{filename}' not found in {raw_dir} and download=False."
        )

    url = f"{CODENET_BASE_URL}/{filename}"
    downloaded = _download_file(url, local_jsonl, timeout=max(timeout, 600.0))
    with downloaded.open("r", encoding="utf-8", errors="replace") as text_f:
        yield from text_f


def iter_codenet_programs(
    split: str,
    raw_dir: Path = Path("data/raw/codenet"),
    *,
    download: bool = True,
    stats: LoaderStats | None = None,
    source_groups: dict[str, str] | None = None,
) -> Iterator[ProgramSpec]:
    """Stream Samsoup/CodeNet C rows as ProgramSpec objects, stopping early on demand."""
    from optimal_c.evaluator import ProgramSpec

    counter = stats if stats is not None else LoaderStats()
    split_label = CODENET_CANONICAL_SPLIT.get(split, split)

    for idx, raw_line in enumerate(_iter_codenet_lines(split, raw_dir, download=download)):
        line = raw_line.strip()
        if not line:
            continue
        counter.raw_rows += 1
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            counter.dropped_status_or_missing_io += 1
            continue

        if not isinstance(row, dict):
            counter.dropped_status_or_missing_io += 1
            continue

        metadata = row.get("metadata")
        prompt_components = row.get("prompt_components")
        source_code = row.get("input_text")

        if not isinstance(metadata, dict) or not isinstance(prompt_components, dict):
            counter.dropped_status_or_missing_io += 1
            continue

        if metadata.get("status") != "Accepted":
            counter.dropped_status_or_missing_io += 1
            continue

        sample_input = prompt_components.get("sample_input")
        gold_output = prompt_components.get("gold_output")
        if (
            not isinstance(source_code, str)
            or not source_code.strip()
            or not isinstance(sample_input, str)
            or not isinstance(gold_output, str)
            or not gold_output.strip()
        ):
            counter.dropped_status_or_missing_io += 1
            continue

        problem_id = str(metadata.get("problem_id") or "")
        submission_id = str(metadata.get("submission_id") or f"{idx:07d}")
        if problem_id:
            program_id = f"codenet:{split_label}:{problem_id}:{submission_id}"
        else:
            program_id = f"codenet:{split_label}:{idx:07d}"

        if source_groups is not None:
            source_groups[program_id] = problem_id

        counter.yielded += 1
        yield ProgramSpec(
            program_id=program_id,
            dataset="codenet",
            source_code=source_code,
            harness_type="stdio",
            stdio_tests=((sample_input, gold_output),),
        )

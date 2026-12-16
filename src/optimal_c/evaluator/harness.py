"""Compilation, section size extraction, and stdio/exebench test harnesses."""

from __future__ import annotations

import contextlib
import hashlib
import json
import math
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
from pathlib import Path
from typing import Any

from .elf import ELF_MAGIC, parse_elf64_sections, parse_macho_sections_darwin
from .guardrails import check_unsafe_includes
from .types import CompilerConfig, FailureReason, ProgramSpec, SectionSizes

_PYTMPFILE_INCLUDE_RE = re.compile(r'#include\s+"[^"]*pytmpfile[^"]*\.c"')
_TMP_C_INCLUDE_RE = re.compile(r'#include\s+"/tmp/[^"]+\.c"')
_STATIC_INLINE_KW_RE = re.compile(r"\b(?:static|inline|__inline|__inline__)\b\s*")
_INCLUDE_LINE_RE = re.compile(r"^\s*(?:#|%:)\s*include\b")
_PURE_TAG_DEF_RE = re.compile(r"^(?:struct|union|enum)\b[^;]*\}\s*;$", re.DOTALL)
_STORAGE_PREFIX_RE = re.compile(r"^(?:typedef|extern|static)\b")
_CPP_ONLY_KEYWORDS = frozenset(
    {
        "alignas",
        "alignof",
        "and",
        "and_eq",
        "bitand",
        "bitor",
        "catch",
        "class",
        "compl",
        "concept",
        "const_cast",
        "consteval",
        "constexpr",
        "constinit",
        "decltype",
        "delete",
        "dynamic_cast",
        "explicit",
        "export",
        "friend",
        "mutable",
        "namespace",
        "new",
        "noexcept",
        "not",
        "not_eq",
        "nullptr",
        "operator",
        "or",
        "or_eq",
        "private",
        "protected",
        "public",
        "reinterpret_cast",
        "requires",
        "static_assert",
        "static_cast",
        "template",
        "this",
        "thread_local",
        "throw",
        "try",
        "typeid",
        "typename",
        "using",
        "virtual",
        "xor",
        "xor_eq",
    }
)
_CPP_KW_RE = re.compile(r"\b(" + "|".join(sorted(_CPP_ONLY_KEYWORDS)) + r")\b")
_SANDBOX_ENV = {"PATH": "/usr/bin:/bin", "LC_ALL": "C", "LANG": "C"}
_COMPILER_ENV_ALLOWLIST = (
    "PATH",
    "HOME",
    "TMPDIR",
    "LANG",
    "LC_ALL",
    "SDKROOT",
    "CPATH",
    "LIBRARY_PATH",
)
_SECRET_SUFFIXES = ("_KEY", "_TOKEN", "_SECRET", "_PASSWORD")


def _compiler_env() -> dict[str, str]:
    env: dict[str, str] = {}
    for key in _COMPILER_ENV_ALLOWLIST:
        if any(key.endswith(suf) for suf in _SECRET_SUFFIXES):
            continue
        val = os.environ.get(key)
        if val is not None:
            env[key] = val
    env.setdefault("PATH", "/usr/bin:/bin")
    return env


def resolve_compiler_binary(preferred: str, fallback: str) -> str:
    """Use preferred compiler (e.g. clang-18); only fall back on macOS local dev."""
    if shutil.which(preferred):
        return preferred
    if sys.platform == "darwin" and shutil.which(fallback):
        return fallback
    return preferred


def _compose_c_unit(source_code: str, deps_code: str) -> str:
    if deps_code.strip():
        return f"{deps_code}\n{source_code}\n"
    return source_code


def _mask_c_comments_and_literals(source: str) -> str:
    """Strictly 1:1 length-preserving masker: replaces comment/literal chars with spaces (keeps \\n)."""
    out = list(source)
    i = 0
    n = len(source)
    while i < n:
        ch = source[i]
        if ch == "/" and i + 1 < n and source[i + 1] == "/":
            out[i] = " "
            out[i + 1] = " "
            i += 2
            while i < n and source[i] != "\n":
                out[i] = " "
                i += 1
        elif ch == "/" and i + 1 < n and source[i + 1] == "*":
            out[i] = " "
            out[i + 1] = " "
            i += 2
            while i < n:
                if source[i] == "*" and i + 1 < n and source[i + 1] == "/":
                    out[i] = " "
                    out[i + 1] = " "
                    i += 2
                    break
                if source[i] != "\n":
                    out[i] = " "
                i += 1
        elif ch in ('"', "'"):
            quote = ch
            out[i] = " "
            i += 1
            while i < n:
                cur = source[i]
                if cur == "\\" and i + 1 < n:
                    out[i] = " "
                    if source[i + 1] != "\n":
                        out[i + 1] = " "
                    i += 2
                    continue
                if cur != "\n":
                    out[i] = " "
                i += 1
                if cur == quote:
                    break
        else:
            i += 1
    return "".join(out)


def _advance_preprocessor_line(source: str, start: int) -> int:
    n = len(source)
    i = start
    while i < n:
        nl = source.find("\n", i)
        if nl == -1:
            return n
        prev = nl - 1
        if prev >= start and source[prev] == "\r":
            prev -= 1
        if prev >= start and source[prev] == "\\":
            i = nl + 1
            continue
        return nl + 1
    return n


def _has_top_level_char(text: str, target: str) -> bool:
    b_depth = 0
    p_depth = 0
    for ch in text:
        if ch == "{":
            b_depth += 1
        elif ch == "}":
            b_depth = max(0, b_depth - 1)
        elif ch == "(":
            p_depth += 1
        elif ch == ")":
            p_depth = max(0, p_depth - 1)
        elif ch == target and b_depth == 0 and p_depth == 0:
            return True
    return False


def _find_param_open_paren(clean_header: str) -> int:
    """Return index of `(` matching the final `)` in a function signature header, or -1."""
    end_paren = clean_header.rfind(")")
    if end_paren == -1:
        return -1
    depth = 0
    for idx in range(end_paren, -1, -1):
        ch = clean_header[idx]
        if ch == ")":
            depth += 1
        elif ch == "(":
            depth -= 1
            if depth == 0:
                return idx
    return -1


def _is_function_prototype(clean_stmt: str) -> bool:
    if _has_top_level_char(clean_stmt, "="):
        return False
    b_depth = 0
    first_paren = -1
    for idx, ch in enumerate(clean_stmt):
        if ch == "{":
            b_depth += 1
        elif ch == "}":
            b_depth = max(0, b_depth - 1)
        elif ch == "(" and b_depth == 0:
            first_paren = idx
            break
    if first_paren == -1:
        return False
    if re.match(r"^\(\s*\*", clean_stmt[first_paren:]):
        return False
    return clean_stmt.rstrip().endswith(");")


def _strip_specifier_span(source: str, masked: str, start: int, end: int) -> tuple[str, bool]:
    """Strip static/inline keywords in source[start:end] only where masked is non-space."""
    seg = source[start:end]
    m_seg = masked[start:end]
    changed = False

    def _repl(match: re.Match[str]) -> str:
        nonlocal changed
        if m_seg[match.start() : match.end()].strip():
            changed = True
            return ""
        return match.group(0)

    new_seg = _STATIC_INLINE_KW_RE.sub(_repl, seg)
    return new_seg, changed


def strip_top_level_static_inline(source_code: str) -> tuple[str, bool]:
    """Strip leading static/inline from top-level C function decls/defs (preserving params)."""
    masked = _mask_c_comments_and_literals(source_code)
    n = len(source_code)
    spec_spans: list[tuple[int, int]] = []
    depth = 0
    stmt_start = 0
    i = 0

    while i < n:
        ch = masked[i]
        if depth == 0 and (ch == "#" or masked[i : i + 2] == "%:") and not masked[stmt_start:i].strip():
            i = _advance_preprocessor_line(source_code, i)
            stmt_start = i
            continue
        if ch == "{":
            if depth == 0:
                clean_hdr = masked[stmt_start:i]
                if clean_hdr.rstrip().endswith(")") and not _has_top_level_char(clean_hdr, "="):
                    rel_paren = _find_param_open_paren(clean_hdr)
                    if rel_paren != -1:
                        spec_spans.append((stmt_start, stmt_start + rel_paren))
            depth += 1
        elif ch == "}":
            depth = max(0, depth - 1)
            if depth == 0:
                stmt_start = i + 1
        elif ch == ";" and depth == 0:
            clean_stmt = masked[stmt_start : i + 1]
            if _is_function_prototype(clean_stmt):
                rel_paren = _find_param_open_paren(clean_stmt)
                if rel_paren != -1:
                    spec_spans.append((stmt_start, stmt_start + rel_paren))
            stmt_start = i + 1
        i += 1

    if not spec_spans:
        return source_code, False

    parts: list[str] = []
    cursor = 0
    changed = False
    for start, end in spec_spans:
        parts.append(source_code[cursor:start])
        new_seg, seg_changed = _strip_specifier_span(source_code, masked, start, end)
        changed = changed or seg_changed
        parts.append(new_seg)
        cursor = end
    parts.append(source_code[cursor:])
    return "".join(parts), changed


def _run_subprocess(
    cmd: list[str],
    timeout: float,
    stdin_text: str | None = None,
    cwd: Path | None = None,
    *,
    sandbox: bool = False,
    asan: bool = False,
) -> tuple[subprocess.CompletedProcess[str] | None, bool]:
    if not sandbox:
        try:
            proc = subprocess.run(
                cmd,
                check=False,
                input=stdin_text,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout,
                cwd=str(cwd) if cwd is not None else None,
                env=_compiler_env(),
            )
            return proc, False
        except subprocess.TimeoutExpired:
            return None, True
        except FileNotFoundError as exc:
            return (
                subprocess.CompletedProcess(
                    args=cmd, returncode=127, stdout="", stderr=str(exc)
                ),
                False,
            )

    try:
        popen = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE if stdin_text is not None else subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            cwd=str(cwd) if cwd is not None else None,
            env={**_SANDBOX_ENV, **({"ASAN_OPTIONS": "detect_leaks=0:halt_on_error=1:symbolize=0"} if asan else {})},
            start_new_session=True,
        )
    except FileNotFoundError as exc:
        return (
            subprocess.CompletedProcess(
                args=cmd, returncode=127, stdout="", stderr=str(exc)
            ),
            False,
        )

    try:
        stdout, stderr = popen.communicate(input=stdin_text, timeout=timeout)
        return (
            subprocess.CompletedProcess(
                args=cmd, returncode=popen.returncode, stdout=stdout, stderr=stderr
            ),
            False,
        )
    except subprocess.TimeoutExpired:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(popen.pid, signal.SIGKILL)
        popen.wait()
        return None, True


def compile_object_sizes(
    source_code: str,
    deps_code: str,
    opt_flag: str,
    config: CompilerConfig,
    *,
    fcommon: bool = False,
) -> tuple[SectionSizes | None, str]:
    """Compile C source to an object file at opt_flag and return SectionSizes or an error message."""
    unsafe_deps = check_unsafe_includes(deps_code)
    if unsafe_deps is not None:
        return None, unsafe_deps

    cc = resolve_compiler_binary(config.binary, "clang")
    unit_src = _compose_c_unit(source_code, deps_code)

    with tempfile.TemporaryDirectory(prefix="optimal_c_obj_") as tmpdir_str:
        tmpdir = Path(tmpdir_str)
        src_path = tmpdir / "unit.c"
        obj_path = tmpdir / "unit.o"
        src_path.write_text(unit_src, encoding="utf-8")

        extra_flags = ["-fno-caret-diagnostics"]
        if fcommon:
            extra_flags.append("-fcommon")

        std_flag = f"-std={config.standard}" if config.standard else "-std=gnu11"
        base_cmd = [cc]
        if config.target:
            base_cmd.append(f"--target={config.target}")
        base_cmd.extend(
            [
                "-x",
                "c",
                std_flag,
                "-w",
                *config.common_flags,
                *extra_flags,
                opt_flag,
                "-c",
                str(src_path),
                "-o",
                str(obj_path),
            ]
        )

        proc, timed_out = _run_subprocess(base_cmd, timeout=config.compile_timeout_seconds)
        if timed_out:
            return None, f"Object compilation timed out after {config.compile_timeout_seconds}s"
        assert proc is not None

        if proc.returncode != 0 and sys.platform == "darwin" and config.target:
            darwin_common = [f for f in config.common_flags if not f.startswith("-march=")]
            fallback_cmd = [
                cc,
                "-x",
                "c",
                std_flag,
                "-w",
                *darwin_common,
                *extra_flags,
                opt_flag,
                "-c",
                str(src_path),
                "-o",
                str(obj_path),
            ]
            proc_fb, timed_out_fb = _run_subprocess(
                fallback_cmd, timeout=config.compile_timeout_seconds
            )
            if timed_out_fb:
                return None, f"Object compilation timed out after {config.compile_timeout_seconds}s"
            assert proc_fb is not None
            proc = proc_fb

        if proc.returncode != 0 or not obj_path.exists():
            err = (proc.stderr or proc.stdout or "").strip()
            return None, err[:1000] if err else f"Compiler exited with code {proc.returncode}"

        obj_bytes = obj_path.read_bytes()
        try:
            if obj_bytes[:4] == ELF_MAGIC:
                return parse_elf64_sections(obj_bytes), ""
            if sys.platform == "darwin":
                return parse_macho_sections_darwin(obj_path), ""
            return None, "Compiled object is not a valid ELF64 file"
        except (ValueError, OSError, subprocess.SubprocessError) as exc:
            return None, f"Failed to parse object sections: {exc}"


def _normalize_stdio_output(text: str) -> str:
    lines = [line.rstrip() for line in text.replace("\r\n", "\n").split("\n")]
    while lines and lines[-1] == "":
        lines.pop()
    return "\n".join(lines)


def _run_stdio_harness(
    spec: ProgramSpec,
    source_code: str,
    config: CompilerConfig,
) -> tuple[FailureReason | None, str]:
    if not spec.stdio_tests:
        return FailureReason.EMPTY_OR_INVALID_SOURCE, "No stdio_tests provided"

    unsafe_deps = check_unsafe_includes(spec.deps_code)
    if unsafe_deps is not None:
        return FailureReason.BANNED_CONSTRUCT, unsafe_deps

    cc = resolve_compiler_binary(config.binary, "clang")
    unit_src = _compose_c_unit(source_code, spec.deps_code)

    with tempfile.TemporaryDirectory(prefix="optimal_c_stdio_") as tmpdir_str:
        tmpdir = Path(tmpdir_str)
        src_path = tmpdir / "program.c"
        src_path.write_text(unit_src, encoding="utf-8")

        binaries: dict[str, Path] = {}
        for label, opt_flag, err_reason in (
            ("o0", config.unoptimized_flag, FailureReason.COMPILE_ERROR_O0),
            ("oz", config.size_optimized_flag, FailureReason.COMPILE_ERROR_OZ),
        ):
            bin_path = tmpdir / f"program_{label}"
            cmd = [
                cc,
                "-x",
                "c",
                "-std=gnu11",
                "-w",
                "-fno-caret-diagnostics",
                opt_flag,
                str(src_path),
                "-o",
                str(bin_path),
                "-lm",
            ]
            proc, timed_out = _run_subprocess(cmd, timeout=config.compile_timeout_seconds)
            if timed_out:
                return err_reason, f"Link/compile timed out at {opt_flag}"
            assert proc is not None
            if proc.returncode != 0 or not bin_path.exists():
                err = (proc.stderr or proc.stdout or "").strip()
                return err_reason, err[:1000] if err else f"Link/compile failed at {opt_flag}"
            binaries[label] = bin_path

        for idx, (stdin_data, expected_stdout) in enumerate(spec.stdio_tests):
            outputs: dict[str, str] = {}
            for label in ("o0", "oz"):
                proc, timed_out = _run_subprocess(
                    [str(binaries[label])],
                    timeout=config.run_timeout_seconds,
                    stdin_text=stdin_data,
                    cwd=tmpdir,
                    sandbox=True,
                )
                if timed_out:
                    return FailureReason.TEST_TIMEOUT, f"Test {idx} timed out at -{label}"
                assert proc is not None
                if proc.returncode != 0:
                    err = (proc.stderr or "").strip()
                    return (
                        FailureReason.TEST_RUNTIME_ERROR,
                        f"Test {idx} exited with code {proc.returncode} at {label}: {err[:300]}",
                    )
                outputs[label] = proc.stdout

            norm_o0 = _normalize_stdio_output(outputs["o0"])
            norm_oz = _normalize_stdio_output(outputs["oz"])
            norm_exp = _normalize_stdio_output(expected_stdout)

            if norm_o0 != norm_oz:
                return (
                    FailureReason.TEST_OUTPUT_MISMATCH,
                    f"Test {idx} output diverged between -O0 ({norm_o0!r}) and -Oz ({norm_oz!r})",
                )
            if norm_o0 != norm_exp:
                return (
                    FailureReason.TEST_OUTPUT_MISMATCH,
                    f"Test {idx} output mismatch: expected {norm_exp!r}, got {norm_o0!r}",
                )

    return None, ""


def _parse_maybe_json(val: Any) -> Any:
    if isinstance(val, str):
        try:
            return json.loads(val)
        except json.JSONDecodeError:
            return val
    return val


def _normalize_exebench_mapping(raw: Any) -> dict[str, Any]:
    """Support {"var": v}, [{"var": k, "value": json_str}], and {"var": [...], "value": [...]}."""
    if isinstance(raw, list):
        out: dict[str, Any] = {}
        for item in raw:
            if isinstance(item, dict) and "var" in item and "value" in item:
                out[str(item["var"])] = _parse_maybe_json(item["value"])
        return out
    if isinstance(raw, dict):
        if (
            set(raw.keys()) == {"var", "value"}
            and isinstance(raw["var"], list)
            and isinstance(raw["value"], list)
        ):
            return {
                str(k): _parse_maybe_json(v)
                for k, v in zip(raw["var"], raw["value"], strict=False)
            }
        return dict(raw)
    return {}


def _json_values_equal(
    actual: Any, expected: Any, rel_tol: float = 1e-3, abs_tol: float = 1e-6
) -> bool:
    if isinstance(actual, bool) or isinstance(expected, bool):
        return actual is expected
    if isinstance(actual, (int, float)) and isinstance(expected, (int, float)):
        if math.isnan(actual) and math.isnan(expected):
            return True
        if math.isinf(actual) or math.isinf(expected):
            return actual == expected
        if isinstance(actual, int) and isinstance(expected, int):
            return actual == expected
        return math.isclose(float(actual), float(expected), rel_tol=rel_tol, abs_tol=abs_tol)
    if isinstance(actual, list) and isinstance(expected, list):
        if len(actual) != len(expected):
            return False
        return all(
            _json_values_equal(a, b, rel_tol=rel_tol, abs_tol=abs_tol)
            for a, b in zip(actual, expected, strict=True)
        )
    if isinstance(actual, dict) and isinstance(expected, dict):
        if set(actual.keys()) != set(expected.keys()):
            return False
        return all(
            _json_values_equal(actual[k], expected[k], rel_tol=rel_tol, abs_tol=abs_tol)
            for k in expected
        )
    return actual == expected


def _rewrite_exebench_wrapper(wrapper_code: str) -> str:
    rewritten = _PYTMPFILE_INCLUDE_RE.sub('#include "unit_decls.h"', wrapper_code)
    return _TMP_C_INCLUDE_RE.sub('#include "unit_decls.h"', rewritten)


def _strip_declarator_initializers(raw_stmt: str, clean_stmt: str) -> str:
    """Strip `= <init>` per comma-separated declarator at brace_depth==0, paren_depth==0."""
    out: list[str] = []
    b_depth = 0
    p_depth = 0
    skipping_init = False
    for r_ch, c_ch in zip(raw_stmt, clean_stmt, strict=True):
        if c_ch == "{":
            b_depth += 1
        elif c_ch == "}":
            b_depth = max(0, b_depth - 1)
        elif c_ch == "(":
            p_depth += 1
        elif c_ch == ")":
            p_depth = max(0, p_depth - 1)

        if b_depth == 0 and p_depth == 0:
            if not skipping_init and c_ch == "=":
                skipping_init = True
                while out and out[-1] in (" ", "\t"):
                    out.pop()
                continue
            if skipping_init and c_ch in (",", ";"):
                skipping_init = False
                out.append(r_ch)
                continue

        if not skipping_init:
            out.append(r_ch)
    return "".join(out)


def _transform_top_level_stmt(raw_stmt: str, clean_stmt: str) -> str:
    stripped_clean = clean_stmt.strip()
    if not stripped_clean:
        return raw_stmt
    if (
        _STORAGE_PREFIX_RE.match(stripped_clean)
        or _PURE_TAG_DEF_RE.match(stripped_clean)
        or _is_function_prototype(stripped_clean)
    ):
        return raw_stmt
    return f"extern {_strip_declarator_initializers(raw_stmt, clean_stmt).lstrip()}"


def _externify_deps_globals(deps_code: str) -> str:
    """Convert top-level global variable definitions in deps_code to extern declarations."""
    if not deps_code.strip():
        return ""
    masked = _mask_c_comments_and_literals(deps_code)
    out: list[str] = []
    n = len(deps_code)
    b_depth = 0
    p_depth = 0
    stmt_start = 0
    in_func_def = False
    i = 0

    while i < n:
        ch = masked[i]
        if (
            b_depth == 0
            and p_depth == 0
            and (ch == "#" or masked[i : i + 2] == "%:")
            and not masked[stmt_start:i].strip()
        ):
            line_end = _advance_preprocessor_line(deps_code, i)
            out.append(deps_code[stmt_start:line_end])
            stmt_start = line_end
            i = line_end
            continue

        if ch == "(":
            p_depth += 1
        elif ch == ")":
            p_depth = max(0, p_depth - 1)
        elif ch == "{":
            if b_depth == 0:
                clean_hdr = masked[stmt_start:i]
                in_func_def = clean_hdr.rstrip().endswith(")") and not _has_top_level_char(
                    clean_hdr, "="
                )
            b_depth += 1
        elif ch == "}":
            b_depth = max(0, b_depth - 1)
            if b_depth == 0 and in_func_def:
                out.append(deps_code[stmt_start : i + 1])
                stmt_start = i + 1
                in_func_def = False
        elif ch == ";" and b_depth == 0 and p_depth == 0:
            raw_stmt = deps_code[stmt_start : i + 1]
            clean_stmt = masked[stmt_start : i + 1]
            out.append(_transform_top_level_stmt(raw_stmt, clean_stmt))
            stmt_start = i + 1
        i += 1

    if stmt_start < n:
        out.append(deps_code[stmt_start:])
    return "".join(out)


def _wrap_c_decls_for_cpp(c_decls_text: str) -> str:
    """Wrap C declarations in extern \"C\", temporarily closing/reopening around #include lines."""
    masked = _mask_c_comments_and_literals(c_decls_text)
    raw_lines = c_decls_text.splitlines()
    masked_lines = masked.splitlines()
    out: list[str] = ['#ifdef __cplusplus\nextern "C" {\n#endif']
    for raw_line, m_line in zip(raw_lines, masked_lines, strict=True):
        if _INCLUDE_LINE_RE.match(m_line):
            out.append("#ifdef __cplusplus\n}\n#endif")
            out.append(raw_line)
            out.append('#ifdef __cplusplus\nextern "C" {\n#endif')
        else:
            out.append(raw_line)
    out.append("#ifdef __cplusplus\n}\n#endif\n")
    return "\n".join(out)


def _extract_c_function_declarations(source_code: str) -> str:
    """Extract top-level C function prototypes (header before `{`) as `;`-terminated decls."""
    masked = _mask_c_comments_and_literals(source_code)
    decls: list[str] = []
    depth = 0
    stmt_start = 0
    i = 0
    n = len(masked)

    while i < n:
        ch = masked[i]
        if depth == 0 and (ch == "#" or masked[i : i + 2] == "%:") and not masked[stmt_start:i].strip():
            i = _advance_preprocessor_line(source_code, i)
            stmt_start = i
            continue
        if ch == "{":
            if depth == 0:
                header = masked[stmt_start:i].strip()
                if header.endswith(")") and not _has_top_level_char(header, "="):
                    header = _STATIC_INLINE_KW_RE.sub("", header)
                    paren_idx = _find_param_open_paren(header)
                    if paren_idx != -1:
                        prefix = header[: paren_idx + 1]
                        params = _CPP_KW_RE.sub(r"_c_\1", header[paren_idx + 1 :])
                        header = prefix + params
                    decls.append(f"{header};")
            depth += 1
        elif ch == "}":
            depth = max(0, depth - 1)
            if depth == 0:
                stmt_start = i + 1
        elif ch == ";" and depth == 0:
            stmt_start = i + 1
        i += 1

    return "\n".join(decls)


_EXEBENCH_CACHE_LOCK = threading.Lock()
_EXEBENCH_CACHE_DIR: Path | None = None
_EXEBENCH_SYNTH_CACHE: dict[tuple[str, str], Path] = {}
_EXEBENCH_PCH_CACHE: dict[str, Path | None] = {}
_EXEBENCH_PCH_HEADER = """\
#include <cmath>
#include <cstring>
#include <ctime>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <nlohmann/json.hpp>
#include <vector>
"""


def _get_exebench_cache_dir() -> Path:
    global _EXEBENCH_CACHE_DIR
    if _EXEBENCH_CACHE_DIR is None or not _EXEBENCH_CACHE_DIR.is_dir():
        _EXEBENCH_CACHE_DIR = Path(tempfile.mkdtemp(prefix="optimal_c_eb_cache_"))
    return _EXEBENCH_CACHE_DIR


def _get_exebench_pch(cxx: str, timeout: float) -> Path | None:
    """Build and cache a precompiled header for <nlohmann/json.hpp> once per process."""
    with _EXEBENCH_CACHE_LOCK:
        if cxx in _EXEBENCH_PCH_CACHE:
            cached = _EXEBENCH_PCH_CACHE[cxx]
            if cached is None or cached.is_file():
                return cached
        cache_dir = _get_exebench_cache_dir()
        safe_tag = re.sub(r"[^A-Za-z0-9_.-]", "_", cxx)
        hdr_path = cache_dir / f"exebench_std_{safe_tag}.hpp"
        pch_path = cache_dir / f"exebench_std_{safe_tag}.hpp.pch"
        hdr_path.write_text(_EXEBENCH_PCH_HEADER, encoding="utf-8")
        cmd = [
            cxx,
            "-x",
            "c++-header",
            "-std=c++17",
            "-w",
            "-fno-caret-diagnostics",
            "-Drestrict=__restrict__",
            "-O0",
            str(hdr_path),
            "-o",
            str(pch_path),
        ]
        proc, timed_out = _run_subprocess(cmd, timeout=max(timeout, 30.0))
        if timed_out or proc is None or proc.returncode != 0 or not pch_path.is_file():
            _EXEBENCH_PCH_CACHE[cxx] = None
            return None
        _EXEBENCH_PCH_CACHE[cxx] = pch_path
        return pch_path


def _compile_synthesizer_obj(
    tmpdir: Path, config: CompilerConfig, cc: str
) -> tuple[list[str], list[str], FailureReason | None, str]:
    include_flags: list[str] = [f"-I{tmpdir}"]
    synth_objs: list[str] = []
    clib_dir = config.exebench_clib_dir
    if clib_dir is None or not clib_dir.is_dir():
        return include_flags, synth_objs, None, ""

    include_flags.append(f"-I{clib_dir}")
    synth_c = clib_dir / "synthesizer.c"
    if not synth_c.is_file():
        return include_flags, synth_objs, None, ""

    cache_key = (cc, str(clib_dir.resolve()))
    with _EXEBENCH_CACHE_LOCK:
        cached_o = _EXEBENCH_SYNTH_CACHE.get(cache_key)
        if cached_o is not None and cached_o.is_file():
            synth_objs.append(str(cached_o))
            return include_flags, synth_objs, None, ""

        cache_dir = _get_exebench_cache_dir()
        safe_tag = hashlib.sha256(f"{cc}:{clib_dir}".encode()).hexdigest()[:12]
        synth_o = cache_dir / f"synthesizer_{safe_tag}.o"
        synth_cmd = [
            cc,
            "-x",
            "c",
            "-std=gnu11",
            "-w",
            "-fno-caret-diagnostics",
            "-O2",
            f"-I{clib_dir}",
            "-c",
            str(synth_c),
            "-o",
            str(synth_o),
        ]
        proc_s, timed_out_s = _run_subprocess(synth_cmd, timeout=config.compile_timeout_seconds)
        if timed_out_s or proc_s is None or proc_s.returncode != 0 or not synth_o.is_file():
            err = (proc_s.stderr if proc_s else "timeout") or ""
            return (
                include_flags,
                [],
                FailureReason.COMPILE_ERROR_O0,
                f"synthesizer.c compile failed: {err[:400]}",
            )
        _EXEBENCH_SYNTH_CACHE[cache_key] = synth_o
        synth_objs.append(str(synth_o))
        return include_flags, synth_objs, None, ""


def _build_exebench_base_objects(
    tmpdir: Path,
    spec: ProgramSpec,
    source_code: str,
    config: CompilerConfig,
    cc: str,
    cxx: str,
) -> tuple[dict[str, Path] | None, Path | None, list[str], list[str], FailureReason | None, str]:
    """Compile synthesizer.o, wrapper.o, unit_o0.o, and unit_oz.o (C compiled as pure C)."""
    rewritten_wrapper = _rewrite_exebench_wrapper(spec.exe_wrapper_code)
    unsafe_wrap = check_unsafe_includes(rewritten_wrapper)
    if unsafe_wrap is not None:
        return None, None, [], [], FailureReason.BANNED_CONSTRUCT, unsafe_wrap

    unit_path = tmpdir / "unit_under_test.c"
    decls_path = tmpdir / "unit_decls.h"
    wrapper_path = tmpdir / "wrapper.cpp"

    unit_path.write_text(_compose_c_unit(source_code, spec.deps_code), encoding="utf-8")
    extern_deps = _externify_deps_globals(spec.deps_code)
    decls = _extract_c_function_declarations(source_code)
    decls_path.write_text(_wrap_c_decls_for_cpp(f"{extern_deps}\n{decls}\n"), encoding="utf-8")
    wrapper_path.write_text(rewritten_wrapper, encoding="utf-8")

    include_flags, synth_objs, synth_err, synth_detail = _compile_synthesizer_obj(tmpdir, config, cc)
    if synth_err is not None:
        return None, None, [], include_flags, synth_err, synth_detail

    pch_path = _get_exebench_pch(cxx, config.compile_timeout_seconds)
    pch_flags = ["-include-pch", str(pch_path)] if pch_path is not None else []

    wrapper_o = tmpdir / "wrapper.o"
    wrapper_cmd = [
        cxx,
        "-std=c++17",
        "-w",
        "-fno-caret-diagnostics",
        "-Drestrict=__restrict__",
        "-O0",
        *pch_flags,
        *include_flags,
        "-c",
        str(wrapper_path),
        "-o",
        str(wrapper_o),
    ]
    proc_w, timed_out_w = _run_subprocess(wrapper_cmd, timeout=config.compile_timeout_seconds)
    if timed_out_w or proc_w is None or proc_w.returncode != 0 or not wrapper_o.exists():
        err = (proc_w.stderr or proc_w.stdout if proc_w else "timeout") or ""
        return (
            None,
            None,
            [],
            include_flags,
            FailureReason.COMPILE_ERROR_O0,
            f"ExeBench wrapper compile failed: {err[:800]}",
        )

    unit_objs: dict[str, Path] = {}
    for label, opt_flag, err_reason in (
        ("o0", config.unoptimized_flag, FailureReason.COMPILE_ERROR_O0),
        ("oz", config.size_optimized_flag, FailureReason.COMPILE_ERROR_OZ),
    ):
        unit_o = tmpdir / f"unit_{label}.o"
        unit_cmd = [
            cc,
            *(["-fsanitize=address","-fno-omit-frame-pointer"] if config.diagnostic_asan else []),
            "-x",
            "c",
            "-std=gnu11",
            "-w",
            "-fno-caret-diagnostics",
            "-fcommon",
            opt_flag,
            *include_flags,
            "-c",
            str(unit_path),
            "-o",
            str(unit_o),
        ]
        proc_u, timed_out_u = _run_subprocess(unit_cmd, timeout=config.compile_timeout_seconds)
        if timed_out_u or proc_u is None or proc_u.returncode != 0 or not unit_o.exists():
            err = (proc_u.stderr or proc_u.stdout if proc_u else "timeout") or ""
            return (
                None,
                None,
                [],
                include_flags,
                err_reason,
                f"ExeBench C unit compile failed at {opt_flag}: {err[:800]}",
            )
        unit_objs[label] = unit_o

    return unit_objs, wrapper_o, synth_objs, include_flags, None, ""


def _link_exebench_binaries(
    tmpdir: Path,
    cache_idx: int,
    dummy_code: str,
    extern_deps: str,
    wrapper_o: Path,
    unit_objs: dict[str, Path],
    synth_objs: list[str],
    include_flags: list[str],
    config: CompilerConfig,
    cc: str,
    cxx: str,
) -> tuple[dict[str, Path] | None, FailureReason | None, str]:
    extra_dummy_objs: list[str] = []
    if dummy_code:
        unsafe_dummy = check_unsafe_includes(dummy_code)
        if unsafe_dummy is not None:
            return None, FailureReason.BANNED_CONSTRUCT, unsafe_dummy
        dummy_c = tmpdir / f"dummy_{cache_idx}.c"
        dummy_o = tmpdir / f"dummy_{cache_idx}.o"
        dummy_c.write_text(f"{extern_deps}\n{dummy_code}\n", encoding="utf-8")
        d_cmd = [
            cc,
            "-x",
            "c",
            "-std=gnu11",
            "-w",
            "-fno-caret-diagnostics",
            "-fcommon",
            "-O2",
            *include_flags,
            "-c",
            str(dummy_c),
            "-o",
            str(dummy_o),
        ]
        proc_d, timed_out_d = _run_subprocess(d_cmd, timeout=config.compile_timeout_seconds)
        if timed_out_d or proc_d is None or proc_d.returncode != 0 or not dummy_o.exists():
            err = (proc_d.stderr or proc_d.stdout if proc_d else "timeout") or ""
            return None, FailureReason.COMPILE_ERROR_O0, f"dummy_funcs compile failed: {err[:600]}"
        extra_dummy_objs.append(str(dummy_o))

    bins: dict[str, Path] = {}
    for label, err_reason in (
        ("o0", FailureReason.COMPILE_ERROR_O0),
        ("oz", FailureReason.COMPILE_ERROR_OZ),
    ):
        bin_path = tmpdir / f"wrapper_{cache_idx}_{label}"
        link_cmd = [
            cxx,
            *(["-fsanitize=address"] if config.diagnostic_asan else []),
            "-fno-caret-diagnostics",
            str(wrapper_o),
            str(unit_objs[label]),
            *synth_objs,
            *extra_dummy_objs,
            "-o",
            str(bin_path),
            "-lm",
        ]
        proc_l, timed_out_l = _run_subprocess(link_cmd, timeout=config.compile_timeout_seconds)
        if timed_out_l or proc_l is None or proc_l.returncode != 0 or not bin_path.exists():
            err = (proc_l.stderr or proc_l.stdout if proc_l else "timeout") or ""
            return None, err_reason, f"ExeBench link failed at {label}: {err[:800]}"
        bins[label] = bin_path
    return bins, None, ""


def _run_exebench_pair(
    tmpdir: Path,
    idx: int,
    pair: dict[str, Any],
    binaries: dict[str, Path],
    config: CompilerConfig,
) -> tuple[FailureReason | None, str]:
    inp_dict = _normalize_exebench_mapping(pair.get("input", {}))
    exp_dict = _normalize_exebench_mapping(pair.get("output", {}))

    inp_path = tmpdir / f"input_{idx}.json"
    inp_path.write_text(json.dumps(inp_dict), encoding="utf-8")

    parsed_outputs: dict[str, Any] = {}
    for label in ("o0", "oz"):
        out_path = tmpdir / f"output_{idx}_{label}.json"
        proc, timed_out = _run_subprocess(
            [str(binaries[label]), str(inp_path), str(out_path)],
            asan=config.diagnostic_asan,
            timeout=config.run_timeout_seconds,
            cwd=tmpdir,
            sandbox=True,
        )
        if timed_out:
            return FailureReason.TEST_TIMEOUT, f"ExeBench test {idx} timed out at {label}"
        assert proc is not None
        if proc.returncode != 0 or not out_path.exists():
            err = (proc.stderr or proc.stdout or "").strip()
            return (
                FailureReason.TEST_RUNTIME_ERROR,
                f"ExeBench test {idx} failed at {label} (rc={proc.returncode}): {err[:1800 if config.diagnostic_asan else 300]}",
            )
        try:
            parsed_outputs[label] = json.loads(
                out_path.read_text(encoding="utf-8", errors="replace")
            )
        except json.JSONDecodeError as exc:
            return (
                FailureReason.TEST_OUTPUT_MISMATCH,
                f"ExeBench test {idx} invalid JSON output at {label}: {exc}",
            )

    if not _json_values_equal(parsed_outputs["o0"], parsed_outputs["oz"]):
        return (
            FailureReason.TEST_OUTPUT_MISMATCH,
            f"ExeBench test {idx} diverged between -O0 and -Oz",
        )
    if not _json_values_equal(parsed_outputs["o0"], exp_dict):
        return (
            FailureReason.TEST_OUTPUT_MISMATCH,
            f"ExeBench test {idx} output mismatch: expected {exp_dict!r}, got {parsed_outputs['o0']!r}",
        )
    return None, ""


def _run_exebench_harness(
    spec: ProgramSpec,
    source_code: str,
    config: CompilerConfig,
) -> tuple[FailureReason | None, str]:
    if not spec.exebench_io_pairs:
        return FailureReason.EMPTY_OR_INVALID_SOURCE, "No exebench_io_pairs provided"
    if not spec.exe_wrapper_code or not spec.exe_wrapper_code.strip():
        return FailureReason.EMPTY_OR_INVALID_SOURCE, "Missing exe_wrapper_code"

    unsafe_deps = check_unsafe_includes(spec.deps_code)
    if unsafe_deps is not None:
        return FailureReason.BANNED_CONSTRUCT, unsafe_deps

    cc = resolve_compiler_binary(config.binary, "clang")
    cxx = resolve_compiler_binary(config.cxx_binary, "clang++")
    extern_deps = _externify_deps_globals(spec.deps_code)

    with tempfile.TemporaryDirectory(prefix="optimal_c_exebench_") as tmpdir_str:
        tmpdir = Path(tmpdir_str)
        unit_objs, wrapper_o, synth_objs, include_flags, build_err, build_detail = (
            _build_exebench_base_objects(tmpdir, spec, source_code, config, cc, cxx)
        )
        if build_err is not None or unit_objs is None or wrapper_o is None:
            return build_err or FailureReason.COMPILE_ERROR_O0, build_detail

        linked_cache: dict[str, dict[str, Path]] = {}
        for idx, pair in enumerate(spec.exebench_io_pairs):
            dummy_code = str(pair.get("dummy_funcs") or "").strip()
            if dummy_code not in linked_cache:
                bins, link_err, link_detail = _link_exebench_binaries(
                    tmpdir,
                    len(linked_cache),
                    dummy_code,
                    extern_deps,
                    wrapper_o,
                    unit_objs,
                    synth_objs,
                    include_flags,
                    config,
                    cc,
                    cxx,
                )
                if link_err is not None or bins is None:
                    return link_err or FailureReason.COMPILE_ERROR_O0, link_detail
                linked_cache[dummy_code] = bins

            pair_err, pair_detail = _run_exebench_pair(
                tmpdir, idx, pair, linked_cache[dummy_code], config
            )
            if pair_err is not None:
                return pair_err, pair_detail

    return None, ""


def run_behavioral_tests(
    spec: ProgramSpec,
    source_code: str,
    config: CompilerConfig,
) -> tuple[FailureReason | None, str]:
    """Run all behavioral tests for spec at both -O0 and -Oz."""
    if spec.harness_type == "stdio":
        return _run_stdio_harness(spec, source_code, config)
    if spec.harness_type == "exebench":
        return _run_exebench_harness(spec, source_code, config)
    return FailureReason.EMPTY_OR_INVALID_SOURCE, f"Unsupported harness_type: {spec.harness_type}"

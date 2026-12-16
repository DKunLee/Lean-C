"""Extraction and normalization of C source code from raw teacher LLM completions."""

from __future__ import annotations

import re

_THINK_CLOSED_RE = re.compile(r"<think\b[^>]*>.*?</think>", re.IGNORECASE | re.DOTALL)
_THINK_OPEN_RE = re.compile(r"<think\b[^>]*>", re.IGNORECASE)
_FENCE_CLOSED_RE = re.compile(
    r"```[ \t]*([a-zA-Z0-9_+-]*)[ \t]*\n(.*?)```",
    re.DOTALL,
)
_FENCE_UNCLOSED_RE = re.compile(
    r"```[ \t]*([a-zA-Z0-9_+-]*)[ \t]*\n(.*)\Z",
    re.DOTALL,
)
_LINEMARKER_RE = re.compile(r"^\s*#\s*(?:line\s+)?\d+\b.*$")

_C_FENCE_LANGS = frozenset({"", "c", "cpp", "c++", "cc", "h"})
_C_LINE_START_RE = re.compile(
    r"^\s*(?:#\s*(?:include|define|undef|if|ifdef|ifndef|elif|else|endif|error)\b"
    r"|/\*|//"
    r"|(?:typedef|struct|union|enum|static|inline|extern|const|volatile|restrict|"
    r"unsigned|signed|void|int|char|short|long|float|double|bool|_Bool|size_t|ssize_t|"
    r"uint\d+_t|int\d+_t|ptrdiff_t|intptr_t|uintptr_t)\b)"
)
_C_FUNC_SIG_RE = re.compile(
    r"^\s*[A-Za-z_][A-Za-z0-9_\s\*]*\b[A-Za-z_][A-Za-z0-9_]*\s*\([^;:?!]*\)\s*$"
)


def _strip_think_blocks(text: str) -> str:
    """Strip closed <think>...</think> blocks and recover code after unclosed <think> prefixes."""
    cleaned = _THINK_CLOSED_RE.sub("", text)
    while True:
        match = _THINK_OPEN_RE.search(cleaned)
        if match is None:
            break
        before = cleaned[: match.start()]
        after = cleaned[match.end() :]
        fence_pos = after.find("```")
        if fence_pos != -1:
            cleaned = f"{before}\n{after[fence_pos:]}"
        else:
            cleaned = before
            break
    return cleaned


def _has_c_statements(code: str) -> bool:
    return any(tok in code for tok in ("{", "}", ";"))


def _extract_from_fences(text: str) -> str | None:
    """Extract C code from markdown fences, preferring the last C block with C statements."""
    blocks: list[tuple[str, str]] = [
        (m.group(1).strip().lower(), m.group(2)) for m in _FENCE_CLOSED_RE.finditer(text)
    ]
    if not blocks:
        unclosed = _FENCE_UNCLOSED_RE.search(text)
        if unclosed is not None:
            blocks.append((unclosed.group(1).strip().lower(), unclosed.group(2)))
    if not blocks:
        return None

    c_lang_blocks = [(lang, body) for lang, body in blocks if lang in _C_FENCE_LANGS]
    candidates = c_lang_blocks if c_lang_blocks else blocks

    with_stmts = [body for _lang, body in candidates if _has_c_statements(body)]
    if with_stmts:
        return with_stmts[-1]
    return candidates[-1][1]


def _looks_like_c_line(line: str, next_non_empty: str = "") -> bool:
    stripped = line.strip()
    if not stripped:
        return False
    if _C_LINE_START_RE.match(stripped):
        return True
    if any(tok in stripped for tok in ("{", "}", ";", "*/")):
        return True
    return bool(_C_FUNC_SIG_RE.match(stripped) and next_non_empty.startswith("{"))


def _next_non_empty_line(lines: list[str], idx: int) -> str:
    for j in range(idx + 1, len(lines)):
        candidate = lines[j].strip()
        if candidate:
            return candidate
    return ""


def _strip_unfenced_prose(text: str) -> str:
    """Strip leading and trailing non-C prose lines from unfenced model output."""
    if not _has_c_statements(text):
        return ""
    lines = text.split("\n")

    start = 0
    while start < len(lines) and not _looks_like_c_line(
        lines[start],
        _next_non_empty_line(lines, start),
    ):
        start += 1

    end = len(lines) - 1
    while end >= start and not _looks_like_c_line(lines[end]):
        end -= 1

    if start > end:
        return ""
    return "\n".join(lines[start : end + 1])


def extract_and_normalize_c_code(raw_text: str) -> str:
    """Strip <think> blocks and markdown fences, returning normalized C source text."""
    if not raw_text:
        return ""

    text = raw_text.replace("\r\n", "\n").replace("\r", "\n")
    text = _strip_think_blocks(text)

    fenced = _extract_from_fences(text)
    code = fenced if fenced is not None else _strip_unfenced_prose(text)

    lines = [
        line.rstrip(" \t")
        for line in code.split("\n")
        if not _LINEMARKER_RE.match(line)
    ]

    while lines and not lines[0].strip():
        lines.pop(0)
    while lines and not lines[-1].strip():
        lines.pop()

    if not lines:
        return ""
    return "\n".join(lines) + "\n"

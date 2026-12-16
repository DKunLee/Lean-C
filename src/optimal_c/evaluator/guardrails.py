"""Comment- and literal-aware D012 banned-construct gate for C source code."""

from __future__ import annotations

import re

from .types import CompilerConfig

_LINE_SPLICE_RE = re.compile(r"\\\r?\n")
_INLINE_ASM_RE = re.compile(r"\b(?:asm|__asm|__asm__)\b")
_PRAGMA_RE = re.compile(
    r"^\s*(?:#|%:)\s*pragma\s+(?:clang|GCC|optimize|unroll)\b",
    re.MULTILINE | re.IGNORECASE,
)
_PRAGMA_OP_RE = re.compile(r"\b_Pragma\b")
_EMBED_RE = re.compile(r"^\s*(?:#|%:)\s*embed\b", re.MULTILINE)
_HAS_EMBED_RE = re.compile(r"\b__has_embed\b")
_INCLUDE_NEXT_RE = re.compile(r"^\s*(?:#|%:)\s*include_next\b", re.MULTILINE)
_COMPUTED_INCLUDE_RE = re.compile(r'^\s*(?:#|%:)\s*include\s+(?![<"])', re.MULTILINE)
_UNSAFE_INCLUDE_RE = re.compile(
    r'^\s*(?:#|%:)\s*include\s*[<"](?:/|\\|\.\.|[^>"]*[/\\]\.\.)',
    re.MULTILINE,
)
_UNSAFE_HAS_INCLUDE_RE = re.compile(
    r'\b__has_include(?:_next)?\s*\(\s*[<"](?:/|\\|\.\.|[^>"]*[/\\]\.\.)'
)
_BUILTIN_RE = re.compile(r"\b__builtin_[A-Za-z0-9_]+\b")
_ATTR_START_RE = re.compile(r"\b__attribute(?:__)?\s*\(\s*\(")
_BARE_ATTR_RE = re.compile(r"\b__attribute(?:__)?\b(?!\s*\(\s*\()")
_C23_ATTR_RE = re.compile(r"(?:\[\[([^\]]*)\]\]|<:<:(.*?):>:>)", re.DOTALL)
_DEFINE_LINE_RE = re.compile(r"^\s*(?:#|%:)\s*define\b(.*)$", re.MULTILINE)

_BANNED_CODEGEN_ATTRS = frozenset(
    {
        "optimize",
        "optnone",
        "minsize",
        "optsize",
        "target",
        "naked",
        "section",
        "always_inline",
        "noinline",
        "flatten",
        "hot",
        "cold",
    }
)
_IDENT_RE = re.compile(r"\b(?:__)?([A-Za-z_][A-Za-z0-9_]*?)(?:__)?\b")


def _skip_line_comment(source: str, i: int, out: list[str]) -> int:
    n = len(source)
    i += 2
    while i < n and source[i] != "\n":
        i += 1
    out.append(" ")
    return i


def _skip_block_comment(source: str, i: int, out: list[str]) -> int:
    n = len(source)
    i += 2
    out.append(" ")
    while i < n:
        if source[i] == "*" and i + 1 < n and source[i + 1] == "/":
            return i + 2
        if source[i] == "\n":
            out.append("\n")
        i += 1
    return i


def _skip_quoted_literal(source: str, i: int, out: list[str], *, strip_literals: bool) -> int:
    n = len(source)
    quote = source[i]
    out.append(quote)
    i += 1
    while i < n:
        cur = source[i]
        if cur == "\\" and i + 1 < n:
            if not strip_literals:
                out.append(source[i : i + 2])
            elif source[i + 1] == "\n":
                out.append("\n")
            i += 2
            continue
        if cur == quote:
            out.append(quote)
            return i + 1
        if not strip_literals:
            out.append(cur)
        elif cur == "\n":
            out.append("\n")
        i += 1
    out.append(quote)
    return i


def _scan_c_source(source_code: str, *, strip_literals: bool) -> str:
    normalized = _LINE_SPLICE_RE.sub("", source_code)
    out: list[str] = []
    i = 0
    n = len(normalized)
    while i < n:
        ch = normalized[i]
        if ch == "/" and i + 1 < n and normalized[i + 1] == "/":
            i = _skip_line_comment(normalized, i, out)
        elif ch == "/" and i + 1 < n and normalized[i + 1] == "*":
            i = _skip_block_comment(normalized, i, out)
        elif ch in ('"', "'"):
            i = _skip_quoted_literal(normalized, i, out, strip_literals=strip_literals)
        else:
            out.append(ch)
            i += 1
    return "".join(out)


def strip_c_comments_and_literals(source_code: str) -> str:
    """Normalize line splices and strip C comments + string/char literals, preserving newlines."""
    return _scan_c_source(source_code, strip_literals=True)


def check_unsafe_includes(source_code: str) -> str | None:
    """Reject #embed, #include_next, computed #include, and absolute/.. #include paths."""
    if not source_code:
        return None
    no_comments = _scan_c_source(source_code, strip_literals=False)
    for label, pattern in (
        ("unsafe_directive", _EMBED_RE),
        ("unsafe_directive", _HAS_EMBED_RE),
        ("unsafe_include", _INCLUDE_NEXT_RE),
        ("unsafe_include", _COMPUTED_INCLUDE_RE),
        ("unsafe_include", _UNSAFE_INCLUDE_RE),
        ("unsafe_include", _UNSAFE_HAS_INCLUDE_RE),
    ):
        match = pattern.search(no_comments)
        if match:
            return f"{label}: {match.group(0).strip()}"
    return None


def _find_banned_ident(text: str) -> str | None:
    for ident_match in _IDENT_RE.finditer(text):
        if ident_match.group(1) in _BANNED_CODEGEN_ATTRS:
            return ident_match.group(1)
    return None


def _find_banned_codegen_attribute(stripped: str) -> str | None:
    if _BARE_ATTR_RE.search(stripped):
        return "bare_attribute_macro"

    has_attr_syntax = False
    for match in _ATTR_START_RE.finditer(stripped):
        has_attr_syntax = True
        pos = match.end()
        depth = 2
        n = len(stripped)
        while pos < n and depth > 0:
            ch = stripped[pos]
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
            pos += 1
        body = stripped[match.end() : pos - 2 if depth == 0 else pos]
        found = _find_banned_ident(body)
        if found is not None:
            return found

    for match in _C23_ATTR_RE.finditer(stripped):
        has_attr_syntax = True
        body = match.group(1) if match.group(1) is not None else match.group(2)
        found = _find_banned_ident(body)
        if found is not None:
            return found

    if has_attr_syntax:
        for def_match in _DEFINE_LINE_RE.finditer(stripped):
            found = _find_banned_ident(def_match.group(1))
            if found is not None:
                return f"define_alias:{found}"

    return None


def check_banned_constructs(source_code: str, config: CompilerConfig) -> str | None:
    """Return a reason string if source_code contains a D012-banned construct, else None."""
    unsafe_inc = check_unsafe_includes(source_code)
    if unsafe_inc is not None:
        return unsafe_inc

    stripped = strip_c_comments_and_literals(source_code)

    any_guardrail = (
        config.reject_inline_asm
        or config.reject_compiler_pragmas
        or config.reject_codegen_attributes
        or config.reject_builtins
    )
    if any_guardrail and ("##" in stripped or "%:%:" in stripped):
        return "token_pasting: ##"

    if config.reject_inline_asm:
        m = _INLINE_ASM_RE.search(stripped)
        if m:
            return f"inline_asm: {m.group(0)}"

    if config.reject_compiler_pragmas:
        m = _PRAGMA_RE.search(stripped)
        if m:
            return f"compiler_pragma: {m.group(0).strip()}"
        if _PRAGMA_OP_RE.search(stripped):
            return "compiler_pragma: _Pragma"

    if config.reject_codegen_attributes:
        attr = _find_banned_codegen_attribute(stripped)
        if attr is not None:
            return f"codegen_attribute: {attr}"

    if config.reject_builtins:
        m = _BUILTIN_RE.search(stripped)
        if m:
            return f"builtin: {m.group(0)}"

    return None

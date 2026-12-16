"""Static C readability metrics and anti-obfuscation gate for Stage 2 pair filtering."""

from __future__ import annotations

import re

from .types import ReadabilityMetrics

_IDENT_RE = re.compile(r"\b[A-Za-z_][A-Za-z0-9_]*\b")
_FOR_HEADER_RE = re.compile(r"\bfor\s*\(")
_INCLUDE_DIRECTIVE_RE = re.compile(r"^\s*(?:#|%:)\s*include\b")

_C_KEYWORDS: frozenset[str] = frozenset(
    {
        "auto",
        "break",
        "case",
        "char",
        "const",
        "continue",
        "default",
        "do",
        "double",
        "else",
        "enum",
        "extern",
        "float",
        "for",
        "goto",
        "if",
        "inline",
        "int",
        "long",
        "register",
        "restrict",
        "return",
        "short",
        "signed",
        "sizeof",
        "static",
        "struct",
        "switch",
        "typedef",
        "union",
        "unsigned",
        "void",
        "volatile",
        "while",
        "_Alignas",
        "_Alignof",
        "_Atomic",
        "_Bool",
        "_Complex",
        "_Generic",
        "_Imaginary",
        "_Noreturn",
        "_Static_assert",
        "_Thread_local",
        "bool",
        "true",
        "false",
        "NULL",
        # Preprocessor directive keywords
        "include",
        "define",
        "undef",
        "ifdef",
        "ifndef",
        "endif",
        "elif",
        "pragma",
        "error",
        "warning",
        "line",
        "defined",
    }
)


def _mask_c_comments_and_literals(source: str) -> str:
    """1:1 length-preserving masker replacing C comments and string/char literals with spaces."""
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


def _line_stats(code: str) -> tuple[int, int, float]:
    """Return (loc, max_line_len, avg_line_len) across non-blank source lines."""
    normalized = code.replace("\r\n", "\n").replace("\r", "\n")
    non_blank = [line for line in normalized.splitlines() if line.strip()]
    loc = len(non_blank)
    if loc == 0:
        return 0, 0, 0.0
    lengths = [len(line) for line in non_blank]
    return loc, max(lengths), round(sum(lengths) / loc, 4)


def _max_brace_nesting(masked: str) -> int:
    """Compute maximum curly-brace nesting depth on comment/literal-masked C source."""
    depth = 0
    max_depth = 0
    for ch in masked:
        if ch == "{":
            depth += 1
            max_depth = max(max_depth, depth)
        elif ch == "}":
            depth = max(0, depth - 1)
    return max_depth


def _avg_identifier_length(masked: str) -> float:
    """Compute mean identifier length excluding standard C and preprocessor keywords."""
    lengths: list[int] = []
    for line in masked.splitlines():
        if _INCLUDE_DIRECTIVE_RE.match(line):
            continue
        for match in _IDENT_RE.finditer(line):
            ident = match.group(0)
            if ident not in _C_KEYWORDS:
                lengths.append(len(ident))
    if not lengths:
        return 0.0
    return round(sum(lengths) / len(lengths), 4)


def _count_non_for_semicolons(masked_line: str) -> int:
    """Count semicolons on a masked line excluding those inside `for (...)` header clauses."""
    if ";" not in masked_line:
        return 0
    chars = list(masked_line)
    n = len(chars)
    pos = 0
    while True:
        match = _FOR_HEADER_RE.search(masked_line, pos)
        if match is None:
            break
        open_idx = match.end() - 1
        depth = 0
        idx = open_idx
        while idx < n:
            ch = masked_line[idx]
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth == 0:
                    idx += 1
                    break
            elif ch == ";" and depth > 0:
                chars[idx] = " "
            idx += 1
        pos = idx
    return "".join(chars).count(";")


def assess_c_readability(
    original_code: str,
    candidate_code: str,
    *,
    max_line_length: int = 240,
    min_line_ratio_for_multiline: float = 0.15,
    enforce_gate: bool = True,
) -> ReadabilityMetrics:
    """Compute static C readability metrics and anti-obfuscation gate verdict."""
    orig_norm = original_code.replace("\r\n", "\n").replace("\r", "\n")
    cand_norm = candidate_code.replace("\r\n", "\n").replace("\r", "\n")

    orig_loc, orig_max_line_len, orig_avg_line_len = _line_stats(orig_norm)
    cand_loc, cand_max_line_len, cand_avg_line_len = _line_stats(cand_norm)

    orig_masked = _mask_c_comments_and_literals(orig_norm)
    cand_masked = _mask_c_comments_and_literals(cand_norm)

    orig_avg_ident_len = _avg_identifier_length(orig_masked)
    cand_avg_ident_len = _avg_identifier_length(cand_masked)
    orig_max_nesting = _max_brace_nesting(orig_masked)
    cand_max_nesting = _max_brace_nesting(cand_masked)

    if cand_loc == 0:
        return ReadabilityMetrics(
            orig_loc=orig_loc,
            cand_loc=cand_loc,
            orig_max_line_len=orig_max_line_len,
            cand_max_line_len=cand_max_line_len,
            orig_avg_line_len=orig_avg_line_len,
            cand_avg_line_len=cand_avg_line_len,
            orig_avg_ident_len=orig_avg_ident_len,
            cand_avg_ident_len=cand_avg_ident_len,
            orig_max_nesting=orig_max_nesting,
            cand_max_nesting=cand_max_nesting,
            passed_readability_gate=False,
            readability_reason="empty_candidate",
        )

    if not enforce_gate:
        return ReadabilityMetrics(
            orig_loc=orig_loc,
            cand_loc=cand_loc,
            orig_max_line_len=orig_max_line_len,
            cand_max_line_len=cand_max_line_len,
            orig_avg_line_len=orig_avg_line_len,
            cand_avg_line_len=cand_avg_line_len,
            orig_avg_ident_len=orig_avg_ident_len,
            cand_avg_ident_len=cand_avg_ident_len,
            orig_max_nesting=orig_max_nesting,
            cand_max_nesting=cand_max_nesting,
            passed_readability_gate=True,
            readability_reason="",
        )

    reasons: list[str] = []

    cand_masked_lines = [line for line in cand_masked.splitlines() if line.strip()]
    cand_masked_max_line_len = max((len(line.rstrip()) for line in cand_masked_lines), default=0)

    if (cand_max_line_len > max_line_length and cand_max_line_len > orig_max_line_len) or (
        cand_masked_max_line_len > max_line_length
    ):
        reasons.append(
            f"line_too_long (cand_max_line_len={cand_max_line_len}, "
            f"cand_masked_max_line_len={cand_masked_max_line_len}, "
            f"max_line_length={max_line_length})"
        )

    min_allowed_lines = max(2, int(orig_loc * min_line_ratio_for_multiline))
    if (orig_loc >= 5 and cand_loc <= 1) or (orig_loc >= 10 and cand_loc < min_allowed_lines):
        reasons.append(
            f"minified_multiline_collapse (orig_loc={orig_loc}, cand_loc={cand_loc}, "
            f"min_allowed_lines={min_allowed_lines})"
        )

    max_semis = max((_count_non_for_semicolons(line) for line in cand_masked_lines), default=0)
    if max_semis >= 4:
        reasons.append(f"statement_packing (max_semicolons_per_line={max_semis})")

    passed = not reasons
    return ReadabilityMetrics(
        orig_loc=orig_loc,
        cand_loc=cand_loc,
        orig_max_line_len=orig_max_line_len,
        cand_max_line_len=cand_max_line_len,
        orig_avg_line_len=orig_avg_line_len,
        cand_avg_line_len=cand_avg_line_len,
        orig_avg_ident_len=orig_avg_ident_len,
        cand_avg_ident_len=cand_avg_ident_len,
        orig_max_nesting=orig_max_nesting,
        cand_max_nesting=cand_max_nesting,
        passed_readability_gate=passed,
        readability_reason="; ".join(reasons),
    )

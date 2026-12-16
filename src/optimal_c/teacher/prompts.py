"""Prompt builders for Stage 2 teacher C rewrite generation."""

from __future__ import annotations

import re

from optimal_c.data import PreparedRecord

_LINEMARKER_RE = re.compile(r"^\s*#\s*(?:line\s+)?\d+\b.*$")

_SYSTEM_PROMPT_V1 = """\
You are an expert C systems programmer optimizing single-function C code for \
unoptimized (-O0) code-size efficiency without regressing size-optimized (-Oz) output.

Your task is to rewrite the given C program P into a clean, human-readable, idiomatic \
single-function C program P' such that:
1. P' preserves exact observable behavior on all valid inputs (return values, outputs, \
memory mutations, and exit status).
2. P' reduces the -O0 vs -Oz .text size gap:
   |O0(P')| - |Oz(P')| < |O0(P)| - |Oz(P)|  and  |Oz(P')| <= |Oz(P)|.
   Achieve this through clean algorithmic and structural simplifications (removing dead \
or redundant branches/temporaries, simplifying control flow, avoiding unnecessary local \
copies, folding constant work, and using concise idiomatic C expressions).

Strict constraints (violations are automatically rejected):
- Single function only: define strictly ONE C function in your output (no helper functions).
- NO inline assembly (`asm`, `__asm`, `__asm__`).
- NO `#pragma` directives.
- NO compiler attributes (`__attribute__`, `[[...]]`).
- NO compiler builtins (`__builtin_*`).
- NO code-golfing or single-line minification: keep clean multi-line formatting, standard \
indentation, and readable variable names.
- Output ONLY the complete rewritten C translation unit inside a single ```c ... ``` \
code fence. Do not output diffs, prose, or explanations."""


def _strip_linemarkers(code: str) -> str:
    """Remove preprocessor linemarkers such as `# 1 "file.c"` from C source."""
    if not code:
        return ""
    lines = [
        line.rstrip(" \t")
        for line in code.replace("\r\n", "\n").replace("\r", "\n").split("\n")
        if not _LINEMARKER_RE.match(line)
    ]
    return "\n".join(lines).strip()


def build_teacher_messages(
    record: PreparedRecord,
    prompt_version: str = "v1",
) -> list[dict[str, str]]:
    """Build [system, user] chat messages instructing C size-gap reduction without banned constructs."""
    if prompt_version != "v1":
        raise ValueError(f"Unsupported prompt_version: {prompt_version!r} (expected 'v1').")

    user_sections: list[str] = [
        (
            f"Rewrite the following C program (`{record.program_id}`, dataset: `{record.dataset}`) "
            f"to reduce its `-O0` vs `-Oz` `.text` size gap while preserving exact behavior.\n"
            f"Baseline measurements: -O0 .text = {record.o0_text_bytes} bytes, "
            f"-Oz .text = {record.oz_text_bytes} bytes, "
            f"gap = {record.gap_bytes} bytes."
        ),
    ]

    if record.harness_type == "exebench":
        cleaned_deps = _strip_linemarkers(record.deps_code)
        if cleaned_deps:
            user_sections.append(
                "Read-only external header/type context (`deps_code`, automatically prepended "
                "at compile time):\n"
                "IMPORTANT: Do NOT duplicate, redeclare, or redefine any types, macros, structs, "
                "or declarations from this context in your output. Preserve the exact target "
                "function signature, parameter types, and return type.\n"
                f"```c\n{cleaned_deps}\n```"
            )
        else:
            user_sections.append(
                "Preserve the exact function signature, parameter types, return type, "
                "and all observable side effects."
            )
    else:
        user_sections.append(
            "This is a standalone `stdio` program. Preserve exact `main` stdin/stdout "
            "behavior, exit status, and any required `#include` directives."
        )

    source_clean = record.source_code.replace("\r\n", "\n").replace("\r", "\n").strip()
    user_sections.append(
        "Original C program to rewrite:\n"
        f"```c\n{source_clean}\n```"
    )
    user_sections.append(
        "Return ONLY the complete rewritten single-function C code inside a single "
        "```c ... ``` fence with clean multi-line formatting."
    )

    return [
        {"role": "system", "content": _SYSTEM_PROMPT_V1},
        {"role": "user", "content": "\n\n".join(user_sections)},
    ]

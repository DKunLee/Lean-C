# M4 Blinded LLM-as-a-Judge Readability Audit (`m04_validated_v1`, n = 50)

> **Disclosure**: This audit was scored by an **LLM judge** (blinded to system identity, pass/fail status, and byte-gap reduction) on a working copy of `audit.jsonl`, **not** by human raters. Report explicitly as an LLM-as-a-judge readability audit in M5.

- **Sample**: 50 rank-1 outputs (`seed = 42`; 31 CodeNet, 19 ExeBench; 11 succeeded, 39 failed)
- **Scale**: 1 (Obfuscated/Broken) to 5 (Much Cleaner) relative to original `P` (`3` = Comparable/Unchanged)
- **Source JSONL**: `audit_llm_judge.jsonl` (sealed `results/runs/m04_validated_v1/audit.jsonl` untouched)

| System | Sampled | Mean (1–5) | Median | Succeeded Mean (n) | Failed Mean (n) | >=4 Cleaner | =3 Comparable | <=2 Worse | Obfuscated Flagged |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `original` | 8 | 3.00 | 3.0 | — (0) | 3.00 (8) | 0 | 8 | 0 | 0 |
| `clang-tidy` | 11 | 2.91 | 3.0 | — (0) | 2.91 (11) | 0 | 10 | 1 | 0 |
| `qwen1.5b_nft` | 2 | 3.00 | 3.0 | — (0) | 3.00 (2) | 0 | 2 | 0 | 0 |
| `qwen7b_nft` | 8 | 3.12 | 4.0 | 4.00 (1) | 3.00 (7) | 5 | 1 | 2 | 2 |
| `qwen1.5b_ft` | 7 | 3.00 | 4.0 | 3.00 (1) | 3.00 (6) | 4 | 1 | 2 | 0 |
| `comparator` | 6 | 4.00 | 4.0 | 4.33 (3) | 3.67 (3) | 5 | 1 | 0 | 0 |
| `qwen7b_ft` | 8 | 3.62 | 3.5 | 3.83 (6) | 3.00 (2) | 4 | 4 | 0 | 0 |
| `ALL` | 50 | 3.22 | 3.0 | 3.91 (11) | 3.03 (39) | 18 | 27 | 5 | 2 |

## Flagged Worse/Broken Items (`rating <= 2`)
- **Item 9** (`qwen7b_nft`, `exebench:test_real:0000133`, succeeded=`False`, reason=`test_output_mismatch`): rating=`1`, obfuscated=`True` — Replaced idiomatic temp swap with broken, obfuscated arithmetic swap attempt
- **Item 17** (`clang-tidy`, `codenet:test:p02916:s814554285`, succeeded=`False`, reason=`gap_not_reduced`): rating=`2`, obfuscated=`False` — Added unindented braces at column 0 without fixing messy spacing/indentation
- **Item 37** (`qwen7b_nft`, `exebench:test_real:0000285`, succeeded=`False`, reason=`test_output_mismatch`): rating=`1`, obfuscated=`True` — Removed meaningful enum names for raw magic indices and crammed statements with comma operators (also wrong indices)
- **Item 40** (`qwen1.5b_ft`, `exebench:test_real:0000224`, succeeded=`False`, reason=`test_runtime_error`): rating=`1`, obfuscated=`False` — Broken rewrite: removed initialization and bounds check into assignment-based loop; dropped clarifying precedence parens
- **Item 45** (`qwen1.5b_ft`, `codenet:test:p02634:s597873003`, succeeded=`False`, reason=`compile_error_o0`): rating=`1`, obfuscated=`False` — Broken rewrite: deleted arr1/arr2 declarations while still indexing them

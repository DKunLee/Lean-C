# Stage 2 Teacher Distillation Yield & Failure Taxonomy Report

## Overall Summary

| Metric | Value |
| :--- | ---: |
| Total Raw Rows | 16000 |
| Malformed / Schema Invalid | 0 |
| Filtered Out (License) | 0 |
| Missing Reference Program | 0 |
| Evaluated Candidates | 16000 |
| Unique Programs Evaluated | 5000 |
| Accepted Programs (Deduplicated) | 2019 |
| Failed Rows Logged | 10975 |
| Overall Acceptance Yield | 40.3800% |
| Calibrated Raw Target (1,500 Accepted) | 3715 |
| Calibrated Raw Target (3,000 Accepted) | 7430 |

## Per-Teacher Yield (Pre-Deduplication)

| Teacher | License | Candidates | Programs | Compile % | Test % | Success@1 | Success@k | Mean Rel Gap Red | Readability Rej | Smaller-Oz Larger-Gap | .rodata/.data Growth |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `openrouter:qwen/qwen3-coder` | `apache-2.0` | 8000 | 4000 | 99.49% | 95.61% | 1343 (33.58%) | 1571 (39.27%) | 0.1220 | 2 | 838 (10.47%) | 95 |
| `vllm:Qwen/Qwen2.5-Coder-32B-Instruct` | `apache-2.0` | 4000 | 1000 | 98.72% | 93.17% | 291 (29.10%) | 345 (34.50%) | 0.1261 | 0 | 494 (12.35%) | 14 |
| `vllm:Qwen/Qwen3-Coder-30B-A3B-Instruct` | `apache-2.0` | 4000 | 1000 | 99.20% | 94.65% | 295 (29.50%) | 305 (30.50%) | 0.0921 | 0 | 304 (7.60%) | 10 |

## Failure Taxonomy

| Failure Reason | Count | Share of Failures |
| :--- | ---: | ---: |
| `gap_not_reduced` | 6032 | 54.96% |
| `oz_size_regression` | 2467 | 22.48% |
| `smaller_oz_larger_gap` | 1636 | 14.91% |
| `test_output_mismatch` | 630 | 5.74% |
| `compile_error_o0` | 107 | 0.97% |
| `test_runtime_error` | 79 | 0.72% |
| `test_timeout` | 15 | 0.14% |
| `banned_construct` | 5 | 0.05% |
| `multi_function` | 2 | 0.02% |
| `readability_gate_failed` | 2 | 0.02% |

## Readability Summary

| Metric | Value |
| :--- | ---: |
| Readability Gate Enforced | True |
| Gate Passed Candidates | 15985 |
| Gate Failed Candidates | 15 |
| Rejected After Eval Pass | 2 |
| Accepted Mean LOC (Orig -> Cand) | 21.16 -> 17.89 |
| Accepted Mean Max Line Len (Orig -> Cand) | 45.73 -> 44.62 |
| Accepted Mean Ident Len (Orig -> Cand) | 2.99 -> 3.22 |
| Accepted Mean Max Nesting (Orig -> Cand) | 2.55 -> 2.45 |

# M3 Val-Split Evaluation (`LLM_nft` vs `LLM_ft`)

All numbers on the `val` split only (held-out `test` untouched), scored by the pinned Clang 19.1.1 x86-64 ELF evaluator. Failures count as 0 gap reduction.

| System | Split | N | Success@1 | Mean Rel Gap Red | Test Pass | Compile Pass | Smaller-Oz Larger-Gap |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `qwen1.5b_ft` | all | 500 | 25.80% | 0.0910 | 73.00% | 95.40% | 6.20% |
| `qwen1.5b_ft` | codenet | 250 | 36.00% | 0.1447 | 74.80% | 94.40% | 8.80% |
| `qwen1.5b_ft` | exebench | 250 | 15.60% | 0.0374 | 71.20% | 96.40% | 3.60% |
| `qwen1.5b_nft` | all | 500 | 3.80% | 0.0077 | 44.20% | 50.60% | 0.60% |
| `qwen1.5b_nft` | codenet | 250 | 2.00% | 0.0023 | 8.80% | 10.40% | 0.00% |
| `qwen1.5b_nft` | exebench | 250 | 5.60% | 0.0132 | 79.60% | 90.80% | 1.20% |
| `qwen7b_t4_ft` | all | 500 | 32.60% | 0.1011 | 83.60% | 98.40% | 7.80% |
| `qwen7b_t4_ft` | codenet | 250 | 39.60% | 0.1449 | 87.20% | 99.20% | 8.80% |
| `qwen7b_t4_ft` | exebench | 250 | 25.60% | 0.0573 | 80.00% | 97.60% | 6.80% |
| `qwen7b_t4_nft` | all | 500 | 25.60% | 0.0673 | 84.80% | 96.00% | 8.40% |
| `qwen7b_t4_nft` | codenet | 250 | 30.80% | 0.0899 | 88.00% | 96.80% | 12.00% |
| `qwen7b_t4_nft` | exebench | 250 | 20.40% | 0.0448 | 81.60% | 95.20% | 4.80% |

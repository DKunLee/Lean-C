# Google Colab Launcher Notebooks

All model, data, and evaluator logic lives in `src/optimal_c/` and `scripts/`. Notebooks in this directory are **thin Colab GPU launchers** that clone the public `Lean-C` repository, mount Google Drive for persistent checkpoints/data, and invoke `scripts/`.

- `colab_teacher_gen.ipynb`: Stage 2 teacher distillation launcher (`scripts/run_shard.sh`). Set `SHARD_ID` (`0`..`4`), mount Drive with the prepared shard file, and click `Runtime -> Run all` to install `Clang 19.1.1` + `vLLM` and checkpoint outputs to Drive.
- `colab_sft_train.ipynb`: Stage 3 QLoRA fine-tuning launcher (`scripts/04_train_sft.py`) supporting `1.5B` (T4) and `7B` (T4/L4/A100) with automatic checkpoint resume and validation-only evaluation.
- `colab_eval_full_m4.ipynb`: Stage 4 unattended end-to-end held-out evaluation supervisor (`scripts/08_full_m4.py`) across all seven systems with ASan preflight, commit pinning, and optional OpenRouter comparator support.
- `colab_eval.ipynb`: Stage 4 manual per-system launcher (`scripts/00_preflight.py`, `05_run_baselines.py`, `06_evaluate.py`, `07_analyze_results.py`). Leave `RUN_TEST = False` for a dry run.

Clear notebook cell outputs before committing updates.

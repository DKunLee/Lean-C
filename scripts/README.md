# Pipeline CLI Scripts

Numbered entrypoints corresponding to the project's stages. Keep reusable logic inside `src/optimal_c/` and keep these scripts thin so both local runs and Google Colab notebooks invoke the exact same code.

- **Turnkey One-Command Shard Runner (`run_shard.sh`)**:
  ```bash
  # Google Colab / Linux GPU ($0 API spend — auto-installs Clang 19.1.1 + vLLM & auto-detects VRAM):
  bash scripts/run_shard.sh <SHARD_ID: 1..4>

  # Local laptop via API (paste key in .env first; auto-bootstraps .venv & resumes safely):
  bash scripts/run_shard.sh <SHARD_ID: 1..4> [openrouter|deepseek|deepinfra|openai|anthropic|gemini]
  ```

1. `01_prepare_data.py`: Load ExeBench (`jordiae/exebench`) and CodeNet (`Samsoup/CodeNet`), filter to single-function compilable C programs with valid tests and positive `-O0` vs. `-Oz` gap, deduplicate across splits (`test > val > train`), write `data/processed/{exebench,codenet}_{train,val,test}.jsonl` + `filter_report.json` + `shard_manifest.json`, and export stratified training shards (`--num-shards 5`) to `data/teacher_pairs/shards/shard_0.jsonl` … `shard_4.jsonl`.
   - Standard run:
     ```bash
     python scripts/01_prepare_data.py \
       --config configs/data.yaml \
       --compiler-config configs/compiler.yaml \
       --num-shards 5 \
       --max-train-per-dataset 2500 \
       --max-eval-per-dataset 250 \
       --workers 4
     ```
   - Compiler determinism verification (`>= 50` programs, cross-machine comparison):
     ```bash
     python scripts/01_prepare_data.py \
       --verify-determinism 50 \
       --determinism-out data/processed/determinism_local.json
     python scripts/01_prepare_data.py \
       --verify-determinism 50 \
       --determinism-out data/processed/determinism_colab.json \
       --compare-determinism data/processed/determinism_local.json
     ```
2. `02_generate_teacher.py`: Generate raw candidate rewrites $P'_{\text{opt}}$ for one assigned shard (`--shard <0..4> --provider <...> --model <...>`) into `data/teacher_pairs/raw/shard_<k>_<teacher>.jsonl` with append-only resume and uniform provenance metadata.
3. `03_filter_pairs.py`: Merge all raw teacher shards, normalize extracted C code uniformly across providers, re-verify 100% of candidates with the pinned compiler evaluator, enforce the static C readability / anti-obfuscation gate, deduplicate `data_succeed.jsonl` to at most one winning rewrite per `program_id`, log all failed attempts to `data_failed.jsonl`, and export per-teacher yield, failure taxonomy, and stratified readability audit reports.
   - Standard run (inside pinned Clang container or local environment):
     ```bash
     python scripts/03_filter_pairs.py \
       --teacher-config configs/teacher.yaml \
       --compiler-config configs/compiler.yaml \
       --workers 4 \
       --report-json results/tables/m02_teacher_yield.json \
       --report-md results/tables/m02_teacher_yield.md \
       --readability-audit-out results/tables/m02_readability_audit.md \
       --audit-sample-size 30
     ```
   - Open-weight-only ablation (filter to permissive open-weight licenses configured in `configs/teacher.yaml`):
     ```bash
     python scripts/03_filter_pairs.py \
       --open-weight-only \
       --workers 4 \
       --succeed-out data/teacher_pairs/filtered/data_succeed_open.jsonl \
       --failed-out data/teacher_pairs/filtered/data_failed_open.jsonl \
       --report-json results/tables/m02_teacher_yield_open.json
     ```
   - Optional flags: `--shards-dir`, `--reference-jsonl` (repeatable), `--raw-dir`, `--raw-file` (repeatable), `--no-readability-gate` (logs metrics without rejecting on readability).
4. `04_train_sft.py`: Fine-tune the base coding model (`LLM_nft` -> `LLM_ft`) with PyTorch/PEFT SFT (`configs/sft_a100.yaml` for L4/A100 `bf16` or `configs/sft_t4.yaml` for T4).
   Prompts reuse the Stage 2 teacher prompt; targets are the verified `candidate_code` in one ```` ```c ```` fence; prompt tokens are masked out of the loss. A 5% group-aware holdout of training pairs gives the holdout loss curve (the `val` split has no reference rewrites). Checkpoint selection uses `val` evaluator metrics only, and any `*_test*` file or `:test` record is refused.
   ```bash
   python scripts/04_train_sft.py prepare  --config configs/sft_t4.yaml           # dataset stats, no GPU
   python scripts/04_train_sft.py train    --config configs/sft_t4.yaml           # auto-resumes from newest checkpoint
   python scripts/04_train_sft.py eval-val --config configs/sft_t4.yaml --tag qwen1.5b_nft
   python scripts/04_train_sft.py eval-val --config configs/sft_t4.yaml --tag qwen1.5b_ft \
       --adapter checkpoints/sft_1.5b/final_adapter
   python scripts/04_train_sft.py report                                          # -> results/tables/m03_val_metrics.{json,md}
   ```
   Add `--max-steps N` (train) or `--limit N` (eval-val) for quick smoke tests; `--train-file` is repeatable (e.g. per-shard `shard_*_succeed.jsonl`, deduplicated by `program_id`). On Colab use `notebooks/colab_sft_train.ipynb`.
5. `05_run_baselines.py`: Run comparator baselines (`LLM_nft`, commercial LLMs, and C linter tools).
6. `06_evaluate.py`: Evaluate `LLM_ft` and baselines on held-out test splits using the shared fixed-compiler evaluator.
7. `07_analyze_results.py`: Aggregate $\Delta(P)$ vs. $\Delta(P')$ metrics, per-teacher yields, failure taxonomies, and export tables/figures to `results/`.

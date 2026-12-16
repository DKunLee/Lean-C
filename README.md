# Lean-C: Fine-Tuning LLMs for Optimal C Code Rewrites

**Lean-C** investigates whether open-weight coding LLMs (`Qwen2.5-Coder`) can be fine-tuned via supervised learning to rewrite single-function C programs into readable, behavior-preserving C source that leaves a fixed optimizing compiler with less machine-code size left to optimize.

## Contributors

- Dongkun Lee (`dklee518@umd.edu`)
- Han Lin (`hlin1238@umd.edu`)
- Praharsh Nanduri (`pnanduri@umd.edu`)
- Rohan Prabhakar (`rprab1@umd.edu`)
- Rohith Banda (`rbanda@umd.edu`)

---

## Problem Formulation & Evaluation Criteria

For a single-function, compilable C program $P$, let $|O_0(P)|$ and $|O_z(P)|$ be the compiled `.text`-section byte sizes of its object file (`-c`) under one fixed compiler toolchain (`Clang 19.1.1`, `x86_64-pc-linux-gnu`, `-march=x86-64 -fno-ident`, `-std=gnu11`). We define the compiler optimization gap as:

$$\Delta(P) = |O_0(P)| - |O_z(P)|$$

A candidate rewrite $P'$ succeeds if and only if:
1. **Compilability & Behavioral Equivalence**: $P'$ compiles cleanly as a single function (one `STT_FUNC` symbol, excluding outlined/cold compiler thunks), contains no banned compiler-gaming constructs (inline `asm`, `#pragma clang/GCC`, codegen attributes, `__builtin_*`), and passes all original test cases identically at both `-O0` and `-Oz`.
2. **Strict Gap Reduction**: $\Delta(P') < \Delta(P)$.
3. **Non-Increased Optimized Size**: $|O_z(P')| \le |O_z(P)|$.

Static readability / anti-obfuscation checks are enforced during teacher-pair filtering and reported diagnostically at evaluation time alongside a blinded 50-item LLM-as-a-Judge readability audit. Both successful (`data_succeed.jsonl`) and failed (`data_failed.jsonl`) attempts are logged with structured failure reasons.

---

## Held-Out Results (`m04_validated_v1`)

Evaluated on the frozen, AddressSanitizer-validated held-out test set ($n = 446$: $250$ CodeNet + $196$ ExeBench; $54$ ExeBench originals excluded by original-only ASan undefined-behavior preflight) under pinned `Clang 19.1.1`:

| System | Success@1 | Success@3 | Mean Rel. Gap Red. | Compile | Test | Readability Gate |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `original` | 0.0% | 0.0% | 0.00% | 100.0% | 100.0% | 96.6% |
| `clang-tidy` | 0.0% | 0.0% | 0.00% | 100.0% | 100.0% | 96.6% |
| `qwen1.5b_nft` | 4.5% | 9.0% | 0.61% | 48.4% | 45.1% | 98.7% |
| `qwen7b_nft` | 20.9% | 28.9% | 5.49% | 94.4% | 83.6% | 98.7% |
| `qwen1.5b_ft` | 25.1% | 35.7% | 11.34% | 94.2% | 72.2% | 99.8% |
| `comparator` (`qwen/qwen3-coder-flash`) | 31.8% | 35.0% | 10.42% | 99.1% | 94.4% | 99.8% |
| **`qwen7b_ft`** | **35.9%** | **46.4%** | **13.35%** | 96.0% | 83.2% | 99.6% |

### Committed Summary Artifacts

- **Dataset filtering & sharding**: [filter_report.json](data/processed/filter_report.json), [shard_manifest.json](data/processed/shard_manifest.json)
- **Stage 2 teacher distillation (`2,019 / 5,000 = 40.38%` accepted, 100% Apache-2.0 teachers)**: [m02_teacher_yield.md](results/tables/m02_teacher_yield.md), [m02_readability_audit.md](results/tables/m02_readability_audit.md)
- **Stage 3 QLoRA SFT validation & loss curves**: [m03_val_metrics.md](results/tables/m03_val_metrics.md), [1.5B loss curve](results/figures/m03_qwen1.5b_loss_curve.png), [7B loss curve](results/figures/m03_qwen7b_t4_loss_curve.png)
- **Stage 4 held-out evaluation**: [metrics.csv](results/tables/m04_validated_v1/metrics.csv), [failures.csv](results/tables/m04_validated_v1/failures.csv), [readability.csv](results/tables/m04_validated_v1/readability.csv), [dataset.json](results/tables/m04_validated_v1/dataset.json), [Blinded LLM-Judge Readability Audit](results/tables/m04_llm_judge_readability_audit.md), [success.png](results/figures/m04_validated_v1/success.png), [failures.png](results/figures/m04_validated_v1/failures.png)

---

## Repository Layout

```text
Lean-C/
├── env/              # Pinned Clang 19.1.1 x86-64 ELF Docker, Colab setup & ExeBench clib
├── configs/          # YAML configs (compiler, data, teacher, SFT, held-out eval)
├── src/optimal_c/    # Core Python package organized by pipeline stage
│   ├── data/         # ExeBench & CodeNet loaders, single-function filters, splits, sharding
│   ├── evaluator/    # Fixed-compiler -O0/-Oz build, ELF64 parser, guardrails, test harness
│   ├── teacher/      # Teacher prompts, C extraction, multi-provider backends, readability filter
│   ├── training/     # PyTorch / PEFT QLoRA SFT training & val-only evaluation
│   ├── baselines/    # Original, clang-tidy, base/FT Qwen, OpenRouter comparator, ASan preflight
│   └── analysis/     # Metric aggregation, failure taxonomy, tables & plots
├── scripts/          # Numbered CLI entrypoints (00_preflight.py -> 08_full_m4.py)
├── notebooks/        # Thin Google Colab GPU launchers invoking scripts/
├── tests/            # Unit, compiler-harness, and fault-injection tests (pytest)
├── data/             # Directory layout & filtering manifests (large JSONLs gitignored)
└── results/          # Lightweight final summary tables & figures (raw runs gitignored)
```

---

## Installation & Verification

### 1. Reproducible Compiler Container (Recommended for Exact Size Measurements)

Local toolchains differ across OSes and ISAs (e.g., macOS `arm64` Mach-O vs. Linux `x86-64` ELF). All reported `.text` sizes are generated with pinned `Clang 19.1.1` on `linux/amd64`:

```bash
docker build --platform linux/amd64 -t lean-c-env -f env/Dockerfile .
docker run --init --rm --platform linux/amd64 -v "$PWD:/workspace" lean-c-env pytest -q tests
```

### 2. Local Python Environment (Dev / Analysis)

```bash
# Option A: Conda
conda env create -f environment.yml
conda activate optimal_c
pytest -q tests

# Option B: venv + pip
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev,data,analysis]"
pytest -q tests
```

GPU fine-tuning dependencies live under the optional `[train]` extra in `pyproject.toml` (installed automatically on GPU runtimes by `env/colab_setup.sh`). For API-backed teacher or comparator runs, copy `.env.example` to `.env` and fill in only the provider key you need (never commit `.env`).

---

## Reproducing the Pipeline

All heavy logic lives in `src/optimal_c/` and is invoked identically via `scripts/` locally, in Docker, or from the thin Colab notebooks in `notebooks/`.

1. **Stage 1 — Dataset Preparation & 5-Way Sharding** (`scripts/01_prepare_data.py`):
   ```bash
   docker run --init --rm --platform linux/amd64 -v "$PWD:/workspace" lean-c-env \
     python3 scripts/01_prepare_data.py --workers 4
   ```
   Downloads and filters `jordiae/exebench` and `Samsoup/CodeNet` into zero-overlap `train` (`5,000`), `val` (`500`), and `test` (`500`) splits under `data/processed/`, and writes 5 stratified training shards to `data/teacher_pairs/shards/`.

2. **Stage 2 — Teacher Distillation & Pair Filtering** (`scripts/02_generate_teacher.py`, `scripts/03_filter_pairs.py`, `scripts/run_shard.sh`):
   ```bash
   # Generate candidate rewrites for shard 0 via offline vLLM (or openrouter/deepinfra/openai/anthropic/gemini)
   python3 scripts/02_generate_teacher.py --shard 0 --provider vllm \
     --model Qwen/Qwen3-Coder-30B-A3B-Instruct --license apache-2.0 --num-candidates 4

   # Re-verify all candidates in pinned Clang 19.1.1 Docker, enforce readability gate, and export data_succeed.jsonl
   docker run --init --rm --platform linux/amd64 -v "$PWD:/workspace" lean-c-env \
     python3 scripts/03_filter_pairs.py \
       --report-json results/tables/m02_teacher_yield.json \
       --report-md results/tables/m02_teacher_yield.md \
       --readability-audit-out results/tables/m02_readability_audit.md \
       --workers 4
   ```

3. **Stage 3 — Supervised Fine-Tuning** (`scripts/04_train_sft.py` or [notebooks/colab_sft_train.ipynb](notebooks/colab_sft_train.ipynb)):
   ```bash
   python3 scripts/04_train_sft.py prepare  --config configs/sft_t4_7b.yaml
   python3 scripts/04_train_sft.py train    --config configs/sft_t4_7b.yaml
   python3 scripts/04_train_sft.py eval-val --config configs/sft_t4_7b.yaml --tag qwen7b_t4_ft \
     --adapter checkpoints/sft_7b_t4/final_adapter
   python3 scripts/04_train_sft.py report
   ```
   Use `configs/sft_t4.yaml` (`1.5B` on T4), `configs/sft_t4_7b.yaml` (`7B` FP16 QLoRA on T4), or `configs/sft_a100.yaml` (`7B` BF16 QLoRA on L4/A100). Held-out `*_test.jsonl` inputs are explicitly blocked during Stage 3.

4. **Stage 4 — Held-Out Evaluation & Analysis** (`scripts/00_preflight.py`, `scripts/05_run_baselines.py` – `08_full_m4.py`, or [notebooks/colab_eval_full_m4.ipynb](notebooks/colab_eval_full_m4.ipynb)):
   ```bash
   # Synthetic offline smoke test
   python3 scripts/06_evaluate.py --smoke

   # Full resumable seven-system evaluation supervisor (requires GPU + prepared test splits & adapters)
   python3 scripts/08_full_m4.py --root <DATA_AND_CKPT_ROOT> --run-id m04_validated_v1
   ```
   > **Safety note**: Executing model-generated C programs carries inherent risk. Always run evaluation inside the provided Docker container or an isolated ephemeral GPU runtime.

---

## License & Third-Party Attribution

- **Code**: Released under the [Apache License 2.0](LICENSE).
- **ExeBench runtime helpers** (`env/exebench_clib/`): MIT-licensed FACC synthesizer runtime helpers from [ExeBench](https://huggingface.co/datasets/jordiae/exebench).
- **Upstream datasets & models**: Experiments use [ExeBench](https://huggingface.co/datasets/jordiae/exebench), [CodeNet](https://huggingface.co/datasets/Samsoup/CodeNet), and Apache-2.0 open-weight `Qwen2.5-Coder` / `Qwen3-Coder` models; users are responsible for complying with their respective licenses.

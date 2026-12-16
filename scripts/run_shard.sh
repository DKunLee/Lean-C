#!/usr/bin/env bash
# Turnkey one-command Stage 2 shard runner for all 5 team members (macOS, Linux, WSL, Colab).
#
# Usage:
#   bash scripts/run_shard.sh <SHARD_ID> [PRESET] [CUSTOM_MODEL] [NUM_CANDIDATES]
#
# Examples:
#   # 1) Google Colab GPU ($0 API cost — auto-installs Clang 19 + vLLM & auto-detects VRAM):
#   bash scripts/run_shard.sh 1
#
#   # 2) Local laptop via API (paste key in .env first, no GPU required):
#   bash scripts/run_shard.sh 1 openrouter
#   bash scripts/run_shard.sh 2 deepseek
#   bash scripts/run_shard.sh 3 openai
#   bash scripts/run_shard.sh 4 anthropic
#   bash scripts/run_shard.sh 4 gemini

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"

export PATH="/opt/bin:/usr/local/nvidia/bin:/usr/local/cuda/bin:${HOME}/.local/bin:${PATH}"

usage() {
    cat <<'EOF'
Usage:
  bash scripts/run_shard.sh <SHARD_ID: 0..4> [PRESET] [CUSTOM_MODEL] [NUM_CANDIDATES]

Presets:
  auto        (default) Uses colab-vllm if an NVIDIA GPU is present, otherwise uses the first API key found in .env
  colab-vllm  $0 API cost offline vLLM on Colab/Linux GPU (runs Qwen3-30B + Qwen2.5-32B on >=40GB VRAM, or Qwen2.5-14B-AWQ on T4/L4)
  qwen3       Single vLLM teacher: Qwen/Qwen3-Coder-30B-A3B-Instruct (apache-2.0, k=4)
  qwen25      Single vLLM teacher: Qwen/Qwen2.5-Coder-32B-Instruct (apache-2.0, k=4)
  openrouter  OpenRouter API: qwen/qwen3-coder (apache-2.0, k=2)
  deepseek    OpenRouter API: deepseek/deepseek-v3.2 (mit, k=2)
  deepinfra   DeepInfra API: Qwen/Qwen2.5-Coder-32B-Instruct (apache-2.0, k=2)
  openai      OpenAI API: gpt-4.1 (proprietary, k=1)
  anthropic   Anthropic API: claude-sonnet-4-20250514 (proprietary, k=1)
  gemini      Google Gemini API: gemini-2.5-pro (proprietary, k=2)
  mock        Offline deterministic mock teacher for instant smoke testing
EOF
}

if [ "${1:-}" = "" ] || [ "${1:-}" = "-h" ] || [ "${1:-}" = "--help" ]; then
    usage
    exit 0
fi

SHARD_ID="$1"
PRESET_RAW="${2:-auto}"
CUSTOM_MODEL="${3:-}"
CUSTOM_K="${4:-}"

case "${SHARD_ID}" in
    0|1|2|3|4) ;;
    *)
        echo "ERROR: SHARD_ID must be 0, 1, 2, 3, or 4 (got '${SHARD_ID}')." >&2
        exit 1
        ;;
esac

SHARD_PATH="${SHARD_FILE_OVERRIDE:-data/teacher_pairs/shards/shard_${SHARD_ID}.jsonl}"
if [ ! -f "${SHARD_PATH}" ]; then
    echo "ERROR: Shard file not found: ${SHARD_PATH}" >&2
    exit 1
fi

PRESET="$(printf '%s' "${PRESET_RAW}" | tr '[:upper:]' '[:lower:]')"
ENV_FILE="${ENV_FILE_OVERRIDE:-.env}"
LIMIT_ARG="${RUN_SHARD_LIMIT:-0}"
DRIVE_ROOT="${LEAN_C_DRIVE_DIR:-${OPTIMAL_C_DRIVE_DIR:-/content/drive/MyDrive/lean_c_m02}}"

has_nvidia_gpu() {
    command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi -L >/dev/null 2>&1
}

ensure_python_env() {
    if command -v python3 >/dev/null 2>&1 && python3 -c "import optimal_c, yaml" >/dev/null 2>&1; then
        PYTHON_BIN="python3"
        return
    fi
    if [ -x ".venv/bin/python" ] && .venv/bin/python -c "import optimal_c, yaml" >/dev/null 2>&1; then
        PYTHON_BIN=".venv/bin/python"
        return
    fi
    echo "=== Bootstrapping lightweight local .venv for optimal-c ==="
    python3 -m venv .venv
    .venv/bin/pip install -q --upgrade pip
    .venv/bin/pip install -q -e .
    PYTHON_BIN=".venv/bin/python"
}

detect_preset_from_env() {
    "${PYTHON_BIN}" - "${ENV_FILE}" <<'PY'
import os
import sys
from pathlib import Path

env_path = Path(sys.argv[1])
if env_path.is_file():
    for raw in env_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[7:].strip()
        if "=" in line:
            k, v = line.split("=", 1)
            v = v.strip().strip("'\"")
            if k.strip() and v:
                os.environ.setdefault(k.strip(), v)

order = [
    ("OPENROUTER_API_KEY", "openrouter"),
    ("DEEPINFRA_API_KEY", "deepinfra"),
    ("OPENAI_API_KEY", "openai"),
    ("ANTHROPIC_API_KEY", "anthropic"),
    ("GEMINI_API_KEY", "gemini"),
]
for env_name, preset in order:
    if os.environ.get(env_name, "").strip():
        print(preset)
        raise SystemExit(0)
print("none")
PY
}

if [ "${PRESET}" = "auto" ]; then
    if has_nvidia_gpu; then
        PRESET="colab-vllm"
        echo "=== Auto-detected NVIDIA GPU -> using preset 'colab-vllm' (\$0 API cost) ==="
    else
        ensure_python_env
        DETECTED="$(detect_preset_from_env)"
        if [ "${DETECTED}" != "none" ]; then
            PRESET="${DETECTED}"
            echo "=== Auto-detected API key in environment/.env -> using preset '${PRESET}' ==="
        else
            echo "ERROR: No NVIDIA GPU detected and no API key found in '${ENV_FILE}'." >&2
            echo "" >&2
            echo "To run in one command, either:" >&2
            echo "  A) Run on Google Colab GPU (\$0 API cost): open notebooks/colab_teacher_gen.ipynb" >&2
            echo "  B) Or add an API key to .env and re-run:" >&2
            echo "       cp .env.example .env   # paste OPENROUTER_API_KEY / OPENAI_API_KEY / ANTHROPIC_API_KEY / GEMINI_API_KEY" >&2
            echo "       bash scripts/run_shard.sh ${SHARD_ID}" >&2
            exit 1
        fi
    fi
fi

# Restore any partial shard checkpoints from mounted Google Drive on Colab before resuming.
if [ -d "/content/drive/MyDrive" ]; then
    mkdir -p "${DRIVE_ROOT}/raw" "${DRIVE_ROOT}/filtered" "${DRIVE_ROOT}/tables" data/teacher_pairs/raw
    for existing in "${DRIVE_ROOT}/raw/shard_${SHARD_ID}_"*.jsonl; do
        if [ -f "${existing}" ] && [ ! -f "data/teacher_pairs/raw/$(basename "${existing}")" ]; then
            cp "${existing}" "data/teacher_pairs/raw/$(basename "${existing}")"
            echo "Restored existing checkpoint from Google Drive: $(basename "${existing}")"
        fi
    done
fi

sync_to_drive_if_mounted() {
    if [ -d "/content/drive/MyDrive" ]; then
        mkdir -p "${DRIVE_ROOT}/raw" "${DRIVE_ROOT}/filtered" "${DRIVE_ROOT}/tables"
        for f in "data/teacher_pairs/raw/shard_${SHARD_ID}_"*.jsonl; do
            [ -f "${f}" ] && cp "${f}" "${DRIVE_ROOT}/raw/"
        done
        for f in "data/teacher_pairs/filtered/shard_${SHARD_ID}_"*.jsonl; do
            [ -f "${f}" ] && cp "${f}" "${DRIVE_ROOT}/filtered/"
        done
        for f in "results/tables/shard_${SHARD_ID}_"* "results/tables/m02_shard${SHARD_ID}_"*; do
            [ -f "${f}" ] && cp "${f}" "${DRIVE_ROOT}/tables/"
        done
        echo "Synced shard_${SHARD_ID} outputs to Google Drive: ${DRIVE_ROOT}"
    fi
}

run_single_teacher() {
    local provider="$1"
    local model="$2"
    local license_tag="$3"
    local num_cands="$4"
    local batch_sz="$5"
    local quant="${6:-}"

    local slug
    slug="$(printf '%s' "${model}" | sed -E 's/[^a-zA-Z0-9._-]+/_/g; s/^[_.]*//; s/[_.]*$//' | tr '[:upper:]' '[:lower:]')"
    local out_jsonl="data/teacher_pairs/raw/shard_${SHARD_ID}_${slug}.jsonl"
    local stats_json="results/tables/shard_${SHARD_ID}_${slug}_stats.json"

    local cmd=(
        "${PYTHON_BIN}" -u scripts/02_generate_teacher.py
        --config configs/teacher.yaml
        --shard "${SHARD_ID}"
        --shard-path "${SHARD_PATH}"
        --provider "${provider}"
        --model "${model}"
        --license "${license_tag}"
        --num-candidates "${num_cands}"
        --batch-size "${batch_sz}"
        --max-model-len 4096
        --env-file "${ENV_FILE}"
        --output "${out_jsonl}"
        --stats-out "${stats_json}"
    )
    if [ "${LIMIT_ARG}" != "0" ]; then
        cmd+=(--limit "${LIMIT_ARG}")
    fi
    if [ "${quant}" != "" ]; then
        cmd+=(--quantization "${quant}")
    fi

    echo ""
    echo "=== Generating Shard ${SHARD_ID} | ${provider}:${model} (license=${license_tag}, k=${num_cands}) ==="
    "${cmd[@]}"
    sync_to_drive_if_mounted
}

case "${PRESET}" in
    colab-vllm|vllm|qwen3|qwen25)
        if ! has_nvidia_gpu; then
            echo "ERROR: Preset '${PRESET}' requires an NVIDIA GPU (switch Colab Runtime -> GPU, or use an API preset)." >&2
            exit 1
        fi
        if [ "$(uname -s)" = "Linux" ]; then
            if ! command -v clang-19 >/dev/null 2>&1 || ! clang-19 --version | grep -q "19.1"; then
                echo "=== Installing pinned Clang 19.1.1 & optimal-c environment ==="
                bash env/colab_setup.sh
            fi
        fi
        ensure_python_env
        if ! "${PYTHON_BIN}" -c "import vllm" >/dev/null 2>&1; then
            echo "=== Installing vLLM ==="
            if command -v uv >/dev/null 2>&1 && [ "${PYTHON_BIN}" = "python3" ]; then
                uv pip install --system -q vllm
            else
                PIP_BREAK_SYSTEM_PACKAGES=1 "${PYTHON_BIN}" -m pip install -q vllm
            fi
        fi

        VRAM_GB="$("${PYTHON_BIN}" -c "import torch; print(int(torch.cuda.get_device_properties(0).total_memory // (1024**3)))")"
        echo "=== Detected GPU VRAM: ${VRAM_GB} GiB ==="
        K_VAL="${CUSTOM_K:-4}"

        if [ "${CUSTOM_MODEL}" != "" ]; then
            run_single_teacher "vllm" "${CUSTOM_MODEL}" "apache-2.0" "${K_VAL}" "32" ""
        elif [ "${VRAM_GB}" -ge 70 ]; then
            if [ "${PRESET}" != "qwen25" ]; then
                run_single_teacher "vllm" "Qwen/Qwen3-Coder-30B-A3B-Instruct" "apache-2.0" "${K_VAL}" "50" ""
            fi
            if [ "${PRESET}" != "qwen3" ]; then
                run_single_teacher "vllm" "Qwen/Qwen2.5-Coder-32B-Instruct" "apache-2.0" "${K_VAL}" "50" ""
            fi
        elif [ "${VRAM_GB}" -ge 35 ]; then
            if [ "${PRESET}" != "qwen25" ]; then
                run_single_teacher "vllm" "Qwen/Qwen3-Coder-30B-A3B-Instruct-FP8" "apache-2.0" "${K_VAL}" "32" ""
            fi
            if [ "${PRESET}" != "qwen3" ]; then
                run_single_teacher "vllm" "Qwen/Qwen2.5-Coder-32B-Instruct-AWQ" "apache-2.0" "${K_VAL}" "32" "awq"
            fi
        else
            echo "=== GPU VRAM < 35 GiB (T4/L4 tier) -> selecting Qwen/Qwen2.5-Coder-14B-Instruct-AWQ ==="
            run_single_teacher "vllm" "Qwen/Qwen2.5-Coder-14B-Instruct-AWQ" "apache-2.0" "${K_VAL}" "16" "awq"
        fi
        ;;
    openrouter)
        ensure_python_env
        run_single_teacher "openrouter" "${CUSTOM_MODEL:-qwen/qwen3-coder}" "apache-2.0" "${CUSTOM_K:-2}" "8"
        ;;
    deepseek)
        ensure_python_env
        run_single_teacher "openrouter" "${CUSTOM_MODEL:-deepseek/deepseek-v3.2}" "mit" "${CUSTOM_K:-2}" "8"
        ;;
    deepinfra)
        ensure_python_env
        run_single_teacher "deepinfra" "${CUSTOM_MODEL:-Qwen/Qwen2.5-Coder-32B-Instruct}" "apache-2.0" "${CUSTOM_K:-2}" "8"
        ;;
    openai)
        ensure_python_env
        run_single_teacher "openai" "${CUSTOM_MODEL:-gpt-4.1}" "proprietary" "${CUSTOM_K:-1}" "8"
        ;;
    anthropic)
        ensure_python_env
        run_single_teacher "anthropic" "${CUSTOM_MODEL:-claude-sonnet-4-20250514}" "proprietary" "${CUSTOM_K:-1}" "8"
        ;;
    gemini)
        ensure_python_env
        run_single_teacher "gemini" "${CUSTOM_MODEL:-gemini-2.5-pro}" "proprietary" "${CUSTOM_K:-2}" "8"
        ;;
    mock)
        ensure_python_env
        run_single_teacher "mock" "${CUSTOM_MODEL:-mock-teacher}" "apache-2.0" "${CUSTOM_K:-2}" "16"
        ;;
    *)
        echo "ERROR: Unknown preset '${PRESET}'." >&2
        usage
        exit 1
        ;;
esac

RAW_FILES=()
for f in "data/teacher_pairs/raw/shard_${SHARD_ID}_"*.jsonl; do
    if [ -f "${f}" ]; then
        RAW_FILES+=("${f}")
    fi
done

FILTER_ARGS=(
    scripts/03_filter_pairs.py
    --teacher-config configs/teacher.yaml
    --compiler-config configs/compiler.yaml
    --reference-jsonl "${SHARD_PATH}"
    --succeed-out "data/teacher_pairs/filtered/shard_${SHARD_ID}_succeed.jsonl"
    --failed-out "data/teacher_pairs/filtered/shard_${SHARD_ID}_failed.jsonl"
    --report-json "results/tables/m02_shard${SHARD_ID}_yield.json"
    --report-md "results/tables/m02_shard${SHARD_ID}_yield.md"
    --readability-audit-out "results/tables/m02_shard${SHARD_ID}_readability_audit.md"
    --workers 4
)
for rf in "${RAW_FILES[@]}"; do
    FILTER_ARGS+=(--raw-file "${rf}")
done

if [ "${SKIP_FILTER:-0}" != "1" ] && [ "${#RAW_FILES[@]}" -gt 0 ]; then
    if [ "$(uname -s)" = "Linux" ] && command -v clang-19 >/dev/null 2>&1 && clang-19 --version | grep -q "19.1"; then
        echo ""
        echo "=== Running pinned Clang 19.1.1 evaluator on Shard ${SHARD_ID} ==="
        "${PYTHON_BIN}" -u "${FILTER_ARGS[@]}"
        sync_to_drive_if_mounted
    elif command -v docker >/dev/null 2>&1 && docker info >/dev/null 2>&1 && docker image inspect optimal-c-env:latest >/dev/null 2>&1; then
        echo ""
        echo "=== Running pinned Clang 19.1.1 evaluator via Docker (optimal-c-env) ==="
        docker run --init --rm --platform linux/amd64 -v "${REPO_ROOT}:/workspace" -w /workspace optimal-c-env \
            python3 -u "${FILTER_ARGS[@]}"
    else
        echo ""
        echo "=== Skipping local Clang 19.1.1 filter (will be verified when merging all 5 shards) ==="
    fi
fi

echo ""
echo "=================================================================="
echo "Shard ${SHARD_ID} generation complete!"
echo "Raw output file(s) to share with the team (upload to shared Drive):"
for rf in "${RAW_FILES[@]}"; do
    echo "  -> ${rf}"
done
if [ -f "results/tables/m02_shard${SHARD_ID}_yield.md" ]; then
    echo "Yield report:"
    echo "  -> results/tables/m02_shard${SHARD_ID}_yield.md"
fi
echo "=================================================================="

#!/usr/bin/env bash
# Setup helper for Google Colab notebooks (Ubuntu 22.04 / 24.04 x86-64).
# Run from the repository root (Lean-C/).

set -euo pipefail

CLANG_VERSION="19.1"
CLANG_MAJOR="19"

SUDO=""
if [ "$(id -u)" -ne 0 ] && command -v sudo >/dev/null 2>&1; then
    SUDO="sudo"
fi

echo "=== GPU check ==="

if command -v nvidia-smi >/dev/null 2>&1; then
    nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
else
    echo "No GPU detected (CPU runtime)."
fi

echo "=== Installing Clang ${CLANG_MAJOR} & build dependencies ==="

${SUDO} apt-get -o Acquire::Retries=3 update -qq
${SUDO} apt-get install -y --no-install-recommends \
    ca-certificates \
    wget \
    gnupg \
    lsb-release \
    software-properties-common \
    build-essential \
    libc6-dev \
    nlohmann-json3-dev \
    zstd \
    python3 \
    python3-pip

if ! command -v clang-19 >/dev/null 2>&1 || \
   ! clang-19 --version | grep -q "${CLANG_VERSION}"; then
    CODENAME="$(. /etc/os-release && echo "${VERSION_CODENAME:-jammy}")"
    if [ "${CODENAME}" = "noble" ]; then
        ${SUDO} apt-get install -y --no-install-recommends clang-19 llvm-19 clang-tidy-19
    else
        # Official LLVM installation script for Ubuntu 22.04 (jammy) Colab runtimes
        wget -q https://apt.llvm.org/llvm.sh -O /tmp/llvm.sh
        chmod +x /tmp/llvm.sh
        ${SUDO} /tmp/llvm.sh "${CLANG_MAJOR}"
    fi
fi

echo "=== Verifying compiler ==="

if [ "${M4_FULL:-0}" = "1" ]; then
    ${SUDO} apt-get -o Acquire::Retries=3 install -y --no-install-recommends \
        clang-tidy-19 libclang-rt-19-dev
    clang-19 --version | grep -E 'version 19\.1\.1([^0-9]|$)'
    clang++-19 --version | grep -E 'version 19\.1\.1([^0-9]|$)'
fi

clang-19 --version

if ! clang-19 --version | grep -q "${CLANG_VERSION}"; then
    echo "ERROR: Expected Clang ${CLANG_VERSION}.x"
    exit 1
fi

export CC=clang-19
export CXX=clang++-19

echo "Compiler: $(command -v clang-19)"
echo "Target:"
clang-19 -dumpmachine

echo "=== Installing optimal-c package ==="

if [ "${M4_FULL:-0}" = "1" ]; then
    # Keep Colab's CUDA torch. No training-only TRL or vLLM install.
    read -r -a pins <<< "${M4_PINS:-}"
    PIP_BREAK_SYSTEM_PACKAGES=1 python3 -m pip install --retries 2 -q -e ".[dev,data,analysis]" \
        'transformers>=4.44' 'peft>=0.12' 'accelerate>=0.33' 'bitsandbytes>=0.43' "${pins[@]}"
elif command -v nvidia-smi >/dev/null 2>&1; then
    PIP_BREAK_SYSTEM_PACKAGES=1 python3 -m pip install -q -e ".[dev,data,train,analysis]"
else
    PIP_BREAK_SYSTEM_PACKAGES=1 python3 -m pip install -q -e ".[dev,data,analysis]"
fi

echo "Setup complete."

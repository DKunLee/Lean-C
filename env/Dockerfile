# Reproducible x86-64 Linux ELF environment
# Pin the Ubuntu base image by digest before finalizing M1.
FROM --platform=linux/amd64 ubuntu:24.04

ENV DEBIAN_FRONTEND=noninteractive

# Compiler version used throughout the project
ENV CLANG_VERSION=19.1.1
ENV CC=clang-19
ENV CXX=clang++-19

RUN apt-get update && apt-get install -y --no-install-recommends \
    clang-19=1:19.1.1-1ubuntu1~24.04.2 \
    llvm-19 \
    clang-tidy-19 \
    binutils \
    build-essential \
    libc6-dev \
    nlohmann-json3-dev \
    zstd \
    ca-certificates \
    python3 \
    python3-pip \
    python3-venv \
    git \
    && ln -sf /usr/bin/clang-19 /usr/local/bin/clang \
    && ln -sf /usr/bin/clang++-19 /usr/local/bin/clang++ \
    && ln -sf /usr/bin/llvm-readelf-19 /usr/local/bin/llvm-readelf \
    && ln -sf /usr/bin/clang-tidy-19 /usr/local/bin/clang-tidy \
    && rm -rf /var/lib/apt/lists/*

# Verify the installed compiler
RUN clang-19 --version | head -n 1 && \
    clang-19 --version | grep -q "19.1.1"

WORKDIR /workspace

COPY pyproject.toml README.md /workspace/
COPY configs /workspace/configs
COPY env /workspace/env
COPY src /workspace/src
COPY scripts /workspace/scripts
COPY notebooks /workspace/notebooks
COPY tests /workspace/tests

RUN pip3 install --no-cache-dir --break-system-packages -e ".[dev,data,analysis]"

CMD ["bash"]

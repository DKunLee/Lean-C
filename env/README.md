# Reproducible Compiler & Runtime Environment

C compilers and target architectures produce different `.text` sizes across machines (for example, macOS Apple `clang` on `arm64` Mach-O vs. Linux `x86-64` ELF). All reported size measurements in Lean-C use one pinned toolchain: `Clang 19.1.1` targeting `x86_64-pc-linux-gnu` (`-march=x86-64 -fno-ident -std=gnu11`).

## Files

- `Dockerfile`: Container targeting `linux/amd64` Ubuntu `24.04` with pinned `clang-19` (`19.1.1`), `clang-tidy-19`, `llvm-readelf-19`, `nlohmann-json3-dev`, `zstd`, and Python package dependencies.
- `colab_setup.sh`: Matching setup script run inside Google Colab (`x86-64` Linux) notebooks to install `Clang 19.1.1` and install `optimal-c` in editable mode.
- `exebench_clib/`: MIT-licensed ExeBench FACC synthesizer C runtime helpers (`clib/synthesizer.h`, `synthesizer.c`) linked when compiling ExeBench harness wrappers.

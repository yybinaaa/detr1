#!/usr/bin/env bash
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export CUDA_HOME="$ROOT/benchmarks/toolchain"
export PATH="$ROOT/benchmarks/.venv/bin:$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$ROOT/.venv/lib/python3.11/site-packages/torch/lib:$CUDA_HOME/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export TORCH_HOME="$ROOT/weights/torch"
export TORCH_CUDA_ARCH_LIST=8.9 MAX_JOBS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4

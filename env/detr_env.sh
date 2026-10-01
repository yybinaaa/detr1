#!/usr/bin/env bash
# DETR 系列训练环境（原 benchmarks/env.sh + benchmarks/weld_only/env.sh）。
source "$(dirname -- "${BASH_SOURCE[0]}")/paths.sh"
_ROOT="$DETR_SERVER_ROOT"

export CUDA_HOME="$_ROOT/benchmarks/toolchain"
export PATH="$_ROOT/benchmarks/.venv/bin:$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$_ROOT/.venv/lib/python3.11/site-packages/torch/lib:$CUDA_HOME/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export TORCH_HOME="$_ROOT/weights/torch"
export TORCH_CUDA_ARCH_LIST=8.9 MAX_JOBS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4

unset _ROOT

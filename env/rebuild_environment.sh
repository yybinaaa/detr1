#!/usr/bin/env bash
# 在 RT-DETR 环境之上建立 DETR 系列环境 $DETR_SERVER_ROOT/benchmarks/.venv，
# 并编译 Deformable DETR / DINO 的多尺度可变形注意力 CUDA 算子到 $DETR_SERVER_ROOT/benchmarks/ops。
set -euo pipefail
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd -- "$HERE/.." && pwd)"
source "$HERE/paths.sh"
ROOT="$DETR_SERVER_ROOT"
cd "$ROOT"

# 已有的 RT-DETR 环境必须保持在 ROOT/.venv
if [ ! -x benchmarks/.venv/bin/python ]; then
  .venv/bin/python -m venv --without-pip benchmarks/.venv
fi
SITE=$(benchmarks/.venv/bin/python -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
printf '%s\n' "$ROOT/.venv/lib/python3.11/site-packages" > "$SITE/shared_rtdetr_environment.pth"
benchmarks/.venv/bin/python -m pip install -r "$HERE/requirements/detr_extra.txt"

if [ ! -x benchmarks/toolchain/bin/nvcc ]; then
  /home/seu/anaconda3/bin/conda create -y --prefix "$ROOT/benchmarks/toolchain" --override-channels \
    -c https://conda.anaconda.org/nvidia/label/cuda-11.8.0 \
    cuda-nvcc=11.8.89 cuda-cudart-dev=11.8.89 cuda-cccl=11.8.89
fi

source "$HERE/detr_env.sh"
for model in deformable_detr dino; do
  src="$REPO/models/$model/v1_base/code/models/ops"
  if [ "$model" = dino ]; then src="$REPO/models/dino/v1_base/code/models/dino/ops"; fi
  (cd "$src" && "$ROOT/benchmarks/.venv/bin/python" setup.py build_ext --build-lib "$ROOT/benchmarks/ops/$model")
  benchmarks/.venv/bin/python "$REPO/common/checks/check_operator.py" "$model"
done
benchmarks/.venv/bin/python -m pip check

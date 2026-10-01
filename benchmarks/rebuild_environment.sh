#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
# The existing RT-DETR environment must remain at ROOT/.venv.
if [ ! -x benchmarks/.venv/bin/python ]; then
  .venv/bin/python -m venv --without-pip benchmarks/.venv
fi
SITE=$(benchmarks/.venv/bin/python -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
printf '%s\n' "$ROOT/.venv/lib/python3.11/site-packages" > "$SITE/shared_rtdetr_environment.pth"
benchmarks/.venv/bin/python -m pip install -r benchmarks/requirements-extra.txt
if [ ! -x benchmarks/toolchain/bin/nvcc ]; then
  /home/seu/anaconda3/bin/conda create -y --prefix "$ROOT/benchmarks/toolchain" --override-channels -c https://conda.anaconda.org/nvidia/label/cuda-11.8.0 cuda-nvcc=11.8.89 cuda-cudart-dev=11.8.89 cuda-cccl=11.8.89
fi
source benchmarks/env.sh
for model in deformable_detr dino; do
  src="$ROOT/repos/$model/models/ops"
  if [ "$model" = dino ]; then src="$ROOT/repos/dino/models/dino/ops"; fi
  (cd "$src" && "$ROOT/benchmarks/.venv/bin/python" setup.py build_ext --build-lib "$ROOT/benchmarks/ops/$model")
  benchmarks/.venv/bin/python benchmarks/check_operator.py "$model"
done
benchmarks/.venv/bin/python -m pip check

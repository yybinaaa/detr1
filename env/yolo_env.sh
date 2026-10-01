#!/usr/bin/env bash
# YOLO26n 训练环境（原 benchmarks/weld_only/yolo_env.sh）。
source "$(dirname -- "${BASH_SOURCE[0]}")/paths.sh"
_YOLO_HERE="$YOLO_VENV_PARENT"

export YOLO_PYTHON="$_YOLO_HERE/.venv_yolo/bin/python"
export YOLO_CONFIG_DIR="$_YOLO_HERE/.yolo_settings"
export PATH="$_YOLO_HERE/.venv_yolo/bin:$YOLO_BASE_ENV/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
export LD_LIBRARY_PATH="$_YOLO_HERE/.venv_yolo/lib/cuda_runtime:$YOLO_BASE_ENV/lib/python3.11/site-packages/torch/lib:$YOLO_BASE_ENV/lib"
unset PYTHONPATH
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export MPLBACKEND=Agg

unset _YOLO_HERE

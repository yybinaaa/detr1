#!/usr/bin/env bash
_YOLO_HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export YOLO_PYTHON="$_YOLO_HERE/.venv_yolo/bin/python"
export YOLO_CONFIG_DIR="$_YOLO_HERE/.yolo_settings"
export PATH="$_YOLO_HERE/.venv_yolo/bin:/home/seu/anaconda3/envs/env1/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
export LD_LIBRARY_PATH="$_YOLO_HERE/.venv_yolo/lib/cuda_runtime:/home/seu/anaconda3/envs/env1/lib/python3.11/site-packages/torch/lib:/home/seu/anaconda3/envs/env1/lib"
unset PYTHONPATH
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export MPLBACKEND=Agg
unset _YOLO_HERE

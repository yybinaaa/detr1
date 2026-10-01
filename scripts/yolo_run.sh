#!/usr/bin/env bash
# 训练 YOLO26n：bash scripts/yolo_run.sh [models/yolo26n/v1_base/code/yolo_train.py 参数]
set -euo pipefail
REPO="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
source "$REPO/env/yolo_env.sh"
cd "$YOLO_VENV_PARENT/.venv_yolo/assets"
exec "$YOLO_PYTHON" "$REPO/models/yolo26n/v1_base/code/yolo_train.py" "$@"

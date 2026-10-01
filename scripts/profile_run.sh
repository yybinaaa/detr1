#!/usr/bin/env bash
# 推理性能测量：bash scripts/profile_run.sh <model|yolo> --checkpoint <best 权重> [--version v1_base]
set -euo pipefail
REPO="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
MODEL="$1"
shift
if [[ "$MODEL" == "yolo" ]]; then
    source "$REPO/env/yolo_env.sh"
    PROFILE_PYTHON="$YOLO_VENV_PARENT/.venv_yolo/bin/python"
else
    source "$REPO/env/detr_env.sh"
    PROFILE_PYTHON="$DETR_PYTHON"
fi
exec "$PROFILE_PYTHON" -u "$REPO/common/profile_models.py" --model "$MODEL" "$@"

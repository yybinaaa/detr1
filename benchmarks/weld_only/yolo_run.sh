#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/yolo_env.sh"
cd "$HERE/.venv_yolo/assets"
exec "$YOLO_PYTHON" "$HERE/yolo_train.py" "$@"

#!/usr/bin/env bash
# 后台顺序训练七个模型并测速：bash scripts/start_queue.sh [--resume] [--models ...] [--version v1_base]
set -euo pipefail
REPO="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
source "$REPO/env/paths.sh"
nohup "$DETR_PYTHON" -u "$REPO/common/run_queue.py" "$@" >> "$DETR_SERVER_ROOT/logs/weld_only_queue.log" 2>&1 < /dev/null &
echo "Welding-only queue PID: $!"
echo "Status: $DETR_SERVER_ROOT/reports/weld_only/queue_status.json"

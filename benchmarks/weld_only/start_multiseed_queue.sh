#!/usr/bin/env bash
set -euo pipefail
ROOT="/home/seu/Desktop/detr"
mkdir -p "$ROOT/logs/weld_only_multiseed"
source "$ROOT/benchmarks/env.sh"
nohup "$ROOT/benchmarks/.venv/bin/python" -u "$ROOT/benchmarks/weld_only/run_multiseed_queue.py" "$@" >> "$ROOT/logs/weld_only_multiseed/queue.log" 2>&1 < /dev/null &
QUEUE_PID=$!
nohup "$ROOT/benchmarks/.venv/bin/python" -u "$ROOT/benchmarks/weld_only/complete_multiseed_results.py" --wait-for-queue --queue-pid "$QUEUE_PID" >> "$ROOT/logs/weld_only_multiseed/finalization.log" 2>&1 < /dev/null &
echo "Three-seed comparison queue PID: $QUEUE_PID"
echo "Final report process PID: $!"
echo "Status: $ROOT/reports/weld_only_multiseed/queue_status.json"

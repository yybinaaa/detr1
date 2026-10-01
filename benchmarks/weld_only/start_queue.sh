#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
nohup "$ROOT/benchmarks/.venv/bin/python" -u "$ROOT/benchmarks/weld_only/run_queue.py" "$@" >> "$ROOT/logs/weld_only_queue.log" 2>&1 < /dev/null &
echo "Welding-only queue PID: $!"
echo "Status: $ROOT/reports/weld_only/queue_status.json"

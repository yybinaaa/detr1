#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$ROOT/benchmarks/env.sh"
nohup "$ROOT/benchmarks/.venv/bin/python" -u "$ROOT/benchmarks/run_all.py" "$@" >> "$ROOT/logs/benchmark_queue.log" 2>&1 < /dev/null &
echo "Queue PID: $!"
echo "Status: $ROOT/reports/benchmark_queue_status.json"

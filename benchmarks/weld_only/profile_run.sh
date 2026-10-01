#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
MODEL="$1"
shift
if [[ "$MODEL" == "yolo" ]]; then
    source "$ROOT/benchmarks/weld_only/yolo_env.sh"
    PROFILE_PYTHON="$ROOT/benchmarks/weld_only/.venv_yolo/bin/python"
else
    source "$ROOT/benchmarks/env.sh"
    PROFILE_PYTHON="$ROOT/benchmarks/.venv/bin/python"
fi
exec "$PROFILE_PYTHON" -u "$ROOT/benchmarks/weld_only/profile_models.py" --model "$MODEL" "$@"

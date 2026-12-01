#!/usr/bin/env bash
set -euo pipefail
WRAPPER=/home/seu/Desktop/detr/.code_sync/issue172R_20261128_v1/python_quant172.sh
if [[ "$#" -ge 2 && "$1" = -u ]]; then
  case "$2" in
    */quant/build_engine.py|*/quant/evaluate_backend.py)
      exec "$WRAPPER" -u "$(dirname "$0")/stage_adapter.py" "${@:2}"
      ;;
  esac
fi
exec "$WRAPPER" "$@"

#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
exec "$ROOT/train.sh" --config "$ROOT/rtdetr_pytorch/configs/weld/smoke_r50_weld.yml" "$@"

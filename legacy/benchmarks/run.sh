#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/env.sh"
cd "$ROOT"
exec "$HERE/.venv/bin/python" -u "$HERE/train.py" --model "$@"

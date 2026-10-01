#!/usr/bin/env bash
# 训练一个 DETR 系列模型。
#   bash scripts/train.sh <model> [--version v1_base] [其它 common/train.py 参数]
#   model: rtdetr | detr | deformable_detr | dab_detr | dn_detr | dino
set -euo pipefail
REPO="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
source "$REPO/env/detr_env.sh"
cd "$DETR_SERVER_ROOT"
exec "$DETR_PYTHON" -u "$REPO/common/train.py" --model "$@"

#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/env.sh"
cd "$ROOT"
# 单独运行时训练前后自动提交；由队列调用时（AUTOGIT_MANAGED=1）交给队列处理
AUTOGIT=(python3 "$ROOT/scripts/autogit.py")
# 冒烟和截断调试运行不归档结果
PUBLISH=1
for arg in "$@"; do case "$arg" in --smoke|--max-train-batches*|--max-val-images*) PUBLISH=0;; esac; done
OUT="$("${AUTOGIT[@]}" run-args "$@")"
mkdir -p "$OUT"
if [[ "${AUTOGIT_MANAGED:-0}" != 1 ]]; then
  "${AUTOGIT[@]}" snapshot --label "$1" --output "$OUT" || true
fi
# 终端输出同时写入输出目录，随结果一起归档
code=0
"$ROOT/benchmarks/.venv/bin/python" -u "$HERE/train.py" --model "$@" 2>&1 | tee -a "$OUT/console.log" || code=$?
if [[ "${AUTOGIT_MANAGED:-0}" != 1 && $code == 0 && $PUBLISH == 1 ]]; then
  "${AUTOGIT[@]}" publish --dest "results/runs/$(basename "$OUT")_$(date +%F)" --source "$OUT" \
    --message "exp($1): 归档 $(basename "$OUT") 训练结果" || true
fi
exit $code

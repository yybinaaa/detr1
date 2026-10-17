#!/usr/bin/env bash
# YOLO26 + SAHI + 自适应重切片 + V4E 双尺度复检（服务器入口）：
#   bash yolo26_sahi/run.sh slice [--limit N --output DIR]                 生成 1024 切片 + 整图训练集
#   bash yolo26_sahi/run.sh train --seed N [--model yolo26n|yolo26l|yolo26x] [--resume] [--smoke --output DIR]
#   bash yolo26_sahi/run.sh evaluate --seed N [--model ...] [--weights last|best|epoch170] [--limit N]
#   bash yolo26_sahi/run.sh evaluate --run outputs/rtdetr_vs_yolo26/A3_s42 --tag a3   （整图训练的模型套 SAHI）
# 输出目录 outputs/yolo26_sahi/<model>_s<seed>；结果由 scripts/autogit.py 归档到 results/runs/yolo26_sahi/。
set -euo pipefail
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd -- "$HERE/.." && pwd)"
WELD="$REPO/benchmarks/weld_only"
ROOT="${DETR_ROOT:-/home/seu/Desktop/detr}"
DETR_PY="${DETR_PYTHON:-$ROOT/benchmarks/.venv/bin/python}"
OUT="$ROOT/outputs/yolo26_sahi"
LOGS="$ROOT/logs/yolo26_sahi"

# SKIP_ENV=1 DETR_PYTHON=... YOLO_PY=... 只用于离开服务器的测试
yolo() {  # YOLO 环境：torch 2.1、ultralytics 8.4.34；cwd 与 yolo_run.sh 相同（AMP 检查权重）
  ( [ -n "${SKIP_ENV:-}" ] || source "$WELD/yolo_env.sh"; cd "${YOLO_CWD:-$WELD/.venv_yolo/assets}"
    exec "${YOLO_PY:-$YOLO_PYTHON}" -u "$HERE/$1" "${@:2}" )
}
detr_eval() { ( [ -n "${SKIP_ENV:-}" ] || source "$WELD/env.sh"; cd "$REPO/rtdetr_vs_yolo26"; exec "$DETR_PY" -u unified_eval.py "$@" ); }

autogit() { [ -f "$REPO/scripts/autogit.py" ] || return 0; python3 "$REPO/scripts/autogit.py" "$@" || true; }
publish_run() {  # <run dir> <commit message>
  local run="$1" name sources; name="$(basename "$1")"
  [ -d "$run" ] || return 0
  sources=(--source "$run")
  [ -f "$LOGS/${name}_console.log" ] && sources+=(--source "$LOGS/${name}_console.log=console.log")
  autogit publish --dest "results/runs/yolo26_sahi/$name" "${sources[@]}" --message "$2"
}
default_model() { sed -n 's/^  name: *\([a-z0-9]*\).*/\1/p' "$HERE/config.yaml" | head -1; }

cmd="${1:-}"; shift || true
case "$cmd" in
  slice) yolo make_slice_dataset.py "$@" ;;
  train)
    seed=""; model="$(default_model)"; output=""; publish=1; prev=""
    for arg in "$@"; do
      case "$prev" in --seed) seed="$arg" ;; --model) model="$arg" ;; --output) output="$arg" ;; esac
      case "$arg" in --smoke|--prepare-only) publish=0 ;; esac
      prev="$arg"
    done
    [ -n "$seed" ] || { echo 'train 需要 --seed' >&2; exit 2; }
    [ -n "$output" ] && publish=0   # 自定义输出目录只用于调试
    run="$OUT/${model}_s${seed}"; name="$(basename "$run")"
    mkdir -p "$LOGS"
    console="$LOGS/${name}_console.log"; [ "$publish" = 1 ] || console=/dev/null
    [ "$publish" = 1 ] && autogit snapshot --label "yolo26_sahi $name" --output "$run"
    code=0
    yolo train.py "$@" 2>&1 | tee -a "$console" || code=$?
    if [ "$code" = 0 ] && [ "$publish" = 1 ]; then publish_run "$run" "exp(yolo): 归档 $name 训练结果"; fi
    exit "$code" ;;
  evaluate)
    seed=""; model="$(default_model)"; run=""; weights=last; tag=""; limit=""; args=()
    while [ $# -gt 0 ]; do
      case "$1" in
        --seed) seed="$2"; shift 2 ;;
        --model) model="$2"; shift 2 ;;
        --run) run="$2"; shift 2 ;;
        --weights) weights="$2"; shift 2 ;;
        --tag) tag="$2"; shift 2 ;;
        --limit) limit="$2"; args+=("$1" "$2"); shift 2 ;;
        *) args+=("$1"); shift ;;
      esac
    done
    if [ -n "$run" ]; then case "$run" in /*) ;; *) run="$ROOT/$run" ;; esac
    elif [ -n "$seed" ]; then run="$OUT/${model}_s${seed}"
    else echo 'evaluate 需要 --seed 或 --run' >&2; exit 2; fi
    case "$weights" in last|best|epoch[0-9]*) ;; *) echo '--weights 只能是 last、best 或 epochN' >&2; exit 2 ;; esac
    [ -n "$tag" ] || tag="$weights"
    yolo predict.py --run "$run" --weights "$weights" --tag "$tag" "${args[@]}"
    fast=(); [ -z "$limit" ] || fast=(--fast)   # 子集只算 12 个标准 COCO 指标
    for stage in sahi_base v3e v4e; do
      detr_eval --predictions "$run/eval/${tag}_${stage}_predictions.json" \
        --output "$run/eval/${tag}_${stage}_metrics.json" "${fast[@]}"
    done
    # 预测文件留在服务器；指标、汇总和逐图轨迹归档。子集调试不归档
    [ -n "$limit" ] && exit 0
    case "$run" in "$OUT"/*) publish_run "$run" "exp(eval): 归档 $(basename "$run") ${tag} SAHI-V4E 评估结果" ;;
      *) autogit publish --dest "results/runs/yolo26_sahi/$(basename "$run")_${tag}" \
           --source "$run/eval/${tag}_sahi_summary.json" --source "$run/eval/${tag}_sahi_trace.json" \
           --source "$run/eval/${tag}_sahi_base_metrics.json" --source "$run/eval/${tag}_v3e_metrics.json" \
           --source "$run/eval/${tag}_v4e_metrics.json" \
           --message "exp(eval): 归档 $(basename "$run") ${tag} SAHI-V4E 评估结果" ;;
    esac ;;
  *) sed -n '2,7p' "$0"; exit 2 ;;
esac

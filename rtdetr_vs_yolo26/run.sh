#!/usr/bin/env bash
# Entry point on the server: picks the right environment for each step.
#   bash rtdetr_vs_yolo26/run.sh <command> [args]
# Commands (see README.md for the full order):
#   preflight | checks | split | selfcheck | profile [--latency] | calib
#   diagnose-bn [--stats-only] [--checkpoints RUN:TAG ...]   (YOLO BN/FP16 anomaly check)
#   train <EXP> --seed N [--resume ...] | evaluate <EXP> --seed N [--weights last|best]
#   summarize | plan --stage 1|2
#   export <EXP> --seed N | engine <EXP> --seed N --precision fp16|int8
#   quant-eval <EXP> --seed N --backend tensorrt|onnxruntime [--precision fp16|int8] | quant-table <RUN>...
#   legacy --exp A1|A3 --source <old run dir>   (section 7 dry run with the old weights)
set -euo pipefail
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd -- "$HERE/.." && pwd)"
WELD="$REPO/benchmarks/weld_only"
ROOT="${DETR_ROOT:-/home/seu/Desktop/detr}"
DETR_PY="${DETR_PYTHON:-$ROOT/benchmarks/.venv/bin/python}"

# SKIP_ENV=1 DETR_PYTHON=... YOLO_PY=... only for testing away from the server.
detr() {  # DETR environment: torch 2.0.1, pycocotools, rtdetr_pytorch
  ( [ -n "${SKIP_ENV:-}" ] || source "$WELD/env.sh"; cd "$HERE"; exec "$DETR_PY" -u "$HERE/$1" "${@:2}" )
}
yolo() {  # YOLO environment: torch 2.1, ultralytics 8.4.34; cwd = assets dir as in yolo_run.sh (AMP check weights)
  ( [ -n "${SKIP_ENV:-}" ] || source "$WELD/yolo_env.sh"; cd "${YOLO_CWD:-$WELD/.venv_yolo/assets}"
    exec "${YOLO_PY:-$YOLO_PYTHON}" -u "$HERE/$1" "${@:2}" )
}
quant() {  # TensorRT steps; defaults to the YOLO environment with tensorrt installed
  ( [ -n "${SKIP_ENV:-}" ] || source "$WELD/yolo_env.sh"; cd "$HERE"
    exec "${QUANT_PYTHON:-${YOLO_PY:-$YOLO_PYTHON}}" -u "$HERE/$1" "${@:2}" )
}
family() { ( cd "$HERE"; "$DETR_PY" common.py family "$1" ); }

cmd="${1:-}"; shift || true
case "$cmd" in
  preflight) detr preflight.py "$@" ;;
  checks)    detr tests/run_checks.py "$@" ;;
  split)     detr freeze_split.py "$@" ;;
  diagnose-bn) yolo diagnose_yolo_bn.py "$@" ;;
  selfcheck)
    detr gt_selfcheck.py --mode coco
    detr gt_selfcheck.py --mode rtdetr --resize stretch
    detr gt_selfcheck.py --mode rtdetr --resize letterbox
    detr gt_selfcheck.py --mode official-aug --samples 50 ;;
  profile)
    detr profile_models.py --exp A2 A1 --merge "$@"
    yolo profile_models.py --exp A3 A4 A5 --merge "$@" ;;
  calib)     detr quant/make_calib_list.py "$@" ;;
  legacy)    detr quant/adopt_legacy_run.py "$@" ;;
  train)
    exp="$1"; shift
    if [ "$(family "$exp")" = rtdetr ]; then detr train_rtdetr.py --exp "$exp" "$@"
    else yolo train_yolo.py --exp "$exp" "$@"; fi ;;
  evaluate)
    exp="$1"; shift
    weights=last; seed=""; run=""; prediction=""; args=()
    while [ $# -gt 0 ]; do
      case "$1" in
        --weights) weights="$2"; args+=("$1" "$2"); shift 2 ;;
        --seed) seed="$2"; args+=("$1" "$2"); shift 2 ;;
        --run) run="$2"; args+=("$1" "$2"); shift 2 ;;
        --output) prediction="$2"; args+=("$1" "$2"); shift 2 ;;
        *) args+=("$1"); shift ;;
      esac
    done
    if [ -n "$run" ]; then
      run="$(cd "$HERE"; "$DETR_PY" common.py resolve "$run")"
    elif [ -n "$seed" ]; then
      run="$(cd "$HERE"; "$DETR_PY" common.py rundir "$exp" "$seed")"
    else
      echo 'evaluate needs --seed or --run' >&2; exit 2
    fi
    if [ "$(family "$exp")" = rtdetr ]; then detr predict_rtdetr.py --exp "$exp" "${args[@]}"
    else yolo predict_yolo.py --exp "$exp" "${args[@]}"; fi
    tag="$weights"; [ "$tag" = last ] || [ "$tag" = best ] || tag=custom
    if [ -n "$prediction" ]; then
      prediction="$(cd "$HERE"; "$DETR_PY" common.py resolve "$prediction")"
      metrics="${prediction%.json}_metrics.json"
    else
      prediction="$run/eval/${tag}_predictions.json"; metrics="$run/eval/${tag}_metrics.json"
    fi
    detr unified_eval.py --predictions "$prediction" --output "$metrics" ;;
  summarize) yolo summarize.py "$@" ;;
  plan)
    if [ "${1:-}" = --stage ] && [ "${2:-}" = 1 ]; then
      for exp in A1 A2 A3 A4 A5 A6 B1_l B1_x B2; do echo "bash rtdetr_vs_yolo26/run.sh train $exp --seed 42"; done
    else yolo summarize.py --plan-stage 2 | sed -n '/^bash /p' | sort -u; fi ;;
  export)
    exp="$1"; shift
    if [ "$(family "$exp")" = rtdetr ]; then detr quant/export_onnx.py --exp "$exp" --check "$@"
    else yolo quant/export_onnx.py --exp "$exp" --check "$@"; fi ;;
  engine)     exp="$1"; shift; quant quant/build_engine.py --exp "$exp" "$@" ;;
  quant-eval) exp="$1"; shift; quant quant/evaluate_backend.py --exp "$exp" --eval-python "$DETR_PY" "$@" ;;
  quant-table) detr quant/summarize_quant.py --runs "$@" ;;
  *) sed -n '2,12p' "$0"; exit 1 ;;
esac

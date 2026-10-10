#!/usr/bin/env bash
# Entry point on the server: picks the right environment for each step.
#   bash rtdetr_vs_yolo26/run.sh <command> [args]
# Commands (see README.md for the full order):
#   preflight | checks | split | selfcheck | profile [--latency] | calib
#   diagnose-bn [--stats-only] [--checkpoints RUN:TAG ...]   (YOLO BN/FP16 anomaly check)
#   train <EXP> --seed N [--resume ...] | evaluate <EXP> --seed N [--weights last|best] [--size N (RT-DETR only)]
#   summarize | plan --stage 1|2
#   export <EXP> --seed N | engine <EXP> --seed N --precision fp32|fp16|int8
#   quant-eval <EXP> --seed N --backend tensorrt|onnxruntime [--precision fp32|fp16|int8] | quant-table <RUN>...
#   compare-cases --pred NAME=PRED.json --pred NAME=PRED.json [--output DIR]   (side-by-side failure cases)
#   iou-breakdown --pred GROUP/NAME=PRED.json|EXP:SEED ... [--output DIR]   (per-IoU AP, five-class, weld/undercut)
#   error-breakdown --pred GROUP/NAME=PRED.json|EXP:SEED ... [--weights best|last] [--output DIR]   (miss/false-alarm causes, missed-box tiles)
#   stage-timing <EXP> --seed N --backend tensorrt|onnxruntime [--precision ...]   (read/decode/pre/infer/post)
#   fp32-gap <EXP> --seed N [--variants ...]   (ORT FP32 vs PyTorch: TF32, CPU, box-level diff)
#   legacy --exp A1|A3 --source <old run dir>   (section 7 dry run with the old weights)
#   tabpfn-setup [--versions v2 ...]   (.venv_tabpfn and TabPFN checkpoints under weights/tabpfn)
#   rescore-extract <EXP> --seed N --split train|val [--weights best|last]   (RT-DETR candidates + decoder query features)
#   rescore <EXP> --seed N [--weights best] [--context val-cv|train] [--classifier tabpfn|logreg|identity] [...]
#   rescore-summary --exp EXP --seeds 42 43 44 --variants V ... [--weights best] [--output DIR]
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
quant() {  # TensorRT/ONNX Runtime steps: .venv_quant with its own CUDA 12 libraries (quant_env.sh)
  ( [ -n "${SKIP_ENV:-}" ] || { source "$WELD/yolo_env.sh"; source "$WELD/quant_env.sh"; }; cd "$HERE"
    exec "${QUANT_PYTHON:-${YOLO_PY:-$YOLO_PYTHON}}" -u "$HERE/$1" "${@:2}" )
}
tabpfn() {  # TabPFN rescoring: .venv_tabpfn (torch 2.5 + CUDA 12 wheels, tabpfn); not env.sh's CUDA 11.8 libraries
  ( if [ -z "${SKIP_ENV:-}" ]; then
      unset LD_LIBRARY_PATH
      export TABPFN_MODEL_CACHE_DIR="${TABPFN_MODEL_CACHE_DIR:-$ROOT/weights/tabpfn}" TABPFN_NO_BROWSER=1
    fi
    cd "$HERE"; exec "${TABPFN_PYTHON:-$ROOT/benchmarks/.venv_tabpfn/bin/python}" -u "$HERE/$1" "${@:2}" )
}
family() { ( cd "$HERE"; "$DETR_PY" common.py family "$1" ); }
rundir() { ( cd "$HERE"; "$DETR_PY" common.py "$@" ); }

# Automatic commits (scripts/autogit.py, see AGENTS.md): train/evaluate/summarize publish their
# results to results/ after success. AUTOGIT=0 turns it off. The console log is kept outside the
# run directory because the resume guard rejects run directories with files it did not write.
LOGS="$ROOT/logs/rtdetr_vs_yolo26"
autogit() { [ -f "$REPO/scripts/autogit.py" ] || return 0; python3 "$REPO/scripts/autogit.py" "$@" || true; }
publish_run() {  # <run dir> <commit message>
  local run="$1" name sources; name="$(basename "$1")"
  [ -d "$run" ] || return 0
  sources=(--source "$run")
  [ -f "$LOGS/${name}_console.log" ] && sources+=(--source "$LOGS/${name}_console.log=console.log")
  autogit publish --dest "results/runs/rtdetr_vs_yolo26/$name" "${sources[@]}" --message "$2"
}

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
    fam="$(family "$exp")"; seed=""; output=""; publish=1
    prev=""
    for arg in "$@"; do
      case "$prev" in --seed) seed="$arg" ;; --output) output="$arg" ;; esac
      case "$arg" in --smoke|--prepare-only) publish=0 ;; esac
      prev="$arg"
    done
    if [ -n "$output" ]; then run="$(rundir resolve "$output")"
    elif [ -n "$seed" ]; then run="$(rundir rundir "$exp" "$seed")"
    else run=""; publish=0; fi
    [ "$publish" = 1 ] && autogit snapshot --label "rtdetr_vs_yolo26 $exp"
    mkdir -p "$LOGS"
    console="$LOGS/$(basename "${run:-$exp}")_console.log"
    [ "$publish" = 1 ] || console=/dev/null
    code=0
    if [ "$fam" = rtdetr ]; then detr train_rtdetr.py --exp "$exp" "$@" 2>&1 | tee -a "$console" || code=$?
    else yolo train_yolo.py --exp "$exp" "$@" 2>&1 | tee -a "$console" || code=$?; fi
    if [ "$code" = 0 ] && [ "$publish" = 1 ]; then
      publish_run "$run" "exp($fam): 归档 $(basename "$run") 训练结果"
    fi
    exit "$code" ;;
  evaluate)
    exp="$1"; shift
    weights=last; seed=""; run=""; prediction=""; size=""; args=()
    while [ $# -gt 0 ]; do
      case "$1" in
        --weights) weights="$2"; args+=("$1" "$2"); shift 2 ;;
        --size) size="$2"; args+=("$1" "$2"); shift 2 ;;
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
    elif [ -n "$size" ]; then echo 'evaluate --size is implemented for RT-DETR runs only' >&2; exit 2
    else yolo predict_yolo.py --exp "$exp" "${args[@]}"; fi
    tag="$weights"; [ "$tag" = last ] || [ "$tag" = best ] || tag=custom
    [ -z "$size" ] || tag="${tag}_s${size}"   # same name predict_rtdetr.py gives an explicit --size
    if [ -n "$prediction" ]; then
      prediction="$(cd "$HERE"; "$DETR_PY" common.py resolve "$prediction")"
      metrics="${prediction%.json}_metrics.json"
    else
      prediction="$run/eval/${tag}_predictions.json"; metrics="$run/eval/${tag}_metrics.json"
    fi
    detr unified_eval.py --predictions "$prediction" --output "$metrics"
    # Predictions stay on the server; metrics and run metadata go to results/.
    publish_run "$run" "exp(eval): 归档 $(basename "$run") ${tag} 权重评估结果" ;;
  summarize)
    yolo summarize.py "$@"
    out=""; prev=""
    for arg in "$@"; do
      [ "$prev" = --output ] && out="$arg"
      [ "$arg" = --plan-stage ] && exit 0   # plan output only, nothing to archive
      prev="$arg"
    done
    if [ -n "$out" ]; then out="$(rundir resolve "$out")"; else out="$(rundir outputroot)/summary"; fi
    autogit publish --dest "results/rtdetr_vs_yolo26_summary_$(date +%F)" --source "$out" \
      --message "exp(results): 归档 RT-DETR 与 YOLO26 对比汇总" ;;
  plan)
    if [ "${1:-}" = --stage ] && [ "${2:-}" = 1 ]; then
      for exp in A1 A2 A3 A4 A5 A6 B1_l B1_x B2; do echo "bash rtdetr_vs_yolo26/run.sh train $exp --seed 42"; done
    else yolo summarize.py --plan-stage 2 | sed -n '/^bash /p' | sort -u; fi ;;
  export)
    exp="$1"; shift
    if [ "$(family "$exp")" = rtdetr ]; then detr quant/export_onnx.py --exp "$exp" --check "$@"
    else yolo quant/export_onnx.py --exp "$exp" --check "$@"; fi ;;
  engine)     exp="$1"; shift; quant quant/build_engine.py --exp "$exp" "$@" ;;
  quant-eval)
    exp="$1"; shift
    quant quant/evaluate_backend.py --exp "$exp" --eval-python "$DETR_PY" "$@"
    run=""; seed=""; backend=""; precision=fp32; prev=""
    for arg in "$@"; do
      case "$prev" in --run) run="$arg" ;; --seed) seed="$arg" ;; --backend) backend="$arg" ;; --precision) precision="$arg" ;; esac
      prev="$arg"
    done
    if [ -n "$run" ]; then run="$(rundir resolve "$run")"; elif [ -n "$seed" ]; then run="$(rundir rundir "$exp" "$seed")"; fi
    # Export, engine build and backend metrics/latency JSON of the run; engines and predictions stay on the server.
    [ -n "$run" ] && publish_run "$run" "exp(quant): 归档 $(basename "$run") ${backend} ${precision} 量化评估结果"
    exit 0 ;;
  compare-cases)
    out="$(rundir outputroot)/summary/cases"; prev=""
    for arg in "$@"; do [ "$prev" = --output ] && out="$(rundir resolve "$arg")"; prev="$arg"; done
    detr compare_cases.py --output "$out" "$@"
    autogit publish --dest "results/rtdetr_vs_yolo26_cases_$(date +%F)" --source "$out" \
      --message "exp(results): 归档 RT-DETR 与 YOLO26 同图预测对比" ;;
  iou-breakdown)
    out="$(rundir outputroot)/summary/iou_breakdown"; prev=""
    for arg in "$@"; do [ "$prev" = --output ] && out="$(rundir resolve "$arg")"; prev="$arg"; done
    detr iou_breakdown.py --output "$out" "$@"
    autogit publish --dest "results/rtdetr_vs_yolo26_iou_$(date +%F)" --source "$out" \
      --message "exp(results): 归档逐 IoU、五类与 weld/undercut 混淆统计" ;;
  error-breakdown)
    out="$(rundir outputroot)/summary/error_breakdown"; prev=""
    for arg in "$@"; do [ "$prev" = --output ] && out="$(rundir resolve "$arg")"; prev="$arg"; done
    detr error_breakdown.py --output "$out" "$@"
    autogit publish --dest "results/rtdetr_vs_yolo26_errors_$(date +%F)" --source "$out" \
      --message "exp(results): 归档误差分解、数据统计与漏检拼图" ;;
  stage-timing|fp32-gap)
    exp="$1"; shift
    if [ "$cmd" = stage-timing ]; then quant quant/stage_timing.py --exp "$exp" "$@"
    else quant quant/diagnose_fp32_gap.py --exp "$exp" --eval-python "$DETR_PY" "$@"; fi
    run=""; seed=""; prev=""
    for arg in "$@"; do
      case "$prev" in --run) run="$arg" ;; --seed) seed="$arg" ;; esac
      prev="$arg"
    done
    if [ -n "$run" ]; then run="$(rundir resolve "$run")"; elif [ -n "$seed" ]; then run="$(rundir rundir "$exp" "$seed")"; fi
    # JSON/Markdown reports only; prediction files stay on the server.
    [ -n "$run" ] && publish_run "$run" "exp(quant): 归档 $(basename "$run") ${cmd} 诊断结果"
    exit 0 ;;
  quant-table)
    detr quant/summarize_quant.py --runs "$@"
    autogit publish --dest "results/rtdetr_vs_yolo26_quant_$(date +%F)" \
      --source "$(rundir outputroot)/summary/quant_table.md" --source "$(rundir outputroot)/summary/quant_table.json" \
      --message "exp(quant): 归档量化汇总表" ;;
  tabpfn-setup) bash "$HERE/rescore/setup_env.sh" "$@" ;;
  rescore-extract)
    exp="$1"; shift
    [ "$(family "$exp")" = rtdetr ] || { echo 'rescore-extract is implemented for RT-DETR runs only' >&2; exit 2; }
    detr rescore/extract_candidates.py --exp "$exp" "$@" ;;
  rescore)
    exp="$1"; shift
    seed=""; run=""; prev=""
    for arg in "$@"; do
      case "$prev" in --seed) seed="$arg" ;; --run) run="$arg" ;; esac
      prev="$arg"
    done
    log="$(mktemp)"
    tabpfn rescore/rescore.py --exp "$exp" "$@" | tee "$log"
    pred="$(sed -n 's/^RESCORED \([^ ]*\) .*/\1/p' "$log" | tail -n 1)"; rm -f "$log"
    [ -n "$pred" ] || { echo 'rescore.py did not report its predictions file' >&2; exit 1; }
    dir="$(dirname "$pred")"
    detr unified_eval.py --predictions "$pred" --output "$dir/metrics.json"
    if [ -n "$run" ]; then run="$(rundir resolve "$run")"; elif [ -n "$seed" ]; then run="$(rundir rundir "$exp" "$seed")"; fi
    # report.json and metrics.json; the rescored predictions stay on the server.
    [ -n "$run" ] && autogit publish --dest "results/runs/rtdetr_vs_yolo26/$(basename "$run")/rescore/$(basename "$dir")" \
      --source "$dir" --message "exp(rtdetr): 归档 $(basename "$run") $(basename "$dir") TabPFN 重打分评估结果"
    exit 0 ;;
  rescore-summary)
    out="$(rundir outputroot)/summary/rescore"; prev=""
    for arg in "$@"; do [ "$prev" = --output ] && out="$(rundir resolve "$arg")"; prev="$arg"; done
    detr rescore/summarize_rescore.py --output "$out" "$@"
    autogit publish --dest "results/rtdetr_vs_yolo26_rescore_$(date +%F)" --source "$out" \
      --message "exp(results): 归档 TabPFN 重打分汇总" ;;
  *) sed -n '2,20p' "$0"; exit 1 ;;
esac

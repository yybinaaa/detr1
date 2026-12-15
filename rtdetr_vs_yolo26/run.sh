#!/usr/bin/env bash
# Entry point on the server: picks the right environment for each step.
#   bash rtdetr_vs_yolo26/run.sh <command> [args]
# Commands (see README.md for the full order):
#   preflight | checks | split | selfcheck | profile [--latency] | calib
#   diagnose-bn [--stats-only] [--checkpoints RUN:TAG ...]   (YOLO BN/FP16 anomaly check)
#   train <EXP> --seed N [--resume ...] | evaluate <EXP> --seed N [--weights last|best] [--size N | --tiles G | --enc-score-fusion W | --decoder-layers N --num-queries K --time-runs R (RT-DETR only)]
#   summarize | plan --stage 1|2
#   export <EXP> --seed N | engine <EXP> --seed N --precision fp32|fp16|int8
#   quant-eval <EXP> --seed N --backend tensorrt|onnxruntime [--precision fp32|fp16|int8] [--preprocess VARIANT] | quant-table <RUN>...
#   ptq-errors | ptq-replay | ptq-cohort | ptq-trial | ptq-timing  (see quant/PTQ_FOLLOWUP.md)
#   ptq-distillation | ptq-threshold-transfer | ptq-output-swap  (see quant/PTQ_ABLATIONS.md)
#   compare-cases --pred NAME=PRED.json --pred NAME=PRED.json [--output DIR]   (side-by-side failure cases)
#   iou-breakdown --pred GROUP/NAME=PRED.json|EXP:SEED ... [--output DIR]   (per-IoU AP, five-class, weld/undercut)
#   error-breakdown --pred GROUP/NAME=PRED.json|EXP:SEED ... [--weights best|last] [--output DIR]   (miss/false-alarm causes, missed-box tiles)
#   score-ranking --pred GROUP/NAME=PRED.json|EXP:SEED ... [--weights best|last] [--classes ...] [--tile-classes ...] [--output DIR]   (TP vs FP score ranking, AP50 per FP kind, top FPs, tiles)
#   label-audit [--output DIR]   (label consistency on duplicate images, box granularity, degenerate boxes; no model)
#   feature-focus --run EXP_sSEED --output DIR [--max-images N] | --summarize DIR   (where feature distillation puts its weight)
#   query-trace --run EXP_sSEED --output DIR [--max-images N] | --summarize DIR     (which cells the queries come from, per GT box)
#   class-prior-trace --run EXP_sSEED --output NEW_DIR   (norms of an SQ9-style class prior next to S and the decoder states)
#   size-class-ap --pred NAME=PRED.json|EXP:SEED ... [--weights best|last] [--output DIR]   (AP per class x size with GT counts)
#   oracle-ap --pred NAME=PRED.json|EXP:SEED ... [--weights best|last] [--assoc-iou 0.1] --output NEW_DIR   (AP if the scores or boxes were perfect)
#   recheck predict --exp EXP --seed N [--weights best|last] --output DIR [--modes base,s1600,cr,v4e] [--limit N]
#   recheck evaluate --output DIR [--workers N]   (training-free V4E / CR weak-region re-check probe, gate 1)
#   ensemble-ap --pair NAME=X+Y ... [--control NAME ...] [--weights best|last] [--iou 0.55] --output NEW_DIR   (AP of two runs' fused predictions)
#   fp-review --pred NAME=PRED.json|EXP:SEED ... [--classes spatter] [--conf 0.5] [--max 96] --output NEW_DIR   (numbered tiles of high-scoring false positives)
#   exclude-images --exclude FILE_NAME ... --pred GROUP/NAME=PRED.json|EXP:SEED ... [--weights best|last] [--output DIR]   (AP without some val images, sensitivity check)
#   stage-timing <EXP> --seed N --backend tensorrt|onnxruntime [--precision ...] [--preprocess VARIANT]   (read/decode/pre/infer/post)
#   fp32-gap <EXP> --seed N [--variants ...]   (ORT FP32 vs PyTorch: TF32, CPU, box-level diff)
#   stem-fakequant <EXP> --seed N|--run DIR [--modes w a wa]   (stem-only fake-quantized FP32 ONNX + label-free SQNR, #187)
#   stem-stats <EXP> --seed N|--run DIR [--stages ...] [--override-percentiles ...]   (early-backbone activations vs INT8 scales, #185)
#   stem-weights <EXP> --seed N|--run DIR   (folded stem weights: per-channel INT8 SQNR and crest factor, CPU, #191)
#   stem-noise <EXP> --seed N|--run DIR [--snr-db 30] [--draws 3]   (FP32 ONNX with noisy stem weights: sensitivity, #192)
#   bias-correction <EXP> --seed N|--run DIR [--scope stem|backbone]   (biascorr-<scope>.onnx: INT8 weight-rounding bias removed, #193)
#   gray-split <EXP> --seed N [--run DIR] [--allocation dc|integer|equal|cov|joint] [--bias-reference FILE --bias-scope stem|backbone|first|poststem]
#   stem-normalize <EXP> --seed N|--run DIR [--mean M] [--scale S] [--bias-correction]   (stemnorm-*.onnx: per-image contrast-normalized stem, #194)
#   public-data lohi-weld|neu-det --source DIR ...   (convert a public dataset; see PUBLIC.md)
# Commands that take an <EXP> export DETR_DATASET from its `dataset` entry (common.DATASETS); for split,
# calib and public-data set DETR_DATASET=lohi_weld|neu_det yourself (the weld data is the default).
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
quant() {  # TensorRT/ONNX Runtime steps: .venv_quant with its own CUDA 12 libraries (quant_env.sh)
  ( [ -n "${SKIP_ENV:-}" ] || { source "$WELD/yolo_env.sh"; source "$WELD/quant_env.sh"; }; cd "$HERE"
    exec "${QUANT_PYTHON:-${YOLO_PY:-$YOLO_PYTHON}}" -u "$HERE/$1" "${@:2}" )
}
family() { ( cd "$HERE"; "$DETR_PY" common.py family "$1" ); }
use_dataset() {  # <EXP>: every later step runs on the experiment's dataset
  local dataset
  dataset="$(cd "$HERE"; "$DETR_PY" common.py dataset "$1")" || exit 2
  if [ -n "${DETR_DATASET:-}" ] && [ "$DETR_DATASET" != "$dataset" ]; then
    echo "$1 is a $dataset experiment but DETR_DATASET=$DETR_DATASET" >&2; exit 2
  fi
  export DETR_DATASET="$dataset"
}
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
  pa18-zero) detr pa18_zero.py "$@" ;;
  qat-probe) detr qat_probe.py "$@" ;;
  benchmark) detr benchmark_run.py "$@" ;;
  memory-probe) quant quant/memory_probe.py "$@" ;;
  pa18-metrics) detr pa18_metrics.py "$@" ;;
  kdg158-attribution) detr kdg158_attribution.py "$@" ;;
  kdg158-deploy) quant quant/kdg158_deploy.py --eval-python "$DETR_PY" "$@" ;;
  kdg158-replay)
    if [ "${1:-}" = worker ]; then
      shift
      quant quant/kdg158_ort_worker.py "$@"
    else
      detr quant/kdg158_replay.py "$@"
    fi ;;
  kdg158-d) detr kdg158_decision.py "$@" ;;
  kdg161-stats) detr quant/kdg161_stats.py "$@" ;;
  kdg161-offline) detr quant/kdg161_deploy.py offline "$@" ;;
  kdg161-online)
    export QUANT_PYTHON="${QUANT_PYTHON:-$ROOT/benchmarks/weld_only/.venv_quant/bin/python}"
    quant quant/kdg161_deploy.py online --eval-python "$DETR_PY" "$@" ;;
  kdg161-ort) detr quant/kdg161_ort.py "$@" ;;
  kdg161-ort-worker) quant quant/kdg161_ort_worker.py "$@" ;;
  kdg161-j) detr kdg161_train.py "$@" ;;
  kdg161-d)
    if [ "${1:-}" = final ]; then
      shift
      export QUANT_PYTHON="${QUANT_PYTHON:-$ROOT/benchmarks/weld_only/.venv_quant/bin/python}"
      quant quant/kdg161_adapt.py final --eval-python "$DETR_PY" "$@"
    else
      detr quant/kdg161_adapt.py "$@"
    fi ;;
  kdg161) exec bash "$HERE/kdg161_workflow.sh" "$@" ;;
  pa18-ort-replay) quant quant/pa18_replay.py "$@" ;;
  ptq-errors) detr quant/paired_int8_errors.py "$@" ;;
  ptq-cohort) detr quant/calib_cohort.py "$@" ;;
  ptq-replay) quant quant/paired_replay.py "$@" ;;
  ptq-trial)  quant quant/ptq_trial.py "$@" ;;
  ptq-timing) quant quant/paired_timing.py "$@" ;;
  ptq-distillation) detr quant/ptq_distillation.py "$@" ;;
  ptq-threshold-transfer) detr quant/ptq_threshold_transfer.py "$@" ;;
  ptq-output-swap) detr quant/ptq_output_swap.py "$@" ;;
  class-prior-trace) detr class_prior_trace.py "$@" ;;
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
  public-data) detr public_data.py "$@" ;;
  legacy)    detr quant/adopt_legacy_run.py "$@" ;;
  train)
    exp="$1"; shift; use_dataset "$exp"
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
    exp="$1"; shift; use_dataset "$exp"
    weights=last; seed=""; run=""; prediction=""; size=""; tiles=""; esf=""; layers=""; queries=""; split=val; args=()
    while [ $# -gt 0 ]; do
      case "$1" in
        --weights) weights="$2"; args+=("$1" "$2"); shift 2 ;;
        --size) size="$2"; args+=("$1" "$2"); shift 2 ;;
        --tiles) tiles="$2"; args+=("$1" "$2"); shift 2 ;;
        --enc-score-fusion) esf="$2"; args+=("$1" "$2"); shift 2 ;;
        --decoder-layers) layers="$2"; args+=("$1" "$2"); shift 2 ;;
        --num-queries) queries="$2"; args+=("$1" "$2"); shift 2 ;;
        --split) split="$2"; args+=("$1" "$2"); shift 2 ;;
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
    elif [ -n "$size" ] || [ -n "$tiles" ] || [ -n "$esf" ] || [ -n "$layers" ] || [ -n "$queries" ]; then
      echo 'evaluate --size/--tiles/--enc-score-fusion/--decoder-layers/--num-queries is implemented for RT-DETR runs only' >&2; exit 2
    else yolo predict_yolo.py --exp "$exp" "${args[@]}"; fi
    tag="$weights"; [ "$tag" = last ] || [ "$tag" = best ] || tag=custom
    [ -z "$size" ] || tag="${tag}_s${size}"   # same name predict_rtdetr.py gives an explicit --size
    [ -z "$tiles" ] || [ "$tiles" = 0 ] || tag="${tag}_tiles${tiles}"   # and --tiles
    [ -z "$esf" ] || tag="${tag}_esf${esf}"   # and --enc-score-fusion (as written on the command line)
    [ -z "$layers" ] || tag="${tag}_L${layers}"   # and --decoder-layers
    [ -z "$queries" ] || tag="${tag}_Q${queries}"   # and --num-queries
    [ "$split" = val ] || tag="${split}_${tag}"   # and --split test (public datasets)
    if [ -n "$prediction" ]; then
      prediction="$(cd "$HERE"; "$DETR_PY" common.py resolve "$prediction")"
      metrics="${prediction%.json}_metrics.json"
    else
      prediction="$run/eval/${tag}_predictions.json"; metrics="$run/eval/${tag}_metrics.json"
    fi
    detr unified_eval.py --predictions "$prediction" --output "$metrics" --split "$split"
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
    exp="$1"; shift; use_dataset "$exp"
    if [ "$(family "$exp")" = rtdetr ]; then detr quant/export_onnx.py --exp "$exp" --check "$@"
    else yolo quant/export_onnx.py --exp "$exp" --check "$@"; fi ;;
  engine)     exp="$1"; shift; use_dataset "$exp"; quant quant/build_engine.py --exp "$exp" "$@" ;;
  quant-eval)
    exp="$1"; shift; use_dataset "$exp"
    quant quant/evaluate_backend.py --exp "$exp" --eval-python "$DETR_PY" "$@"
    run=""; seed=""; backend=""; precision=fp32; split=val; prev=""
    for arg in "$@"; do
      case "$prev" in --run) run="$arg" ;; --seed) seed="$arg" ;; --backend) backend="$arg" ;; --precision) precision="$arg" ;; --split) split="$arg" ;; esac
      prev="$arg"
    done
    if [ -n "$run" ]; then run="$(rundir resolve "$run")"; elif [ -n "$seed" ]; then run="$(rundir rundir "$exp" "$seed")"; fi
    # Export, engine build and backend metrics/latency JSON of the run; engines and predictions stay on the server.
    [ -n "$run" ] && publish_run "$run" "exp(quant): 归档 $(basename "$run") ${backend} ${precision} ${split} 量化评估结果"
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
  score-ranking)
    out="$(rundir outputroot)/summary/score_ranking"; prev=""
    for arg in "$@"; do [ "$prev" = --output ] && out="$(rundir resolve "$arg")"; prev="$arg"; done
    detr score_ranking.py --output "$out" "$@"
    autogit publish --dest "results/rtdetr_vs_yolo26_ranking_$(date +%F)" --source "$out" \
      --message "exp(results): 归档检对框与误检的分数排序" ;;
  feature-focus) detr feature_focus.py "$@" ;;
  query-trace) detr query_trace.py "$@" ;;
  size-class-ap)
    out="$(rundir outputroot)/summary/size_class_ap"; prev=""; args=("$@")
    for arg in "$@"; do [ "$prev" = --output ] && out="$(rundir resolve "$arg")"; prev="$arg"; done
    case " $* " in *" --output "*) ;; *) args+=(--output "$out") ;; esac
    detr size_class_ap.py "${args[@]}"
    autogit publish --dest "results/rtdetr_vs_yolo26_size_class_$(date +%F)" --source "$out" \
      --message "exp(results): 归档按类别 × 尺寸的 AP" ;;
  oracle-ap)
    out=""; prev=""
    for arg in "$@"; do [ "$prev" = --output ] && out="$(rundir resolve "$arg")"; prev="$arg"; done
    [ -n "$out" ] || { echo "oracle-ap: give --output NEW_DIR" >&2; exit 2; }
    detr oracle_ap.py "$@"
    autogit publish --dest "results/rtdetr_vs_yolo26_oracle_ap_$(date +%F)" --source "$out" \
      --message "exp(results): 归档分数修正与框修正的 AP 上限" ;;
  ensemble-ap)
    out=""; prev=""
    for arg in "$@"; do [ "$prev" = --output ] && out="$(rundir resolve "$arg")"; prev="$arg"; done
    [ -n "$out" ] || { echo "ensemble-ap: give --output NEW_DIR" >&2; exit 2; }
    detr ensemble_ap.py "$@"
    autogit publish --dest "results/rtdetr_vs_yolo26_ensemble_ap_$(date +%F)" --source "$out" \
      --message "exp(results): 归档两个运行预测融合后的 AP" ;;
  fp-review)
    out=""; prev=""
    for arg in "$@"; do [ "$prev" = --output ] && out="$(rundir resolve "$arg")"; prev="$arg"; done
    [ -n "$out" ] || { echo "fp-review: give --output NEW_DIR" >&2; exit 2; }
    detr fp_review.py "$@"
    autogit publish --dest "results/rtdetr_vs_yolo26_fp_review_$(date +%F)" --source "$out" \
      --message "exp(results): 归档高分误检核查拼图" ;;
  label-audit)
    out="$(rundir outputroot)/summary/label_audit"; prev=""
    for arg in "$@"; do [ "$prev" = --output ] && out="$(rundir resolve "$arg")"; prev="$arg"; done
    detr label_audit.py --output "$out" "$@"
    autogit publish --dest "results/label_audit_$(date +%F)" --source "$out" \
      --message "exp(results): 归档训练集标注核对结果" ;;
  exclude-images)
    out="$(rundir outputroot)/summary/exclude_images"; prev=""
    for arg in "$@"; do [ "$prev" = --output ] && out="$(rundir resolve "$arg")"; prev="$arg"; done
    detr exclude_images.py --output "$out" "$@"
    autogit publish --dest "results/rtdetr_vs_yolo26_exclude_$(date +%F)" --source "$out" \
      --message "exp(results): 归档剔除指定验证图后的重算 AP" ;;
  stem-fakequant)
    exp="$1"; shift; use_dataset "$exp"
    quant quant/stem_fakequant.py --exp "$exp" "$@" ;;
  stem-stats)
    exp="$1"; shift; use_dataset "$exp"
    quant quant/stem_activations.py --exp "$exp" "$@" ;;
  stem-weights)
    exp="$1"; shift; use_dataset "$exp"
    quant quant/stem_weight_stats.py --exp "$exp" "$@" ;;
  stem-noise)
    exp="$1"; shift; use_dataset "$exp"
    quant quant/stem_noise.py --exp "$exp" "$@" ;;
  gray-split)
    exp="$1"; shift; use_dataset "$exp"
    quant quant/gray_split.py --exp "$exp" "$@" ;;
  bias-correction)
    exp="$1"; shift; use_dataset "$exp"
    quant quant/bias_correction.py --exp "$exp" "$@" ;;
  stem-normalize)
    exp="$1"; shift; use_dataset "$exp"
    quant quant/stem_normalize.py --exp "$exp" "$@" ;;
  stem-cle)  # #195: cross-layer equalization of the stem (DFQ baseline)
    exp="$1"; shift; use_dataset "$exp"
    quant quant/stem_cle.py --exp "$exp" "$@" ;;
  contrast-data)  # #195: DETR_DATASET=<variant> bash run.sh contrast-data (quant env: OpenCV for he/clahe)
    quant public_data.py contrast "$@" ;;
  contrast-stats)  # #195: contrast-stats <EXP> --domains <levels>: rho of each test-image level (no model)
    exp="$1"; shift; use_dataset "$exp"
    detr quant/contrast_bins.py stats "$@"
    autogit publish --dest "results/rtdetr_vs_yolo26_contrast195_$(date +%F)" \
      --source "$ROOT/outputs/rtdetr_vs_yolo26/contrast195" --message "exp(results): 归档 #195 各对比度档位的图像统计" ;;
  contrast-bins|contrast-sqnr)  # #195: INT8 loss and stem SQNR per natural-contrast bin of the unmodified images
    exp="$1"; shift; use_dataset "$exp"
    if [ "$cmd" = contrast-bins ]; then detr quant/contrast_bins.py ap --exp "$exp" "$@"
    else quant quant/contrast_bins.py sqnr --exp "$exp" "$@"; fi
    seed=""; prev=""
    for arg in "$@"; do [ "$prev" = --seed ] && seed="$arg"; prev="$arg"; done
    if [ -n "$seed" ]; then
      publish_run "$(rundir rundir "$exp" "$seed")" "exp(quant): 归档 ${exp}_s${seed} 天然对比度分组结果（${cmd}）"
    fi ;;
  coco-contrast)  # #195: COCO checkpoints under test-time contrast (quant/coco_contrast.py)
    export DETR_DATASET=neu_det  # pipeline.py's 640 canvas; no NEU-DET file is read
    sub="${1:-}"; model=""; prev=""
    for arg in "$@"; do [ "$prev" = --model ] && model="$arg"; prev="$arg"; done
    case "$sub" in
      export) if [ "$model" = rtdetr-r18 ]; then detr quant/coco_contrast.py "$@"; else yolo quant/coco_contrast.py "$@"; fi ;;
      report) quant quant/coco_contrast.py "$@"
              autogit publish --dest "results/rtdetr_vs_yolo26_coco_contrast_$(date +%F)" \
                --source "$ROOT/outputs/rtdetr_vs_yolo26/COCO-contrast/report" \
                --message "exp(results): 归档 COCO 测试时对比度与 INT8 实验（#195）" ;;
      *) quant quant/coco_contrast.py --eval-python "$DETR_PY" "$@" ;;
    esac ;;
  stage-timing|fp32-gap)
    exp="$1"; shift; use_dataset "$exp"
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
  recheck)
    sub="${1:-}"; shift || true
    case "$sub" in
      predict)
        exp=""; prev=""
        for arg in "$@"; do [ "$prev" = --exp ] && exp="$arg"; prev="$arg"; done
        [ -n "$exp" ] || { echo 'recheck predict needs --exp (and --seed)' >&2; exit 2; }
        # GPU passes only; raw arrays stay on the server and are scored by `recheck evaluate`.
        if [ "$(family "$exp")" = rtdetr ]; then detr recheck_predict.py "$@"; else yolo recheck_predict.py "$@"; fi ;;
      evaluate)
        out=""; prev=""
        for arg in "$@"; do [ "$prev" = --output ] && out="$(rundir resolve "$arg")"; prev="$arg"; done
        [ -n "$out" ] || { echo 'recheck evaluate: give --output DIR (the predict directory)' >&2; exit 2; }
        detr recheck_eval.py "$@"
        if [ -f "$out/summary/SMOKE" ]; then echo 'recheck: --limit smoke run, summary not archived'; exit 0; fi
        autogit publish --dest "results/rtdetr_vs_yolo26_recheck_$(date +%F)" --source "$out/summary" \
          --message "exp(results): 归档复检探针（V4E 与 CR 弱响应区域复检）" ;;
      *) echo 'usage: run.sh recheck predict|evaluate ...' >&2; exit 2 ;;
    esac ;;
  quant-table)
    detr quant/summarize_quant.py --runs "$@"
    autogit publish --dest "results/rtdetr_vs_yolo26_quant_$(date +%F)" \
      --source "$(rundir outputroot)/summary/quant_table.md" --source "$(rundir outputroot)/summary/quant_table.json" \
      --message "exp(quant): 归档量化汇总表" ;;
  *) sed -n '2,16p' "$0"; exit 1 ;;
esac

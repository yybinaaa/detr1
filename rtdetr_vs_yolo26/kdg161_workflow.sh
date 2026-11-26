#!/usr/bin/env bash
# Each stage uses a new directory. The outer shell can continue independent stages after a failure.
set -euo pipefail
if [[ $# != 2 || "$1" == --help ]]; then
  echo "usage: bash rtdetr_vs_yolo26/run.sh kdg161 {prepare|ab|c|d|intervals|all} NEW_REPORT_ROOT"
  [[ "${1:-}" == --help ]] && exit 0
  exit 2
fi
phase="$1"
out="$2"
here="$(cd -- "$(dirname -- "$0")" && pwd)"
run="$here/run.sh"
root="${DETR_ROOT:-/home/seu/Desktop/detr}"
py="${DETR_PYTHON:-$root/benchmarks/.venv/bin/python}"
export QUANT_PYTHON="${QUANT_PYTHON:-$root/benchmarks/weld_only/.venv_quant/bin/python}"
export DETR_SPLIT_MANIFEST="${DETR_SPLIT_MANIFEST:-$root/rtdetr_vs_yolo26/split/split_manifest.json}"
# Keep the execution checkout pinned. The server archives verified results in its publication checkout.
export AUTOGIT=0
case "$phase" in prepare|ab|c|d|intervals|all) ;; *) echo "Unknown stage $phase" >&2; exit 2 ;; esac
if [[ "$phase" == all ]]; then
  bash "$0" prepare "$out"
  failed=0
  ab_complete=0
  if bash "$0" ab "$out"; then ab_complete=1; else failed=1; fi
  bash "$0" c "$out" || failed=1
  if (( ab_complete )); then bash "$0" d "$out" || failed=1; fi
  bash "$0" intervals "$out" || failed=1
  exit "$failed"
fi
if [[ "$phase" == prepare ]]; then
  mkdir -- "$out"
  out="$(cd -- "$out" && pwd)"
  mkdir -- "$out/logs"
  git -C "$here" rev-parse HEAD > "$out/implementation.sha"
else
  out="$(cd -- "$out" && pwd)"
  [[ "$(git -C "$here" rev-parse HEAD)" == "$(cat "$out/implementation.sha")" ]]
fi
invoke() {
  local label="$1" log rc
  shift
  log="$(mktemp "$out/logs/$label-XXXXXX")"
  printf '%q ' bash "$run" "$@" > "$log.command"
  printf '\n' >> "$log.command"
  if bash "$run" "$@" > "$log" 2>&1; then rc=0; else rc=$?; fi
  printf '%s\n' "$rc" > "$log.rc"
  echo "$label rc=$rc  $log"
  if (( rc != 0 )); then tail -n 12 "$log" >&2; fi
  return "$rc"
}
workspace_args=()
field_args=()
if [[ -n "${KDG161_WORKPIECES:-}" ]]; then workspace_args=(--workpieces "$KDG161_WORKPIECES"); fi
if [[ -n "${KDG161_FIELD_COCO:-}" || -n "${KDG161_FIELD_IMAGES:-}" ]]; then
  field_args=(--field-coco "${KDG161_FIELD_COCO:?missing field COCO}" --field-images "${KDG161_FIELD_IMAGES:?missing field images}")
fi
if [[ "$phase" == prepare ]]; then
  invoke bootstrap-plan kdg161-stats register --output "$out/bootstrap" "${workspace_args[@]}"
  invoke ort-plan kdg161-ort plan --output "$out/C-plan"
  invoke preregistration kdg161-stats seal --root "$out"
  exit 0
fi
invoke verify-preregistration kdg161-stats verify --root "$out"

case "$phase" in
  ab)
    invoke offline kdg161-offline --output "$out/A" "${workspace_args[@]}"
    invoke online kdg161-online --offline "$out/A" --output "$out/B" "${workspace_args[@]}" "${field_args[@]}" ;;
  c)
    rc=0
    invoke ort-full kdg161-ort run --plan "$out/C-plan/plan.json" --output "$out/C" || rc=$?
    "$py" -c 'import json,sys; s=json.load(open(sys.argv[1])); rc=int(sys.argv[2]); sys.exit(0 if rc in (0,1) and s["complete"] is True and s["strict_rc"]==rc else 2)' "$out/C/summary.json" "$rc" ;;
  d)
    invoke train-gate kdg161-d gate --offline "$out/A" --online "$out/B" --output "$out/D-gate"
    enabled="$("$py" -c 'import json,sys; print(int(json.load(open(sys.argv[1]))["eligible"]))' "$out/D-gate/decision.json")"
    if [[ "$enabled" == 0 ]]; then echo "D not eligible: $out/D-gate/decision.json"; exit 0; fi
    invoke native-zero kdg161-j zero --output "$out/D-zero"
    invoke original-views kdg161-j views --exp KDG18 --output "$out/D-views/KDG18"
    for model in KDG161-J0 KDG161-J25 KDG161-J50; do
      invoke "$model-train" train "$model" --seed 42 --batch-size 6
      invoke "$model-views" kdg161-j views --exp "$model" --step 3000 --output "$out/D-views/$model"
      invoke "$model-midpoint" kdg161-j views --exp "$model" --step 1500 --output "$out/D-midpoint/$model"
    done
    invoke train-screen kdg161-d screen --gate "$out/D-gate/decision.json" --views "$out/D-views" --output "$out/D-screen"
    winner="$("$py" -c 'import json,sys; print(json.load(open(sys.argv[1]))["winner"] or "")' "$out/D-screen/screen.json")"
    if [[ -z "$winner" ]]; then echo "No eligible J model"; exit 0; fi
    case "$winner" in KDG161-J25|KDG161-J50) ;; *) echo 'Invalid winner' >&2; exit 2 ;; esac
    job="$root/outputs/rtdetr_vs_yolo26/${winner}_s42"
    if [[ -e "$job/quant/export.json" || -e "$job/quant/int8.engine" || -e "$job/quant/fp16.engine" ]]; then
      echo "Existing deployment for $winner; preserve it and resume from verified receipts" >&2; exit 2
    fi
    invoke export-reference kdg161-j bind-export --run "$job" --views "$out/D-views/$winner"
    invoke export export "$winner" --seed 42 --weights "$job/step_003000.pth"
    invoke verify-fp32 quant-eval "$winner" --seed 42 --backend onnxruntime --precision fp32
    for precision in fp16 int8; do
      opts=()
      if [[ "$precision" == int8 ]]; then opts=(--calib-list "$root/rtdetr_vs_yolo26/quant/calib_images.txt" --calibrator entropy2); fi
      invoke "build-$precision" engine "$winner" --seed 42 --precision "$precision" "${opts[@]}"
      for view in default pil_draft; do
        invoke "evaluate-$precision-$view" quant-eval "$winner" --seed 42 --backend tensorrt --precision "$precision" --preprocess "$view"
      done
    done
    invoke final kdg161-d final --screen "$out/D-screen/screen.json" --output "$out/D-final" "${workspace_args[@]}" "${field_args[@]}" ;;
  intervals)
    any=0
    for stream in A C D-screen/default D-screen/pil_draft D-final; do
      if [[ ! -f "$out/$stream/stats_inputs.json" ]]; then continue; fi
      reference=default
      case "$stream" in C) reference=T0 ;; D-screen/*) reference=KDG18 ;; esac
      label="${stream//\//-}"
      invoke "ci-$label" kdg161-stats intervals --registration "$out/bootstrap" --inputs "$out/$stream/stats_inputs.json" --reference "$reference" --output "$out/ci-$label"
      any=1
    done
    [[ "$any" == 1 ]] ;;
esac

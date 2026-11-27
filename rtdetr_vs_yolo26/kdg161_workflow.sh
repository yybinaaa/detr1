#!/usr/bin/env bash
# Each stage uses a new directory. The outer shell can continue independent stages after a failure.
set -euo pipefail
# D (decode-adaptation training) was cancelled by the user before its gate was evaluated (#161, 2026-11-27):
# the d stage and b-retry only record the gate for reference and never train.
if [[ "${1:-}" == --help || ( "${1:-}" == b-retry && $# != 3 ) || ( "${1:-}" != b-retry && $# != 2 ) ]]; then
  echo "usage: bash rtdetr_vs_yolo26/run.sh kdg161 {prepare|ab|c|d|intervals|all} NEW_REPORT_ROOT"
  echo "       bash rtdetr_vs_yolo26/run.sh kdg161 b-retry EXISTING_REPORT_ROOT NAME   (new B-NAME, D-gate-NAME)"
  [[ "${1:-}" == --help ]] && exit 0
  exit 2
fi
phase="$1"
out="$2"
retry="${3:-}"
here="$(cd -- "$(dirname -- "$0")" && pwd)"
run="$here/run.sh"
root="${DETR_ROOT:-/home/seu/Desktop/detr}"
py="${DETR_PYTHON:-$root/benchmarks/.venv/bin/python}"
export QUANT_PYTHON="${QUANT_PYTHON:-$root/benchmarks/weld_only/.venv_quant/bin/python}"
export DETR_SPLIT_MANIFEST="${DETR_SPLIT_MANIFEST:-$root/rtdetr_vs_yolo26/split/split_manifest.json}"
# Keep the execution checkout pinned. The server archives verified results in its publication checkout.
export AUTOGIT=0
case "$phase" in prepare|ab|c|d|intervals|all|b-retry) ;; *) echo "Unknown stage $phase" >&2; exit 2 ;; esac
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
elif [[ "$phase" == b-retry ]]; then
  # Re-run only B (and record the D gate) in an existing report root after the B path fix. The sealed
  # implementation.sha stays as it is; the code under rtdetr_vs_yolo26/ may differ from it only in the fix.
  out="$(cd -- "$out" && pwd)"
  [[ "$retry" =~ ^[A-Za-z0-9_]+$ ]] || { echo "NAME must be alphanumeric" >&2; exit 2; }
  sealed="$(cat "$out/implementation.sha")"
  head="$(git -C "$here" rev-parse HEAD)"
  allowed='^rtdetr_vs_yolo26/(quant/kdg158_deploy\.py|kdg161_workflow\.sh|tests/.*|.*\.md)$'
  changed="$(git -C "$here" diff --name-only "$sealed" "$head" -- "$here")"
  unexpected="$(printf '%s\n' "$changed" | grep -Ev "$allowed" | grep -v '^$' || true)"
  if [[ -n "$unexpected" ]]; then
    printf 'Code differs from the sealed %s beyond the B fix:\n%s\n' "$sealed" "$unexpected" >&2
    exit 2
  fi
  for done_stage in A/summary.json C/summary.json preregistration.json; do
    [[ -f "$out/$done_stage" ]] || { echo "Missing $out/$done_stage" >&2; exit 2; }
  done
  for new_dir in "B-$retry" "D-gate-$retry"; do
    [[ ! -e "$out/$new_dir" ]] || { echo "$out/$new_dir exists; choose another NAME" >&2; exit 2; }
  done
  "$py" - "$out/retry-$retry.json" "$sealed" "$head" "$changed" <<'PY'
import json, sys
path, sealed, head, changed = sys.argv[1:5]
with open(path, "x", encoding="utf-8") as f:
    json.dump({"stage": "B retry after the online path fix", "sealed_implementation": sealed,
               "retry_implementation": head, "changed_files": [x for x in changed.splitlines() if x],
               "reused": ["A", "C", "bootstrap", "C-plan", "preregistration", "intervals of A and C"],
               "first_failure_kept": "B", "D": "cancelled by user decision on 2026-11-27 before evaluation"},
              f, indent=2)
PY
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

record_d_cancelled() {  # $1 gate directory: decision.json written by kdg161-d gate (reference only)
  "$py" - "$1/decision.json" "$out/D-cancelled-$(basename "$1").json" <<'PY'
import json, sys
gate, path = sys.argv[1:3]
decision = json.load(open(gate))
with open(path, "x", encoding="utf-8") as f:
    json.dump({"status": "cancelled", "decided": "2026-11-27, user, before the gate was evaluated",
               "reason": "the fast decodes do not lose AP; the A gate fails for default itself; the training "
                         "would address 1-3 spatter boxes on the reused 349-image validation set",
               "gate": gate, "gate_eligible": decision.get("eligible"), "trainings": 0}, f, indent=2)
PY
  echo "D cancelled; gate recorded in $1/decision.json"
}

case "$phase" in
  ab)
    invoke offline kdg161-offline --output "$out/A" "${workspace_args[@]}"
    invoke online kdg161-online --offline "$out/A" --output "$out/B" "${workspace_args[@]}" "${field_args[@]}" ;;
  c)
    rc=0
    invoke ort-full kdg161-ort run --plan "$out/C-plan/plan.json" --output "$out/C" || rc=$?
    "$py" -c 'import json,sys; s=json.load(open(sys.argv[1])); rc=int(sys.argv[2]); sys.exit(0 if rc in (0,1) and s["complete"] is True and s["strict_rc"]==rc else 2)' "$out/C/summary.json" "$rc" ;;
  b-retry)
    invoke "online-$retry" kdg161-online --offline "$out/A" --output "$out/B-$retry" "${workspace_args[@]}" "${field_args[@]}"
    invoke "train-gate-$retry" kdg161-d gate --offline "$out/A" --online "$out/B-$retry" --output "$out/D-gate-$retry"
    record_d_cancelled "$out/D-gate-$retry" ;;
  d)
    invoke train-gate kdg161-d gate --offline "$out/A" --online "$out/B" --output "$out/D-gate"
    record_d_cancelled "$out/D-gate" ;;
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

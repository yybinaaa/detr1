#!/usr/bin/env bash
# One detached process owns this run. Interleave with other owners of the shared GPU lock.
set -euo pipefail
ulimit -c 0
: "${DETR_ROOT:?isolated runtime directory}" "${DETR_PYTHON:?Python for evaluation}"
: "${QUANT_PYTHON:?TensorRT Python}" "${GPU_QUEUE_LOCK:?shared GPU lock}"
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$DETR_ROOT" && pwd)
[[ -d "$root/runs" ]]
state_dir="$root/queue"
mkdir -p "$state_dir"
exec 7>>"$state_dir/queue.lock"
flock -n 7 || exit 73
export AUTOGIT=0 AUTOGIT_PUSH=0 PYTHONDONTWRITEBYTECODE=1
unset DETR_DATASET DETR_SPLIT_MANIFEST
status() {
    printf '%s %s\n' "$(date -Is)" "$*" | tee "$state_dir/status.tmp"
    mv "$state_dir/status.tmp" "$state_dir/status"
}
trap 'status exit "$?"' EXIT
if [[ $# == 0 ]]; then set -- p20 p21 p22 p23; fi
failed=0
for phase in "$@"; do
    case "$phase" in p20|p21|p22|p23) ;; *) exit 2 ;; esac
    for exp in NEUC050-R18A NEU-KDG18; do
        status waiting "$phase" "$exp"
        exec 8>>"$GPU_QUEUE_LOCK"
        while true; do
            flock 8
            pids=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)
            [[ -z "$pids" ]] && break
            flock -u 8
            sleep 30
        done
        [[ $(df -Pk "$root" | awk 'NR==2 {print $4}') -ge 16777216 ]] || exit 75
        status running "$phase" "$exp"
        if DETR_DATASET=$([[ "$exp" == NEUC050-R18A ]] && echo neu_det_c050 || echo neu_det) \
            "$DETR_PYTHON" -Bu "$here/gray_p2.py" run --root "$root/runs" --phase "$phase" --exp "$exp"; then
            status done "$phase" "$exp"
        else
            code=$?
            status failed "$phase" "$exp" "$code"
            failed=1
        fi
        flock -u 8
        exec 8>&-
    done
done
exit "$failed"

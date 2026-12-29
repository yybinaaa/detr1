#!/usr/bin/env bash
# Wait on the predecessor once. Hold the common GPU lock for one recipe at a time.
set -euo pipefail
ulimit -c 0
: "${DETR_ROOT:?isolated runtime}" "${DETR_PYTHON:?evaluation Python}"
: "${QUANT_PYTHON:?TensorRT Python}" "${GPU_QUEUE_LOCK:?shared GPU lock}"
root=$(cd "$DETR_ROOT" && pwd)
here=$(cd "$(dirname "$0")" && pwd)
[[ -d "$root/runs" && -f "$GPU_QUEUE_LOCK" ]]
state="$root/queue"
mkdir -p "$state"
exec 7>>"$state/queue.lock"
flock -n 7 || exit 73
export AUTOGIT=0 AUTOGIT_PUSH=0 PYTHONDONTWRITEBYTECODE=1
unset DETR_DATASET DETR_SPLIT_MANIFEST
status() {
    printf '%s %s\n' "$(date -Is)" "$*" | tee "$state/status.tmp"
    mv "$state/status.tmp" "$state/status"
}
trap 'status exit "$?"' EXIT
if [[ $# == 0 ]]; then set -- p24 p25 p26; fi
for phase in "$@"; do
    case "$phase" in p24|p25|p26|p27|p28|p29|p3[0-8]|p4[0-8]|p5[0-8]|p6[0-8]|p7[0-8]|p8[0-8]|p9[0-8]|p10[0-8]|p11[0-8]|p12[0-8]|p13[0-8]|p14[0-8]|p15[0-8]|p16[0-8]|p17[0-8]|p18[0-8]|p19[0-8]|p20[0-8]|p21[0-6]) ;; *) exit 2 ;; esac
done
if [[ -n "${PREVIOUS_RUNNER_LOCK:-}" ]]; then
    [[ -f "$PREVIOUS_RUNNER_LOCK" ]]
    status waiting-predecessor
    exec 9<"$PREVIOUS_RUNNER_LOCK"
    flock 9
    exec 9<&-
fi
failed=0
for phase in "$@"; do
    cpu_only=0
    case "$phase" in
        p216) driver="$here/gray_weld_teacher.py"; cpu_only=1 ;;
        p215) driver="$here/gray_weld_residual.py"; cpu_only=1 ;;
        p214) driver="$here/gray_weld_contrast.py" ;;
        p213) driver="$here/gray_weld_paired_ap.py"; cpu_only=1 ;;
        p21[0-2]) driver="$here/gray_guard_alignment.py"; cpu_only=1 ;;
        p20[6-8]) driver="$here/gray_guard_model_coverage.py"; cpu_only=1 ;;
        p20[3-5]) driver="$here/gray_guard_seed_coverage.py"; cpu_only=1 ;;
        p20[0-2]) driver="$here/gray_guard_unlabeled.py"; cpu_only=1 ;;
        p19[6-8]) driver="$here/gray_guard_joint_coverage.py"; cpu_only=1 ;;
        p19[3-5]) driver="$here/gray_guard_replacement.py"; cpu_only=1 ;;
        p19[0-2]) driver="$here/gray_guard_alternatives.py"; cpu_only=1 ;;
        p18[6-8]) driver="$here/gray_guard_box_iou.py"; cpu_only=1 ;;
        p18[3-5]) driver="$here/gray_guard_overlap.py"; cpu_only=1 ;;
        p18[0-2]) driver="$here/gray_guard_burden.py"; cpu_only=1 ;;
        p17[6-8]) driver="$here/gray_guard_single.py"; cpu_only=1 ;;
        p17[3-5]) driver="$here/gray_guard_reserve.py"; cpu_only=1 ;;
        p17[0-2]) driver="$here/gray_guard_transition.py"; cpu_only=1 ;;
        p16[6-8]) driver="$here/gray_guard_triad.py"; cpu_only=1 ;;
        p16[3-5]) driver="$here/gray_guard_scope.py"; cpu_only=1 ;;
        p16[0-2]) driver="$here/gray_guard_scale.py"; cpu_only=1 ;;
        p15[6-8]) driver="$here/gray_guard_rerank.py"; cpu_only=1 ;;
        p15[3-5]) driver="$here/gray_guard_misses.py"; cpu_only=1 ;;
        p15[0-2]) driver="$here/gray_guard_boundary.py"; cpu_only=1 ;;
        p14[6-8]) driver="$here/gray_guard_vote.py"; cpu_only=1 ;;
        p14[3-5]) driver="$here/gray_guard_crossing.py"; cpu_only=1 ;;
        p14[0-2]) driver="$here/gray_guard_geometry.py"; cpu_only=1 ;;
        p13[6-8]) driver="$here/gray_guard_swap.py"; cpu_only=1 ;;
        p13[3-5]) driver="$here/gray_guard_identity.py"; cpu_only=1 ;;
        p13[0-2]) driver="$here/gray_guard_strata.py"; cpu_only=1 ;;
        p12[6-8]) driver="$here/gray_guard_seed.py"; cpu_only=1 ;;
        p12[3-5]) driver="$here/gray_guard_rank.py"; cpu_only=1 ;;
        p12[0-2]) driver="$here/gray_guard_route.py"; cpu_only=1 ;;
        p11[6-8]) driver="$here/gray_guard_refit.py"; cpu_only=1 ;;
        p11[3-5]) driver="$here/gray_guard_froc.py"; cpu_only=1 ;;
        p11[0-2]) driver="$here/gray_guard_ap.py"; cpu_only=1 ;;
        p10[6-8]) driver="$here/gray_stem_guard.py" ;;
        p10[3-5]) driver="$here/gray_band_coverage.py"; cpu_only=1 ;;
        p10[0-2]) driver="$here/gray_band_refit.py"; cpu_only=1 ;;
        p9[6-8]) driver="$here/gray_band_ceiling.py"; cpu_only=1 ;;
        p9[3-5]) driver="$here/gray_band_froc.py"; cpu_only=1 ;;
        p9[0-2]) driver="$here/gray_band_ap.py"; cpu_only=1 ;;
        p8[6-8]) driver="$here/gray_train_band.py" ;;
        p8[3-5]) driver="$here/gray_hit_transfer.py"; cpu_only=1 ;;
        p8[0-2]) driver="$here/gray_contrast_gate.py"; cpu_only=1 ;;
        p7[6-8]) driver="$here/gray_class_floor.py"; cpu_only=1 ;;
        p7[3-5]) driver="$here/gray_class_budget.py"; cpu_only=1 ;;
        p7[0-2]) driver="$here/gray_froc.py"; cpu_only=1 ;;
        p6[6-8]) driver="$here/gray_refit_bootstrap.py"; cpu_only=1 ;;
        p6[3-5]) driver="$here/gray_cutoff_transfer.py"; cpu_only=1 ;;
        p6[0-2]) driver="$here/gray_operating_point.py"; cpu_only=1 ;;
        p5[6-8]) driver="$here/gray_paired_ap.py"; cpu_only=1 ;;
        p5[3-5]) driver="$here/gray_contrast_shift.py" ;;
        p3[3-8]|p4[0-8]|p5[0-2]) driver="$here/gray_midpoint.py" ;;
        p3*) driver="$here/gray_steps.py" ;;
        *) driver="$here/gray_transfer.py" ;;
    esac
    plan=$("$DETR_PYTHON" -Bu "$driver" plan --phase "$phase")
    [[ -n "$plan" ]]
    while read -r exp dataset; do
        if [[ "$phase" == p214 ]]; then
            cpu_only=0
            if [[ "$exp" == WELDCON ]]; then cpu_only=1; fi
            [[ $(df -Pk "$root" | awk 'NR==2 {print $4}') -ge 17301504 ]] || exit 75
        fi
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
        env_args=("DETR_DATASET=$dataset")
        # Synchronize with the GPU queue at handoff, then free it for other jobs.
        if (( cpu_only )); then
            flock -u 8
            exec 8>&-
            env_args+=(CUDA_VISIBLE_DEVICES=)
        fi
        status running "$phase" "$exp"
        if env "${env_args[@]}" "$DETR_PYTHON" -Bu "$driver" run --phase "$phase" --exp "$exp" </dev/null; then
            status done "$phase" "$exp"
        else
            code=$?
            status failed "$phase" "$exp" "$code"
            failed=1
        fi
        if (( ! cpu_only )); then
            flock -u 8
            exec 8>&-
        fi
    done <<< "$plan"
done
exit "$failed"

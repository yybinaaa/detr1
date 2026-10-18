#!/usr/bin/env bash
# D-FINE 焊缝实验入口（服务器）：
#   bash dfine_weld/run.sh setup-env                                  建 benchmarks/.venv_dfine
#   bash dfine_weld/run.sh weights                                    下载并校验 COCO 预训练权重
#   bash dfine_weld/run.sh train D1|D2|D3|G1|G2|G3|G4|G5|G6|M1|M2|P1..P10 --seed N [--resume] [-- <train.py 额外参数>]
#   bash dfine_weld/run.sh evaluate D1|D2|D3|G1|G2|G3|G4|G5|G6|M1|M2|P1..P10 --seed N [--weights last|best] [<predict_dfine.py 额外参数>]
# D1 = D-FINE-L 官方损失（FDR + GO-LSD 自蒸馏），D2 = 去掉 GO-LSD（loss_ddf 置 0），
# D3 = D2 + 60 轮、第 40 轮降学习率、最后 6 轮关闭强增强。
# G1 = D3 + GO-LSD（loss_ddf 1.5），G2 = D3 + GO-LSD（loss_ddf 3.0），G3 = D3 + GO-LSD（loss_ddf 0.5）。
# G4、G5 = G1 的蒸馏温度从 5 改为 2、10。G6 = D1 + GO-LSD 加到 3.0（120 轮）。
# M1、M2 = D2、D1 关掉全局最优匹配（use_go_indices False），20 轮早停。
# P1–P10 = D1 只改一个参数，20 轮早停，见 research_reviews/drafts/dfine_param_plan_2026-10-18/plan.md。
# 输出目录 outputs/dfine_weld/<EXP>_s<seed>；结果由 scripts/autogit.py 归档到 results/runs/dfine_weld/。
set -euo pipefail
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd -- "$HERE/.." && pwd)"
WELD="$REPO/benchmarks/weld_only"
DFINE="$REPO/repos/d_fine"
ROOT="${DETR_ROOT:-/home/seu/Desktop/detr}"
DETR_PY="${DETR_PYTHON:-$ROOT/benchmarks/.venv/bin/python}"
DFINE_PY="${DFINE_PYTHON:-$ROOT/benchmarks/.venv_dfine/bin/python}"
OUT="$ROOT/outputs/dfine_weld"
LOGS="$ROOT/logs/dfine_weld"

WEIGHTS_URL=https://github.com/Peterande/storage/releases/download/dfinev1.0/dfine_l_coco.pth
WEIGHTS="$ROOT/weights/dfine_l_coco.pth"
WEIGHTS_SHA256=f1d76b20c06610e03fa833ac9524337635e5e74204f22f4f8721174f19303d78

# SKIP_ENV=1 DETR_PYTHON=... DFINE_PYTHON=... 只用于离开服务器的测试
env_sh() { [ -n "${SKIP_ENV:-}" ] || source "$WELD/env.sh"; }
dfine_train() { ( env_sh; cd "$DFINE"; exec "$DFINE_PY" -u train.py "$@" ); }
dfine_py() { ( env_sh; cd "$HERE"; exec "$DFINE_PY" -u "$HERE/$1" "${@:2}" ); }
detr_eval() { ( env_sh; cd "$REPO/rtdetr_vs_yolo26"; exec "$DETR_PY" -u unified_eval.py "$@" ); }

autogit() { [ -f "$REPO/scripts/autogit.py" ] || return 0; python3 "$REPO/scripts/autogit.py" "$@" || true; }
publish_run() {  # <run dir> <commit message>
  local run="$1" name sources; name="$(basename "$1")"
  [ -d "$run" ] || return 0
  sources=(--source "$run")
  [ -f "$LOGS/${name}_console.log" ] && sources+=(--source "$LOGS/${name}_console.log=console.log")
  autogit publish --dest "results/runs/dfine_weld/$name" "${sources[@]}" --message "$2"
}

config_of() {
  case "$1" in
    D1) echo "$HERE/configs/dfine_l_weld.yml" ;;
    D2) echo "$HERE/configs/dfine_l_weld_no_golsd.yml" ;;
    D3) echo "$HERE/configs/dfine_l_weld_no_golsd_e60.yml" ;;
    G1) echo "$HERE/configs/dfine_l_weld_e60_golsd.yml" ;;
    G2) echo "$HERE/configs/dfine_l_weld_e60_golsd_w3.yml" ;;
    G3) echo "$HERE/configs/dfine_l_weld_e60_golsd_w05.yml" ;;
    G4) echo "$HERE/configs/dfine_l_weld_e60_golsd_t2.yml" ;;
    G5) echo "$HERE/configs/dfine_l_weld_e60_golsd_t10.yml" ;;
    G6) echo "$HERE/configs/dfine_l_weld_golsd_w3.yml" ;;
    M1) echo "$HERE/configs/dfine_l_weld_no_go_no_golsd.yml" ;;
    M2) echo "$HERE/configs/dfine_l_weld_no_go.yml" ;;
    P1) echo "$HERE/configs/dfine_l_weld_p1_lr_half.yml" ;;
    P2) echo "$HERE/configs/dfine_l_weld_p2_wd5e-4.yml" ;;
    P3) echo "$HERE/configs/dfine_l_weld_p3_enc_dropout.yml" ;;
    P4) echo "$HERE/configs/dfine_l_weld_p4_vfl2.yml" ;;
    P5) echo "$HERE/configs/dfine_l_weld_p5_cost_class4.yml" ;;
    P6) echo "$HERE/configs/dfine_l_weld_p6_queries500.yml" ;;
    P7) echo "$HERE/configs/dfine_l_weld_p7_denoising200.yml" ;;
    P8) echo "$HERE/configs/dfine_l_weld_p8_reg_scale8.yml" ;;
    P9) echo "$HERE/configs/dfine_l_weld_p9_fgl03.yml" ;;
    P10) echo "$HERE/configs/dfine_l_weld_p10_no_zoomout.yml" ;;
    *) echo "未知实验 $1（可选 D1、D2、D3、G1、G2、G3、G4、G5、G6、M1、M2、P1–P10）" >&2; return 2 ;;
  esac
}
check_weights() {
  echo "$WEIGHTS_SHA256  $WEIGHTS" | sha256sum -c --status \
    || { echo "权重缺失或校验失败：$WEIGHTS，先运行 bash dfine_weld/run.sh weights" >&2; exit 1; }
}

cmd="${1:-}"; shift || true
case "$cmd" in
  setup-env) bash "$HERE/setup_env.sh" ;;
  weights)
    if [ -f "$WEIGHTS" ] && echo "$WEIGHTS_SHA256  $WEIGHTS" | sha256sum -c --status; then echo "OK      $WEIGHTS"; exit 0; fi
    mkdir -p "$(dirname "$WEIGHTS")"
    curl -L --fail --retry 3 --connect-timeout 20 --max-time 1800 "$WEIGHTS_URL" -o "$WEIGHTS.part"
    echo "$WEIGHTS_SHA256  $WEIGHTS.part" | sha256sum -c -
    mv "$WEIGHTS.part" "$WEIGHTS"
    echo "FETCHED $WEIGHTS" ;;
  train)
    exp="${1:?train 需要实验名 D1 或 D2}"; shift
    cfg="$(config_of "$exp")"; seed=""; resume=0; extra=()
    while [ $# -gt 0 ]; do
      case "$1" in
        --seed) seed="$2"; shift 2 ;;
        --resume) resume=1; shift ;;
        --) shift; extra=("$@"); break ;;
        *) echo "未知参数 $1" >&2; exit 2 ;;
      esac
    done
    [ -n "$seed" ] || { echo 'train 需要 --seed' >&2; exit 2; }
    run="$OUT/${exp}_s${seed}"; name="$(basename "$run")"
    if [ "$resume" = 1 ]; then
      [ -f "$run/last.pth" ] || { echo "没有可续训的 $run/last.pth" >&2; exit 1; }
      init=(-r "$run/last.pth")
    else
      # 不覆盖已有结果；重跑请先把旧目录改名
      [ ! -e "$run/last.pth" ] && [ ! -e "$run/log.txt" ] || { echo "$run 已有训练结果；续训加 --resume" >&2; exit 1; }
      check_weights
      init=(-t "$WEIGHTS")
    fi
    # 带额外参数的调试运行只做快照，不归档
    publish=1; [ ${#extra[@]} -eq 0 ] || publish=0
    mkdir -p "$run" "$LOGS"
    autogit snapshot --label "dfine_weld $exp" --output "$run"
    console="$LOGS/${name}_console.log"; [ "$publish" = 1 ] || console=/dev/null
    # --use-amp 必须显式传：train.py 会把未给出的 store_true 参数当作 False 覆盖配置里的 use_amp
    code=0
    dfine_train -c "$cfg" "${init[@]}" --use-amp --seed "$seed" --output-dir "$run" "${extra[@]}" \
      2>&1 | tee -a "$console" || code=$?
    if [ "$code" = 0 ] && [ "$publish" = 1 ]; then
      publish_run "$run" "exp(dfine): 归档 $name 训练结果"
    fi
    exit "$code" ;;
  evaluate)
    exp="${1:?evaluate 需要实验名 D1 或 D2}"; shift
    cfg="$(config_of "$exp")"; seed=""; weights=last; extra=()
    while [ $# -gt 0 ]; do
      case "$1" in
        --seed) seed="$2"; shift 2 ;;
        --weights) weights="$2"; shift 2 ;;
        *) extra+=("$1"); shift ;;
      esac
    done
    [ -n "$seed" ] || { echo 'evaluate 需要 --seed' >&2; exit 2; }
    case "$weights" in last|best) ;; *) echo '--weights 只能是 last 或 best' >&2; exit 2 ;; esac
    run="$OUT/${exp}_s${seed}"; name="$(basename "$run")"
    prediction="$run/eval/${weights}_predictions.json"; metrics="$run/eval/${weights}_metrics.json"
    dfine_py predict_dfine.py --config "$cfg" --run "$run" --weights "$weights" --exp "$exp" --seed "$seed" \
      --output "$prediction" "${extra[@]}"
    detr_eval --predictions "$prediction" --output "$metrics"
    # 预测文件留在服务器；指标与训练日志归档到 results/。带额外参数的调试评估不归档
    [ ${#extra[@]} -eq 0 ] || exit 0
    publish_run "$run" "exp(eval): 归档 $name ${weights} 权重评估结果" ;;
  *)
    sed -n '2,13p' "$0"; exit 2 ;;
esac

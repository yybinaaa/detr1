# KDG18 的 INT8 配对诊断与校准实验

要回答两个问题：KDG18 从 TensorRT FP16 切到同后端 INT8 后，哪些焊接缺陷判定发生了变化？调整校准算法或样本组成，能否在保住速度的同时，稳定挽回这部分精度？本轮沿用 #151 的模型、验证集和评估器，先做免训练实验。

扩展方案增加了六组实验。可先用归档表判断蒸馏收益集中在哪些类别，再用预测文件拆分分数、框和阈值的影响，最后用校准交互与重建波动解释候选收益。运行顺序、预算和已完成的归档复算见[实验 5–10](PTQ_ABLATIONS.md)。

## 已知结果与实验取舍

#151 在 349 张验证图、RTX 4090 和 TensorRT 10.13.3.9 上测得下表。AP 为六类 COCO AP50:95，表中差值为百分点（pp），按未取整数据计算。

| KDG18 seed | PyTorch FP32 AP (%) | TRT FP16 AP (%) | TRT INT8 AP (%) | INT8 − TRT FP16 (pp) | INT8 − PyTorch FP32 (pp) |
|---|---:|---:|---:|---:|---:|
| 42 | 50.971 | 50.823 | 50.662 | −0.162 | −0.309 |
| 43 | 50.239 | 50.100 | 49.770 | −0.330 | −0.469 |
| 44 | 50.529 | 50.460 | 50.403 | −0.057 | −0.126 |
| 三种子均值 | 50.580 | 50.461 | 50.278 | −0.183 | −0.301 |

- 同为 INT8，蒸馏学生 KDG18 比未蒸馏的同骨干 R18A 平均高约 0.96 pp。用相同权重的 TRT FP16 估计切换精度引起的差异，同时保留与 PyTorch FP32 的总差衡量部署损失。
- KDG18 的 `overlap` 同后端 AP 分别变化 −0.668、−0.918、−0.544 pp，R18A 此类的三种子均值也下降约 0.79 pp。归档中 KDG18 的 `overlap` 在 IoU 0.50、1 FP/image 处的漏检率三次均无变化。优先检查该类的框定位和分数排序；同时逐项报告 `porosity`、`slag`、`spatter` 的召回及小目标覆盖。
- 选跌幅最大的 seed 43 做排查和候选选择，容易高估修复收益。提前保留 42、44 作配方确认。三者仍复用同一验证集；生产验收另需独立图像。
- #151 的 INT8 纯推理约 1.42 ms；缩小 JPEG 解码曾显著改变端到端耗时。本轮统一使用 `default` 预处理。独立完成精度与速度确认后，可另行测试部署端实际解码方式。

依据见 [#151 运行交接](../../results/handoff/issue-151.md)、[逐模型和逐类量化表](../../results/rtdetr_vs_yolo26_deploy_2026-11-22/resume-v2/table1_quant.csv)、[预处理对照](../../results/rtdetr_vs_yolo26_deploy_2026-11-22/resume-v2/table4_preprocessing.csv)及 [#151 判读](../../research_reviews/drafts/deploy_151/review.md)。下列实验把《RT-DETR 蒸馏模型 INT8 精度下降诊断与补救方案》中的同输入对照、逐目标归因和逐项补救映射到这些结果。

## 运行环境

在有 #151 原始权重、引擎、带图像 SHA256 的冻结划分和完整 predictions 的服务器上，从包含本文件的仓库根目录执行。GitHub 归档保留了小型回执；引擎和逐框预测位于服务器的 `outputs`。使用已有 DETR 与量化环境。下面的命令在同一个 Bash 会话执行。

```bash
set -euo pipefail
export DETR_ROOT="${DETR_ROOT:-/home/seu/Desktop/detr}"
export QUANT_PYTHON="${QUANT_PYTHON:-$DETR_ROOT/benchmarks/weld_only/.venv_quant/bin/python}"
RUN="$PWD/rtdetr_vs_yolo26/run.sh"
P="$DETR_ROOT/outputs/rtdetr_vs_yolo26"
GT="$DETR_ROOT/data/weld_only/annotations/instances_val.json"
CAL="$DETR_ROOT/rtdetr_vs_yolo26/quant/calib_images.txt"
OUT="$(mktemp -d "$P/ptq_followup_XXXXXXXX")"
printf '本轮输出 %s\n' "$OUT"
```

独立代码检出需包含仓库的 `benchmarks/weld_only` 环境脚本。上面显式指定原服务器量化环境；若 #151 的解释器位于其他路径，请传入当时的 `QUANT_PYTHON`。当前代码目录还需有 `rtdetr_vs_yolo26/split/split_manifest.json`。独立检出可执行下段复用原冻结清单；如两份内容不同，`cmp` 会终止。原始运行文件须保留在验证回执所记录的服务器路径。

```bash
live_split="$DETR_ROOT/rtdetr_vs_yolo26/split/split_manifest.json"
code_split="$PWD/rtdetr_vs_yolo26/split/split_manifest.json"
if [[ ! -f "$code_split" ]]; then
  mkdir -p "$(dirname "$code_split")"
  cp -n -- "$live_split" "$code_split"
fi
cmp -- "$live_split" "$code_split"
```

如果旧清单没有逐图 SHA256，先用 `bash "$RUN" split --check` 核对冻结数据，再用 `bash "$RUN" split --output "$OUT/split_with_hashes.json"` 单独生成带哈希的清单，只在 `ptq-cohort` 的命令中追加 `--split-manifest "$OUT/split_with_hashes.json"`。新清单的数据指纹须匹配 #151 原始回执。发现跨划分重复图或指纹不匹配时，应先核查数据来源。

## 实验 1 · 全验证集逐目标诊断（CPU）

在相同 seed、相同 ONNX 和预处理下，分别比较 TRT FP16 与 TRT INT8。主终点为历史统一评估器的 AP50:95（maxDets=100）；同时读取 AP50、AP75、各类 AP 与 AR100。新增诊断使用相同的输出筛选下限 0.001、每图最多 300 个结果，在同类内按分数一对一匹配。每个 GT 记录两个引擎均检出、仅 FP16 检出（lost）、仅 INT8 检出（gained）或均漏检。每类误报的分母包含所有验证图。

```bash
for run in KDG18_s43 R18A_s43 KDG18_s42 KDG18_s44; do
  q="$P/$run/quant"
  for iou in 0.50 0.75; do
    bash "$RUN" ptq-errors --annotations "$GT" \
      --fp16 "$q/tensorrt_fp16_predictions.json" --int8 "$q/tensorrt_int8_predictions.json" \
      --fp16-engine-sha256 "$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["engine_sha256"])' "$q/fp16_build.json")" \
      --int8-engine-sha256 "$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["engine_sha256"])' "$q/int8_build.json")" \
      --score 0.5 --fp-per-image 1 --iou "$iou" --max-probes 64 \
      --output "$OUT/errors_${run}_${iou}"
  done
done
```

`summary.json` 的 `classes.<类名>.fixed` 比较两端共用阈值，`budget` 比较每个引擎、每类分别拟合的 1 FP/image 工作点。0.5 是探索用的固定阈值；若有上线阈值，应在查看本轮结果前用 `--class-score 类名=数值` 明确锁定。报告实际 FP/image、TP/FN/FP、召回和 lost/gained 数，连同一张图中的所有目标一起重采样，计算固定阈值召回差的 95% 区间。预算阈值以同分为一组，实际误报可能低于预算。直接在同一批图拟合出的预算点只作描述。独立测试时用**同一对引擎和相同 IoU**在新预测上加 `--locked-thresholds <验证输出>/thresholds.json`；保留测试集实际 FP/image。

先读 `overlap` 的差值是集中在 IoU 0.75、还是在 0.50 也出现。用 `cases.jsonl` 查同一 GT 在另一端的最高同类 IoU 框与分数。阈值重调后差距收窄提示分数偏移；IoU 0.75 独有的损失值得检视框坐标。两者都是后续干预的线索。对照 R18A s43，保留所有六类和分母，避免把普遍现象归于蒸馏。

## 实验 2 · 同一输入张量重放（GPU）

`probe_images.json` 优先选固定阈值下 lost 多的图，其次考虑 gained。最多 64 张；若没有转换样本则记录零例并跳过该子集重放。在定位问题时可把命令换成 IoU 0.75 的探针目录。样例集用途是查错，全体验证图用于估计发生率。

```bash
bash "$RUN" ptq-replay --run "$P/KDG18_s43" \
  --probe "$OUT/errors_KDG18_s43_0.50/probe_images.json" \
  --include-ort --output "$OUT/replay_s43"
```

每幅图只预处理一次，保存输入张量 SHA256、原始尺寸及各后端最终 300 组标签、框和分数（NPZ）。按原顺序与各自历史 COCO 输出对照，图号、类号、检测数须一致，分数和原图坐标的绝对容差分别为 `1e-5`、`1e-3` 像素。失败先检查输入、尺寸、类别映射和引擎版本。PyTorch FP32 使用 #151 全验证集基准，重放覆盖 ONNX Runtime FP32、TRT FP16、TRT INT8。现有 INT8 引擎使用隐式校准；显式 Q/DQ 或 fake-quant 参考图尚需构建并独立验证。

## 实验 3 · 每次只改变一个校准因素（GPU 构建，CPU 可生成清单）

固定同一 checkpoint/ONNX、1280 输入、batch 1、500 张训练图、默认预处理、TensorRT 版本和 builder flags（INT8 + FP16，TF32 开启）。每个分支在新目录建引擎与校准缓存，原生评估器覆盖全部验证图。

| 分支 | 算法 | 校准集 | 可检验的差异 |
|---|---|---|---|
| baseline | Entropy2 | 原 #151 清单 | 检查同配方重建的漂移 |
| minmax | MinMax | 原 #151 清单及顺序 | 算法改变的效果 |
| cohort | Entropy2 | 等量训练图分层清单 | 采样组成改变的效果 |
| minmax_cohort（扩展） | MinMax | 同一份分层清单 | 与前三组组成 2×2，估计交互作用 |
| repeat_baseline（扩展） | Entropy2 | 原 #151 清单 | 独立重建，量化同配方波动 |

```bash
bash "$RUN" ptq-cohort --baseline-list "$CAL" --baseline-build "$P/KDG18_s43/quant/int8_build.json" \
  --output "$OUT/cohorts"
arms=(minmax cohort)
if [[ "${PTQ_EXTENDED:-1}" == 1 ]]; then arms+=(minmax_cohort repeat_baseline); fi
bash "$RUN" ptq-trial --run "$P/KDG18_s43" --baseline-list "$OUT/cohorts/original.txt" \
  --cohort-list "$OUT/cohorts/stratified.txt" --arms "${arms[@]}" --output "$OUT/s43"
for arm in baseline "${arms[@]}"; do
  bash "$RUN" ptq-errors --annotations "$GT" --fp16 "$P/KDG18_s43/quant/tensorrt_fp16_predictions.json" \
    --int8 "$OUT/s43/$arm/quant/tensorrt_int8_predictions.json" --score 0.5 --iou 0.50 \
    --fp-per-image 1 --output "$OUT/errors_s43_$arm"
done
```

清单生成器保留原清单字节，按少数缺陷、小框、仅焊缝和背景图抽样。小框取 `sqrt(w*h) * 1280/max(图宽, 图高) < 32`，其余名额按六类再随机补足；默认固定采样 seed 0。查看 `cohorts/manifest.json` 的各层可用量、实得量、两组重叠数和哈希。若另有封存集图像哈希，可加 `--holdout-sha256 文件` 检查训练池交叉。`s43/baseline_check.json` 记录重建与归档的 AP 差；绝对值超过 **0.10 pp** 时程序停止，先查环境、校准和回执。`s43/summary.json` 中原生 AP 以 0–1 记，`delta_vs_baseline_pp` 以百分点记。以上命令默认跑五个分支。在运行前设置 `PTQ_EXTENDED=0` 可只跑原三组；这种情况下两因素的交互未估计。

历史尺寸统计有 7,966 个训练小气孔框、1,057 个训练小夹渣框，训练小飞溅框只有 1 个，验证小飞溅框为 0 个。校准脚本会将稀缺小目标类的余下配额用于同类其他尺寸，并记录各组独立图像哈希数。小气孔、小夹渣可逐尺寸分析；飞溅报告全尺寸结果，验证小飞溅召回记为无可评估目标。见[冻结数据的尺寸统计](../../results/rtdetr_vs_yolo26_errors_2026-10-10/dataset_sizes.csv)。

## 实验 4 · 候选确认与配对计时（GPU）

下面是本轮**预设筛选门槛**。先按 s43 相对同次 baseline 的 AP50:95 改善至少 0.10 pp 筛选。在固定阈值下，要求 `overlap/porosity/slag/spatter` 各类召回相对同次 baseline 的下降均不超过 1 pp，并列出 lost/gained 的绝对数量；样本少时一个 GT 即可触发复核。候选为 minmax、cohort 和已测的 minmax_cohort。若有多个过线，选 AP 较高者；精确同分依次优先 minmax、cohort、minmax_cohort。repeat_baseline 只用于评估重建波动。无候选通过就保留现有 INT8，停止后续 GPU 扩展。

冻结唯一候选后，只在剩余两个种子重建该候选与 baseline。把上一段选出的分支名传给 `ARM`。

```bash
: "${ARM:?请先按 seed 43 筛选结果设置 ARM}"
case "$ARM" in
  minmax) extra=() ;;
  cohort|minmax_cohort) extra=(--cohort-list "$OUT/cohorts/stratified.txt") ;;
  *) echo 'ARM 仅可取 minmax、cohort 或 minmax_cohort' >&2; exit 2 ;;
esac
for seed in 42 44; do
  bash "$RUN" ptq-trial --run "$P/KDG18_s$seed" --baseline-list "$OUT/cohorts/original.txt" \
    --arms "$ARM" "${extra[@]}" --output "$OUT/s$seed"
  for arm in baseline "$ARM"; do
    bash "$RUN" ptq-errors --annotations "$GT" --fp16 "$P/KDG18_s$seed/quant/tensorrt_fp16_predictions.json" \
      --int8 "$OUT/s$seed/$arm/quant/tensorrt_int8_predictions.json" --score 0.5 --iou 0.50 \
      --fp-per-image 1 --output "$OUT/errors_s${seed}_$arm"
  done
done
for arm in baseline "$ARM"; do
  bash "$RUN" ptq-timing --fp16-run "$P/KDG18_s43" --int8-run "$OUT/s43/$arm" \
    --rounds 4 --cycles 1 --executions 1000 --warmup 50 --output "$OUT/timing_s43_$arm"
done
```

- **精度确认**。分别列出 42/43/44 的候选减同次 baseline、候选减同模型 TRT FP16、候选减同模型 PyTorch FP32。要求 42、44 的候选改变量均为正，三种子平均相对 PyTorch FP32 的损失不超过 #151 既定的 0.30 pp，并逐种子复核上述四类召回门槛。小于重建漂移或各轮方向不稳的改善只作探索结果。
- **速度确认**。在同卡空闲、相同功耗与时钟设置下测量。每次测量交替 FP16→INT8、INT8→FP16，保存预加载输入纯执行和热文件缓存下读图至输出检测的 P50、P95、逐轮 P95 和样本。用共同 FP16 对照检查运行漂移。候选纯执行 P95 须优于 FP16；端到端 P95 相对同次实验的 baseline 增幅建议不超过 5%。若各轮波动已超过该幅度，在相同负载下复测。若有实际产线时延上限，用预先确定的上限判定。
- **交付判定**。汇总每个候选的 `summary.json`、逐类错误和时延回执，记录版本、各引擎 SHA 及独立测试状态。若没有独立工件/批次测试集，本轮只能确认验证集上的跨种子一致性。按产线工件或采集批次封存新数据后，方法、阈值和引擎均锁定再作验收。

## 何时做内部探针或 QAT

若同输入重放通过、PTQ 仍无法消除有业务影响且可重复的缺陷漏检，下一层应在相同坐标网格上导出 **decoder 前**的 encoder 候选分数、位置编号和回归框。先验证插桩 FP16/INT8 与各自原引擎的输出，再对同一批 GT 比较四种组合：FP16 位置配 FP16 框、INT8 位置配 FP16 框、FP16 位置配 INT8 框、INT8 位置配 INT8 框。报告 top-K 位置交集、各尺度入选数，以及小目标 GT 在 IoU 0.50/0.75 下的覆盖率。能复现损失的组件才进入单模块 FP16 回退对照；每个回退重新验证实际精度分配、全验证集 AP 和端到端 P95。当前 `ptq-replay` 的 300 个结果已经经过 decoder 和最终排序，无法提供这些 encoder 位置。

现有结果未触发 #151 的持续损失大于 0.50 pp 的 QAT 条件。若 PTQ 后在多个种子上仍越线，或独立测试确认了不可接受的关键缺陷漏检，再立项比较 T0 等预算浮点微调后按原配方 PTQ、T1 QAT、T2 QAT 加一项由探针定位的蒸馏损失。三组共用起点、数据顺序、训练步数与最终部署评估。内部探针、定点回退和这三组训练为条件性后续实验。

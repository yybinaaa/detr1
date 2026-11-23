# KDG18 量化扩展实验（5–10）

按[主方案](PTQ_FOLLOWUP.md)设置 `RUN`、`P`、`GT`、`CAL`、`OUT`。实验 5 只用 Git 中已有的数据表，实验 6、7 只读取 #151 的预测、标注和回执，均可在 CPU 上做。先看这三组的结果，再决定是否构建新引擎。

| 实验 | 要回答的问题 | 主对照 | 资源 |
|---|---|---|---|
| 5 · 蒸馏 × 推理精度 | KDG18 比 R18A 更容易受量化影响吗？ | 同一训练种子下两种模型的 INT8−FP16 差 | 已用归档 CSV 复算 |
| 6 · 分数 × 框 | 在两端都保留的检测中，换回哪部分能恢复 AP？ | 在 INT8 输出上只替换 FP16 分数、只替换框、两者皆换 | CPU，全验证集 |
| 7 · 阈值迁移 | 固定误报预算下的召回差，能否靠重定阈值在其他图上挽回？ | 共用 FP16 阈值 vs 两端各自阈值，两折互换拟合与检验 | CPU，全验证集 |
| 8 · 校准算法 × 样本组成 | 分层采样的效果是否取决于校准算法？ | Entropy2/MinMax × 原清单/分层清单 | GPU，基础三组上加 1 个组合 |
| 9 · 相同配方重建 | 观察到的收益是否和引擎重建波动一样大？ | 同一模型、算法、样本及顺序，另起缓存重建 | GPU，加 1 个对照 |
| 10 · 校准集重抽样 | 换一份相同抽样规则的 500 张训练图后，入选配方还有收益吗？ | 固定模型 seed 43 和算法，只改校准清单随机种子 | 仅分层配方入选时，另加 4 次构建 |

### 5 · 在 12 个归档单元上复算蒸馏与量化的交互

同一个训练 seed 内，计算 `(KDG18_INT8 − KDG18_FP16) − (R18A_INT8 − R18A_FP16)`。负值表示从 TRT FP16 切到 INT8 后，KDG18 相对 R18A 的优势缩小。输入为两模型 × 两种 TRT 精度 × 三个种子；每个单元须有成功状态和通过的 FP32 验证。以下是本次用[原始量化表](../../results/rtdetr_vs_yolo26_deploy_2026-11-22/resume-v2/table1_quant.csv)实际复算的 AP50:95 差值，单位均为百分点。

| 指标 | seed 42 | seed 43 | seed 44 | 均值 | KDG18 相对 R18A 的平均优势，FP16 → INT8 |
|---|---:|---:|---:|---:|---:|
| 六类总体 | +0.209 | −0.324 | −0.017 | −0.044 | +1.002 → +0.958 |
| overlap | +1.110 | −1.053 | +0.189 | +0.082 | +0.871 → +0.953 |
| porosity | −0.257 | −0.236 | −0.122 | −0.205 | +0.212 → +0.007 |
| slag | −0.447 | −0.351 | −0.334 | −0.377 | +0.952 → +0.575 |
| spatter | +0.019 | +0.082 | +0.348 | +0.150 | +2.877 → +3.027 |
| undercut | +0.505 | −0.169 | +0.767 | +0.368 | +0.463 → +0.830 |
| weld | +0.323 | −0.217 | −0.952 | −0.282 | +0.637 → +0.355 |

```bash
python3 rtdetr_vs_yolo26/quant/ptq_distillation.py --output "$OUT/distillation_precision.json"
```

`overlap` 的 KDG18 绝对 AP 在三个种子上均下降，然而相对 R18A 的变化有正有负。把它作为两模型共同受影响的诊断对象。夹渣和气孔的蒸馏优势在三个种子上都缩小，优先检查这两类的小目标、分类分数与阈值迁移。三个种子共用 349 张图；逐类方向可用于排序假设，推广到新工件仍需独立验证。

### 6 · 对已配对的检测交换分数和框

先跑 KDG18 s43 与 R18A s43。按图像、类别和几何 IoU 一对一配对，配对过程不使用 GT。固定 INT8 检测集合，做五组全验证集 COCO 评估：原 FP16、原 INT8、INT8 只换已匹配检测的分数、只换框、分数与框全换。保留未匹配 INT8 检测；单侧漏掉的候选不能通过这种替换恢复。

```bash
for run in KDG18_s43 R18A_s43; do
  for iou in 0.50 0.75; do
    bash "$RUN" ptq-output-swap --run "$P/$run" --annotations "$GT" \
      --match-iou "$iou" --output "$OUT/swap_${run}_${iou}"
  done
done
```

0.50、0.75 是**检测间配对**的 IoU 门槛，每次均用标准 COCO AP50:95 评估。先核对真实 FP16、INT8 基线，再看总量与每类两侧匹配率、AP50、AP75 和 AP50:95。如果只换分数改善明显且在两种匹配门槛上方向相同，优先查分数排序；只换框主要恢复 AP75 时，优先查框定位。两者全换后仍有差距时，查单侧缺失、类别变化和最终候选截断。匹配覆盖低或两种门槛方向相反时，记录未定位。此实验观察最终输出，不能确定误差来自 encoder 或 decoder 的哪一层。

### 7 · 在另一半图像上检验工作阈值

先把字节相同的验证图放入同一折，固定划分种子 151，让两边图像数接近。对每个类别和每图 0.1、0.5、1 个误报的预算，在 A 折拟合 FP16 和 INT8 的阈值，原样应用到 B 折，再交换 A/B。比较同一个 INT8 引擎使用 FP16 阈值或自身阈值时的表现，并保留 FP16 自身作为基准。

```bash
for run in KDG18_s43 R18A_s43 KDG18_s42 KDG18_s44; do
  bash "$RUN" ptq-threshold-transfer --run "$P/$run" --annotations "$GT" \
    --split-manifest "$DETR_ROOT/rtdetr_vs_yolo26/split/split_manifest.json" \
    --budgets 0.1 0.5 1 --seed 151 --iou 0.50 --output "$OUT/threshold_$run"
done
```

若已另外生成带逐图 SHA 的冻结清单，请传入该清单。每张图恰好贡献一次留出评估。按 GT 数汇总召回，按包含空图在内的图像总数汇总实际 FP/image；逐折保留阈值与分母。同分检测整组进出，留出图的实际误报可能超过拟合预算。若重设阈值后关键类召回在两折均恢复、且实测误报可接受，阈值调整可优先于引擎重建；以超预算换来的召回改善单独标记。有工件或采集批次身份时，应在独立批次验证该策略，图像字节去重只能排除完全相同的文件。

### 8、9 · 一次构建完成 2×2 校准和独立重建对照

直接运行[主方案](PTQ_FOLLOWUP.md)的实验 3 即可同时得到这两组结果。五次构建使用同一 KDG18 s43 ONNX，生成新的缓存、引擎、全验证集预测和回执。完整矩阵的四个单元为 A=Entropy2+原清单、B=MinMax+原清单、C=Entropy2+分层清单、D=MinMax+分层清单。另做 A′=从零重复 A。A/A′ 在候选之前运行。

- 从 `summary.json` 读取 `factorial_ap50_95_pp`，逐类和总体查看 `(D−C)−(B−A)`。正值表示 MinMax 在分层清单上的增益大于在原清单上的增益。同时报告 B−A、C−A、D−A，组合是否入选看实际指标。仅跑入选组合和基线的确认轮不能单独估计交互。
- 从 `repeat_baseline_check.json` 读取 A′−A。绝对值超过 0.10 pp 时自动停止；先核查构建环境和量化回执。只用一对重建可发现较大漂移，不能估计重建方差；若候选增益与这次漂移相当，先复现再解释。
- 未开始 s43 的新一轮，完整矩阵连同重建对照一共 **5 次构建**。若历史基础三组已经完成，在**新目录**按全矩阵运行，预算仍按 5 次计。入选方案在 42、44 的三种子确认和速度门槛沿用主方案。

### 10 · 对入选的分层配方再抽两份校准集

条件为 `cohort` 或 `minmax_cohort` 已入选并通过模型种子 42、44 的确认。之前的分层清单使用采样 seed 0；现在固定模型 seed 43、分层规则、500 张图和入选算法，预先选定采样 seed 1、2。每个清单各自重建一次原配方对照和一次候选。选中 minmax 时，其校准集是原始固定清单，这一实验可以跳过。

```bash
case "$ARM" in
  cohort|minmax_cohort)
    for draw in 1 2; do
      cohort="$OUT/cohorts_draw$draw"
      bash "$RUN" ptq-cohort --baseline-list "$CAL" --baseline-build "$P/KDG18_s43/quant/int8_build.json" \
        --seed "$draw" --output "$cohort"
    done
    lists=("$OUT/cohorts/stratified.txt" "$OUT/cohorts_draw1/stratified.txt" "$OUT/cohorts_draw2/stratified.txt")
    for i in 0 1; do
      for ((j=i+1; j<3; ++j)); do
        shared=$(LC_ALL=C comm -12 "${lists[i]}" "${lists[j]}" | wc -l)
        printf 'draw %s / %s 共用 %s 张\n' "$i" "$j" "$shared"
        if (( shared == 500 )); then echo '两份清单相同，停止重抽样实验' >&2; exit 1; fi
      done
    done
    for draw in 1 2; do
      cohort="$OUT/cohorts_draw$draw"
      bash "$RUN" ptq-trial --run "$P/KDG18_s43" --baseline-list "$cohort/original.txt" \
        --arms "$ARM" --cohort-list "$cohort/stratified.txt" --output "$OUT/draw$draw"
      for arm in baseline "$ARM"; do
        bash "$RUN" ptq-errors --annotations "$GT" --fp16 "$P/KDG18_s43/quant/tensorrt_fp16_predictions.json" \
          --int8 "$OUT/draw$draw/$arm/quant/tensorrt_int8_predictions.json" --score 0.5 \
          --fp-per-image 1 --iou 0.50 --output "$OUT/errors_draw${draw}_$arm"
      done
    done ;;
esac
```

核对三份 `manifest.json` 的清单哈希、各层覆盖、独立图像哈希数，以及三份分层清单彼此间的重叠。比较每次候选减同次 baseline 的总体与逐类 AP、固定阈值下的四个关键类召回。采样 seed 1、2 均有正向 AP 变化且均通过与主方案相同的逐类召回门槛，才把收益描述为在这三份清单上可重复；若清单相同、符号反转或改善与重建波动相当，保留三份结果，不能从中挑最好的作确认。整个过程继续使用冻结训练池，独立工件验收另行进行。

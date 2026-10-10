<!-- issue32_20261010 -->
# Issue #32 任务交接

# RT-DETR R50 best 权重推理分辨率探测

执行日期：2026-10-10；Issue #32。评估结论：直接执行。**全部评估与完整性验收通过**。本轮只读取A6 seed42/43/44的既有best EMA权重，三个尺寸1280/1600/1920，FP32、默认batch4；1920仅发生OOM才按issue允许重试batch2。没有训练、重新校准或修改评估口径。weld为合格焊缝，undercut为咬边缺陷。

## 实测结论与建议

更大输入使极小气孔更容易在诊断阈值下检对，但本轮未提高整体检测AP。1280/1600/1920的总体AP50:95分别为50.036±0.282、49.489±0.384、47.949±0.168%；1600和1920相对1280下降0.547和2.088百分点。气孔<8px召回从26.884±5.155%提高到34.710±9.351%和40.942±4.887%，同时16–32px气孔召回从46.045%降到40.113%和34.463%，气孔AP也由13.873%降到13.548%和12.204%。

1600下weld/undercut AP均值变化为+0.035/+0.152百分点，spatter下降2.486百分点；1920下三类均下降（weld -1.442、undercut -0.886、spatter -4.460百分点）。预测elapsed/349均值为34.817/51.301/72.919ms。建议保留1280作为现有权重的整体推理基线；1600重训可作为兼顾极小气孔的受控候选，不能把本轮召回改善直接当重训收益，也不能把1920视为默认更好。阈值变化与样本标准差见下表。

## 三种子总体与各类 AP

所有AP单位为百分数，均值±样本标准差（42/43/44，ddof=1）；六类AP列均为AP50:95。CSV存比例，逐种子完整值与预测耗时见[per_seed_metrics.csv](../rtdetr_vs_yolo26_size_probe_2026-10-10/per_seed_metrics.csv)，三尺寸汇总见[size_metrics_summary.csv](../rtdetr_vs_yolo26_size_probe_2026-10-10/size_metrics_summary.csv)。未跑完整三种子时不填均值±标准差。

| 输入尺寸 | AP50:95 | AP50 | AP75 | AP_S（1280口径） | overlap AP | porosity AP | slag AP | spatter AP | undercut AP | weld AP | 预测耗时 ms/张 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1280 | 50.036 ± 0.282 | 70.611 ± 0.470 | 48.669 ± 1.358 | 28.274 ± 6.725 | 53.557 ± 2.216 | 13.873 ± 0.796 | 28.505 ± 0.195 | 14.508 ± 1.169 | 94.684 ± 0.140 | 95.092 ± 0.768 | 34.817 ± 0.728 |
| 1600 | 49.489 ± 0.384 | 69.831 ± 0.293 | 48.025 ± 1.228 | 30.687 ± 6.065 | 53.260 ± 1.781 | 13.548 ± 1.086 | 28.143 ± 0.709 | 12.021 ± 0.987 | 94.836 ± 0.402 | 95.126 ± 0.220 | 51.301 ± 0.487 |
| 1920 | 47.949 ± 0.168 | 67.259 ± 0.637 | 46.624 ± 0.224 | 27.786 ± 9.362 | 51.223 ± 2.802 | 12.204 ± 1.248 | 26.770 ± 0.256 | 10.047 ± 0.767 | 93.799 ± 1.340 | 93.650 ± 0.263 | 72.919 ± 0.858 |

AP_S对GT与预测均按原图长边缩放到1280后使用COCO面积<32²口径，三个输入尺寸使用同一GT分档。AP50:95/50/75均为COCO maxDets100，候选conf≥0.001且每图最多300。AR100/AR50@100见各metrics JSON，分别是IoU0.50:0.05:0.95及IoU0.50的COCO召回，不是固定置信度Recall。

“预测耗时”严格采用预测JSON的elapsed_seconds/349：含dataloader读取/预处理、H2D、前向和CPU后处理以及末尾权重SHA计算；不含模型加载与统一COCO评估，不是纯GPU执行延迟或端到端吞吐。三种子的原始秒数都保存在CSV/provenance。环境和权重相同，仅输入分辨率不同。

## 1280复现核对

三组核对通过=True，最大绝对AP差=0.0003416367740340931（比例单位）；容差0.0005=0.05百分点。总体AP50:95/AP50与每类AP50:95/AP50均逐项比较既有best_metrics.json，详见[reproduction_checks.json](../rtdetr_vs_yolo26_size_probe_2026-10-10/reproduction_checks.json)。为先核对全部种子，实际执行顺序为42/43/44各1280，再按种子1600/1920；仅调整排队顺序。

## 气孔分档召回与误差构成

以下召回为同类IoU≥0.5、每个运行各自F1最优阈值下tp/该档GT；分档固定为1280口径，不随输入尺寸改变。阈值：R50@1280/s42: 0.50；R50@1280/s43: 0.55；R50@1280/s44: 0.55；R50@1600/s42: 0.55；R50@1600/s43: 0.55；R50@1600/s44: 0.50；R50@1920/s42: 0.50；R50@1920/s43: 0.50；R50@1920/s44: 0.55。阈值也由同一验证集选择，尺寸间阈值不同，不能单独把变化归因于分辨率。

| 输入尺寸 | <8 px（460 GT） | 8–16 px（933 GT） | 16–32 px |
|---|---|---|---|
| 1280 | 26.884 ± 5.155 | 51.590 ± 3.813 | 46.045 ± 4.491 |
| 1600 | 34.710 ± 9.351 | 56.520 ± 3.716 | 40.113 ± 5.126 |
| 1920 | 40.942 ± 4.887 | 57.163 ± 3.976 | 34.463 ± 0.647 |

全部尺寸档见[porosity_recall_summary.csv](../rtdetr_vs_yolo26_size_probe_2026-10-10/porosity_recall_summary.csv)。以下构成以本类全部GT为分母，单位百分数，均值±样本标准差；互斥规则优先检对、同类未匹配候选、grouped、loc、cls、missed，后三类之外的误差仍保留。

| 输入尺寸 | 类别 | 检对 tp | 低分 low_score | 完全没框 missed | grouped / loc / cls |
|---|---|---|---|---|---|
| 1280 | porosity | 43.888 ± 4.289 | 29.055 ± 3.298 | 13.284 ± 1.631 | 1.874 ± 0.196 / 11.899 ± 1.927 / 0.000 ± 0.000 |
| 1280 | slag | 63.723 ± 1.715 | 29.213 ± 2.698 | 2.649 ± 0.765 | 0.442 ± 0.221 / 3.974 ± 0.962 / 0.000 ± 0.000 |
| 1280 | spatter | 36.410 ± 2.350 | 54.103 ± 0.444 | 4.359 ± 1.601 | 2.051 ± 0.444 / 3.077 ± 1.332 / 0.000 ± 0.000 |
| 1600 | porosity | 47.963 ± 5.270 | 29.319 ± 8.453 | 8.761 ± 1.348 | 1.691 ± 0.314 / 12.266 ± 4.333 / 0.000 ± 0.000 |
| 1600 | slag | 60.927 ± 4.016 | 33.701 ± 4.339 | 2.134 ± 0.836 | 0.221 ± 0.221 / 3.017 ± 0.674 / 0.000 ± 0.000 |
| 1600 | spatter | 28.718 ± 5.122 | 61.026 ± 6.542 | 5.897 ± 2.221 | 1.538 ± 0.769 / 2.821 ± 1.175 / 0.000 ± 0.000 |
| 1920 | porosity | 49.226 ± 3.141 | 27.628 ± 1.341 | 7.641 ± 2.227 | 1.671 ± 0.475 / 13.835 ± 2.486 / 0.000 ± 0.000 |
| 1920 | slag | 59.088 ± 1.331 | 35.541 ± 1.147 | 2.575 ± 0.674 | 0.147 ± 0.127 / 2.649 ± 0.000 / 0.000 ± 0.000 |
| 1920 | spatter | 23.846 ± 2.035 | 63.590 ± 2.473 | 9.487 ± 2.701 | 1.795 ± 0.444 / 1.282 ± 0.888 / 0.000 ± 0.000 |

low_score均为同类IoU≥0.5候选的score低于该运行阈值。 missed指既无符合分类规则的候选也无匹配框，不能把所有未检对GT都当完全没框。误差标签是规则分类，不是因果证明；原生[误差分解](../rtdetr_vs_yolo26_size_probe_2026-10-10/error_breakdown.md)与[完整构成](../rtdetr_vs_yolo26_size_probe_2026-10-10/gt_outcomes_summary.csv)均保留。

## 气孔拼图

每个尺寸只画seed42气孔：最多48漏检和16检对参照，固定随机抽样。missed_boxes.csv包含每尺寸seed42气孔所有未检对GT，并非只含missed标签。PNG解码/来源及目视范围见[visual_review.json](../rtdetr_vs_yolo26_size_probe_2026-10-10/visual_review.json)。黄色GT、绿色检对、红色阈值以上同类框、品红其他类框、橙色低分同类框；展示为定向抽样。

- [tiles/R50@1280/porosity_detected.png](../rtdetr_vs_yolo26_size_probe_2026-10-10/tiles/R50@1280/porosity_detected.png)
- [tiles/R50@1280/porosity_missed.png](../rtdetr_vs_yolo26_size_probe_2026-10-10/tiles/R50@1280/porosity_missed.png)
- [tiles/R50@1600/porosity_detected.png](../rtdetr_vs_yolo26_size_probe_2026-10-10/tiles/R50@1600/porosity_detected.png)
- [tiles/R50@1600/porosity_missed.png](../rtdetr_vs_yolo26_size_probe_2026-10-10/tiles/R50@1600/porosity_missed.png)
- [tiles/R50@1920/porosity_detected.png](../rtdetr_vs_yolo26_size_probe_2026-10-10/tiles/R50@1920/porosity_detected.png)
- [tiles/R50@1920/porosity_missed.png](../rtdetr_vs_yolo26_size_probe_2026-10-10/tiles/R50@1920/porosity_missed.png)

## 实际命令、资源与验收

代码commit：`3bf23738696e57e6ac72451ac944bdf906a0bb86`（含PR#28），cwd `/tmp/detr1_issue_diag3`。环境：`DETR_ROOT=/home/seu/Desktop/detr AUTOGIT=0 AUTOGIT_PUSH=0 PYTHONUNBUFFERED=1`。

```bash
bash rtdetr_vs_yolo26/run.sh evaluate A6 --seed 42 --weights best --size 1280
bash rtdetr_vs_yolo26/run.sh evaluate A6 --seed 43 --weights best --size 1280
bash rtdetr_vs_yolo26/run.sh evaluate A6 --seed 44 --weights best --size 1280
bash rtdetr_vs_yolo26/run.sh evaluate A6 --seed 42 --weights best --size 1600
bash rtdetr_vs_yolo26/run.sh evaluate A6 --seed 42 --weights best --size 1920
bash rtdetr_vs_yolo26/run.sh evaluate A6 --seed 43 --weights best --size 1600
bash rtdetr_vs_yolo26/run.sh evaluate A6 --seed 43 --weights best --size 1920
bash rtdetr_vs_yolo26/run.sh evaluate A6 --seed 44 --weights best --size 1600
bash rtdetr_vs_yolo26/run.sh evaluate A6 --seed 44 --weights best --size 1920
bash rtdetr_vs_yolo26/run.sh error-breakdown --pred R50@1280/s42=outputs/rtdetr_vs_yolo26/A6_s42/eval/best_s1280_predictions.json --pred R50@1280/s43=outputs/rtdetr_vs_yolo26/A6_s43/eval/best_s1280_predictions.json --pred R50@1280/s44=outputs/rtdetr_vs_yolo26/A6_s44/eval/best_s1280_predictions.json --pred R50@1600/s42=outputs/rtdetr_vs_yolo26/A6_s42/eval/best_s1600_predictions.json --pred R50@1600/s43=outputs/rtdetr_vs_yolo26/A6_s43/eval/best_s1600_predictions.json --pred R50@1600/s44=outputs/rtdetr_vs_yolo26/A6_s44/eval/best_s1600_predictions.json --pred R50@1920/s42=outputs/rtdetr_vs_yolo26/A6_s42/eval/best_s1920_predictions.json --pred R50@1920/s43=outputs/rtdetr_vs_yolo26/A6_s43/eval/best_s1920_predictions.json --pred R50@1920/s44=outputs/rtdetr_vs_yolo26/A6_s44/eval/best_s1920_predictions.json --tile-classes porosity --output outputs/rtdetr_vs_yolo26/summary/size_probe_error_breakdown
```

| 阶段 | RC | 验证 | 耗时 s | 整卡峰值 MiB，下界 |
|---|---|---|---|---|
| A6_s42_s1280 | 0 | True | 33.514 | 4230 |
| A6_s43_s1280 | 0 | True | 32.498 | 4230 |
| A6_s44_s1280 | 0 | True | 32.494 | 4230 |
| A6_s42_s1600 | 0 | True | 38.613 | 6282 |
| A6_s42_s1920 | 0 | True | 45.716 | 8074 |
| A6_s43_s1600 | 0 | True | 38.597 | 6282 |
| A6_s43_s1920 | 0 | True | 45.728 | 8074 |
| A6_s44_s1600 | 0 | True | 38.602 | 6282 |
| A6_s44_s1920 | 0 | True | 45.726 | 8074 |
| error_breakdown | 0 | CPU阶段 | 23.333 | 490 |

预检81.808秒，runner总计376.060秒，最终完整性复核84.285秒。整卡显存以nvidia-smi约1秒采样为峰值下界，非该PID的精确峰值。103项现有检查通过。2938历史文件、209执行源码/配置、三环境freeze、1865训练/349验证冻结划分、原Git HEAD/status/index与队列锁字节均复核不变。标注SHA `d0d14670a74b0e5f8b3e63bc00acc8a37f6275c1ba706734f557c6641e5a11d9`。9次预测均绑定同seed实际best SHA及同349 IDs；六类宏平均、CSV/JSON统计与PNG核验见[audit.json](../rtdetr_vs_yolo26_size_probe_2026-10-10/audit.json)。仅存在的实测产物归档。

异常：

无非零退出、OOM重试或1280核对失败。

临时克隆忽略软链接benchmarks/.venv、benchmarks/weld_only/.venv_yolo、rtdetr_vs_yolo26/split沿用原目录。原训练目录仍`daf048026372dd27d89f7eb9204411ed501c3ba7`且工作区干净，三个未推送提交及122旧日志原字节保留，不执行原仓库pull/rebase/reset/checkout/push。

- `cb2e883595a4e260f8267b387399499e1e98e5ee` — exp(quant):归档A2_s42 onnxruntime fp32量化评估结果
- `3c633e4e8b100bae97cd038649f5d131dd2c3f85` — exp(quant):归档量化汇总表
- `daf048026372dd27d89f7eb9204411ed501c3ba7` — docs(quant):回报v5引擎成功及评估失败

## 结果用途与归档

该对照回答既有1280训练权重在更大输入下的表现；不能直接预测1600重训收益。同一验证集选best与诊断阈值的限制保留。提高分辨率对小孔和weld/undercut/spatter的影响以实测表为准，后续训练需另设实验。

本轮只提交新目录里的9份metrics（成功产生的项）、md/csv/json/PNG、交接与CHANGELOG；预测JSON留服务器，不上传权重、数据、环境、凭据或日志。精确代码与文件SHA见[provenance.json](../rtdetr_vs_yolo26_size_probe_2026-10-10/provenance.json)、[autogit_manifest.json](../rtdetr_vs_yolo26_size_probe_2026-10-10/autogit_manifest.json)。实际归档提交哈希写入issue回报与发布记录，避免文档自引用。

## 本轮完整归档清单

- `CHANGELOG.md`
- `results/handoff/issue-32.md`
- `results/rtdetr_vs_yolo26_size_probe_2026-10-10/A6_s42/best_s1280_metrics.json`
- `results/rtdetr_vs_yolo26_size_probe_2026-10-10/A6_s42/best_s1600_metrics.json`
- `results/rtdetr_vs_yolo26_size_probe_2026-10-10/A6_s42/best_s1920_metrics.json`
- `results/rtdetr_vs_yolo26_size_probe_2026-10-10/A6_s43/best_s1280_metrics.json`
- `results/rtdetr_vs_yolo26_size_probe_2026-10-10/A6_s43/best_s1600_metrics.json`
- `results/rtdetr_vs_yolo26_size_probe_2026-10-10/A6_s43/best_s1920_metrics.json`
- `results/rtdetr_vs_yolo26_size_probe_2026-10-10/A6_s44/best_s1280_metrics.json`
- `results/rtdetr_vs_yolo26_size_probe_2026-10-10/A6_s44/best_s1600_metrics.json`
- `results/rtdetr_vs_yolo26_size_probe_2026-10-10/A6_s44/best_s1920_metrics.json`
- `results/rtdetr_vs_yolo26_size_probe_2026-10-10/README.md`
- `results/rtdetr_vs_yolo26_size_probe_2026-10-10/audit.json`
- `results/rtdetr_vs_yolo26_size_probe_2026-10-10/autogit_manifest.json`
- `results/rtdetr_vs_yolo26_size_probe_2026-10-10/error_breakdown.csv`
- `results/rtdetr_vs_yolo26_size_probe_2026-10-10/error_breakdown.json`
- `results/rtdetr_vs_yolo26_size_probe_2026-10-10/error_breakdown.md`
- `results/rtdetr_vs_yolo26_size_probe_2026-10-10/gt_outcomes_summary.csv`
- `results/rtdetr_vs_yolo26_size_probe_2026-10-10/label_semantics.json`
- `results/rtdetr_vs_yolo26_size_probe_2026-10-10/missed_boxes.csv`
- `results/rtdetr_vs_yolo26_size_probe_2026-10-10/per_seed_metrics.csv`
- `results/rtdetr_vs_yolo26_size_probe_2026-10-10/porosity_recall_summary.csv`
- `results/rtdetr_vs_yolo26_size_probe_2026-10-10/provenance.json`
- `results/rtdetr_vs_yolo26_size_probe_2026-10-10/reproduction_checks.json`
- `results/rtdetr_vs_yolo26_size_probe_2026-10-10/size_metrics_summary.csv`
- `results/rtdetr_vs_yolo26_size_probe_2026-10-10/stage_records.json`
- `results/rtdetr_vs_yolo26_size_probe_2026-10-10/tiles/R50@1280/porosity_detected.png`
- `results/rtdetr_vs_yolo26_size_probe_2026-10-10/tiles/R50@1280/porosity_missed.png`
- `results/rtdetr_vs_yolo26_size_probe_2026-10-10/tiles/R50@1600/porosity_detected.png`
- `results/rtdetr_vs_yolo26_size_probe_2026-10-10/tiles/R50@1600/porosity_missed.png`
- `results/rtdetr_vs_yolo26_size_probe_2026-10-10/tiles/R50@1920/porosity_detected.png`
- `results/rtdetr_vs_yolo26_size_probe_2026-10-10/tiles/R50@1920/porosity_missed.png`
- `results/rtdetr_vs_yolo26_size_probe_2026-10-10/visual_review.json`

# Image Contrast and the Accuracy Cost of INT8 Object Detection

## Abstract

Industrial inspection systems often operate on images with consistently low contrast. How much detection accuracy does integer quantization cost when training, calibration and deployment share that condition? We train RT-DETR detectors at controlled contrast levels on NEU-DET and LoHi-WELD and compare paired TensorRT FP16 and INT8 engines. Across five training seeds, the mean AP gap falls from 4.03 to 0.42 percentage points across the NEU-DET contrast range and from 0.88 to 0.27 on LoHi-WELD. A separate mixed-precision experiment on a distilled detector localizes most of the NEU-DET gap to the backbone stem. Retaining FP16 in the stem recovers 97.3% of the gap on average across three seeds. Together, these measurements identify image contrast and stem precision as practical variables to check when deploying a detector on low-contrast imagery.

## Introduction

A surface defect can remain detectable even when there is little intensity difference between it and the surrounding material. A detector trained on such images may retain similar floating-point accuracy across a range of contrasts. It is less clear whether integer deployment preserves that accuracy equally well across the same range. This matters in industrial inspection, where a camera and lighting configuration can establish a persistent contrast distribution throughout training and deployment.

We vary the contrast of the same annotated images, retain their data splits, and retrain and recalibrate the detector for each condition. Paired evaluations of the same checkpoint isolate the change in AP associated with INT8 deployment at each level. We then use mixed-precision engines to locate the component that recovers the largest share of that change.

## Related work

Jacob et al. formalized integer-arithmetic inference with quantized weights and activations. Wu et al. examined the practical choices involved in INT8 calibration and precision assignment. HAWQ estimates layer sensitivity from curvature, and Q-DETR studies low-bit detection transformers. Experiments by Campos et al. and Fuengfusin et al. provide examples of early-layer sensitivity in a jet classifier and a 3D detector. These results motivate the precision interventions in our detector. Our experiment measures how the cost of deployed INT8 inference changes with the contrast of the data used to train and calibrate it.

Karimov et al. evaluate YOLO under test-image degradations, including reduced contrast, with clean or mixed calibration data. Their models retain the training distribution while test conditions change. Here each contrast level has its own training and calibration images, and we quantify the FP16–INT8 difference within that level. This design addresses deployments in which low contrast persists across the entire image pipeline.

## Experimental settings

We use LoHi-WELD, which contains four weld-defect categories, and NEU-DET, which contains six steel-surface defect categories. LoHi-WELD uses the authors’ held-out test lists and fold-0 split, giving 1,933 training, 484 validation and 605 test images. NEU-DET uses a fixed class-stratified split of 1,260, 180 and 360 images, respectively. Labels and split membership are fixed across the contrast transformations.

The dose experiment uses RT-DETR with a ResNet-18 backbone (R18A). A separate experiment uses a ResNet-18 student distilled from a ResNet-50 teacher (KDG18). Public-data images are evaluated at 640 × 640. We select checkpoints on validation data and report test AP averaged over IoU thresholds 0.50 to 0.95. For each contrast condition, TensorRT Entropy2 calibration uses 500 training images with matched filenames and order across conditions of the same dataset. We define the deployment loss as FP16 AP minus INT8 AP from the same checkpoint, expressed in percentage points (pp).

## Results

**Contrast and deployment loss.** From the lowest to the highest measured contrast, mean R18A deployment loss decreases from 4.03 ± 0.93 to 0.42 ± 0.42 pp on NEU-DET and from 0.88 ± 0.27 to 0.27 ± 0.19 pp on LoHi-WELD (mean ± sample SD, five seeds per condition). The means decrease at every successive contrast level in both datasets. On NEU-DET every seed has a larger loss at the lowest than at the highest level. Only one seed shows a monotonic decrease across all five levels. A separate three-seed comparison on NEU-DET gives a mean loss of 1.66 pp at native contrast and 0.26 pp after contrast stretching for KDG18. Its mean PyTorch test AP also changes, from 45.11% to 44.31%, so the smaller deployment gap alone does not establish an absolute accuracy gain.

**Localization to the backbone stem.** On NEU-KDG18, keeping the full backbone in FP16 recovers 94.75% of the original deployment gap, averaged over three seed-specific ratios. Keeping the decoder or detection heads in FP16 recovers 0.33% or 2.03%, respectively. A stage-level intervention recovers 97.26% with the stem in FP16, compared with −10.04% for Res2 and 0.26% for Res3. Precision inspection did not verify isolated FP16 execution for Res4 or Res5. An independent stem-only check improves absolute test AP by 1.744 pp on NEU-R18A, 0.311 pp on LoHi-WELD R18A, and 0.173 pp on LoHi-WELD KDG18.

**Controls on the source of the loss.** Widening the stem calibration range to the tested upper percentiles or the observed maximum yields negative mean recovery on NEU-KDG18. Quantizing only the input in ONNX Runtime reduces AP by 0.139 pp with signed input or 0.192 pp with unsigned input, against a mean TensorRT deployment loss of 1.664 pp. In the stem fake-quantization experiment, quantizing only weights gives a loss of 0.822 pp, only activations gives 0.325 pp, and applying both gives 1.715 pp relative to the unmodified ONNX baseline. The combined perturbation reproduces the scale of the gap under that diagnostic.

## 写作资料与待填段落

| 写作内容 | 已归档材料 |
|---|---|
| 引言与相关工作 | [17 条 BibTeX](references.bib) · [阅读笔记](../../../research_reviews/drafts/related_work_quant_contrast/notes.md) · [14 篇正文与补充材料](../../papers/quantization/README.md) · [Karimov 原文](../../papers/2508.19600v3.pdf) · [Fuengfusin 原文](../../papers/1333.pdf) · [Campos 原文](../../papers/122.pdf) |
| 数据、配方、指标 | [公开数据划分与评估协议](../../../rtdetr_vs_yolo26/PUBLIC.md) · [冻结的对比度数据与校准清单说明](../../../results/contrast_dose_issue189_2026-12-03/README.md) |
| 剂量结果 | [#190 完整逐种子表](../../../results/contrast_dose_issue189_2026-12-03/d1_complete/README.md) · [两图与英文图注](../02-figures/README.md) |
| 定位与复测 | [#180 分段](../../../results/neu_det_precision_segments_issue180_boundary_fp16_20261130/variants.csv) · [#182 分级](../../../results/neu_det_backbone_stages_issue182_2026-12-01/verified_run/report_data.json) · [#184 跨模型复测](../../../results/stem_fp16_recheck_issue184_2026-12-01/README.md) |
| 对照实验 | [#185 范围校准](../../../results/stem_calibration_issue185_2026-12-01/README.md) · [#186 输入口径](../../../results/input_quant_issue186_2026-12-01/README.md) · [#187 权重/激活分解](../../../results/stem_fakequant_issue187_2026-12-03/README.md) |

**机制与修复。** 留待 [#191](https://github.com/yybinaaa/detr1/issues/191)、[#193](https://github.com/yybinaaa/detr1/issues/193)、[#192](https://github.com/yybinaaa/detr1/issues/192) 的可核验结果归档后撰写。现有定位结果支持描述 stem 的精度敏感性，误差偏置及其修复效果仍待实验判定。

**复核备注。** #190 补测对 NEU 0.75 档 seed 46 单独采用 0.20 pp 的 ONNX 验证容差，实测验证集 AP50 偏差为 −0.1093 pp。该次运行覆盖 360 张测试图，FP16–INT8 AP50:95 差为 3.8526 pp，已计入五种子曲线。图中误差条表示训练种子间波动。

**文献版本。** BibTeX 来自出版方在 Crossref 登记的记录、会议论文集或 arXiv，各条注明元数据来源。Karimov 等的初版发布于 2025 年，存档 PDF 为 2026 年 5 月修订的 v3，BibTeX 沿用该版本导出的年份。[arXiv 版本记录](https://arxiv.org/abs/2508.19600v3)

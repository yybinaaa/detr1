# 核心图与数据

## 图 1　图像对比度与 INT8 精度损失

![两个数据集上，对比度增加时，五个种子的平均 INT8 损失均下降](contrast-dose.png)

**Figure 1.** Test AP loss after INT8 quantization of RT-DETR-R18A across matched training, calibration and test contrast conditions. Contrast is the mean within-image pixel standard deviation over the decoded test images. Each point is the mean paired FP16 minus INT8 AP50:95 difference in percentage points across five training seeds (42–46). Error bars show one sample standard deviation. LoHi-WELD has four contrast levels and 605 test images per level. NEU-DET has five levels and 360 test images per level.

[单栏 PDF](contrast-dose.pdf) · [SVG](contrast-dose.svg) · [45 行逐种子数据](dose-source.csv) · [原始归档与 #190 补测说明](../../../results/contrast_dose_issue189_2026-12-03/d1_complete/README.md)

两条线连接各档均值。NEU 的五个种子在最低和最高对比度间方向一致，其中一个种子在全部五档均单调。蒸馏学生 KDG18 的三种子双端点复核单列于初稿，图中两条完整曲线均使用 R18A。

## 图 2　保留各部分 FP16 后的精度恢复

![NEU-DET 蒸馏学生上，骨干与 stem 的三种子平均恢复接近全部量化损失](fp16-localization.png)

**Figure 2.** Recovery of the TensorRT FP16–INT8 test AP50:95 gap in NEU-DET with the distilled RT-DETR-R18 student. Each mixed-precision engine retains FP16 in one network segment (a) or one backbone stage (b). For each seed, recovery is 100 × (mixed AP − INT8 AP) / (FP16 AP − INT8 AP). Open circles show seeds 42–44, diamonds show their arithmetic mean, and horizontal bars span the observed range. The dashed line denotes full recovery. The encoder lacked an isolated FP16 run. Engine inspection found residual INT8 operations in the requested Res4 and Res5 stages.

[双栏 PDF](fp16-localization.pdf) · [SVG](fp16-localization.svg) · [逐种子数据与精度核验标记](localization-source.csv) · [分段归档](../../../results/neu_det_precision_segments_issue180_boundary_fp16_20261130/variants.csv) · [分级归档](../../../results/neu_det_backbone_stages_issue182_2026-12-01/verified_run/report_data.json)

原表共 24 行。绘制 18 行实际目标精度通过的结果，另 6 行在 CSV 的 `verified` 列标为 `False`。encoder 没有单独的 FP16 变体。负恢复率代表混合精度 AP 低于 INT8 基线，超过 100% 代表超过同种子 FP16 基线。

## 复现

使用 Python 3 和 Matplotlib（本次使用 3.11.2）。在含 `results/` 的仓库根目录运行以下命令，可从归档重建两张图的 PDF、SVG、PNG 和两份逐行 CSV。PDF 用于排版，PNG 用于浏览。输入采用 [2026-12-06 的归档版本](https://github.com/yybinaaa/detr1/tree/7d7b0eeb20c830fcebc96a1c9d42b48fc6f051d2/results)。

```bash
python docs/icme2027/02-figures/make_figures.py
```

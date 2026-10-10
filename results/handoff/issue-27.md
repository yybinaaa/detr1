<!-- issue27_20261010 -->
# Issue #27 任务交接

评估结论：直接执行并完成。下面统计来自本次实测，所有验收数据完整；未改实验代码或既有训练/评估结果。

结果目录：`results/rtdetr_vs_yolo26_errors_2026-10-10`。归档目录合计 **27文件 / 10316432字节（9.84MiB）**；其中12PNG为9728011字节，低于30MB。提交仅包含此目录、交接和CHANGELOG，实际提交哈希于issue评论及发布记录回填，避免自引用哈希。原训练仓库历史未发布。

# Best 权重误差分解与数据尺寸诊断（Issue #27）

## 执行结论

直接执行；六组 best 预测完成真实数据 CPU 诊断，RC=0，耗时 38.585 秒。完整性核验通过，103 项源码检查通过。代码 commit：`e5038fa02b7f71dad72a66a4ee940ffe89d153a3`。训练/评估参数与既有 best 预测均保持，未重新训练或生成预测。

R50 的主要观测：porosity 检对 43.89±4.29%，低分框 29.01±3.27%，定位类 11.90±1.93%，完全缺框 13.30±1.64%；spatter 低分框占 54.10±0.44%；slag 检对 63.72±1.71%。porosity 在 1280 下 <8 px 共460个 GT，R50召回约27%，8–16 px 共933个 GT，召回约52%。spatter 的 GT 尺寸中位数为110.09 px，不能把其低召回统一归结为小框问题。

## 统计定义

均值与样本标准差来自三个种子42/43/44，ddof=1；占比以各类 GT 为分母。尺寸是原图框面积平方根，再按图像长边1280缩放，不是最短边或实际缺陷直径。GT匹配 IoU≥0.5，loc 阈值0.1；grouped 覆盖率≥0.7且预测框面积≥2倍GT。互斥标签按既定脚本优先级分类，是观测拆分，不能单独证明训练/标注/模型的因果根因。low_score 使用原始候选框；本轮另核查六组均无“未匹配GT却存在阈值以上同类IoU≥0.5框”这一竞争情形。

阈值按每个run在同一验证集上搜索F1最优（0.05..0.95）。这是固定阈值下的实例匹配计数/召回，与COCO AP及AR@100不同；best同样由该验证集选取。不同模型阈值不相同。

| 运行 | 阈值 | TP | FP | FN | F1 |
| --- | --- | --- | --- | --- | --- |
| R50/s42 | 0.5 | 1406 | 1009 | 1108 | 0.570501 |
| R50/s43 | 0.55 | 1258 | 733 | 1256 | 0.558491 |
| R50/s44 | 0.55 | 1317 | 851 | 1197 | 0.562580 |
| YOLO26-n/s42 | 0.2 | 1419 | 1234 | 1095 | 0.549255 |
| YOLO26-n/s43 | 0.25 | 1289 | 909 | 1225 | 0.547114 |
| YOLO26-n/s44 | 0.25 | 1293 | 976 | 1221 | 0.540665 |

## 三种子各类 GT 结局

单位百分比（标准差为百分点）；YOLO26-n作为参照。

| 模型 | 类别 | GT | tp (%) | low_score (%) | grouped (%) | loc (%) | cls (%) | missed (%) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| R50 | overlap | 112 | 81.55 ± 2.73 | 16.07 ± 1.79 | 0.00 ± 0.00 | 1.79 ± 1.79 | 0.00 ± 0.00 | 0.60 ± 1.03 |
| R50 | porosity | 1636 | 43.89 ± 4.29 | 29.01 ± 3.27 | 1.89 ± 0.21 | 11.90 ± 1.93 | 0.00 ± 0.00 | 13.30 ± 1.64 |
| R50 | slag | 453 | 63.72 ± 1.71 | 29.21 ± 2.70 | 0.44 ± 0.22 | 3.97 ± 0.96 | 0.00 ± 0.00 | 2.65 ± 0.76 |
| R50 | spatter | 130 | 36.41 ± 2.35 | 54.10 ± 0.44 | 2.05 ± 0.44 | 3.08 ± 1.33 | 0.00 ± 0.00 | 4.36 ± 1.60 |
| R50 | undercut | 77 | 98.27 ± 0.75 | 1.73 ± 0.75 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| R50 | weld | 106 | 100.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| YOLO26-n | overlap | 112 | 88.10 ± 2.73 | 5.95 ± 2.73 | 0.00 ± 0.00 | 2.98 ± 1.03 | 0.00 ± 0.00 | 2.98 ± 1.03 |
| YOLO26-n | porosity | 1636 | 46.07 ± 3.10 | 31.62 ± 3.71 | 2.44 ± 0.21 | 11.25 ± 1.41 | 0.00 ± 0.00 | 8.62 ± 0.76 |
| YOLO26-n | slag | 453 | 58.13 ± 3.76 | 33.41 ± 3.80 | 0.37 ± 0.25 | 2.72 ± 0.89 | 0.00 ± 0.00 | 5.37 ± 0.34 |
| YOLO26-n | spatter | 130 | 31.28 ± 6.54 | 50.26 ± 8.85 | 2.56 ± 0.44 | 3.08 ± 2.04 | 0.00 ± 0.00 | 12.82 ± 0.44 |
| YOLO26-n | undercut | 77 | 96.10 ± 2.25 | 3.03 ± 0.75 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.43 ± 0.75 | 0.43 ± 0.75 |
| YOLO26-n | weld | 106 | 97.48 ± 1.09 | 2.20 ± 0.54 | 0.31 ± 0.54 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |

## 误检来源

阈值以上未匹配预测框计数，均值±样本标准差（单位框）。

| 模型 | 类别 | dup | grouped | loc | cls | bg |
| --- | --- | --- | --- | --- | --- | --- |
| R50 | overlap | 0.00 ± 0.00 | 0.00 ± 0.00 | 5.33 ± 1.15 | 0.00 ± 0.00 | 15.00 ± 6.24 |
| R50 | porosity | 4.33 ± 2.08 | 15.67 ± 4.73 | 394.67 ± 48.01 | 0.00 ± 0.00 | 133.33 ± 45.74 |
| R50 | slag | 3.67 ± 1.53 | 1.00 ± 1.00 | 79.00 ± 9.17 | 0.00 ± 0.00 | 128.33 ± 28.43 |
| R50 | spatter | 2.33 ± 2.31 | 3.00 ± 1.73 | 39.67 ± 6.66 | 0.00 ± 0.00 | 37.67 ± 10.26 |
| R50 | undercut | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| R50 | weld | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.33 ± 0.58 | 0.00 ± 0.00 |
| YOLO26-n | overlap | 3.33 ± 1.15 | 0.00 ± 0.00 | 3.33 ± 1.15 | 0.00 ± 0.00 | 9.33 ± 3.51 |
| YOLO26-n | porosity | 53.67 ± 24.99 | 9.67 ± 1.53 | 550.67 ± 75.65 | 0.00 ± 0.00 | 181.33 ± 38.81 |
| YOLO26-n | slag | 30.00 ± 7.00 | 4.00 ± 1.00 | 55.00 ± 11.36 | 0.00 ± 0.00 | 63.67 ± 10.79 |
| YOLO26-n | spatter | 3.33 ± 1.53 | 1.00 ± 0.00 | 33.33 ± 10.12 | 0.00 ± 0.00 | 19.67 ± 2.31 |
| YOLO26-n | undercut | 5.00 ± 2.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.33 ± 0.58 |
| YOLO26-n | weld | 7.67 ± 2.52 | 0.00 ± 0.00 | 0.33 ± 0.58 | 3.00 ± 1.00 | 2.00 ± 1.00 |

## R50 尺寸档召回

全类 <8 档460 GT，8–16档939 GT（933个气孔、6个夹渣）。无GT档不给数值；仅1/2/6/7个GT的档不能作稳健总体推断。YOLO26-n对应结果及未四舍五入值见 [size_recall_summary.csv](../rtdetr_vs_yolo26_errors_2026-10-10/size_recall_summary.csv)。

| 类别 | 尺寸档 (px) | GT 数 | R50 recall (%) |
| --- | --- | --- | --- |
| overlap | <8 | 0 | — (无GT) |
| overlap | 8-16 | 0 | — (无GT) |
| overlap | 16-32 | 2 | 0.00 ± 0.00 |
| overlap | 32-96 | 94 | 82.27 ± 3.25 |
| overlap | >=96 | 16 | 87.50 ± 0.00 |
| porosity | <8 | 460 | 26.88 ± 5.16 |
| porosity | 8-16 | 933 | 51.59 ± 3.81 |
| porosity | 16-32 | 236 | 46.05 ± 4.49 |
| porosity | 32-96 | 7 | 61.90 ± 16.50 |
| porosity | >=96 | 0 | — (无GT) |
| slag | <8 | 0 | — (无GT) |
| slag | 8-16 | 6 | 77.78 ± 9.62 |
| slag | 16-32 | 226 | 62.09 ± 2.09 |
| slag | 32-96 | 220 | 65.15 ± 0.95 |
| slag | >=96 | 1 | 33.33 ± 57.74 |
| spatter | <8 | 0 | — (无GT) |
| spatter | 8-16 | 0 | — (无GT) |
| spatter | 16-32 | 0 | — (无GT) |
| spatter | 32-96 | 51 | 41.18 ± 1.96 |
| spatter | >=96 | 79 | 33.33 ± 3.19 |
| undercut | <8 | 0 | — (无GT) |
| undercut | 8-16 | 0 | — (无GT) |
| undercut | 16-32 | 0 | — (无GT) |
| undercut | 32-96 | 0 | — (无GT) |
| undercut | >=96 | 77 | 98.27 ± 0.75 |
| weld | <8 | 0 | — (无GT) |
| weld | 8-16 | 0 | — (无GT) |
| weld | 16-32 | 0 | — (无GT) |
| weld | 32-96 | 0 | — (无GT) |
| weld | >=96 | 106 | 100.00 ± 0.00 |

## 图像与框尺寸

统计来自冻结COCO标注中的宽高；train1865图/13861框，val349图/2514框。训练/验证两划分IoU≥0.7的重叠GT对均为0；这项结果不等于全体标注一致性已人工确认。weld为合格焊缝，undercut为咬边缺陷。

| 划分 | 图像宽×高 | 图像数 | 占比 (%) |
| --- | --- | --- | --- |
| train | 4096×3072 | 829 | 44.45 |
| train | 5712×4284 | 567 | 30.40 |
| train | 4032×3024 | 362 | 19.41 |
| train | 4284×5712 | 63 | 3.38 |
| train | 3072×4096 | 29 | 1.55 |
| train | 3024×4032 | 15 | 0.80 |
| val | 4096×3072 | 151 | 43.27 |
| val | 5712×4284 | 117 | 33.52 |
| val | 4032×3024 | 59 | 16.91 |
| val | 4284×5712 | 12 | 3.44 |
| val | 3072×4096 | 6 | 1.72 |
| val | 3024×4032 | 4 | 1.15 |

| 划分 | 类别 | GT | 原图尺寸中位数 (px) | 1280尺寸中位数 (px) | <8 (%) | <16 (%) | <32 (%) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| train | overlap | 2445 | 266.44 | 73.93 | 0.00 | 0.00 | 0.53 |
| train | porosity | 7981 | 32.79 | 9.20 | 35.08 | 91.27 | 99.81 |
| train | slag | 2261 | 124.74 | 33.10 | 0.04 | 1.99 | 46.75 |
| train | spatter | 478 | 394.26 | 96.97 | 0.00 | 0.00 | 0.21 |
| train | undercut | 285 | 1572.29 | 461.15 | 0.00 | 0.00 | 0.00 |
| train | weld | 411 | 1570.38 | 405.02 | 0.00 | 0.00 | 0.00 |
| val | overlap | 112 | 260.49 | 79.03 | 0.00 | 0.00 | 1.79 |
| val | porosity | 1636 | 35.67 | 10.16 | 28.12 | 85.15 | 99.57 |
| val | slag | 453 | 116.75 | 31.50 | 0.00 | 1.32 | 51.21 |
| val | spatter | 130 | 433.17 | 110.09 | 0.00 | 0.00 | 0.00 |
| val | undercut | 77 | 1688.82 | 477.49 | 0.00 | 0.00 | 0.00 |
| val | weld | 106 | 1538.39 | 391.92 | 0.00 | 0.00 | 0.00 |

## 拼图目视复核

12张PNG已完整解码。目视查看R50的porosity、spatter、slag漏检页各前两行、共48格；前三格分别按文件名/GT ID/标签/尺寸/score与missed_boxes.csv及重新构建的tile_samples.json逐项对照。黄色为漏检GT，绿色为检对GT，红色为阈值以上同类预测，品红为其他类，橙色为低分同类候选。气孔与夹渣纹理可辨，部分小孔模糊；飞溅可看到散落斑点，部分大框含多个点。GT与低分框重叠时黄/橙线接近，页脚标签仍可读。未逐张人工判定所有标注正确性。

| 拼图 | 格子 (0起) | 原图 | GT ID | 标签 | 1280尺寸 px | 分数 |
| --- | --- | --- | --- | --- | --- | --- |
| tiles/R50/porosity_missed.png | 0 | porosity_IMG_20251104_151024.jpg | 786 | low_score | 16.13 | 0.3043 |
| tiles/R50/porosity_missed.png | 1 | porosity_IMG_20251104_151034.jpg | 828 | low_score | 5.13 | 0.4771 |
| tiles/R50/porosity_missed.png | 2 | porosity_IMG_20251104_151128.jpg | 859 | missed | 5.73 | n/a |
| tiles/R50/spatter_missed.png | 0 | spatter_IMG_6317.jpg | 2770 | low_score | 329.74 | 0.1887 |
| tiles/R50/spatter_missed.png | 1 | spatter_IMG_6320.jpg | 2773 | low_score | 83.30 | 0.1709 |
| tiles/R50/spatter_missed.png | 2 | spatter_IMG_6327.jpg | 2779 | missed | 62.52 | n/a |
| tiles/R50/slag_missed.png | 0 | slag_IMG_20251104_155552.jpg | 2315 | low_score | 26.37 | 0.3214 |
| tiles/R50/slag_missed.png | 1 | slag_IMG_20251104_155557.jpg | 2320 | low_score | 32.98 | 0.3074 |
| tiles/R50/slag_missed.png | 2 | slag_IMG_20251104_155633.jpg | 2326 | low_score | 21.65 | 0.0118 |

完整12页均保留：每模型三类、每类48漏检+16检对对照；[tiles/R50/porosity_missed.png](../rtdetr_vs_yolo26_errors_2026-10-10/tiles/R50/porosity_missed.png)、[spatter](../rtdetr_vs_yolo26_errors_2026-10-10/tiles/R50/spatter_missed.png)、[slag](../rtdetr_vs_yolo26_errors_2026-10-10/tiles/R50/slag_missed.png)。[missed_boxes.csv](../rtdetr_vs_yolo26_errors_2026-10-10/missed_boxes.csv)有2157行，记录seed42两模型三类的全部未检对GT；其数量包含low_score/grouped/loc/cls/missed，不能与单独的missed标签计数混同。拼图仅抽样展示。

## 实际执行与验证

```bash
cd /tmp/detr1_issue_diag3
export DETR_ROOT=/home/seu/Desktop/detr AUTOGIT=0 AUTOGIT_PUSH=0 PYTHONUNBUFFERED=1
bash rtdetr_vs_yolo26/run.sh error-breakdown --pred R50/s42=outputs/rtdetr_vs_yolo26/A6_s42/eval/best_predictions.json --pred R50/s43=outputs/rtdetr_vs_yolo26/A6_s43/eval/best_predictions.json --pred R50/s44=outputs/rtdetr_vs_yolo26/A6_s44/eval/best_predictions.json --pred YOLO26-n/s42=outputs/rtdetr_vs_yolo26/diagnostics/A3_b6_e300_s42/eval/best_predictions.json --pred YOLO26-n/s43=outputs/rtdetr_vs_yolo26/diagnostics/A3_b6_e300_s43/eval/best_predictions.json --pred YOLO26-n/s44=outputs/rtdetr_vs_yolo26/diagnostics/A3_b6_e300_s44/eval/best_predictions.json --output outputs/rtdetr_vs_yolo26/summary/error_breakdown_best
```

输出路径 `/home/seu/Desktop/detr/outputs/rtdetr_vs_yolo26/summary/error_breakdown_best`。预检耗时94.975秒，完整性复核97.302秒；计算阶段38.585秒，RC0。CPU/RAM峰值没有采样；本诊断不用GPU。预检执行现有检查（详见本地checks.log，103项通过）；补充审计命令为 `DETR_ROOT=/home/seu/Desktop/detr /home/seu/Desktop/detr/benchmarks/.venv/bin/python /home/seu/Desktop/detr/.code_sync/issue27_20261010/collect.py`。未改实验逻辑，辅助脚本只做SHA、统计复算与定向归档。

临时克隆沿用三个忽略软链接：benchmarks/.venv、benchmarks/weld_only/.venv_yolo、rtdetr_vs_yolo26/split均指向原根路径，未提交链接。2922受保护历史文件、105份执行源码/配置、三环境freeze、冻结数据、队列锁字节及原Git HEAD/status/index均与基线相同；349张验证图、标注SHA `d0d14670a74b0e5f8b3e63bc00acc8a37f6275c1ba706734f557c6641e5a11d9`。六组预测的checkpoint SHA与实际best绑定；TP/FP/FN及F1与#24一致；2160原始CSV行、2157漏检清单行及12PNG逐项核验。原始16个输出原字节复制，SHA列于provenance.json。

异常保留：图像处理时两条Pillow DecompressionBombWarning（146434201和151979584像素），命令仍正常RC0。已按tile_samples中的GT2915/2878及源码4倍框边长复算，警告对应飞溅拼图的大裁剪区，并非COCO图像尺寸统计突然变大；未修改裁剪逻辑。首次SSH443 fetch因主机键校验RC128；通过现有可信github.com HostKeyAlias重试fetch成功RC0（6.266秒），没有关闭主机键校验。随后merge --ff-only因历史稀疏排除REPORT.pdf缺旧blob返回RC128，但HEAD/index已快进到e5038fa，105份实际执行文件独立比对Git blob全部一致；未动历史PDF、实验代码或原训练仓库。

原训练目录仍为 `daf048026372dd27d89f7eb9204411ed501c3ba7`，工作区干净、index SHA `bbea2f9225db7e7257c8145f69b60892fef2f57aa7e87b8395e6cca552e61745`，原三个未推送提交及122份旧日志保持。未向远端推送原训练历史：

- `cb2e883595a4e260f8267b387399499e1e98e5ee` — exp(quant):归档A2_s42 onnxruntime fp32量化评估结果
- `3c633e4e8b100bae97cd038649f5d131dd2c3f85` — exp(quant):归档量化汇总表
- `daf048026372dd27d89f7eb9204411ed501c3ba7` — docs(quant):回报v5引擎成功及评估失败


归档辅助脚本首次状态断言把自身生成的新目录当成异常，未完成发布；仅修正任务文件白名单检查后归档成功。原诊断命令及输出无修改，首次辅助失败栈保留于本地archive.log。

## 归档、限制与后续建议

本轮PNG合计 9728011 字节（9.28 MiB），低于30,000,000字节门槛；原始16输出共 10091398 字节。完整归档大小、精确提交清单与SHA见 [autogit_manifest.json](../rtdetr_vs_yolo26_errors_2026-10-10/autogit_manifest.json) 和交接；仅本轮md/csv/json/png与CHANGELOG，不上传预测、权重、数据、环境、凭据或日志。

这些结果支持优先检查气孔的缩放后可见性、低分候选与定位匹配，以及飞溅大框包含多个散点的标注定义。进一步结论需要另开受控实验或标注复核；本轮未调整阈值协议、分辨率、权重、训练参数，也不把cls≈0解读为分类没有问题。


## 本轮完整待提交文件清单

- `CHANGELOG.md`
- `results/handoff/issue-27.md`
- `results/rtdetr_vs_yolo26_errors_2026-10-10/README.md`
- `results/rtdetr_vs_yolo26_errors_2026-10-10/audit.json`
- `results/rtdetr_vs_yolo26_errors_2026-10-10/autogit_manifest.json`
- `results/rtdetr_vs_yolo26_errors_2026-10-10/dataset_sizes.csv`
- `results/rtdetr_vs_yolo26_errors_2026-10-10/error_breakdown.csv`
- `results/rtdetr_vs_yolo26_errors_2026-10-10/error_breakdown.json`
- `results/rtdetr_vs_yolo26_errors_2026-10-10/error_breakdown.md`
- `results/rtdetr_vs_yolo26_errors_2026-10-10/fp_sources_summary.csv`
- `results/rtdetr_vs_yolo26_errors_2026-10-10/gt_outcomes_summary.csv`
- `results/rtdetr_vs_yolo26_errors_2026-10-10/image_sizes.csv`
- `results/rtdetr_vs_yolo26_errors_2026-10-10/missed_boxes.csv`
- `results/rtdetr_vs_yolo26_errors_2026-10-10/provenance.json`
- `results/rtdetr_vs_yolo26_errors_2026-10-10/size_recall_summary.csv`
- `results/rtdetr_vs_yolo26_errors_2026-10-10/tile_samples.json`
- `results/rtdetr_vs_yolo26_errors_2026-10-10/tiles/R50/porosity_detected.png`
- `results/rtdetr_vs_yolo26_errors_2026-10-10/tiles/R50/porosity_missed.png`
- `results/rtdetr_vs_yolo26_errors_2026-10-10/tiles/R50/slag_detected.png`
- `results/rtdetr_vs_yolo26_errors_2026-10-10/tiles/R50/slag_missed.png`
- `results/rtdetr_vs_yolo26_errors_2026-10-10/tiles/R50/spatter_detected.png`
- `results/rtdetr_vs_yolo26_errors_2026-10-10/tiles/R50/spatter_missed.png`
- `results/rtdetr_vs_yolo26_errors_2026-10-10/tiles/YOLO26-n/porosity_detected.png`
- `results/rtdetr_vs_yolo26_errors_2026-10-10/tiles/YOLO26-n/porosity_missed.png`
- `results/rtdetr_vs_yolo26_errors_2026-10-10/tiles/YOLO26-n/slag_detected.png`
- `results/rtdetr_vs_yolo26_errors_2026-10-10/tiles/YOLO26-n/slag_missed.png`
- `results/rtdetr_vs_yolo26_errors_2026-10-10/tiles/YOLO26-n/spatter_detected.png`
- `results/rtdetr_vs_yolo26_errors_2026-10-10/tiles/YOLO26-n/spatter_missed.png`
- `results/rtdetr_vs_yolo26_errors_2026-10-10/visual_review.json`

完整提交总字节：10349775（29文件，含交接与CHANGELOG）。

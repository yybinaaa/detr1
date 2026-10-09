# issue #24 任务交接

<!-- issue24_20261009 -->

评估结论：直接执行。只读已有 best 权重/预测；不训练、不更改参数、评估或 best 选择规则；last 仅复用已有结果。四步全部成功，最终完整性核验通过。

## 实际命令与耗时

cwd `/tmp/detr1_issue_diag3`，实际 HEAD `621e56849d07663b34060754e69adc1e41f4a8b7`。
环境覆盖：`DETR_ROOT=/home/seu/Desktop/detr AUTOGIT=0 AUTOGIT_PUSH=0 PYTHONUNBUFFERED=1`。
三个环境/split 链接仅写在克隆 `.git/info/exclude`，指向原服务器路径，不归档。两个阶段入口用原 benchmarks/.venv；全部是 CPU，未新增 GPU 评估或引擎。未采集 CPU/RAM 峰值，显存峰值不适用；启动 GPU 空闲已核对。

### iou_best: RC 0, 34.096 秒

```bash
bash rtdetr_vs_yolo26/run.sh iou-breakdown --pred R50/s42=outputs/rtdetr_vs_yolo26/A6_s42/eval/best_predictions.json --pred R50/s43=outputs/rtdetr_vs_yolo26/A6_s43/eval/best_predictions.json --pred R50/s44=outputs/rtdetr_vs_yolo26/A6_s44/eval/best_predictions.json --pred R18/s42=outputs/rtdetr_vs_yolo26/A2_s42/eval/best_predictions.json --pred R18/s43=outputs/rtdetr_vs_yolo26/A2_s43/eval/best_predictions.json --pred R18/s44=outputs/rtdetr_vs_yolo26/A2_s44/eval/best_predictions.json --pred YOLO26-n/s42=outputs/rtdetr_vs_yolo26/diagnostics/A3_b6_e300_s42/eval/best_predictions.json --pred YOLO26-n/s43=outputs/rtdetr_vs_yolo26/diagnostics/A3_b6_e300_s43/eval/best_predictions.json --pred YOLO26-n/s44=outputs/rtdetr_vs_yolo26/diagnostics/A3_b6_e300_s44/eval/best_predictions.json --pred YOLO26-l/s42=outputs/rtdetr_vs_yolo26/diagnostics/A4_b6_e300_s42/eval/best_predictions.json --pred YOLO26-l/s43=outputs/rtdetr_vs_yolo26/diagnostics/A4_b6_e300_s43/eval/best_predictions.json --pred YOLO26-l/s44=outputs/rtdetr_vs_yolo26/diagnostics/A4_b6_e300_s44/eval/best_predictions.json --output outputs/rtdetr_vs_yolo26/summary/iou_breakdown_best
```
输出：`/home/seu/Desktop/detr/outputs/rtdetr_vs_yolo26/summary/iou_breakdown_best/iou_breakdown.json`。

### cases_s42: RC 0, 6.963 秒

```bash
bash rtdetr_vs_yolo26/run.sh compare-cases --pred R50=outputs/rtdetr_vs_yolo26/A6_s42/eval/best_predictions.json --pred YOLO26-n=outputs/rtdetr_vs_yolo26/diagnostics/A3_b6_e300_s42/eval/best_predictions.json --output outputs/rtdetr_vs_yolo26/summary/cases_best_A6_vs_A3_s42
```
输出：`/home/seu/Desktop/detr/outputs/rtdetr_vs_yolo26/summary/cases_best_A6_vs_A3_s42/summary.json`。

### cases_s43: RC 0, 6.765 秒

```bash
bash rtdetr_vs_yolo26/run.sh compare-cases --pred R50=outputs/rtdetr_vs_yolo26/A6_s43/eval/best_predictions.json --pred YOLO26-n=outputs/rtdetr_vs_yolo26/diagnostics/A3_b6_e300_s43/eval/best_predictions.json --output outputs/rtdetr_vs_yolo26/summary/cases_best_A6_vs_A3_s43
```
输出：`/home/seu/Desktop/detr/outputs/rtdetr_vs_yolo26/summary/cases_best_A6_vs_A3_s43/summary.json`。

### cases_s44: RC 0, 7.122 秒

```bash
bash rtdetr_vs_yolo26/run.sh compare-cases --pred R50=outputs/rtdetr_vs_yolo26/A6_s44/eval/best_predictions.json --pred YOLO26-n=outputs/rtdetr_vs_yolo26/diagnostics/A3_b6_e300_s44/eval/best_predictions.json --output outputs/rtdetr_vs_yolo26/summary/cases_best_A6_vs_A3_s44
```
输出：`/home/seu/Desktop/detr/outputs/rtdetr_vs_yolo26/summary/cases_best_A6_vs_A3_s44/summary.json`。

总 CPU 阶段耗时 54.946 秒；不含传输、前置 SHA 审计及交付。执行阶段无报错末尾。

## 结果摘要

# 案例目视审阅与 last 对照

2026-10-09：对三个 seed 四组首图共 12/60 张进行目视抽查，另读取 #18 已核验本地远端回读包的 last seed42 四组首图；全部 60 图由 Pillow 完整解码/结构核验，GT、R50、YOLO26-n 三面板及颜色/阈值与 CSV 相符。抽查不是逐张人工审查；小缺陷标签重叠时以 CSV 和原尺寸图为准。

- seed42 R50_better 的 undercut_IMG_7277：R50 正确定位，n 错类并漏掉同类目标；与 last 同图相比模式保留。n_better 的 IMG_20251104_164518：n 检出两个 overlap，R50 有错类/漏检。
- seed43/44 的 undercut_IMG_7293 均显示 R50 错类与漏检、n 正确检出；两模型优势不在所有图片上一致。
- 三个 seed 的 both_bad 首图都是 porosity_IMG_20251104_151907：两处小气孔均漏检，同时有误检，和 #18 last 首图相同。不是换成 best 后就消失。
- localization 首图：s42 weld_IMG_20251104_145643 的 R50/n matched IoU 为 0.964/0.759；s43 undercut_IMG_6461 为 0.960/0.765；s44 weld_IMG_6994 为 0.950/0.524。均见 n 框覆盖或边界偏离 GT，R50 更紧。这是定向选出的图，不是总体均值。
- 全 349 图案例阈值计数中，weld→undercut 均为 0，undercut→weld 在 R50 三 seed 为 2/1/1、n 为 2/3/3；可复现少量方向性混淆，但它不是上千次漏检/误检的主要解释。统计定义见 README。

#18 last 与 best seed42 的定向案例有 12/20 个文件名重叠，排序/入选发生变化；目视未见核心错误类型明显消失。R50 阈值 0.55→0.50，n 仍 0.20：R50 TP/FP/FN 从 1341/824/1173 变 1406/1009/1108，n 从 1396/1080/1118 变 1419/1234/1095。漏检略减同时误检增加，案例阈值 F1 反而从 R50 0.5732→0.5705、n 0.5595→0.5493；与 best 总体 AP 提升并不矛盾，指标定义不同，也不能把阈值变化的影响当成单独权重效应。

weld 表示合格焊缝，undercut 表示咬边缺陷。图像与阈值均在同一验证集上选择，定向图只作错误解释，不能代表部署总体误差。


## 三种子 AP50-95

单位百分数，42/43/44 均值 ± 样本标准差（ddof=1）；五类去掉合格焊缝 weld。

| 模型 | 六类 AP95 | 五类缺陷 AP95 |
|---|---:|---:|
| R50 | 50.0338 ± 0.2786 | 41.0222 ± 0.4876 |
| R18 | 46.2831 ± 0.2368 | 37.0738 ± 0.1333 |
| YOLO26-n | 45.1413 ± 0.6688 | 37.5303 ± 0.5613 |
| YOLO26-l | 39.5962 ± 8.7989 | 33.1018 ± 6.2002 |

## 定位与合并诊断

R50−YOLO26-n 的六类 AP 差（百分点）：IoU 0.5: +1.1733, IoU 0.75: +2.9184, IoU 0.9: +10.2468。
IoU 0.95 下 weld AP 三种子均值：R50 68.9099%, YOLO26-n 16.3253%。

| YOLO26-l seed | weld AP95 | undercut AP95 | 合并 AP95 |
|---|---:|---:|---:|
| 42 | 86.1303 | 86.7916 | 86.3288 |
| 43 | 83.1135 | 83.2137 | 82.5098 |
| 44 | 46.9618 | 46.2048 | 45.0378 |

l seed44 weld 逐 IoU AP：0.5: 83.9117%, 0.75: 46.3715%, 0.9: 2.0356%。
l seed44 混淆（GT→预测）：any: weld→undercut 0，undercut→weld 1; score>=0.3: weld→undercut 0，undercut→weld 1。
混淆为每 GT 取 IoU≥0.5 的最高分任意类检测，非一对一匹配；合并额外对重标注检测按 IoU≥0.7 去重，合并变化不能全部归因于类别混淆。

## best 与 #21 last 的类级差异

按组内三种子平均的类别 AP95 比较，仅列绝对差严格大于 2 个百分点；last 原表字节保留。

| 组 | 类别 | best AP95 | last AP95 | Δ百分点 |
|---|---|---:|---:|---:|
| R50 | overlap | 53.5423 | 50.3773 | +3.1650 |
| R18 | overlap | 49.7246 | 45.7794 | +3.9452 |

## 三种子案例与错误类型

每种子四组各 5 图，共 60 图。各模型阈值在同一验证集上按 F1 选择（0.05–0.95，步长 0.05），类别一致且 IoU≥0.5 贪心匹配。定向案例不代表总体误差发生率；不同种子阈值可能不同。

下表是全部 349 图在各自案例阈值下的计数，用于判断错误类型是否重复；不是 AP 的评估阈值。框不紧计数为 weld/undercut 同类 TP 中 0.5≤IoU<0.75；混淆为每 GT 的最高分任意类匹配，非一对一。

| seed/口径 | 模型 | 阈值 | TP | FP | FN | 框不紧 TP | weld→undercut | undercut→weld |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 42 | R50 | 0.50 | 1406 | 1009 | 1108 | 1 | 0 | 2 |
| 42 | YOLO26-n | 0.20 | 1419 | 1234 | 1095 | 1 | 0 | 2 |
| 43 | R50 | 0.55 | 1258 | 733 | 1256 | 1 | 0 | 1 |
| 43 | YOLO26-n | 0.25 | 1289 | 909 | 1225 | 3 | 0 | 3 |
| 44 | R50 | 0.55 | 1317 | 851 | 1197 | 1 | 0 | 1 |
| 44 | YOLO26-n | 0.25 | 1293 | 976 | 1221 | 6 | 0 | 3 |
| last_s42 | R50 | 0.55 | 1341 | 824 | 1173 | 1 | 0 | 2 |
| last_s42 | YOLO26-n | 0.20 | 1396 | 1080 | 1118 | 2 | 0 | 2 |

各 seed 的漏检、误检及定位不足以计数与图像共同说明；weld/undercut 混淆需逐模型看两方向数值，不能从图上颜色推断它是主要原因。seed42 与 #18 last 的差异也受 F1 最优阈值改变影响，不能单独归因于 best 权重。
关于目视核验和变化结论，见 [案例审阅记录](../rtdetr_vs_yolo26_iou_best_2026-10-09/visual_review.md)。

## 核验与文件

- 12 份 best 预测的 checkpoint SHA 与实际权重一致；同一 349 图标注、六类 AP 宏平均，best 总体与单类 AP95 由本轮逐 IoU 计算复现。
- CSV 352 行，均值与样本标准差已独立复算；60 PNG 结构核验，共 43.67 MiB。
- 2850 个既有文件、94 个源码/配置、三环境、冻结数据划分、原 HEAD/工作区/index/队列锁字节未变；原 3 提交及 122 旧日志保留。
- PR #23 首次实跑确认输出在原 DETR_ROOT 的 summary/iou_breakdown_best 下，临时克隆错误路径未产生。

[逐 IoU 原表](../rtdetr_vs_yolo26_iou_best_2026-10-09/iou_breakdown.md) · [CSV](../rtdetr_vs_yolo26_iou_best_2026-10-09/iou_breakdown.csv) · [JSON](../rtdetr_vs_yolo26_iou_best_2026-10-09/iou_breakdown.json) · [12 run 来源表](../rtdetr_vs_yolo26_iou_best_2026-10-09/best_vs_last.md) · [审计](../rtdetr_vs_yolo26_iou_best_2026-10-09/audit.json)
[best 案例 seed42](../rtdetr_vs_yolo26_cases_best_2026-10-09/s42/cases.md) · [seed43](../rtdetr_vs_yolo26_cases_best_2026-10-09/s43/cases.md) · [seed44](../rtdetr_vs_yolo26_cases_best_2026-10-09/s44/cases.md)

## 口径与限制

AP 使用 StableCOCOeval，IoU 0.50:0.05:0.95、101 召回点、maxDets=100，类别等权。weld 是合格焊缝，undercut 是咬边缺陷。候选 conf=0.001/maxdet=300 与固定置信度 Recall 不同。best 各种子独立选取；同验证集选择 best 的限制保留。原 last 报告与 #18 案例未修改，未重复运行 last。

# best 来源及 best/last AP50-95 对照

单位：AP 为百分数，差值为百分点；轮次均从 1 开始。12 个 run 各自选训练既定规则的 best，未按种子挑最高值。

| 模型 | seed | run | best 轮次 | 总轮数 | best AP95 | last AP95 | best−last |
|---|---:|---|---:|---:|---:|---:|---:|
| R50 | 42 | A6_s42 | 59 | 120 | 49.7136 | 48.7210 | +0.9925 |
| R50 | 43 | A6_s43 | 76 | 120 | 50.1674 | 49.3836 | +0.7838 |
| R50 | 44 | A6_s44 | 114 | 120 | 50.2204 | 49.9788 | +0.2416 |
| R18 | 42 | A2_s42 | 65 | 120 | 46.2136 | 45.5830 | +0.6305 |
| R18 | 43 | A2_s43 | 28 | 120 | 46.0888 | 44.8103 | +1.2785 |
| R18 | 44 | A2_s44 | 48 | 120 | 46.5469 | 45.8158 | +0.7311 |
| YOLO26-n | 42 | diagnostics/A3_b6_e300_s42 | 239 | 300 | 45.7882 | 45.3126 | +0.4756 |
| YOLO26-n | 43 | diagnostics/A3_b6_e300_s43 | 233 | 300 | 45.1831 | 44.7003 | +0.4828 |
| YOLO26-n | 44 | diagnostics/A3_b6_e300_s44 | 235 | 300 | 44.4526 | 44.0440 | +0.4086 |
| YOLO26-l | 42 | diagnostics/A4_b6_e300_s42 | 273 | 300 | 45.3769 | 45.0089 | +0.3680 |
| YOLO26-l | 43 | diagnostics/A4_b6_e300_s43 | 242 | 300 | 43.9417 | 43.8258 | +0.1159 |
| YOLO26-l | 44 | diagnostics/A4_b6_e300_s44 | 233 | 300 | 29.4700 | 29.1258 | +0.3442 |

RT-DETR：实际 best.pth 中 epoch 从 0 开始，表列为 checkpoint epoch + 1；预测 checkpoint_epoch 和 run_report best_epoch 已从 1 开始。YOLO：results.csv 原生 metrics/mAP50-95(B) 最大轮次；本轮六组均无并列。统一 COCO 评估 AP 与原生训练 AP 不混用。
同一验证集用于选 best 和最终评估，有选择偏差；last 仅复用原指标作对照，未重跑。

## 准备异常与建议

Git SSH22/443 和本地 HTTPS 下载先后停滞；采用现有缓存父提交和已认证 Git Data API 获取缺少的 signed commit/tree/source blob，并逐对象验证 Git SHA，使代码 HEAD 精确对应 main。仅旧选型报告 REPORT.pdf 的新 blob 未复制到服务器且稀疏排除，它不参与计算；自动审批拒绝了携带该 PDF 的完整对象包外发，未绕过。所有实际执行代码与指定 HEAD 字节一致。
辅助审计首次把已从 1 开始的 prediction/run_report epoch 再加一次，按实际源码和 checkpoint 修正；另修正辅助脚本量化环境路径到 benchmarks/weld_only/.venv_quant。初次失败日志保留本地；未修改实验源代码、环境、预测或指标。
建议后续引用本轮 best 表时明确权重口径，不将案例阈值/F1 的变化视为独立权重效应；l seed44 的种子不稳定性未由选择 best 消除。

## 保留原训练仓库

原 HEAD `daf048026372dd27d89f7eb9204411ed501c3ba7`，工作区、index 字节和 122 旧日志保持；不 pull/rebase/reset/checkout/push 原目录。
- `cb2e883595a4e260f8267b387399499e1e98e5ee` exp(quant): 归档 A2_s42 onnxruntime fp32 量化评估结果
- `3c633e4e8b100bae97cd038649f5d131dd2c3f85` exp(quant): 归档量化汇总表
- `daf048026372dd27d89f7eb9204411ed501c3ba7` docs(quant): 回报v5引擎成功及评估失败

## 本轮归档清单

仅以下结果/文档和 60 案例 PNG；不含预测、模型、数据、环境、凭据、日志或原目录提交。

- `CHANGELOG.md`
- `results/handoff/issue-24.md`
- `results/rtdetr_vs_yolo26_cases_best_2026-10-09/README.md`
- `results/rtdetr_vs_yolo26_cases_best_2026-10-09/s42/R50_better/01_undercut_IMG_7277.png`
- `results/rtdetr_vs_yolo26_cases_best_2026-10-09/s42/R50_better/02_weld_IMG_7015.png`
- `results/rtdetr_vs_yolo26_cases_best_2026-10-09/s42/R50_better/03_spatter_IMG_7123.png`
- `results/rtdetr_vs_yolo26_cases_best_2026-10-09/s42/R50_better/04_spatter_IMG_7124.png`
- `results/rtdetr_vs_yolo26_cases_best_2026-10-09/s42/R50_better/05_spatter_IMG_7145.png`
- `results/rtdetr_vs_yolo26_cases_best_2026-10-09/s42/YOLO26-n_better/01_IMG_20251104_164518.png`
- `results/rtdetr_vs_yolo26_cases_best_2026-10-09/s42/YOLO26-n_better/02_overlap_IMG_20251104_164518.png`
- `results/rtdetr_vs_yolo26_cases_best_2026-10-09/s42/YOLO26-n_better/03_undercut_IMG_7293.png`
- `results/rtdetr_vs_yolo26_cases_best_2026-10-09/s42/YOLO26-n_better/04_spatter_IMG_6320.png`
- `results/rtdetr_vs_yolo26_cases_best_2026-10-09/s42/YOLO26-n_better/05_spatter_IMG_6317.png`
- `results/rtdetr_vs_yolo26_cases_best_2026-10-09/s42/both_bad/01_porosity_IMG_20251104_151907.png`
- `results/rtdetr_vs_yolo26_cases_best_2026-10-09/s42/both_bad/02_slag_IMG_20251104_155552.png`
- `results/rtdetr_vs_yolo26_cases_best_2026-10-09/s42/both_bad/03_slag_IMG_20251104_155756.png`
- `results/rtdetr_vs_yolo26_cases_best_2026-10-09/s42/both_bad/04_spatter_IMG_6408.png`
- `results/rtdetr_vs_yolo26_cases_best_2026-10-09/s42/both_bad/05_spatter_IMG_7125.png`
- `results/rtdetr_vs_yolo26_cases_best_2026-10-09/s42/cases.csv`
- `results/rtdetr_vs_yolo26_cases_best_2026-10-09/s42/cases.md`
- `results/rtdetr_vs_yolo26_cases_best_2026-10-09/s42/localization/01_weld_IMG_20251104_145643.png`
- `results/rtdetr_vs_yolo26_cases_best_2026-10-09/s42/localization/02_undercut_IMG_6489.png`
- `results/rtdetr_vs_yolo26_cases_best_2026-10-09/s42/localization/03_weld_IMG_20251104_145440.png`
- `results/rtdetr_vs_yolo26_cases_best_2026-10-09/s42/localization/04_weld_IMG_20251104_163209.png`
- `results/rtdetr_vs_yolo26_cases_best_2026-10-09/s42/localization/05_weld_IMG_7020.png`
- `results/rtdetr_vs_yolo26_cases_best_2026-10-09/s42/summary.json`
- `results/rtdetr_vs_yolo26_cases_best_2026-10-09/s43/R50_better/01_undercut_IMG_20251104_153023.png`
- `results/rtdetr_vs_yolo26_cases_best_2026-10-09/s43/R50_better/02_undercut_IMG_6450.png`
- `results/rtdetr_vs_yolo26_cases_best_2026-10-09/s43/R50_better/03_undercut_IMG_6503.png`
- `results/rtdetr_vs_yolo26_cases_best_2026-10-09/s43/R50_better/04_undercut_IMG_7276.png`
- `results/rtdetr_vs_yolo26_cases_best_2026-10-09/s43/R50_better/05_undercut_IMG_7277.png`
- `results/rtdetr_vs_yolo26_cases_best_2026-10-09/s43/YOLO26-n_better/01_undercut_IMG_7293.png`
- `results/rtdetr_vs_yolo26_cases_best_2026-10-09/s43/YOLO26-n_better/02_spatter_IMG_6360.png`
- `results/rtdetr_vs_yolo26_cases_best_2026-10-09/s43/YOLO26-n_better/03_spatter_IMG_6320.png`
- `results/rtdetr_vs_yolo26_cases_best_2026-10-09/s43/YOLO26-n_better/04_slag_IMG_20251104_163931.png`
- `results/rtdetr_vs_yolo26_cases_best_2026-10-09/s43/YOLO26-n_better/05_slag_IMG_6933.png`
- `results/rtdetr_vs_yolo26_cases_best_2026-10-09/s43/both_bad/01_porosity_IMG_20251104_151907.png`
- `results/rtdetr_vs_yolo26_cases_best_2026-10-09/s43/both_bad/02_slag_IMG_20251104_155756.png`
- `results/rtdetr_vs_yolo26_cases_best_2026-10-09/s43/both_bad/03_spatter_IMG_7123.png`
- `results/rtdetr_vs_yolo26_cases_best_2026-10-09/s43/both_bad/04_spatter_IMG_7125.png`
- `results/rtdetr_vs_yolo26_cases_best_2026-10-09/s43/both_bad/05_porosity_IMG_20251104_151235.png`
- `results/rtdetr_vs_yolo26_cases_best_2026-10-09/s43/cases.csv`
- `results/rtdetr_vs_yolo26_cases_best_2026-10-09/s43/cases.md`
- `results/rtdetr_vs_yolo26_cases_best_2026-10-09/s43/localization/01_undercut_IMG_6461.png`
- `results/rtdetr_vs_yolo26_cases_best_2026-10-09/s43/localization/02_weld_IMG_7022.png`
- `results/rtdetr_vs_yolo26_cases_best_2026-10-09/s43/localization/03_weld_IMG_20251104_145643.png`
- `results/rtdetr_vs_yolo26_cases_best_2026-10-09/s43/localization/04_weld_IMG_7026.png`
- `results/rtdetr_vs_yolo26_cases_best_2026-10-09/s43/localization/05_weld_IMG_7020.png`
- `results/rtdetr_vs_yolo26_cases_best_2026-10-09/s43/summary.json`
- `results/rtdetr_vs_yolo26_cases_best_2026-10-09/s44/R50_better/01_undercut_IMG_6450.png`
- `results/rtdetr_vs_yolo26_cases_best_2026-10-09/s44/R50_better/02_undercut_IMG_7276.png`
- `results/rtdetr_vs_yolo26_cases_best_2026-10-09/s44/R50_better/03_weld_IMG_20251104_145440.png`
- `results/rtdetr_vs_yolo26_cases_best_2026-10-09/s44/R50_better/04_weld_IMG_6294.png`
- `results/rtdetr_vs_yolo26_cases_best_2026-10-09/s44/R50_better/05_weld_IMG_6991.png`
- `results/rtdetr_vs_yolo26_cases_best_2026-10-09/s44/YOLO26-n_better/01_undercut_IMG_7293.png`
- `results/rtdetr_vs_yolo26_cases_best_2026-10-09/s44/YOLO26-n_better/02_spatter_IMG_6324.png`
- `results/rtdetr_vs_yolo26_cases_best_2026-10-09/s44/YOLO26-n_better/03_porosity_IMG_6650.png`
- `results/rtdetr_vs_yolo26_cases_best_2026-10-09/s44/YOLO26-n_better/04_porosity_IMG_6560.png`
- `results/rtdetr_vs_yolo26_cases_best_2026-10-09/s44/YOLO26-n_better/05_IMG_6782.png`
- `results/rtdetr_vs_yolo26_cases_best_2026-10-09/s44/both_bad/01_porosity_IMG_20251104_151907.png`
- `results/rtdetr_vs_yolo26_cases_best_2026-10-09/s44/both_bad/02_slag_IMG_20251104_155756.png`
- `results/rtdetr_vs_yolo26_cases_best_2026-10-09/s44/both_bad/03_spatter_IMG_7123.png`
- `results/rtdetr_vs_yolo26_cases_best_2026-10-09/s44/both_bad/04_spatter_IMG_7125.png`
- `results/rtdetr_vs_yolo26_cases_best_2026-10-09/s44/both_bad/05_porosity_IMG_20251104_151645.png`
- `results/rtdetr_vs_yolo26_cases_best_2026-10-09/s44/cases.csv`
- `results/rtdetr_vs_yolo26_cases_best_2026-10-09/s44/cases.md`
- `results/rtdetr_vs_yolo26_cases_best_2026-10-09/s44/localization/01_weld_IMG_6994.png`
- `results/rtdetr_vs_yolo26_cases_best_2026-10-09/s44/localization/02_undercut_IMG_6488.png`
- `results/rtdetr_vs_yolo26_cases_best_2026-10-09/s44/localization/03_weld_IMG_7018.png`
- `results/rtdetr_vs_yolo26_cases_best_2026-10-09/s44/localization/04_undercut_IMG_20251104_165615.png`
- `results/rtdetr_vs_yolo26_cases_best_2026-10-09/s44/localization/05_spatter_IMG_6419.png`
- `results/rtdetr_vs_yolo26_cases_best_2026-10-09/s44/summary.json`
- `results/rtdetr_vs_yolo26_iou_best_2026-10-09/README.md`
- `results/rtdetr_vs_yolo26_iou_best_2026-10-09/audit.json`
- `results/rtdetr_vs_yolo26_iou_best_2026-10-09/best_sources.json`
- `results/rtdetr_vs_yolo26_iou_best_2026-10-09/best_vs_last.csv`
- `results/rtdetr_vs_yolo26_iou_best_2026-10-09/best_vs_last.md`
- `results/rtdetr_vs_yolo26_iou_best_2026-10-09/case_findings.json`
- `results/rtdetr_vs_yolo26_iou_best_2026-10-09/findings.json`
- `results/rtdetr_vs_yolo26_iou_best_2026-10-09/iou_breakdown.csv`
- `results/rtdetr_vs_yolo26_iou_best_2026-10-09/iou_breakdown.json`
- `results/rtdetr_vs_yolo26_iou_best_2026-10-09/iou_breakdown.md`
- `results/rtdetr_vs_yolo26_iou_best_2026-10-09/provenance.json`
- `results/rtdetr_vs_yolo26_iou_best_2026-10-09/stage_records.json`
- `results/rtdetr_vs_yolo26_iou_best_2026-10-09/visual_review.md`

实际提交哈希由发布后的 issue 回报及本地 publication.json 给出（避免文件内自引用提交哈希）。

补充：s42 的 YOLO26-n_better 第 1/2 张 PNG 字节相同（两条验证记录的文件名不同）；原输出保留，60 个 PNG 文件不等于 60 个独立场景，不作独立样本推断。

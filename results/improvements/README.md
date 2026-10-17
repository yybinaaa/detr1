# A6 优化实验台账

在基线 A6（RT-DETR-R50 + 官方增强）上做过的所有优化实验，按时间顺序记录。本页由 `python3 scripts/improvement_board.py` 从 [ledger.yaml](ledger.yaml) 生成，数字全部读自各实验归档的统一评估文件，不要手改。

- 基线 A6：best AP50:95 **50.03 ± 0.28**（seed 42/43/44），last 49.36。
- 差值一律按同种子配对（实验 seed s − A6 seed s），用 best 权重。
- 结论规则：新实验只跑 seed 42，与 A6 同种子的差值 ≥ 0.8 为**有效提升**，≤ 0.3 为**无提升**（≤ −0.8 为**变差**），中间为**待定**（看逐类 AP 和错误分解，不补种子）。已有三个种子的条目按平均差与 0.56（2 倍 A6 种子标准差）比较。

## 总表

| 编号 | 改动 | 类别 | 重训 | 种子 | best AP50:95 | 与 A6 差（同种子） | last AP50:95 | 气孔 | 夹渣 | 飞溅 | 结论 | issue |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| [A6](../../results/rtdetr_vs_yolo26_selection_report_2026-10-09/REPORT.md) | RT-DETR-R50 + 官方增强（基线） | 基线 | 是 | 42/43/44 | 50.03 ± 0.28 | — | 49.36 | — | — | — | **基线** | — |
| [S1600](../../results/rtdetr_vs_yolo26_size_probe_2026-10-10/README.md) | 推理输入放大到 1600（不重训） | 推理设置 | 否 | 42/43/44 | 49.49 ± 0.38 | -0.54（-0.65、-0.35、-0.64） | — | -0.32 | -0.36 | -2.48 | **无提升** | [#32](https://github.com/yybinaaa/detr1/issues/32) |
| [S1920](../../results/rtdetr_vs_yolo26_size_probe_2026-10-10/README.md) | 推理输入放大到 1920（不重训） | 推理设置 | 否 | 42/43/44 | 47.95 ± 0.17 | -2.09（-1.61、-2.40、-2.24） | — | -1.67 | -1.74 | -4.46 | **变差** | [#32](https://github.com/yybinaaa/detr1/issues/32) |
| [D1](../../results/dfine_weld_2026-10-11/README.md) | 换成 D-FINE-L（含 GO-LSD 自蒸馏） | 模型结构 | 是 | 42 | 49.57 | -0.14（-0.14） | 48.06 | -0.98 | +1.18 | -1.33 | **无提升** | [#30](https://github.com/yybinaaa/detr1/issues/30) |
| [D2](../../results/dfine_weld_2026-10-11/README.md) | 换成 D-FINE-L（去掉 GO-LSD） | 模型结构 | 是 | 42 | 49.98 | +0.26（+0.26） | 48.66 | -0.47 | +1.87 | -1.13 | **无提升** | [#30](https://github.com/yybinaaa/detr1/issues/30) |
| [C1](../../results/rtdetr_vs_yolo26_c1_mal_2026-10-17_seeds42_43/README.md) | 分类损失换成 MAL | 损失函数 | 是 | 42/43 | 50.19 ± 0.31 | +0.25（+0.69、-0.19） | 49.29 | -0.25 | -0.13 | +0.54 | **无提升** | [#34](https://github.com/yybinaaa/detr1/issues/34) |
| [D3](../../results/handoff/issue-44.md) | D-FINE-L 去 GO-LSD，训练缩短到 60 轮 | 训练策略 | 是 | 42 | 49.41 | -0.30（-0.30） | 48.67 | -0.40 | +1.27 | -2.83 | **无提升** | [#44](https://github.com/yybinaaa/detr1/issues/44) |
| [G1](../../results/handoff/issue-45.md) | D3 训练长度上打开 GO-LSD（loss_ddf 1.5） | 损失函数 | 是 | 42 | 48.92 | -0.80（-0.80） | 48.23 | -0.99 | +0.17 | -2.98 | **无提升** | [#45](https://github.com/yybinaaa/detr1/issues/45) |
| [G2](../../results/handoff/issue-46.md) | D3 训练长度上打开 GO-LSD（loss_ddf 3.0） | 损失函数 | 是 | 42 | 49.71 | +0.00（+0.00） | 48.88 | -0.64 | +0.46 | -1.52 | **无提升** | [#46](https://github.com/yybinaaa/detr1/issues/46) |

气孔、夹渣、飞溅三列是该类 AP50:95 与 A6 的同种子平均差。

## 与 A6 的差值

![与 A6 的同种子差值](board.svg)

## 分指标、分类别差值

![分指标、分类别差值](per_class.svg)

## 训练曲线

![逐轮验证 AP](curves.svg)

## 各实验说明

- **A6 RT-DETR-R50 + 官方增强（基线）**（2026-10-06）：1280 拉伸输入；颜色扰动、水平翻转、RandomZoomOut、RandomIoUCrop；120 轮，第 100 轮降学习率；batch 6；COCO 预训练。[结果说明](../../results/rtdetr_vs_yolo26_selection_report_2026-10-09/REPORT.md)
- **S1600 推理输入放大到 1600（不重训）**（2026-10-10）：用 A6 的 best 权重，推理输入从 1280 改为 1600。训练仍是 1280，只换推理尺寸；不能代表 1600 重训的效果。[结果说明](../../results/rtdetr_vs_yolo26_size_probe_2026-10-10/README.md)
- **S1920 推理输入放大到 1920（不重训）**（2026-10-10）：用 A6 的 best 权重，推理输入从 1280 改为 1920。训练仍是 1280，只换推理尺寸；不能代表 1920 重训的效果。[结果说明](../../results/rtdetr_vs_yolo26_size_probe_2026-10-10/README.md)
- **D1 换成 D-FINE-L（含 GO-LSD 自蒸馏）**（2026-10-11）：骨干 HGNetv2-B4，框回归改为逐层细化的边界分布（FDR），加 GO-LSD 自蒸馏；训练协议同 A6。第 46 轮断电后续训；best 按 D-FINE 自带的逐轮验证选择。[结果说明](../../results/dfine_weld_2026-10-11/README.md)
- **D2 换成 D-FINE-L（去掉 GO-LSD）**（2026-10-11）：同 D1，只把自蒸馏损失 loss_ddf 置 0。best 按 D-FINE 自带的逐轮验证选择。[结果说明](../../results/dfine_weld_2026-10-11/README.md)
- **C1 分类损失换成 MAL**（2026-10-17）：分类损失从 VFL 换成 DEIM 的 MAL（gamma 1.5），其余与 A6 相同。seed 42 第 5 轮中断后从断点续训；seed 44 未跑。[结果说明](../../results/rtdetr_vs_yolo26_c1_mal_2026-10-17_seeds42_43/README.md)
- **D3 D-FINE-L 去 GO-LSD，训练缩短到 60 轮**（2026-10-17）：同 D2，训练改为 60 轮、第 40 轮后学习率乘 0.1、最后 6 轮关闭颜色扰动、ZoomOut、IoUCrop；训练长度与 A6 不同。前 40 轮配置与 D2 完全相同，两次运行的逐轮 AP 差异是同种子重复运行的噪声（D-FINE 未开确定性训练）；best 按 D-FINE 自带的逐轮验证选择。[结果说明](../../results/handoff/issue-44.md)
- **G1 D3 训练长度上打开 GO-LSD（loss_ddf 1.5）**（2026-10-17）：同 D3，只打开 GO-LSD 自蒸馏，loss_ddf 1.5（官方默认）。best 按 D-FINE 自带的逐轮验证选择。[结果说明](../../results/handoff/issue-45.md)
- **G2 D3 训练长度上打开 GO-LSD（loss_ddf 3.0）**（2026-10-17）：同 G1，loss_ddf 从 1.5 加到 3.0。best 按 D-FINE 自带的逐轮验证选择。[结果说明](../../results/handoff/issue-46.md)

## 候选方向（未跑）

- **1600 输入重新训练**：S1600 显示小于 8 px 的气孔召回从 27% 升到 35%，但 16–32 px 的气孔下降；重训能否两头兼顾还不知道
- **D-FINE-X（约 62M 参数）**：检验 D-FINE 打平 A6 是否因为参数量；D-FINE-L 训练后期过拟合，预期收益不大

## 追加新实验

1. 结果归档后，在 `ledger.yaml` 的 `entries` 末尾追加一个条目，`runs` 指向 seed 42 的 `eval/best_metrics.json`、`eval/last_metrics.json` 和逐轮曲线。
2. 运行 `python3 scripts/improvement_board.py`，把台账和生成的文件一起提交。

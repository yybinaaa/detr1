# A6 优化实验台账

在基线 A6（RT-DETR-R50 + 官方增强）上做过的所有优化实验，按时间顺序记录。本页由 `python3 scripts/improvement_board.py` 从 [ledger.yaml](ledger.yaml) 生成，数字全部读自各实验归档的统一评估文件，不要手改。

- 基线 A6：best AP50:95 **50.03 ± 0.28**（seed 42/43/44），last 49.36。
- 差值一律按同种子配对（实验 seed s − A6 seed s），用 best 权重。
- 结论规则：新实验只跑 seed 42，与 A6 同种子的差值 ≥ 0.3 为**有效提升**，≤ −0.3 为**变差**，其余为**无提升**。单种子的配对差自带约 ±0.4 的种子噪声，有效提升只说明值得继续。已有三个种子的条目按平均差与 0.56（2 倍 A6 种子标准差）比较。

## 总表

| 编号 | 改动 | 类别 | 重训 | 种子 | best AP50:95 | 与 A6 差（同种子） | last AP50:95 | 气孔 | 夹渣 | 飞溅 | 结论 | issue |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| [A6](../../results/rtdetr_vs_yolo26_selection_report_2026-10-09/REPORT.md) | RT-DETR-R50 + 官方增强（基线） | 基线 | 是 | 42/43/44 | 50.03 ± 0.28 | — | 49.36 | — | — | — | **基线** | — |
| [S1600](../../results/rtdetr_vs_yolo26_size_probe_2026-10-10/README.md) | 推理输入放大到 1600（不重训） | 推理设置 | 否 | 42/43/44 | 49.49 ± 0.38 | -0.54（-0.65、-0.35、-0.64） | — | -0.32 | -0.36 | -2.48 | **无提升** | [#32](https://github.com/yybinaaa/detr1/issues/32) |
| [S1920](../../results/rtdetr_vs_yolo26_size_probe_2026-10-10/README.md) | 推理输入放大到 1920（不重训） | 推理设置 | 否 | 42/43/44 | 47.95 ± 0.17 | -2.09（-1.61、-2.40、-2.24） | — | -1.67 | -1.74 | -4.46 | **变差** | [#32](https://github.com/yybinaaa/detr1/issues/32) |
| [D1](../../results/dfine_weld_2026-10-11/README.md) | 换成 D-FINE-L（含 GO-LSD 自蒸馏） | 模型结构 | 是 | 42 | 49.57 | -0.14（-0.14） | 48.06 | -0.98 | +1.18 | -1.33 | **无提升** | [#30](https://github.com/yybinaaa/detr1/issues/30) |
| [D2](../../results/dfine_weld_2026-10-11/README.md) | 换成 D-FINE-L（去掉 GO-LSD） | 模型结构 | 是 | 42 | 49.98 | +0.26（+0.26） | 48.66 | -0.47 | +1.87 | -1.13 | **无提升** | [#30](https://github.com/yybinaaa/detr1/issues/30) |
| [C1](../../results/rtdetr_vs_yolo26_c1_mal_2026-10-17_seeds42_43/README.md) | 分类损失换成 MAL | 损失函数 | 是 | 42/43 | 50.19 ± 0.31 | +0.25（+0.69、-0.19） | 49.29 | -0.25 | -0.13 | +0.54 | **无提升** | [#34](https://github.com/yybinaaa/detr1/issues/34) |
| [D3](../../results/handoff/issue-44.md) | D-FINE-L 去 GO-LSD，训练缩短到 60 轮 | 训练策略 | 是 | 42 | 49.41 | -0.30（-0.30） | 48.67 | -0.40 | +1.27 | -2.83 | **变差** | [#44](https://github.com/yybinaaa/detr1/issues/44) |
| [G1](../../results/handoff/issue-45.md) | D3 训练长度上打开 GO-LSD（loss_ddf 1.5） | 损失函数 | 是 | 42 | 48.92 | -0.80（-0.80） | 48.23 | -0.99 | +0.17 | -2.98 | **变差** | [#45](https://github.com/yybinaaa/detr1/issues/45) |
| [G2](../../results/handoff/issue-46.md) | D3 训练长度上打开 GO-LSD（loss_ddf 3.0） | 损失函数 | 是 | 42 | 49.71 | +0.00（+0.00） | 48.88 | -0.64 | +0.46 | -1.52 | **无提升** | [#46](https://github.com/yybinaaa/detr1/issues/46) |
| [G3](../../results/handoff/issue-49.md) | D3 训练长度上 GO-LSD 降到 0.5（loss_ddf 0.5） | 损失函数 | 是 | 42 | 49.65 | -0.07（-0.07） | 48.49 | -0.58 | +0.53 | +0.13 | **无提升** | [#49](https://github.com/yybinaaa/detr1/issues/49) |
| [G4](../../results/handoff/issue-50.md) | G1 的蒸馏温度降到 2 | 损失函数 | 是 | 42 | 49.18 | -0.53（-0.53） | 48.69 | -1.14 | +1.14 | -2.52 | **变差** | [#50](https://github.com/yybinaaa/detr1/issues/50) |
| [G5](../../results/handoff/issue-51.md) | G1 的蒸馏温度加到 10 | 损失函数 | 是 | 42 | 49.69 | -0.02（-0.02） | 49.11 | -0.91 | +0.67 | -1.81 | **无提升** | [#51](https://github.com/yybinaaa/detr1/issues/51) |
| [P1](../../results/dfine_round3_2026-10-20/P1/README.md) | D1 学习率减半 | 训练策略 | 是 | 42 | 49.29 | -0.42（-0.42） | 49.12 | -0.76 | +1.86 | -2.97 | **变差** | [#59](https://github.com/yybinaaa/detr1/issues/59) |
| [P2](../../results/dfine_round3_2026-10-20/P2/README.md) | D1 权重衰减加到 5e-4 | 训练策略 | 是 | 42 | 49.66 | -0.05（-0.05） | 48.85 | -0.07 | +0.59 | -1.25 | **无提升** | [#59](https://github.com/yybinaaa/detr1/issues/59) |
| [P3](../../results/dfine_round3_2026-10-20/P3/README.md) | D1 编码器 dropout 0.1 | 模型结构 | 是 | 42 | 49.59 | -0.12（-0.12） | 49.03 | -1.08 | +1.52 | -2.87 | **无提升** | [#59](https://github.com/yybinaaa/detr1/issues/59) |
| [P4](../../results/dfine_round3_2026-10-20/P4/README.md) | D1 分类损失权重加倍 | 损失函数 | 是 | 42 | 50.08 | +0.37（+0.37） | 49.65 | -0.25 | +0.58 | +0.29 | **有效提升** | [#59](https://github.com/yybinaaa/detr1/issues/59) |
| [P5](../../results/dfine_round3_2026-10-20/P5/README.md) | D1 匹配分类代价加倍 | 损失函数 | 是 | 42 | 49.54 | -0.18（-0.18） | 48.53 | -1.07 | +0.04 | -0.22 | **无提升** | [#59](https://github.com/yybinaaa/detr1/issues/59) |
| [P6](../../results/dfine_round3_2026-10-20/P6/README.md) | D1 查询数 500 | 模型结构 | 是 | 42 | 50.08 | +0.36（+0.36） | 49.49 | -0.46 | +0.46 | -0.37 | **有效提升** | [#59](https://github.com/yybinaaa/detr1/issues/59) |
| [P7](../../results/dfine_round3_2026-10-20/P7/README.md) | D1 去噪查询 200 | 训练策略 | 是 | 42 | 49.60 | -0.12（-0.12） | 49.02 | -0.40 | +1.67 | -2.26 | **无提升** | [#59](https://github.com/yybinaaa/detr1/issues/59) |
| [P8](../../results/dfine_round3_2026-10-20/P8/README.md) | D1 reg_scale 8 | 模型结构 | 是 | 42 | 49.79 | +0.07（+0.07） | 49.59 | -0.90 | +1.08 | -2.21 | **无提升** | [#59](https://github.com/yybinaaa/detr1/issues/59) |
| [P9](../../results/dfine_round3_2026-10-20/P9/README.md) | D1 FGL 损失权重加倍 | 损失函数 | 是 | 42 | 49.63 | -0.09（-0.09） | 48.60 | -0.62 | +1.47 | -1.28 | **无提升** | [#59](https://github.com/yybinaaa/detr1/issues/59) |
| [P10](../../results/dfine_round3_2026-10-20/P10/README.md) | D1 去掉 RandomZoomOut | 数据增强 | 是 | 42 | 48.55 | -1.16（-1.16） | 47.49 | -1.15 | -0.78 | -1.67 | **变差** | [#59](https://github.com/yybinaaa/detr1/issues/59) |
| [H1](../../results/runs/rtdetr_vs_yolo26/H1_s42/issue69_summary/README.md) | 输入 1280 改为 1600 重训 | 输入尺寸 | 是 | 42 | 50.20 | +0.49（+0.49） | 49.75 | +0.15 | +0.68 | -1.11 | **有效提升** | [#69](https://github.com/yybinaaa/detr1/issues/69) |
| [G6](../../results/handoff/issue-53.md) | D1 的 GO-LSD 权重加到 3.0（120 轮） | 损失函数 | 是 | 42 | 49.39 | -0.33（-0.33） | 48.51 | -0.26 | +0.24 | -2.33 | **变差** | [#53](https://github.com/yybinaaa/detr1/issues/53) |
| [M1](../../results/handoff/issue-55.md) | D2 关掉全局最优匹配 | 损失函数 | 是 | 42 | 50.17 | +0.45（+0.45） | 49.21 | -0.49 | +0.73 | -0.47 | **有效提升** | [#55](https://github.com/yybinaaa/detr1/issues/55) |
| [M2](../../results/handoff/issue-56.md) | D1 关掉全局最优匹配 | 损失函数 | 是 | 42 | 49.73 | +0.01（+0.01） | 49.18 | -0.10 | +1.94 | -0.68 | **无提升** | [#56](https://github.com/yybinaaa/detr1/issues/56) |
| [F4](../../results/handoff/issue-74.md) | 加 stride-4 特征层 | 模型结构 | 是 | 42 | 49.34 | -0.38（-0.38） | 48.84 | -1.02 | -0.74 | -0.94 | **变差** | [#74](https://github.com/yybinaaa/detr1/issues/74) |
| [NF4](../../results/handoff/issue-74.md) | stride-4 特征层 + NWD 损失与匹配 | 模型结构 | 是 | 42 | 48.79 | -0.92（-0.92） | 48.06 | -0.64 | -0.41 | -3.09 | **变差** | [#74](https://github.com/yybinaaa/detr1/issues/74) |
| [N1](../../results/handoff/issue-73.md) | 框损失加 NWD | 损失函数 | 是 | 42 | 49.99 | +0.28（+0.28） | 49.42 | -0.81 | -1.26 | +0.02 | **无提升** | [#73](https://github.com/yybinaaa/detr1/issues/73) |
| [N2](../../results/handoff/issue-73.md) | NWD 损失与匹配 | 损失函数 | 是 | 42 | 49.45 | -0.26（-0.26） | 48.65 | -1.25 | -0.53 | -2.39 | **无提升** | [#73](https://github.com/yybinaaa/detr1/issues/73) |
| [SL2](../../results/rtdetr_vs_yolo26_tile_probe_2026-10-28/README.md) | 切片推理 2×2（不重训） | 推理设置 | 否 | 42 | 48.61 | -1.10（-1.10） | — | -2.91 | -3.73 | -0.00 | **变差** | [#77](https://github.com/yybinaaa/detr1/issues/77) |
| [SL3](../../results/rtdetr_vs_yolo26_tile_probe_2026-10-28/README.md) | 切片推理 3×3（不重训） | 推理设置 | 否 | 42 | 47.74 | -1.98（-1.98） | — | -4.82 | -7.00 | +0.02 | **变差** | [#77](https://github.com/yybinaaa/detr1/issues/77) |
| [V2](../../results/handoff/issue-78.md) | VFL 权重 2 | 损失函数 | 是 | 42 | 50.33 | +0.62（+0.62） | 49.95 | -1.07 | +0.38 | +0.34 | **有效提升** | [#78](https://github.com/yybinaaa/detr1/issues/78) |
| [Q5](../../results/handoff/issue-78.md) | 500 个查询 | 模型结构 | 是 | 42 | 49.51 | -0.20（-0.20） | 49.15 | -1.87 | -0.93 | -0.20 | **无提升** | [#78](https://github.com/yybinaaa/detr1/issues/78) |
| [V3](../../results/handoff/issue-80.md) | VFL 权重 3 | 损失函数 | 是 | 42 | 50.44 | +0.73（+0.73） | 50.27 | -0.43 | +0.03 | +1.65 | **有效提升** | [#80](https://github.com/yybinaaa/detr1/issues/80) |
| [VC](../../results/handoff/issue-80.md) | VFL 权重 2 + 匹配分类代价 4 | 损失函数 | 是 | 42 | 49.65 | -0.07（-0.07） | 49.36 | -0.86 | -2.02 | +0.19 | **无提升** | [#80](https://github.com/yybinaaa/detr1/issues/80) |
| [VM](../../results/handoff/issue-80.md) | MAL 权重 2 | 损失函数 | 是 | 42 | 50.24 | +0.53（+0.53） | 49.87 | -0.47 | -0.76 | +0.86 | **有效提升** | [#80](https://github.com/yybinaaa/detr1/issues/80) |
| [VH](../../results/handoff/issue-80.md) | 1600 输入 + VFL 权重 2 | 输入尺寸 | 是 | 42 | 50.01 | +0.29（+0.29） | 49.71 | -0.81 | +0.69 | -1.91 | **无提升** | [#80](https://github.com/yybinaaa/detr1/issues/80) |
| [V4](../../results/handoff/issue-82.md) | VFL 权重 4 | 损失函数 | 是 | 42 | 50.19 | +0.47（+0.47） | 49.47 | -0.71 | -1.10 | +2.45 | **有效提升** | [#82](https://github.com/yybinaaa/detr1/issues/82) |
| [V3G](../../results/handoff/issue-84.md) | VFL 权重 3 + gamma 1.5 | 损失函数 | 是 | 42 | 49.91 | +0.19（+0.19） | 49.72 | -0.78 | +0.16 | +1.89 | **无提升** | [#84](https://github.com/yybinaaa/detr1/issues/84) |
| [V3A](../../results/handoff/issue-84.md) | VFL 权重 3 + alpha 0.5 | 损失函数 | 是 | 42 | 49.95 | +0.24（+0.24） | 49.78 | -1.71 | +0.35 | -0.43 | **无提升** | [#84](https://github.com/yybinaaa/detr1/issues/84) |
| [V3D](../../results/handoff/issue-84.md) | VFL 权重 3 + 去噪查询 200 | 训练策略 | 是 | 42 | 50.29 | +0.57（+0.57） | 50.12 | -1.53 | +0.01 | +1.33 | **有效提升** | [#84](https://github.com/yybinaaa/detr1/issues/84) |
| [V3K](../../results/handoff/issue-84.md) | VFL 权重 3 + 匹配分类代价 1 | 损失函数 | 是 | 42 | 50.63 | +0.92（+0.92） | 50.39 | -0.28 | +0.45 | +0.98 | **有效提升** | [#84](https://github.com/yybinaaa/detr1/issues/84) |
| [V3W](../../results/handoff/issue-84.md) | VFL 权重 3 + 权重衰减 5e-4 | 训练策略 | 是 | 42 | 50.12 | +0.41（+0.41） | 50.11 | -0.99 | +0.52 | +1.61 | **有效提升** | [#84](https://github.com/yybinaaa/detr1/issues/84) |
| [KC5](../../results/handoff/issue-87.md) | VFL 权重 3 + 匹配分类代价 0.5 | 损失函数 | 是 | 42 | 49.18 | -0.54（-0.54） | 48.94 | -2.26 | -0.18 | -0.78 | **变差** | [#87](https://github.com/yybinaaa/detr1/issues/87) |
| [KG4](../../results/handoff/issue-87.md) | VFL 权重 3 + 匹配分类代价 1 + 匹配 GIoU 代价 4 | 损失函数 | 是 | 42 | 49.32 | -0.39（-0.39） | 49.05 | -1.78 | -1.35 | -0.61 | **变差** | [#87](https://github.com/yybinaaa/detr1/issues/87) |
| [KD2](../../results/handoff/issue-87.md) | VFL 权重 3 + 匹配分类代价 1 + 去噪查询 200 | 训练策略 | 是 | 42 | 49.85 | +0.13（+0.13） | 49.26 | -0.54 | -0.77 | -1.33 | **无提升** | [#87](https://github.com/yybinaaa/detr1/issues/87) |
| [KL3](../../results/handoff/issue-87.md) | VFL 权重 3 + 匹配分类代价 1 + GIoU 损失权重 3 | 损失函数 | 是 | 42 | 49.65 | -0.07（-0.07） | 49.11 | -0.83 | -0.02 | +0.29 | **无提升** | [#87](https://github.com/yybinaaa/detr1/issues/87) |
| [KQ2](../../results/handoff/issue-87.md) | VFL 权重 3 + 匹配分类代价 1 + 200 个查询 | 模型结构 | 是 | 42 | 50.14 | +0.43（+0.43） | 50.13 | +0.14 | -0.32 | +0.26 | **有效提升** | [#87](https://github.com/yybinaaa/detr1/issues/87) |
| [R18A](../../results/handoff/issue-89.md) | RT-DETR-R18 + 官方增强（蒸馏的学生基线） | 学生基线 | 是 | 42 | 49.64 | -0.07（-0.07） | 49.51 | -1.78 | +0.14 | -1.31 | **无提升** | [#89](https://github.com/yybinaaa/detr1/issues/89) |
| [KDG18](../../results/handoff/issue-89.md) | R18 学生 + A6 老师的查询蒸馏（KD-DETR，专用点加通用点） | 蒸馏 | 是 | 42 | 50.97 | +1.26（+1.26） | 50.92 | -1.41 | +1.35 | +2.26 | **有效提升** | [#89](https://github.com/yybinaaa/detr1/issues/89) |
| [DQ18](../../results/handoff/issue-89.md) | R18 学生 + A6 老师的查询蒸馏（只有专用点） | 蒸馏 | 是 | 42 | 50.02 | +0.31（+0.31） | 50.01 | -2.08 | -0.22 | +0.27 | **有效提升** | [#89](https://github.com/yybinaaa/detr1/issues/89) |
| [VD18](../../results/handoff/issue-92.md) | R18 学生 + DINOv2 语义注入（RT-DETRv4 的 DSI 与 GAM） | 蒸馏 | 是 | 42 | 49.54 | -0.18（-0.18） | 48.92 | -1.64 | -0.51 | -1.99 | **无提升** | [#92](https://github.com/yybinaaa/detr1/issues/92) |
| [VDA6](../../results/handoff/issue-92.md) | RT-DETR-R50 + 官方增强 + DINOv2 语义注入（RT-DETRv4 的 DSI 与 GAM） | 蒸馏 | 是 | 42 | 50.48 | +0.76（+0.76） | 50.00 | -0.92 | -0.58 | +1.21 | **有效提升** | [#92](https://github.com/yybinaaa/detr1/issues/92) |
| [KDG50](../../results/handoff/issue-94.md) | RT-DETR-R50 + 官方增强 + A6 查询蒸馏（KD-DETR，同尺寸自蒸馏） | 蒸馏 | 是 | 42 | 50.47 | +0.75（+0.75） | 50.11 | -0.49 | -1.33 | +2.22 | **有效提升** | [#94](https://github.com/yybinaaa/detr1/issues/94) |
| [KDGK18](../../results/handoff/issue-94.md) | R18 学生 + V3K 老师的查询蒸馏（KD-DETR，换更强的老师） | 蒸馏 | 是 | 42 | 50.92 | +1.20（+1.20） | 50.85 | -1.56 | +1.22 | +2.00 | **有效提升** | [#94](https://github.com/yybinaaa/detr1/issues/94) |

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
- **G3 D3 训练长度上 GO-LSD 降到 0.5（loss_ddf 0.5）**（2026-10-18）：同 G1，loss_ddf 从 1.5 降到 0.5。best 按 D-FINE 自带的逐轮验证选择。[结果说明](../../results/handoff/issue-49.md)
- **G4 G1 的蒸馏温度降到 2**（2026-10-18）：同 G1，GO-LSD 蒸馏温度从 5 降到 2。best 按 D-FINE 自带的逐轮验证选择。[结果说明](../../results/handoff/issue-50.md)
- **G5 G1 的蒸馏温度加到 10**（2026-10-18）：同 G1，GO-LSD 蒸馏温度从 5 加到 10。best 按 D-FINE 自带的逐轮验证选择。[结果说明](../../results/handoff/issue-51.md)
- **P1 D1 学习率减半**（2026-10-20）：同 D1，学习率 1e-4 → 5e-5，骨干 1e-5 → 5e-6。20 轮早停，last 为停止那一轮的权重，只按 best 比较；基线为 D1（含 GO-LSD），与 D1 只差这一项。[结果说明](../../results/dfine_round3_2026-10-20/P1/README.md)
- **P2 D1 权重衰减加到 5e-4**（2026-10-20）：同 D1，权重衰减 1e-4 → 5e-4。20 轮早停，last 为停止那一轮的权重，只按 best 比较；基线为 D1（含 GO-LSD），与 D1 只差这一项。[结果说明](../../results/dfine_round3_2026-10-20/P2/README.md)
- **P3 D1 编码器 dropout 0.1**（2026-10-20）：同 D1，HybridEncoder dropout 0 → 0.1。20 轮早停，last 为停止那一轮的权重，只按 best 比较；基线为 D1（含 GO-LSD），与 D1 只差这一项。[结果说明](../../results/dfine_round3_2026-10-20/P3/README.md)
- **P4 D1 分类损失权重加倍**（2026-10-21）：同 D1，loss_vfl 1 → 2。20 轮早停，last 为停止那一轮的权重，只按 best 比较；基线为 D1（含 GO-LSD），与 D1 只差这一项。[结果说明](../../results/dfine_round3_2026-10-20/P4/README.md)
- **P5 D1 匹配分类代价加倍**（2026-10-21）：同 D1，匹配器 cost_class 2 → 4。20 轮早停，last 为停止那一轮的权重，只按 best 比较；基线为 D1（含 GO-LSD），与 D1 只差这一项。[结果说明](../../results/dfine_round3_2026-10-20/P5/README.md)
- **P6 D1 查询数 500**（2026-10-20）：同 D1，num_queries 300 → 500。20 轮早停，last 为停止那一轮的权重，只按 best 比较；基线为 D1（含 GO-LSD），与 D1 只差这一项。[结果说明](../../results/dfine_round3_2026-10-20/P6/README.md)
- **P7 D1 去噪查询 200**（2026-10-21）：同 D1，num_denoising 100 → 200。20 轮早停，last 为停止那一轮的权重，只按 best 比较；基线为 D1（含 GO-LSD），与 D1 只差这一项。[结果说明](../../results/dfine_round3_2026-10-20/P7/README.md)
- **P8 D1 reg_scale 8**（2026-10-20）：同 D1，FDR 的 reg_scale 4 → 8（加载预训练时保留配置值）。20 轮早停，last 为停止那一轮的权重，只按 best 比较；基线为 D1（含 GO-LSD），与 D1 只差这一项。[结果说明](../../results/dfine_round3_2026-10-20/P8/README.md)
- **P9 D1 FGL 损失权重加倍**（2026-10-20）：同 D1，loss_fgl 0.15 → 0.3。20 轮早停，last 为停止那一轮的权重，只按 best 比较；基线为 D1（含 GO-LSD），与 D1 只差这一项。[结果说明](../../results/dfine_round3_2026-10-20/P9/README.md)
- **P10 D1 去掉 RandomZoomOut**（2026-10-21）：同 D1，训练增强去掉 RandomZoomOut。20 轮早停，last 为停止那一轮的权重，只按 best 比较；基线为 D1（含 GO-LSD），与 D1 只差这一项。[结果说明](../../results/dfine_round3_2026-10-20/P10/README.md)
- **H1 输入 1280 改为 1600 重训**（2026-10-26）：训练与推理输入 1280 → 1600；物理 batch 3、梯度累积 2，有效 batch 仍为 6，其余同 A6。气孔分档诊断见 results/rtdetr_vs_yolo26_h1_errors_2026-10-26/。[结果说明](../../results/runs/rtdetr_vs_yolo26/H1_s42/issue69_summary/README.md)
- **G6 D1 的 GO-LSD 权重加到 3.0（120 轮）**（2026-10-26）：同 D1，loss_ddf 1.5 → 3.0。20 轮早停，last 为停止那一轮的权重，只按 best 比较。[结果说明](../../results/handoff/issue-53.md)
- **M1 D2 关掉全局最优匹配**（2026-10-26）：同 D2（无 GO-LSD），use_go_indices False，各层用自己的匹配。20 轮早停，last 为停止那一轮的权重，只按 best 比较。[结果说明](../../results/handoff/issue-55.md)
- **M2 D1 关掉全局最优匹配**（2026-10-26）：同 D1（含 GO-LSD），use_go_indices False，各层用自己的匹配。20 轮早停，last 为停止那一轮的权重，只按 best 比较。[结果说明](../../results/handoff/issue-56.md)
- **F4 加 stride-4 特征层**（2026-10-28）：骨干多输出 C2，编码器融合 stride 4/8/16/32 四层（AIFI 仍只在 stride 32），解码器采样四层；COCO 权重按层映射，新层随机初始化；物理 batch 3、梯度累积 2，有效 batch 仍为 6，其余同 A6。气孔诊断见 results/rtdetr_vs_yolo26_f4_errors_2026-10-28/。[结果说明](../../results/handoff/issue-74.md)
- **NF4 stride-4 特征层 + NWD 损失与匹配**（2026-10-28）：F4 的模型配 N2 的损失：框损失加 NWD（权重 2），匈牙利匹配代价加 NWD（权重 2），C = 12.8；权重映射和 batch 同 F4。气孔诊断见 results/rtdetr_vs_yolo26_f4_errors_2026-10-28/。[结果说明](../../results/handoff/issue-74.md)
- **N1 框损失加 NWD**（2026-10-28）：框损失加 1 − NWD（权重 2，C = 12.8 px），L1、GIoU、VFL 与匹配不变，其余同 A6。第 67 轮 COCO 评分子进程段错误中断，从 training_pending.pth 续训（先补评第 67 轮，再训第 68–120 轮）；气孔诊断见 results/rtdetr_vs_yolo26_nwd_errors_2026-10-28/。[结果说明](../../results/handoff/issue-73.md)
- **N2 NWD 损失与匹配**（2026-10-28）：同 N1，匈牙利匹配代价再加 NWD（权重 2），其余同 A6。气孔诊断见 results/rtdetr_vs_yolo26_nwd_errors_2026-10-28/。[结果说明](../../results/handoff/issue-73.md)
- **SL2 切片推理 2×2（不重训）**（2026-10-28）：用 A6 的 best 权重，整图之外再把原图切成 2×2 个重叠 20% 的小块推理，气孔、夹渣按类 NMS 合并，其余类别只用整图。只合并 NMS 的对照（--tiles 1）为 49.66，下降几乎全部来自小块；气孔 <8 px 召回 32.4%→37.6%，8–16、16–32 px 召回各降约 5、7 点，F1 最优阈值 0.5→0.6（小块带来高分误检）；H1 加 2×2 切片同样下降 1.04。[结果说明](../../results/rtdetr_vs_yolo26_tile_probe_2026-10-28/README.md)
- **SL3 切片推理 3×3（不重训）**（2026-10-28）：同 SL2，小块改为 3×3。小块越小越差，气孔各尺寸召回都下降。[结果说明](../../results/rtdetr_vs_yolo26_tile_probe_2026-10-28/README.md)
- **V2 VFL 权重 2**（2026-10-29）：分类损失 VFL 的权重 1 改为 2，其余同 A6；20 轮早停。第 68 轮最好，第 88 轮早停；提升几乎全部来自 overlap（+5.6，A6 三个种子的 overlap 标准差 2.2），其余五类合计 −0.31，气孔 −1.07；比 A6 三种子平均（50.04）高 0.29；气孔诊断见 results/rtdetr_vs_yolo26_score_query_errors_2026-10-29/。[结果说明](../../results/handoff/issue-78.md)
- **Q5 500 个查询**（2026-10-29）：解码器查询数 300 改为 500，后处理仍取前 300 个框，其余同 A6；20 轮早停。第 33 轮最好，第 53 轮早停；overlap +6.0，其余五类合计 −1.20，气孔 −1.87，各尺寸气孔召回都下降；气孔诊断见 results/rtdetr_vs_yolo26_score_query_errors_2026-10-29/。[结果说明](../../results/handoff/issue-78.md)
- **V3 VFL 权重 3**（2026-10-29）：分类损失 VFL 的权重 1 改为 3，其余同 A6；20 轮早停。第 77 轮最好，第 97 轮早停；overlap +5.1，其余五类合计 −0.12（气孔 −0.43、spatter +1.65、weld −1.58）；比 A6 三种子平均（50.03）高 0.41，不到三种子有效线 0.56；气孔“框对但分数低”从 26.3% 降到 24.5%；气孔诊断见 results/rtdetr_vs_yolo26_vfl_batch_errors_2026-10-30/。[结果说明](../../results/handoff/issue-80.md)
- **VC VFL 权重 2 + 匹配分类代价 4**（2026-10-29）：同 V2（VFL 权重 2），匈牙利匹配的分类代价 2 改为 4；20 轮早停。第 79 轮最好，第 99 轮早停；比 V2 低 0.68；overlap +3.7，其余五类合计 −0.68（slag −2.02、weld −2.12）；气孔“框对但分数低”从 26.3% 降到 18.6%，但“框不准”从 11.5% 升到 18.6%；气孔诊断见 results/rtdetr_vs_yolo26_vfl_batch_errors_2026-10-30/。[结果说明](../../results/handoff/issue-80.md)
- **VM MAL 权重 2**（2026-10-29）：分类损失换成 MAL（同 C1，gamma 1.5），权重 1 改为 2；20 轮早停。第 68 轮最好，第 88 轮早停；比 C1 seed 42（权重 1，50.41）低 0.17；overlap +5.1，其余五类合计 −0.32；气孔“框对但分数低”升到 29.3%；气孔诊断见 results/rtdetr_vs_yolo26_vfl_batch_errors_2026-10-30/。[结果说明](../../results/handoff/issue-80.md)
- **VH 1600 输入 + VFL 权重 2**（2026-10-29）：同 H1（训练与推理 1600，物理 batch 3、梯度累积 2），VFL 权重 1 改为 2；20 轮早停。第 38 轮最好，第 58 轮早停；比 H1 seed 42（50.20）低 0.20，两个改动没有叠加；第 38 轮是单轮尖峰（前后约 49.5–49.7），H1 在 1600 下第 80 轮才到最好，早停可能截掉了后段；overlap +6.0，其余五类合计 −0.71（spatter −1.91）；气孔诊断见 results/rtdetr_vs_yolo26_vfl_batch_errors_2026-10-30/。[结果说明](../../results/handoff/issue-80.md)
- **V4 VFL 权重 4**（2026-10-30）：分类损失 VFL 的权重 1 改为 4，其余同 A6；20 轮早停。#80 第 24 轮评分子进程连续崩溃中断（部分档案 results/runs/rtdetr_vs_yolo26/V4_s42/），#82 从第 24 轮 pending 检查点在副本里续训，数据加载 worker 的随机数与不中断时不完全相同；第 100 轮最好，跑满 120 轮未触发早停；overlap +3.4，其余五类合计 −0.09（spatter +2.45、slag −1.10、weld −1.68）；VFL 权重 1、2、3、4 的 best 依次为 49.71、50.33、50.44、50.19，权重 3 最好。[结果说明](../../results/handoff/issue-82.md)
- **V3G VFL 权重 3 + gamma 1.5**（2026-10-30）：同 V3（VFL 权重 3），VFL 的 gamma 2.0 改为 1.5；20 轮早停。第 81 轮最好，第 101 轮早停；比 V3（gamma 2.0，50.44）低 0.54，gamma 调低没有帮助；overlap +3.2，其余五类合计 −0.33（气孔 −0.78、spatter +1.89、weld −3.09）；训练进程避开 CPU 14/15 后 101 轮评分零崩溃（V3 97 轮 18 次重试日志），硬件根因仍未定。[结果说明](../../results/handoff/issue-84.md)
- **V3A VFL 权重 3 + alpha 0.5**（2026-10-30）：同 V3（VFL 权重 3），VFL 负样本权重 alpha 0.75 改为 0.5；20 轮早停。第 54 轮最好，第 74 轮早停（54 轮后一直在 49.7–49.9 之间）；比 V3（alpha 0.75，50.44）低 0.49，降低负样本权重没有帮助；overlap +5.6，其余五类合计 −0.70（气孔 −1.71、weld −2.41），气孔是六类里掉得最多的；AP75 50.33 与 V3 相当，AP50 69.89 比 A6 低 1.2；避开 CPU 14/15 后评分零崩溃。[结果说明](../../results/handoff/issue-84.md)
- **V3D VFL 权重 3 + 去噪查询 200**（2026-10-30）：同 V3（VFL 权重 3），去噪查询预算 num_denoising 100 改为 200；20 轮早停。第 43 轮最好，第 63 轮早停（之后在 50.1–50.3 之间，V3 第 77 轮才到最好，去噪查询加倍后收敛更快）；比 V3（50.44）低 0.16，在单种子噪声内，两者打平；overlap +6.4，其余五类合计 −0.49（气孔 −1.53、weld −1.71、undercut −1.01）；训练整卡显存峰值 19.4 GiB（V3 系列约 19.0）；避开 CPU 14/15 后评分零崩溃。[结果说明](../../results/handoff/issue-84.md)
- **V3K VFL 权重 3 + 匹配分类代价 1**（2026-10-30）：同 V3（VFL 权重 3），匈牙利匹配的分类代价 2 改为 1；20 轮早停。第 63 轮最好，第 83 轮早停；目前单种子最高；比 V3（50.44）高 0.18，在单种子噪声内；overlap +6.3，其余五类合计 −0.14，是 V3 系列里非 overlap 类掉得最少的（气孔 −0.28、slag +0.45、spatter +0.98、weld −1.60）；与 VC（VFL 2 + 分类代价 4，比 V2 低 0.68）方向一致：分类代价调低有利、调高有害；比 A6 三种子平均（50.03）高 0.60；避开 CPU 14/15 后评分零崩溃。[结果说明](../../results/handoff/issue-84.md)
- **V3W VFL 权重 3 + 权重衰减 5e-4**（2026-10-30）：同 V3（VFL 权重 3），权重衰减 1e-4 改为 5e-4；20 轮早停。第 65 轮最好，第 85 轮早停；比 V3（50.44）低 0.32，加大权重衰减没有帮助，与 D-FINE 上的 P2（D1 加到 5e-4，只比 D1 高 0.09）一致，不再在 V3K 上叠加；对 A6 的提升来自 VFL 权重 3；overlap +3.4，其余五类合计 −0.15（气孔 −0.99、slag +0.52、spatter +1.61、weld −1.62）；避开 CPU 14/15 后 85 轮评分零崩溃，#84 五个实验合计 406 轮零崩溃。[结果说明](../../results/handoff/issue-84.md)
- **KC5 VFL 权重 3 + 匹配分类代价 0.5**（2026-10-31）：同 V3K（VFL 权重 3、匹配分类代价 1），匹配分类代价再降到 0.5；20 轮早停。第 61 轮最好，第 81 轮早停；比 V3K（50.63）低 1.45，分类代价降到 0.5 过头了，AP50 从 70.26 掉到 67.31；分类代价 4 / 2 / 1 / 0.5 的趋势说明 1 附近最好；overlap +1.3，其余五类合计 −0.76（气孔 −2.26、spatter −0.78、weld −1.39）；避开 CPU 14/15 后 81 轮评分零崩溃。[结果说明](../../results/handoff/issue-87.md)
- **KG4 VFL 权重 3 + 匹配分类代价 1 + 匹配 GIoU 代价 4**（2026-10-31）：同 V3K（VFL 权重 3、匹配分类代价 1），匈牙利匹配的 GIoU 代价 2 改为 4；20 轮早停。第 74 轮最好，第 94 轮早停；比 V3K（50.63）低 1.31，匹配里加重框的权重和 KC5 降分类代价一样有害，AP50 掉到 68.53；overlap +3.1，其余五类合计 −0.91（气孔 −1.78、slag −1.35、weld −1.96）；小目标 AP 34.9 偏高是因为 overlap 只有 2 个小框、恰好检出，不代表气孔变好；避开 CPU 14/15 后 94 轮评分零崩溃。[结果说明](../../results/handoff/issue-87.md)
- **KD2 VFL 权重 3 + 匹配分类代价 1 + 去噪查询 200**（2026-10-31）：同 V3K（VFL 权重 3、匹配分类代价 1），去噪查询预算 num_denoising 100 改为 200；20 轮早停。第 87 轮最好，第 107 轮早停；比 V3K（50.63）低 0.78，两个单独有效的改动没有叠加，与 V3D（V3 加去噪查询 200，比 V3 低 0.16）一致，去噪查询加倍在 VFL 3 上没有用；overlap +3.6，其余五类合计 −0.47（气孔 −0.54、slag −0.77、spatter −1.33、weld −0.90）；避开 CPU 14/15 后 107 轮评分零崩溃。[结果说明](../../results/handoff/issue-87.md)
- **KL3 VFL 权重 3 + 匹配分类代价 1 + GIoU 损失权重 3**（2026-11-01）：同 V3K（VFL 权重 3、匹配分类代价 1），criterion 的 GIoU 损失权重 2 改为 3（匹配代价不变）；20 轮早停。第 47 轮最好，第 67 轮早停，是这批里最早停的；比 V3K（50.63）低 0.98，加重框回归损失没有补上 V3K 的 AP75，反而把 AP75 从 50.12 拉到 48.63；overlap +4.2，其余五类合计 −0.92（气孔 −0.83、undercut −1.19、weld −2.86）；KC5、KG4、KD2、KL3 四个 V3K 邻居都落在 49.2 到 49.9，说明 V3K 的 50.63 里可能有一部分是种子运气；避开 CPU 14/15 后 67 轮评分零崩溃。[结果说明](../../results/handoff/issue-87.md)
- **KQ2 VFL 权重 3 + 匹配分类代价 1 + 200 个查询**（2026-11-01）：同 V3K（VFL 权重 3、匹配分类代价 1），decoder 查询数 300 改为 200（后处理仍取 300 个，learnt_init_query 关闭）；20 轮早停。第 84 轮最好，第 104 轮早停；last 50.13 与 best 几乎一样，是 V3K 这批里唯一 best 与 last 不掉的；比 V3K（50.63）低 0.48，但在 V3K 五个单改动邻居（KC5、KG4、KD2、KL3、KQ2）里最好，AP75 保住 50.00；overlap +4.5，其余五类合计 −1.92，主要是 weld −2.18；气孔 +0.14、spatter +0.26、undercut +0.18，气孔是这批邻居里唯一没掉的；查询数减三分之一后比 V3K 只低 0.48，接近单种子噪声，300 个查询可能有冗余。[结果说明](../../results/handoff/issue-87.md)
- **R18A RT-DETR-R18 + 官方增强（蒸馏的学生基线）**（2026-11-01）：骨干从 R50 换成 R18（COCO 预训练 rtdetr_r18vd_dec3_6x），其余同 A6；20 轮早停。跑满 120 轮没有早停，降学习率前最好 49.61（第 95 轮），best 在降学习率后的第 110 轮，last 49.51；同骨干、只有颜色扰动和翻转的 A2 是 46.21，官方增强让 R18 涨了 3.43；与 A6 总分只差 0.07，但这是 overlap +3.39 撑起来的，其余五类合计 −3.83（气孔 −1.78、spatter −1.31、weld −1.49，slag +0.14、undercut +0.60），气孔、spatter 的 AP50 分别低 5.4、6.5，R50 老师的优势在小缺陷的检出；它是 KDG18、DQ18、VD18 三个蒸馏学生的对照，那三个看的是与 R18A 的差和气孔、spatter 能不能补回来。[结果说明](../../results/handoff/issue-89.md)
- **KDG18 R18 学生 + A6 老师的查询蒸馏（KD-DETR，专用点加通用点）**（2026-11-01）：同 R18A，加冻结的 A6（seed 42 best）做老师：学生在老师 top-300 编码器位置（专用点）和每步随机抽的 300 个位置（通用点）上再解码一次，分数逐类 KL 加框 5 L1 + 2 GIoU，每个点按老师最高分加权，解码器和编码器头都蒸馏，权重 1；推理结构与 R18 相同；20 轮早停。第 116 轮最好，跑满 120 轮没有早停，last 50.92 与 best 几乎一样；R18 学生超过了 R50 老师 A6（49.71），也超过之前单种子最好的 V3K（50.63）；与学生基线 R18A（49.64）比 +1.33，六类全涨：spatter +3.57（AP50 +8.3）、overlap +1.67、slag +1.21、undercut +0.75、weld +0.42、气孔 +0.37；与 A6 比，除 overlap 外五类合计 +2.49（spatter +2.26、slag +1.35、undercut +1.35），气孔 −1.41、weld −1.07 仍低于老师；收敛明显加快，第 10 轮 40.7（R18A 34.2），第 30 轮 48.2（R18A 45.1）；训练时间是 R18A 的 1.76 倍（14154 秒对 8051 秒），显存峰值 10.6 GB 对 7.3 GB。[结果说明](../../results/handoff/issue-89.md)
- **DQ18 R18 学生 + A6 老师的查询蒸馏（只有专用点）**（2026-11-02）：同 KDG18，但不加通用点，只在老师 top-300 编码器位置（专用点）上蒸馏；是 KDG18 去掉通用点的消融；20 轮早停。第 42 轮最好，第 62 轮早停，没到第 100 轮降学习率，last 50.01；比 R18A（49.64）高 0.38，但全部来自 overlap（+3.16），其余五类合计 −0.86（undercut −1.43、slag −0.36、weld −0.35、气孔 −0.30，只有 spatter +1.58）；比 KDG18 低 0.95，除 overlap 外五类都比 KDG18 低（undercut −2.18、spatter −1.99、slag −1.57、weld −0.77、气孔 −0.67），说明 KDG18 的收益主要来自通用点（KD-DETR 论文消融里通用点加 1.2）；只有专用点时前 40 轮涨得比 KDG18 还快（第 10 轮 41.9 对 40.7），第 40 轮后停在 49.8 左右；KDG18 降学习率后到第 116 轮还在创新高。[结果说明](../../results/handoff/issue-89.md)
- **VD18 R18 学生 + DINOv2 语义注入（RT-DETRv4 的 DSI 与 GAM）**（2026-11-03）：R18A 上加 RT-DETRv4 的语义注入：冻结的 DINOv2 ViT-B/14 作老师，AIFI 输出经线性投影与其 patch 特征做余弦对齐，GAM 按 AIFI 梯度占比调权重（初始 5，目标 3.5% ± 0.25%）；推理结构不变；20 轮早停。第 96 轮最好，第 116 轮早停，last 48.92；比 R18A（49.64）低 0.11，属于噪声范围；六类有升有降（overlap +0.68、weld +0.53、气孔 +0.14，slag −0.65、spatter −0.68、undercut −0.65）；比 KDG18 低 1.44；到第 96 轮逐轮曲线与 R18A 几乎重合（第 50 轮 47.9 对 47.3，第 90 轮 49.3 对 49.3），降学习率后 R18A 还在涨到第 110 轮，VD18 反而从 49.5 降到 48.9；GAM 按设计工作，AIFI 梯度占比前 10 轮升到 3.6% 后一直在目标区间，权重从 5 升到 28 再回落并稳定在 12.9；推测原因（未验证）：语义注入只作用在 stride 32 的 AIFI 特征上，1280 输入下验证集 74% 的框面积小于 32²（气孔占大头），在这一层不到一个格子，DINOv2 的自然图像语义帮不到小目标。[结果说明](../../results/handoff/issue-92.md)
- **VDA6 RT-DETR-R50 + 官方增强 + DINOv2 语义注入（RT-DETRv4 的 DSI 与 GAM）**（2026-11-03）：同 A6，加 RT-DETRv4 的语义注入（同 VD18，GAM 初始 15，目标 2% ± 0.1%）；推理结构不变；20 轮早停。第 73 轮最好，第 93 轮早停，没到第 100 轮降学习率，last 50.00；比 A6 seed 42 高 0.76，比 A6 三种子均值 50.03 高 0.45；但提升全部来自 overlap（+5.64），其余五类合计 −1.07（spatter +1.21、undercut +0.40，slag −0.58、气孔 −0.92、weld −1.18）；A6 seed 42 的 overlap 51.2 是所有运行里最低的（其他运行在 54.6 到 57.8），大部分差值是 overlap 回到常见水平；逐轮曲线前 30 轮与 A6 重合，A6 在第 59 轮到顶后回落（第 93 轮 49.37），VDA6 一直涨到第 73 轮，语义注入推迟了 R50 后期的过拟合；GAM 按设计工作，AIFI 梯度占比第 5 轮起稳定在 2% 左右，权重在 30 到 43 之间；气孔诊断（阈值 0.5）检对 49.0% 对 A6 48.7%，完全没框 9.6% 对 11.6%，<8 px 召回 34% 对 32%，但框不准的误检 494 对 436，气孔 AP −0.92、AP50 −2.14；与 VD18 合起来看，DINOv2 语义注入没有稳定提升缺陷类，不再沿这条线加实验。[结果说明](../../results/handoff/issue-92.md)
- **KDG50 RT-DETR-R50 + 官方增强 + A6 查询蒸馏（KD-DETR，同尺寸自蒸馏）**（2026-11-03）：同 A6（R50 学生，COCO 预训练），加 KDG18 同样的 A6 老师查询蒸馏（专用点加 300 个通用点，权重 1）；推理结构与 A6 相同；20 轮早停。第 38 轮最好，第 58 轮早停，没到第 100 轮降学习率，last 50.11（A6 seed 42 的 last 48.72）；比 A6 seed 42 高 0.75，比 A6 三种子均值 50.03 高 0.43；与 VDA6 一样，提升集中在 overlap（比 seed 42 +5.25，比三种子均值 +2.93），其余五类比 seed 42 合计 −0.74、比三种子均值合计 −0.34：spatter +2.22（均值 +1.07），slag −1.33（均值 −1.52，A6 三种子标准差只有 0.19），weld −1.02，气孔 −0.49，undercut −0.12；收敛明显更快，第 5 轮 42.06 对 A6 的 38.50，第 36 轮 50.05 对 48.75，之后在 50.0 到 50.3 之间横盘到早停；同一个老师，R18 学生 KDG18 比 R18A 高 1.33、六类全涨，R50 学生的同尺寸自蒸馏只比三种子均值高 0.43 且缺陷类没有整体提升，推测老师与学生同容量时学生能学到的少（未验证）；KDG18 50.97 仍是最好。[结果说明](../../results/handoff/issue-94.md)
- **KDGK18 R18 学生 + V3K 老师的查询蒸馏（KD-DETR，换更强的老师）**（2026-11-03）：同 KDG18（R18 学生，专用点加 300 个通用点，权重 1），只把老师从 A6 换成 V3K（seed 42 best，单种子 50.63）；学生自己的检测损失与 KDG18 相同（VFL 权重 1）；推理结构与 R18 相同；20 轮早停。第 76 轮最好，第 96 轮早停，没到第 100 轮降学习率，last 50.85；比 A6 seed 42 高 1.20，比 A6 三种子均值 50.03 高 0.88，比学生基线 R18A（49.64）高 1.28；与 KDG18（50.97）只差 −0.06，老师从 A6（49.71）换成更强的 V3K 没有带来额外收益；逐轮曲线与 KDG18 几乎重合（第 30 轮 48.13 对 48.23，第 60 轮 50.37 对 50.11，第 96 轮都是 50.85）；KDG18 降学习率后训练中的验证 AP 只从 50.86 涨到 50.97，所以 KDGK18 早停没赶上降学习率对比较影响不大；比 R18A 六类里五类涨：spatter +3.31、overlap +3.13、slag +1.07、气孔 +0.22、undercut +0.02，weld −0.10；比 KDG18 只有 overlap 高（+1.47），其余五类合计 −1.81（undercut −0.74、weld −0.51、spatter −0.27、气孔 −0.15、slag −0.14）；气孔诊断（阈值 0.5，results/rtdetr_vs_yolo26_distill_kd_followup_errors_2026-11-03/）检对 41.4%，六组里最低（KDG18 43.2%、A6 48.7%），低分 36.7%（KDG18 31.0%），框不准 6.8%（KDG18 11.2%），<8 px 召回 23.7%；这与老师 V3K 的模式相同（低分 34.0%、框不准 7.1%），V3K 的 VFL 权重 3 把框不准转成低分，这一点也传给了学生；与 KDG50 合起来看，推测（未验证）查询蒸馏的收益主要来自通用点提供的稠密监督，老师精度高一点影响不大。[结果说明](../../results/handoff/issue-94.md)

## 候选方向（未跑）

- **D-FINE-X（约 62M 参数）**：检验 D-FINE 打平 A6 是否因为参数量；D-FINE-L 训练后期过拟合，预期收益不大
- **VFL 的分数目标对小目标改成尺度感知（如用 NWD 或按框尺寸放宽的 IoU 代替 IoU）**：87 的七组气孔诊断（results/rtdetr_vs_yolo26_v3k_variants_errors_2026-11-01/）里，完全没框的气孔都在 9% 到 12%，几乎不随改动变化；V3K 系列与 A6 的差别主要是框不准转成了低分（低分占比 A6 26.3%、V3K 34.0%、KC5 45.8%），<8 px 召回 A6 是 32.4%，V3K 系列在 18.9% 到 32.0%，只有 KD2 接近 A6；VFL 用 IoU 当分类目标，小框偏一两个像素 IoU 就很低，分数被压低，加大 VFL 权重会放大这一点；N1、N2 把 NWD 用在框损失和匹配上，气孔都变差，只改分数目标还没试过；等

## 追加新实验

1. 结果归档后，在 `ledger.yaml` 的 `entries` 末尾追加一个条目，`runs` 指向 seed 42 的 `eval/best_metrics.json`、`eval/last_metrics.json` 和逐轮曲线。
2. 运行 `python3 scripts/improvement_board.py`，把台账和生成的文件一起提交。

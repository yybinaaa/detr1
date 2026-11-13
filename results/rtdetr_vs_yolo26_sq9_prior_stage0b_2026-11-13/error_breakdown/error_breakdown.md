# 误差分解：漏检、误检从哪里来

验证集 349 张，weld 为合格焊缝。每个运行取各自 F1 最优阈值，同类 IoU ≥ 0.5 贪心匹配；分类规则见 error_breakdown.py 开头。组内为均值 ± 样本标准差。

| 运行 | 阈值 | F1 |
|---|---|---|
| SQ1plain/s42 | 0.50 | 0.5637 |
| SQ9plain/s42 | 0.50 | 0.5680 |
| SQ1esf0.1/s42 | 0.50 | 0.5624 |
| SQ1esf0.2/s42 | 0.45 | 0.5531 |
| SQ1esf0.3/s42 | 0.45 | 0.5331 |
| SQ9esf0.1/s42 | 0.50 | 0.5710 |
| SQ9esf0.2/s42 | 0.50 | 0.5704 |
| SQ9esf0.3/s42 | 0.50 | 0.5678 |

## SQ1plain（1 个运行）

### 每类 GT 的去向（占该类 GT 的 %）

| 类别 | GT 数 | 检对 | 分数低于阈值 | 被大框合并 | 框不准 | 错类 | 完全没框 |
|---|---|---|---|---|---|---|---|
| overlap | 112 | 83.9 | 13.4 | 0.0 | 0.9 | 0.0 | 1.8 |
| porosity | 1636 | 45.8 | 29.0 | 2.5 | 11.3 | 0.0 | 11.4 |
| slag | 453 | 60.5 | 34.7 | 0.0 | 2.6 | 0.0 | 2.2 |
| spatter | 130 | 35.4 | 53.1 | 1.5 | 3.1 | 0.0 | 6.9 |
| undercut | 77 | 100.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| weld | 106 | 100.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |

### 每类误检的来源（个数）

| 类别 | 检对 | 重复框 | 被大框合并 | 框不准 | 错类 | 背景误检 |
|---|---|---|---|---|---|---|
| overlap | 94 | 0 | 0 | 6 | 0 | 19 |
| porosity | 750 | 7 | 13 | 454 | 0 | 147 |
| slag | 274 | 1 | 2 | 74 | 0 | 123 |
| spatter | 46 | 3 | 4 | 28 | 0 | 34 |
| undercut | 77 | 0 | 0 | 0 | 1 | 0 |
| weld | 106 | 0 | 0 | 0 | 1 | 1 |

### 召回率按目标大小（1280 长边下的 √面积，单元格为召回 % 与 GT 数）

| 类别 | <8 | 8-16 | 16-32 | 32-96 | >=96 |
|---|---|---|---|---|---|
| overlap | — | — | 0 (2) | 85 (94) | 88 (16) |
| porosity | 29 (460) | 53 (933) | 50 (236) | 71 (7) | — |
| slag | — | 67 (6) | 55 (226) | 66 (220) | 0 (1) |
| spatter | — | — | — | 45 (51) | 29 (79) |
| undercut | — | — | — | — | 100 (77) |
| weld | — | — | — | — | 100 (106) |

## SQ9plain（1 个运行）

### 每类 GT 的去向（占该类 GT 的 %）

| 类别 | GT 数 | 检对 | 分数低于阈值 | 被大框合并 | 框不准 | 错类 | 完全没框 |
|---|---|---|---|---|---|---|---|
| overlap | 112 | 82.1 | 16.1 | 0.0 | 1.8 | 0.0 | 0.0 |
| porosity | 1636 | 49.2 | 24.9 | 2.7 | 12.3 | 0.0 | 10.9 |
| slag | 453 | 64.7 | 28.9 | 0.7 | 3.5 | 0.0 | 2.2 |
| spatter | 130 | 41.5 | 52.3 | 0.8 | 3.1 | 0.0 | 2.3 |
| undercut | 77 | 98.7 | 1.3 | 0.0 | 0.0 | 0.0 | 0.0 |
| weld | 106 | 100.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |

### 每类误检的来源（个数）

| 类别 | 检对 | 重复框 | 被大框合并 | 框不准 | 错类 | 背景误检 |
|---|---|---|---|---|---|---|
| overlap | 92 | 2 | 0 | 8 | 0 | 22 |
| porosity | 805 | 3 | 15 | 494 | 0 | 199 |
| slag | 293 | 1 | 4 | 84 | 0 | 148 |
| spatter | 54 | 2 | 3 | 44 | 0 | 48 |
| undercut | 76 | 0 | 0 | 0 | 1 | 0 |
| weld | 106 | 0 | 0 | 0 | 3 | 0 |

### 召回率按目标大小（1280 长边下的 √面积，单元格为召回 % 与 GT 数）

| 类别 | <8 | 8-16 | 16-32 | 32-96 | >=96 |
|---|---|---|---|---|---|
| overlap | — | — | 0 (2) | 83 (94) | 88 (16) |
| porosity | 33 (460) | 56 (933) | 52 (236) | 71 (7) | — |
| slag | — | 83 (6) | 62 (226) | 66 (220) | 100 (1) |
| spatter | — | — | — | 49 (51) | 37 (79) |
| undercut | — | — | — | — | 99 (77) |
| weld | — | — | — | — | 100 (106) |

## SQ1esf0.1（1 个运行）

### 每类 GT 的去向（占该类 GT 的 %）

| 类别 | GT 数 | 检对 | 分数低于阈值 | 被大框合并 | 框不准 | 错类 | 完全没框 |
|---|---|---|---|---|---|---|---|
| overlap | 112 | 82.1 | 15.2 | 0.0 | 0.9 | 0.0 | 1.8 |
| porosity | 1636 | 43.8 | 31.1 | 2.3 | 10.7 | 0.0 | 12.1 |
| slag | 453 | 59.6 | 35.5 | 0.0 | 2.4 | 0.0 | 2.4 |
| spatter | 130 | 33.8 | 55.4 | 1.5 | 3.1 | 0.0 | 6.2 |
| undercut | 77 | 98.7 | 1.3 | 0.0 | 0.0 | 0.0 | 0.0 |
| weld | 106 | 98.1 | 1.9 | 0.0 | 0.0 | 0.0 | 0.0 |

### 每类误检的来源（个数）

| 类别 | 检对 | 重复框 | 被大框合并 | 框不准 | 错类 | 背景误检 |
|---|---|---|---|---|---|---|
| overlap | 92 | 0 | 0 | 4 | 0 | 17 |
| porosity | 717 | 3 | 10 | 419 | 0 | 128 |
| slag | 270 | 1 | 1 | 67 | 0 | 104 |
| spatter | 44 | 2 | 3 | 24 | 0 | 31 |
| undercut | 76 | 0 | 0 | 0 | 1 | 0 |
| weld | 104 | 0 | 0 | 0 | 1 | 1 |

### 召回率按目标大小（1280 长边下的 √面积，单元格为召回 % 与 GT 数）

| 类别 | <8 | 8-16 | 16-32 | 32-96 | >=96 |
|---|---|---|---|---|---|
| overlap | — | — | 0 (2) | 83 (94) | 88 (16) |
| porosity | 27 (460) | 51 (933) | 47 (236) | 57 (7) | — |
| slag | — | 67 (6) | 54 (226) | 65 (220) | 0 (1) |
| spatter | — | — | — | 43 (51) | 28 (79) |
| undercut | — | — | — | — | 99 (77) |
| weld | — | — | — | — | 98 (106) |

## SQ1esf0.2（1 个运行）

### 每类 GT 的去向（占该类 GT 的 %）

| 类别 | GT 数 | 检对 | 分数低于阈值 | 被大框合并 | 框不准 | 错类 | 完全没框 |
|---|---|---|---|---|---|---|---|
| overlap | 112 | 85.7 | 11.6 | 0.0 | 0.9 | 0.0 | 1.8 |
| porosity | 1636 | 49.1 | 25.6 | 2.8 | 12.7 | 0.0 | 9.7 |
| slag | 453 | 61.8 | 33.6 | 0.0 | 2.6 | 0.0 | 2.0 |
| spatter | 130 | 39.2 | 51.5 | 2.3 | 3.1 | 0.0 | 3.8 |
| undercut | 77 | 96.1 | 3.9 | 0.0 | 0.0 | 0.0 | 0.0 |
| weld | 106 | 93.4 | 6.6 | 0.0 | 0.0 | 0.0 | 0.0 |

### 每类误检的来源（个数）

| 类别 | 检对 | 重复框 | 被大框合并 | 框不准 | 错类 | 背景误检 |
|---|---|---|---|---|---|---|
| overlap | 96 | 0 | 0 | 6 | 0 | 25 |
| porosity | 804 | 12 | 14 | 562 | 0 | 226 |
| slag | 280 | 3 | 2 | 87 | 0 | 138 |
| spatter | 51 | 3 | 4 | 36 | 0 | 36 |
| undercut | 74 | 0 | 0 | 0 | 1 | 0 |
| weld | 99 | 1 | 0 | 0 | 2 | 1 |

### 召回率按目标大小（1280 长边下的 √面积，单元格为召回 % 与 GT 数）

| 类别 | <8 | 8-16 | 16-32 | 32-96 | >=96 |
|---|---|---|---|---|---|
| overlap | — | — | 0 (2) | 87 (94) | 88 (16) |
| porosity | 34 (460) | 56 (933) | 50 (236) | 57 (7) | — |
| slag | — | 67 (6) | 58 (226) | 66 (220) | 0 (1) |
| spatter | — | — | — | 51 (51) | 32 (79) |
| undercut | — | — | — | — | 96 (77) |
| weld | — | — | — | — | 93 (106) |

## SQ1esf0.3（1 个运行）

### 每类 GT 的去向（占该类 GT 的 %）

| 类别 | GT 数 | 检对 | 分数低于阈值 | 被大框合并 | 框不准 | 错类 | 完全没框 |
|---|---|---|---|---|---|---|---|
| overlap | 112 | 83.9 | 13.4 | 0.0 | 0.9 | 0.0 | 1.8 |
| porosity | 1636 | 46.7 | 28.1 | 2.6 | 12.6 | 0.0 | 10.0 |
| slag | 453 | 60.3 | 35.1 | 0.0 | 2.6 | 0.0 | 2.0 |
| spatter | 130 | 37.7 | 51.5 | 0.8 | 3.1 | 0.0 | 6.9 |
| undercut | 77 | 72.7 | 27.3 | 0.0 | 0.0 | 0.0 | 0.0 |
| weld | 106 | 74.5 | 25.5 | 0.0 | 0.0 | 0.0 | 0.0 |

### 每类误检的来源（个数）

| 类别 | 检对 | 重复框 | 被大框合并 | 框不准 | 错类 | 背景误检 |
|---|---|---|---|---|---|---|
| overlap | 94 | 0 | 0 | 2 | 0 | 22 |
| porosity | 764 | 8 | 13 | 551 | 0 | 209 |
| slag | 273 | 3 | 2 | 87 | 0 | 130 |
| spatter | 49 | 2 | 3 | 35 | 0 | 35 |
| undercut | 56 | 0 | 0 | 0 | 0 | 0 |
| weld | 79 | 0 | 0 | 0 | 2 | 0 |

### 召回率按目标大小（1280 长边下的 √面积，单元格为召回 % 与 GT 数）

| 类别 | <8 | 8-16 | 16-32 | 32-96 | >=96 |
|---|---|---|---|---|---|
| overlap | — | — | 0 (2) | 85 (94) | 88 (16) |
| porosity | 32 (460) | 55 (933) | 44 (236) | 57 (7) | — |
| slag | — | 67 (6) | 55 (226) | 65 (220) | 0 (1) |
| spatter | — | — | — | 51 (51) | 29 (79) |
| undercut | — | — | — | — | 73 (77) |
| weld | — | — | — | — | 75 (106) |

## SQ9esf0.1（1 个运行）

### 每类 GT 的去向（占该类 GT 的 %）

| 类别 | GT 数 | 检对 | 分数低于阈值 | 被大框合并 | 框不准 | 错类 | 完全没框 |
|---|---|---|---|---|---|---|---|
| overlap | 112 | 82.1 | 16.1 | 0.0 | 1.8 | 0.0 | 0.0 |
| porosity | 1636 | 48.7 | 25.4 | 2.7 | 12.3 | 0.0 | 10.9 |
| slag | 453 | 64.5 | 29.6 | 0.7 | 3.3 | 0.0 | 2.0 |
| spatter | 130 | 40.0 | 53.8 | 0.0 | 3.1 | 0.0 | 3.1 |
| undercut | 77 | 98.7 | 1.3 | 0.0 | 0.0 | 0.0 | 0.0 |
| weld | 106 | 100.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |

### 每类误检的来源（个数）

| 类别 | 检对 | 重复框 | 被大框合并 | 框不准 | 错类 | 背景误检 |
|---|---|---|---|---|---|---|
| overlap | 92 | 2 | 0 | 8 | 0 | 21 |
| porosity | 797 | 1 | 14 | 481 | 0 | 180 |
| slag | 292 | 1 | 4 | 81 | 0 | 139 |
| spatter | 52 | 1 | 2 | 42 | 0 | 46 |
| undercut | 76 | 0 | 0 | 0 | 1 | 0 |
| weld | 106 | 0 | 0 | 0 | 3 | 0 |

### 召回率按目标大小（1280 长边下的 √面积，单元格为召回 % 与 GT 数）

| 类别 | <8 | 8-16 | 16-32 | 32-96 | >=96 |
|---|---|---|---|---|---|
| overlap | — | — | 0 (2) | 83 (94) | 88 (16) |
| porosity | 33 (460) | 56 (933) | 51 (236) | 71 (7) | — |
| slag | — | 83 (6) | 62 (226) | 66 (220) | 100 (1) |
| spatter | — | — | — | 47 (51) | 35 (79) |
| undercut | — | — | — | — | 99 (77) |
| weld | — | — | — | — | 100 (106) |

## SQ9esf0.2（1 个运行）

### 每类 GT 的去向（占该类 GT 的 %）

| 类别 | GT 数 | 检对 | 分数低于阈值 | 被大框合并 | 框不准 | 错类 | 完全没框 |
|---|---|---|---|---|---|---|---|
| overlap | 112 | 82.1 | 16.1 | 0.0 | 1.8 | 0.0 | 0.0 |
| porosity | 1636 | 47.6 | 26.5 | 2.4 | 12.2 | 0.0 | 11.3 |
| slag | 453 | 64.0 | 30.5 | 0.7 | 2.9 | 0.0 | 2.0 |
| spatter | 130 | 40.0 | 53.8 | 0.0 | 2.3 | 0.0 | 3.8 |
| undercut | 77 | 97.4 | 2.6 | 0.0 | 0.0 | 0.0 | 0.0 |
| weld | 106 | 100.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |

### 每类误检的来源（个数）

| 类别 | 检对 | 重复框 | 被大框合并 | 框不准 | 错类 | 背景误检 |
|---|---|---|---|---|---|---|
| overlap | 92 | 0 | 0 | 6 | 0 | 20 |
| porosity | 778 | 2 | 12 | 474 | 0 | 165 |
| slag | 290 | 1 | 4 | 76 | 0 | 132 |
| spatter | 52 | 0 | 2 | 39 | 0 | 42 |
| undercut | 75 | 0 | 0 | 0 | 0 | 0 |
| weld | 106 | 0 | 0 | 0 | 2 | 0 |

### 召回率按目标大小（1280 长边下的 √面积，单元格为召回 % 与 GT 数）

| 类别 | <8 | 8-16 | 16-32 | 32-96 | >=96 |
|---|---|---|---|---|---|
| overlap | — | — | 0 (2) | 83 (94) | 88 (16) |
| porosity | 32 (460) | 55 (933) | 50 (236) | 71 (7) | — |
| slag | — | 83 (6) | 62 (226) | 65 (220) | 100 (1) |
| spatter | — | — | — | 47 (51) | 35 (79) |
| undercut | — | — | — | — | 97 (77) |
| weld | — | — | — | — | 100 (106) |

## SQ9esf0.3（1 个运行）

### 每类 GT 的去向（占该类 GT 的 %）

| 类别 | GT 数 | 检对 | 分数低于阈值 | 被大框合并 | 框不准 | 错类 | 完全没框 |
|---|---|---|---|---|---|---|---|
| overlap | 112 | 82.1 | 16.1 | 0.0 | 1.8 | 0.0 | 0.0 |
| porosity | 1636 | 46.3 | 27.8 | 2.3 | 11.9 | 0.0 | 11.7 |
| slag | 453 | 63.6 | 30.9 | 0.4 | 3.1 | 0.0 | 2.0 |
| spatter | 130 | 39.2 | 54.6 | 0.0 | 2.3 | 0.0 | 3.8 |
| undercut | 77 | 97.4 | 2.6 | 0.0 | 0.0 | 0.0 | 0.0 |
| weld | 106 | 100.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |

### 每类误检的来源（个数）

| 类别 | 检对 | 重复框 | 被大框合并 | 框不准 | 错类 | 背景误检 |
|---|---|---|---|---|---|---|
| overlap | 92 | 0 | 0 | 6 | 0 | 20 |
| porosity | 758 | 2 | 11 | 453 | 0 | 157 |
| slag | 288 | 1 | 4 | 76 | 0 | 131 |
| spatter | 51 | 1 | 2 | 38 | 0 | 38 |
| undercut | 75 | 0 | 0 | 0 | 0 | 0 |
| weld | 106 | 0 | 0 | 0 | 2 | 0 |

### 召回率按目标大小（1280 长边下的 √面积，单元格为召回 % 与 GT 数）

| 类别 | <8 | 8-16 | 16-32 | 32-96 | >=96 |
|---|---|---|---|---|---|
| overlap | — | — | 0 (2) | 83 (94) | 88 (16) |
| porosity | 31 (460) | 53 (933) | 48 (236) | 71 (7) | — |
| slag | — | 83 (6) | 62 (226) | 65 (220) | 100 (1) |
| spatter | — | — | — | 47 (51) | 34 (79) |
| undercut | — | — | — | — | 97 (77) |
| weld | — | — | — | — | 100 (106) |

## 数据统计

### val：349 张，2514 个框，6 种图像尺寸

常见尺寸：4096×3072（151），5712×4284（117），4032×3024（59），4284×5712（12），3072×4096（6）

| 类别 | 框数 | 图数 | 单图最多 | √面积 原图 p10/p50/p90 | √面积 1280 p10/p50/p90 | 1280 下 <8 / <16 / <32 px |
|---|---|---|---|---|---|---|
| overlap | 112 | 32 | 5 | 196.2/260.5/360.6 | 58.2/79.0/101.6 | 0% / 0% / 2% |
| porosity | 1636 | 67 | 84 | 20.5/35.7/64.9 | 6.2/10.2/17.8 | 28% / 85% / 100% |
| slag | 453 | 63 | 24 | 80.4/116.7/195.9 | 20.8/31.5/52.4 | 0% / 1% / 51% |
| spatter | 130 | 40 | 11 | 256.7/433.2/750.5 | 65.9/110.1/190.9 | 0% / 0% / 0% |
| undercut | 77 | 77 | 1 | 923.4/1688.8/2213.3 | 258.3/477.5/649.6 | 0% / 0% / 0% |
| weld | 106 | 106 | 1 | 968.5/1538.4/2371.6 | 248.5/391.9/617.2 | 0% / 0% / 0% |

同一图内 IoU ≥ 0.7 的 GT 框对：无

### train：1865 张，13861 个框，6 种图像尺寸

常见尺寸：4096×3072（829），5712×4284（567），4032×3024（362），4284×5712（63），3072×4096（29）

| 类别 | 框数 | 图数 | 单图最多 | √面积 原图 p10/p50/p90 | √面积 1280 p10/p50/p90 | 1280 下 <8 / <16 / <32 px |
|---|---|---|---|---|---|---|
| overlap | 2445 | 564 | 10 | 180.4/266.4/380.3 | 50.0/73.9/108.8 | 0% / 0% / 0% |
| porosity | 7981 | 297 | 87 | 19.2/32.8/55.5 | 5.8/9.2/15.4 | 35% / 91% / 100% |
| slag | 2261 | 297 | 26 | 77.9/124.7/205.5 | 20.5/33.1/56.4 | 0% / 2% / 47% |
| spatter | 478 | 148 | 10 | 204.1/394.3/812.3 | 52.9/97.0/200.0 | 0% / 0% / 0% |
| undercut | 285 | 285 | 1 | 906.9/1572.3/2325.8 | 261.6/461.1/667.5 | 0% / 0% / 0% |
| weld | 411 | 411 | 1 | 958.0/1570.4/2516.0 | 239.3/405.0/657.1 | 0% / 0% / 0% |

同一图内 IoU ≥ 0.7 的 GT 框对：无

## 漏检拼图

黄框 = GT（绿框 = 检对的参照），红 = 同类检测，品红 = 他类检测，橙 = 阈值以下最好的同类框；标签为去向、1280 下大小、IoU ≥ 0.5 的同类框最高分。

- SQ1plain / porosity（SQ1plain/s42）：漏检 886 个，拼图 48 个 [tiles/SQ1plain/porosity_missed.png](tiles/SQ1plain/porosity_missed.png)，检对参照 16 个 [tiles/SQ1plain/porosity_detected.png](tiles/SQ1plain/porosity_detected.png)
- SQ1plain / spatter（SQ1plain/s42）：漏检 84 个，拼图 48 个 [tiles/SQ1plain/spatter_missed.png](tiles/SQ1plain/spatter_missed.png)，检对参照 16 个 [tiles/SQ1plain/spatter_detected.png](tiles/SQ1plain/spatter_detected.png)
- SQ1plain / slag（SQ1plain/s42）：漏检 179 个，拼图 48 个 [tiles/SQ1plain/slag_missed.png](tiles/SQ1plain/slag_missed.png)，检对参照 16 个 [tiles/SQ1plain/slag_detected.png](tiles/SQ1plain/slag_detected.png)
- SQ9plain / porosity（SQ9plain/s42）：漏检 831 个，拼图 48 个 [tiles/SQ9plain/porosity_missed.png](tiles/SQ9plain/porosity_missed.png)，检对参照 16 个 [tiles/SQ9plain/porosity_detected.png](tiles/SQ9plain/porosity_detected.png)
- SQ9plain / spatter（SQ9plain/s42）：漏检 76 个，拼图 48 个 [tiles/SQ9plain/spatter_missed.png](tiles/SQ9plain/spatter_missed.png)，检对参照 16 个 [tiles/SQ9plain/spatter_detected.png](tiles/SQ9plain/spatter_detected.png)
- SQ9plain / slag（SQ9plain/s42）：漏检 160 个，拼图 48 个 [tiles/SQ9plain/slag_missed.png](tiles/SQ9plain/slag_missed.png)，检对参照 16 个 [tiles/SQ9plain/slag_detected.png](tiles/SQ9plain/slag_detected.png)
- SQ1esf0.1 / porosity（SQ1esf0.1/s42）：漏检 919 个，拼图 48 个 [tiles/SQ1esf0.1/porosity_missed.png](tiles/SQ1esf0.1/porosity_missed.png)，检对参照 16 个 [tiles/SQ1esf0.1/porosity_detected.png](tiles/SQ1esf0.1/porosity_detected.png)
- SQ1esf0.1 / spatter（SQ1esf0.1/s42）：漏检 86 个，拼图 48 个 [tiles/SQ1esf0.1/spatter_missed.png](tiles/SQ1esf0.1/spatter_missed.png)，检对参照 16 个 [tiles/SQ1esf0.1/spatter_detected.png](tiles/SQ1esf0.1/spatter_detected.png)
- SQ1esf0.1 / slag（SQ1esf0.1/s42）：漏检 183 个，拼图 48 个 [tiles/SQ1esf0.1/slag_missed.png](tiles/SQ1esf0.1/slag_missed.png)，检对参照 16 个 [tiles/SQ1esf0.1/slag_detected.png](tiles/SQ1esf0.1/slag_detected.png)
- SQ1esf0.2 / porosity（SQ1esf0.2/s42）：漏检 832 个，拼图 48 个 [tiles/SQ1esf0.2/porosity_missed.png](tiles/SQ1esf0.2/porosity_missed.png)，检对参照 16 个 [tiles/SQ1esf0.2/porosity_detected.png](tiles/SQ1esf0.2/porosity_detected.png)
- SQ1esf0.2 / spatter（SQ1esf0.2/s42）：漏检 79 个，拼图 48 个 [tiles/SQ1esf0.2/spatter_missed.png](tiles/SQ1esf0.2/spatter_missed.png)，检对参照 16 个 [tiles/SQ1esf0.2/spatter_detected.png](tiles/SQ1esf0.2/spatter_detected.png)
- SQ1esf0.2 / slag（SQ1esf0.2/s42）：漏检 173 个，拼图 48 个 [tiles/SQ1esf0.2/slag_missed.png](tiles/SQ1esf0.2/slag_missed.png)，检对参照 16 个 [tiles/SQ1esf0.2/slag_detected.png](tiles/SQ1esf0.2/slag_detected.png)
- SQ1esf0.3 / porosity（SQ1esf0.3/s42）：漏检 872 个，拼图 48 个 [tiles/SQ1esf0.3/porosity_missed.png](tiles/SQ1esf0.3/porosity_missed.png)，检对参照 16 个 [tiles/SQ1esf0.3/porosity_detected.png](tiles/SQ1esf0.3/porosity_detected.png)
- SQ1esf0.3 / spatter（SQ1esf0.3/s42）：漏检 81 个，拼图 48 个 [tiles/SQ1esf0.3/spatter_missed.png](tiles/SQ1esf0.3/spatter_missed.png)，检对参照 16 个 [tiles/SQ1esf0.3/spatter_detected.png](tiles/SQ1esf0.3/spatter_detected.png)
- SQ1esf0.3 / slag（SQ1esf0.3/s42）：漏检 180 个，拼图 48 个 [tiles/SQ1esf0.3/slag_missed.png](tiles/SQ1esf0.3/slag_missed.png)，检对参照 16 个 [tiles/SQ1esf0.3/slag_detected.png](tiles/SQ1esf0.3/slag_detected.png)
- SQ9esf0.1 / porosity（SQ9esf0.1/s42）：漏检 839 个，拼图 48 个 [tiles/SQ9esf0.1/porosity_missed.png](tiles/SQ9esf0.1/porosity_missed.png)，检对参照 16 个 [tiles/SQ9esf0.1/porosity_detected.png](tiles/SQ9esf0.1/porosity_detected.png)
- SQ9esf0.1 / spatter（SQ9esf0.1/s42）：漏检 78 个，拼图 48 个 [tiles/SQ9esf0.1/spatter_missed.png](tiles/SQ9esf0.1/spatter_missed.png)，检对参照 16 个 [tiles/SQ9esf0.1/spatter_detected.png](tiles/SQ9esf0.1/spatter_detected.png)
- SQ9esf0.1 / slag（SQ9esf0.1/s42）：漏检 161 个，拼图 48 个 [tiles/SQ9esf0.1/slag_missed.png](tiles/SQ9esf0.1/slag_missed.png)，检对参照 16 个 [tiles/SQ9esf0.1/slag_detected.png](tiles/SQ9esf0.1/slag_detected.png)
- SQ9esf0.2 / porosity（SQ9esf0.2/s42）：漏检 858 个，拼图 48 个 [tiles/SQ9esf0.2/porosity_missed.png](tiles/SQ9esf0.2/porosity_missed.png)，检对参照 16 个 [tiles/SQ9esf0.2/porosity_detected.png](tiles/SQ9esf0.2/porosity_detected.png)
- SQ9esf0.2 / spatter（SQ9esf0.2/s42）：漏检 78 个，拼图 48 个 [tiles/SQ9esf0.2/spatter_missed.png](tiles/SQ9esf0.2/spatter_missed.png)，检对参照 16 个 [tiles/SQ9esf0.2/spatter_detected.png](tiles/SQ9esf0.2/spatter_detected.png)
- SQ9esf0.2 / slag（SQ9esf0.2/s42）：漏检 163 个，拼图 48 个 [tiles/SQ9esf0.2/slag_missed.png](tiles/SQ9esf0.2/slag_missed.png)，检对参照 16 个 [tiles/SQ9esf0.2/slag_detected.png](tiles/SQ9esf0.2/slag_detected.png)
- SQ9esf0.3 / porosity（SQ9esf0.3/s42）：漏检 878 个，拼图 48 个 [tiles/SQ9esf0.3/porosity_missed.png](tiles/SQ9esf0.3/porosity_missed.png)，检对参照 16 个 [tiles/SQ9esf0.3/porosity_detected.png](tiles/SQ9esf0.3/porosity_detected.png)
- SQ9esf0.3 / spatter（SQ9esf0.3/s42）：漏检 79 个，拼图 48 个 [tiles/SQ9esf0.3/spatter_missed.png](tiles/SQ9esf0.3/spatter_missed.png)，检对参照 16 个 [tiles/SQ9esf0.3/spatter_detected.png](tiles/SQ9esf0.3/spatter_detected.png)
- SQ9esf0.3 / slag（SQ9esf0.3/s42）：漏检 165 个，拼图 48 个 [tiles/SQ9esf0.3/slag_missed.png](tiles/SQ9esf0.3/slag_missed.png)，检对参照 16 个 [tiles/SQ9esf0.3/slag_detected.png](tiles/SQ9esf0.3/slag_detected.png)

全部漏检框（每组第一个运行）列在 missed_boxes.csv，可按文件名回看原图核对标注。


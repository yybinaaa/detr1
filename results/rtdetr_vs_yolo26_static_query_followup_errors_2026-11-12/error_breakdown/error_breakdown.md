# 误差分解：漏检、误检从哪里来

验证集 349 张，weld 为合格焊缝。每个运行取各自 F1 最优阈值，同类 IoU ≥ 0.5 贪心匹配；分类规则见 error_breakdown.py 开头。组内为均值 ± 样本标准差。

| 运行 | 阈值 | F1 |
|---|---|---|
| A6/s42 | 0.50 | 0.5705 |
| SQ4/s42 | 0.50 | 0.5709 |
| SQ5/s42 | 0.50 | 0.5526 |
| SQ4Z/s42 | 0.50 | 0.5582 |
| SQ5Z/s42 | 0.50 | 0.5665 |
| SQ6/s42 | 0.50 | 0.5611 |
| SQ7/s42 | 0.50 | 0.5709 |

## A6（1 个运行）

### 每类 GT 的去向（占该类 GT 的 %）

| 类别 | GT 数 | 检对 | 分数低于阈值 | 被大框合并 | 框不准 | 错类 | 完全没框 |
|---|---|---|---|---|---|---|---|
| overlap | 112 | 78.6 | 17.9 | 0.0 | 3.6 | 0.0 | 0.0 |
| porosity | 1636 | 48.7 | 26.3 | 2.0 | 11.5 | 0.0 | 11.6 |
| slag | 453 | 64.2 | 29.8 | 0.7 | 3.5 | 0.0 | 1.8 |
| spatter | 130 | 38.5 | 54.6 | 2.3 | 1.5 | 0.0 | 3.1 |
| undercut | 77 | 97.4 | 2.6 | 0.0 | 0.0 | 0.0 | 0.0 |
| weld | 106 | 100.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |

### 每类误检的来源（个数）

| 类别 | 检对 | 重复框 | 被大框合并 | 框不准 | 错类 | 背景误检 |
|---|---|---|---|---|---|---|
| overlap | 88 | 0 | 0 | 6 | 0 | 8 |
| porosity | 796 | 2 | 21 | 436 | 0 | 185 |
| slag | 291 | 2 | 2 | 87 | 0 | 160 |
| spatter | 50 | 1 | 5 | 43 | 0 | 49 |
| undercut | 75 | 0 | 0 | 0 | 0 | 0 |
| weld | 106 | 0 | 0 | 0 | 2 | 0 |

### 召回率按目标大小（1280 长边下的 √面积，单元格为召回 % 与 GT 数）

| 类别 | <8 | 8-16 | 16-32 | 32-96 | >=96 |
|---|---|---|---|---|---|
| overlap | — | — | 0 (2) | 79 (94) | 88 (16) |
| porosity | 32 (460) | 56 (933) | 51 (236) | 71 (7) | — |
| slag | — | 83 (6) | 63 (226) | 65 (220) | 0 (1) |
| spatter | — | — | — | 41 (51) | 37 (79) |
| undercut | — | — | — | — | 97 (77) |
| weld | — | — | — | — | 100 (106) |

## SQ4（1 个运行）

### 每类 GT 的去向（占该类 GT 的 %）

| 类别 | GT 数 | 检对 | 分数低于阈值 | 被大框合并 | 框不准 | 错类 | 完全没框 |
|---|---|---|---|---|---|---|---|
| overlap | 112 | 85.7 | 12.5 | 0.0 | 1.8 | 0.0 | 0.0 |
| porosity | 1636 | 46.6 | 28.1 | 2.3 | 11.2 | 0.0 | 11.8 |
| slag | 453 | 64.9 | 26.7 | 0.4 | 5.1 | 0.0 | 2.9 |
| spatter | 130 | 30.8 | 61.5 | 1.5 | 2.3 | 0.0 | 3.8 |
| undercut | 77 | 94.8 | 5.2 | 0.0 | 0.0 | 0.0 | 0.0 |
| weld | 106 | 100.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |

### 每类误检的来源（个数）

| 类别 | 检对 | 重复框 | 被大框合并 | 框不准 | 错类 | 背景误检 |
|---|---|---|---|---|---|---|
| overlap | 96 | 0 | 0 | 4 | 0 | 14 |
| porosity | 762 | 8 | 14 | 422 | 0 | 152 |
| slag | 294 | 1 | 0 | 78 | 0 | 147 |
| spatter | 40 | 0 | 4 | 31 | 0 | 38 |
| undercut | 73 | 0 | 0 | 0 | 1 | 0 |
| weld | 106 | 0 | 0 | 0 | 4 | 0 |

### 召回率按目标大小（1280 长边下的 √面积，单元格为召回 % 与 GT 数）

| 类别 | <8 | 8-16 | 16-32 | 32-96 | >=96 |
|---|---|---|---|---|---|
| overlap | — | — | 100 (2) | 85 (94) | 88 (16) |
| porosity | 28 (460) | 54 (933) | 52 (236) | 43 (7) | — |
| slag | — | 67 (6) | 65 (226) | 65 (220) | 0 (1) |
| spatter | — | — | — | 31 (51) | 30 (79) |
| undercut | — | — | — | — | 95 (77) |
| weld | — | — | — | — | 100 (106) |

## SQ5（1 个运行）

### 每类 GT 的去向（占该类 GT 的 %）

| 类别 | GT 数 | 检对 | 分数低于阈值 | 被大框合并 | 框不准 | 错类 | 完全没框 |
|---|---|---|---|---|---|---|---|
| overlap | 112 | 82.1 | 16.1 | 0.0 | 1.8 | 0.0 | 0.0 |
| porosity | 1636 | 45.6 | 27.0 | 2.3 | 12.3 | 0.0 | 12.7 |
| slag | 453 | 62.7 | 29.8 | 0.2 | 4.0 | 0.0 | 3.3 |
| spatter | 130 | 36.9 | 53.8 | 2.3 | 1.5 | 0.0 | 5.4 |
| undercut | 77 | 98.7 | 1.3 | 0.0 | 0.0 | 0.0 | 0.0 |
| weld | 106 | 99.1 | 0.9 | 0.0 | 0.0 | 0.0 | 0.0 |

### 每类误检的来源（个数）

| 类别 | 检对 | 重复框 | 被大框合并 | 框不准 | 错类 | 背景误检 |
|---|---|---|---|---|---|---|
| overlap | 92 | 0 | 0 | 6 | 0 | 14 |
| porosity | 746 | 10 | 18 | 483 | 0 | 173 |
| slag | 284 | 2 | 1 | 79 | 0 | 150 |
| spatter | 48 | 0 | 7 | 33 | 0 | 46 |
| undercut | 76 | 0 | 0 | 0 | 1 | 1 |
| weld | 105 | 0 | 0 | 0 | 1 | 0 |

### 召回率按目标大小（1280 长边下的 √面积，单元格为召回 % 与 GT 数）

| 类别 | <8 | 8-16 | 16-32 | 32-96 | >=96 |
|---|---|---|---|---|---|
| overlap | — | — | 100 (2) | 81 (94) | 88 (16) |
| porosity | 30 (460) | 53 (933) | 47 (236) | 43 (7) | — |
| slag | — | 83 (6) | 61 (226) | 64 (220) | 0 (1) |
| spatter | — | — | — | 45 (51) | 32 (79) |
| undercut | — | — | — | — | 99 (77) |
| weld | — | — | — | — | 99 (106) |

## SQ4Z（1 个运行）

### 每类 GT 的去向（占该类 GT 的 %）

| 类别 | GT 数 | 检对 | 分数低于阈值 | 被大框合并 | 框不准 | 错类 | 完全没框 |
|---|---|---|---|---|---|---|---|
| overlap | 112 | 83.9 | 12.5 | 0.0 | 1.8 | 0.0 | 1.8 |
| porosity | 1636 | 46.3 | 26.3 | 2.6 | 12.5 | 0.0 | 12.2 |
| slag | 453 | 61.8 | 28.7 | 0.7 | 6.0 | 0.0 | 2.9 |
| spatter | 130 | 36.9 | 55.4 | 2.3 | 1.5 | 0.0 | 3.8 |
| undercut | 77 | 96.1 | 3.9 | 0.0 | 0.0 | 0.0 | 0.0 |
| weld | 106 | 100.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |

### 每类误检的来源（个数）

| 类别 | 检对 | 重复框 | 被大框合并 | 框不准 | 错类 | 背景误检 |
|---|---|---|---|---|---|---|
| overlap | 94 | 0 | 0 | 4 | 0 | 21 |
| porosity | 758 | 6 | 11 | 462 | 0 | 172 |
| slag | 280 | 2 | 0 | 91 | 0 | 136 |
| spatter | 48 | 1 | 4 | 39 | 0 | 46 |
| undercut | 74 | 1 | 0 | 0 | 0 | 0 |
| weld | 106 | 0 | 0 | 0 | 3 | 0 |

### 召回率按目标大小（1280 长边下的 √面积，单元格为召回 % 与 GT 数）

| 类别 | <8 | 8-16 | 16-32 | 32-96 | >=96 |
|---|---|---|---|---|---|
| overlap | — | — | 0 (2) | 85 (94) | 88 (16) |
| porosity | 30 (460) | 54 (933) | 49 (236) | 29 (7) | — |
| slag | — | 83 (6) | 60 (226) | 63 (220) | 100 (1) |
| spatter | — | — | — | 41 (51) | 34 (79) |
| undercut | — | — | — | — | 96 (77) |
| weld | — | — | — | — | 100 (106) |

## SQ5Z（1 个运行）

### 每类 GT 的去向（占该类 GT 的 %）

| 类别 | GT 数 | 检对 | 分数低于阈值 | 被大框合并 | 框不准 | 错类 | 完全没框 |
|---|---|---|---|---|---|---|---|
| overlap | 112 | 80.4 | 19.6 | 0.0 | 0.0 | 0.0 | 0.0 |
| porosity | 1636 | 47.0 | 26.9 | 2.0 | 12.0 | 0.0 | 12.1 |
| slag | 453 | 63.8 | 28.9 | 0.7 | 4.4 | 0.0 | 2.2 |
| spatter | 130 | 40.8 | 52.3 | 0.8 | 2.3 | 0.0 | 3.8 |
| undercut | 77 | 98.7 | 1.3 | 0.0 | 0.0 | 0.0 | 0.0 |
| weld | 106 | 100.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |

### 每类误检的来源（个数）

| 类别 | 检对 | 重复框 | 被大框合并 | 框不准 | 错类 | 背景误检 |
|---|---|---|---|---|---|---|
| overlap | 90 | 0 | 0 | 10 | 0 | 13 |
| porosity | 769 | 13 | 15 | 459 | 0 | 147 |
| slag | 289 | 1 | 1 | 84 | 0 | 142 |
| spatter | 53 | 0 | 8 | 49 | 0 | 41 |
| undercut | 76 | 0 | 0 | 0 | 0 | 0 |
| weld | 106 | 0 | 0 | 0 | 3 | 0 |

### 召回率按目标大小（1280 长边下的 √面积，单元格为召回 % 与 GT 数）

| 类别 | <8 | 8-16 | 16-32 | 32-96 | >=96 |
|---|---|---|---|---|---|
| overlap | — | — | 0 (2) | 81 (94) | 88 (16) |
| porosity | 31 (460) | 54 (933) | 50 (236) | 57 (7) | — |
| slag | — | 83 (6) | 61 (226) | 67 (220) | 0 (1) |
| spatter | — | — | — | 45 (51) | 38 (79) |
| undercut | — | — | — | — | 99 (77) |
| weld | — | — | — | — | 100 (106) |

## SQ6（1 个运行）

### 每类 GT 的去向（占该类 GT 的 %）

| 类别 | GT 数 | 检对 | 分数低于阈值 | 被大框合并 | 框不准 | 错类 | 完全没框 |
|---|---|---|---|---|---|---|---|
| overlap | 112 | 87.5 | 8.9 | 0.0 | 1.8 | 0.0 | 1.8 |
| porosity | 1636 | 47.2 | 26.6 | 2.2 | 12.5 | 0.0 | 11.5 |
| slag | 453 | 62.3 | 29.6 | 0.2 | 5.5 | 0.0 | 2.4 |
| spatter | 130 | 36.9 | 55.4 | 2.3 | 3.1 | 0.0 | 2.3 |
| undercut | 77 | 98.7 | 1.3 | 0.0 | 0.0 | 0.0 | 0.0 |
| weld | 106 | 100.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |

### 每类误检的来源（个数）

| 类别 | 检对 | 重复框 | 被大框合并 | 框不准 | 错类 | 背景误检 |
|---|---|---|---|---|---|---|
| overlap | 98 | 0 | 0 | 4 | 1 | 18 |
| porosity | 773 | 9 | 17 | 479 | 0 | 171 |
| slag | 282 | 0 | 1 | 88 | 0 | 143 |
| spatter | 48 | 3 | 5 | 48 | 0 | 43 |
| undercut | 76 | 1 | 0 | 0 | 0 | 0 |
| weld | 106 | 0 | 0 | 0 | 1 | 1 |

### 召回率按目标大小（1280 长边下的 √面积，单元格为召回 % 与 GT 数）

| 类别 | <8 | 8-16 | 16-32 | 32-96 | >=96 |
|---|---|---|---|---|---|
| overlap | — | — | 0 (2) | 89 (94) | 88 (16) |
| porosity | 32 (460) | 54 (933) | 50 (236) | 43 (7) | — |
| slag | — | 83 (6) | 62 (226) | 63 (220) | 0 (1) |
| spatter | — | — | — | 45 (51) | 32 (79) |
| undercut | — | — | — | — | 99 (77) |
| weld | — | — | — | — | 100 (106) |

## SQ7（1 个运行）

### 每类 GT 的去向（占该类 GT 的 %）

| 类别 | GT 数 | 检对 | 分数低于阈值 | 被大框合并 | 框不准 | 错类 | 完全没框 |
|---|---|---|---|---|---|---|---|
| overlap | 112 | 85.7 | 10.7 | 0.0 | 1.8 | 0.0 | 1.8 |
| porosity | 1636 | 46.2 | 27.6 | 3.2 | 10.3 | 0.0 | 12.7 |
| slag | 453 | 61.4 | 31.1 | 0.4 | 4.2 | 0.0 | 2.9 |
| spatter | 130 | 31.5 | 60.0 | 2.3 | 1.5 | 0.0 | 4.6 |
| undercut | 77 | 98.7 | 1.3 | 0.0 | 0.0 | 0.0 | 0.0 |
| weld | 106 | 100.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |

### 每类误检的来源（个数）

| 类别 | 检对 | 重复框 | 被大框合并 | 框不准 | 错类 | 背景误检 |
|---|---|---|---|---|---|---|
| overlap | 96 | 0 | 0 | 4 | 0 | 22 |
| porosity | 756 | 11 | 18 | 403 | 0 | 138 |
| slag | 278 | 4 | 2 | 80 | 0 | 134 |
| spatter | 41 | 1 | 3 | 25 | 0 | 26 |
| undercut | 76 | 0 | 0 | 0 | 0 | 0 |
| weld | 106 | 0 | 0 | 0 | 2 | 0 |

### 召回率按目标大小（1280 长边下的 √面积，单元格为召回 % 与 GT 数）

| 类别 | <8 | 8-16 | 16-32 | 32-96 | >=96 |
|---|---|---|---|---|---|
| overlap | — | — | 0 (2) | 85 (94) | 100 (16) |
| porosity | 28 (460) | 54 (933) | 50 (236) | 43 (7) | — |
| slag | — | 67 (6) | 58 (226) | 65 (220) | 0 (1) |
| spatter | — | — | — | 33 (51) | 30 (79) |
| undercut | — | — | — | — | 99 (77) |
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

- A6 / porosity（A6/s42）：漏检 840 个，拼图 48 个 [tiles/A6/porosity_missed.png](tiles/A6/porosity_missed.png)，检对参照 16 个 [tiles/A6/porosity_detected.png](tiles/A6/porosity_detected.png)
- A6 / spatter（A6/s42）：漏检 80 个，拼图 48 个 [tiles/A6/spatter_missed.png](tiles/A6/spatter_missed.png)，检对参照 16 个 [tiles/A6/spatter_detected.png](tiles/A6/spatter_detected.png)
- A6 / slag（A6/s42）：漏检 162 个，拼图 48 个 [tiles/A6/slag_missed.png](tiles/A6/slag_missed.png)，检对参照 16 个 [tiles/A6/slag_detected.png](tiles/A6/slag_detected.png)
- SQ4 / porosity（SQ4/s42）：漏检 874 个，拼图 48 个 [tiles/SQ4/porosity_missed.png](tiles/SQ4/porosity_missed.png)，检对参照 16 个 [tiles/SQ4/porosity_detected.png](tiles/SQ4/porosity_detected.png)
- SQ4 / spatter（SQ4/s42）：漏检 90 个，拼图 48 个 [tiles/SQ4/spatter_missed.png](tiles/SQ4/spatter_missed.png)，检对参照 16 个 [tiles/SQ4/spatter_detected.png](tiles/SQ4/spatter_detected.png)
- SQ4 / slag（SQ4/s42）：漏检 159 个，拼图 48 个 [tiles/SQ4/slag_missed.png](tiles/SQ4/slag_missed.png)，检对参照 16 个 [tiles/SQ4/slag_detected.png](tiles/SQ4/slag_detected.png)
- SQ5 / porosity（SQ5/s42）：漏检 890 个，拼图 48 个 [tiles/SQ5/porosity_missed.png](tiles/SQ5/porosity_missed.png)，检对参照 16 个 [tiles/SQ5/porosity_detected.png](tiles/SQ5/porosity_detected.png)
- SQ5 / spatter（SQ5/s42）：漏检 82 个，拼图 48 个 [tiles/SQ5/spatter_missed.png](tiles/SQ5/spatter_missed.png)，检对参照 16 个 [tiles/SQ5/spatter_detected.png](tiles/SQ5/spatter_detected.png)
- SQ5 / slag（SQ5/s42）：漏检 169 个，拼图 48 个 [tiles/SQ5/slag_missed.png](tiles/SQ5/slag_missed.png)，检对参照 16 个 [tiles/SQ5/slag_detected.png](tiles/SQ5/slag_detected.png)
- SQ4Z / porosity（SQ4Z/s42）：漏检 878 个，拼图 48 个 [tiles/SQ4Z/porosity_missed.png](tiles/SQ4Z/porosity_missed.png)，检对参照 16 个 [tiles/SQ4Z/porosity_detected.png](tiles/SQ4Z/porosity_detected.png)
- SQ4Z / spatter（SQ4Z/s42）：漏检 82 个，拼图 48 个 [tiles/SQ4Z/spatter_missed.png](tiles/SQ4Z/spatter_missed.png)，检对参照 16 个 [tiles/SQ4Z/spatter_detected.png](tiles/SQ4Z/spatter_detected.png)
- SQ4Z / slag（SQ4Z/s42）：漏检 173 个，拼图 48 个 [tiles/SQ4Z/slag_missed.png](tiles/SQ4Z/slag_missed.png)，检对参照 16 个 [tiles/SQ4Z/slag_detected.png](tiles/SQ4Z/slag_detected.png)
- SQ5Z / porosity（SQ5Z/s42）：漏检 867 个，拼图 48 个 [tiles/SQ5Z/porosity_missed.png](tiles/SQ5Z/porosity_missed.png)，检对参照 16 个 [tiles/SQ5Z/porosity_detected.png](tiles/SQ5Z/porosity_detected.png)
- SQ5Z / spatter（SQ5Z/s42）：漏检 77 个，拼图 48 个 [tiles/SQ5Z/spatter_missed.png](tiles/SQ5Z/spatter_missed.png)，检对参照 16 个 [tiles/SQ5Z/spatter_detected.png](tiles/SQ5Z/spatter_detected.png)
- SQ5Z / slag（SQ5Z/s42）：漏检 164 个，拼图 48 个 [tiles/SQ5Z/slag_missed.png](tiles/SQ5Z/slag_missed.png)，检对参照 16 个 [tiles/SQ5Z/slag_detected.png](tiles/SQ5Z/slag_detected.png)
- SQ6 / porosity（SQ6/s42）：漏检 863 个，拼图 48 个 [tiles/SQ6/porosity_missed.png](tiles/SQ6/porosity_missed.png)，检对参照 16 个 [tiles/SQ6/porosity_detected.png](tiles/SQ6/porosity_detected.png)
- SQ6 / spatter（SQ6/s42）：漏检 82 个，拼图 48 个 [tiles/SQ6/spatter_missed.png](tiles/SQ6/spatter_missed.png)，检对参照 16 个 [tiles/SQ6/spatter_detected.png](tiles/SQ6/spatter_detected.png)
- SQ6 / slag（SQ6/s42）：漏检 171 个，拼图 48 个 [tiles/SQ6/slag_missed.png](tiles/SQ6/slag_missed.png)，检对参照 16 个 [tiles/SQ6/slag_detected.png](tiles/SQ6/slag_detected.png)
- SQ7 / porosity（SQ7/s42）：漏检 880 个，拼图 48 个 [tiles/SQ7/porosity_missed.png](tiles/SQ7/porosity_missed.png)，检对参照 16 个 [tiles/SQ7/porosity_detected.png](tiles/SQ7/porosity_detected.png)
- SQ7 / spatter（SQ7/s42）：漏检 89 个，拼图 48 个 [tiles/SQ7/spatter_missed.png](tiles/SQ7/spatter_missed.png)，检对参照 16 个 [tiles/SQ7/spatter_detected.png](tiles/SQ7/spatter_detected.png)
- SQ7 / slag（SQ7/s42）：漏检 175 个，拼图 48 个 [tiles/SQ7/slag_missed.png](tiles/SQ7/slag_missed.png)，检对参照 16 个 [tiles/SQ7/slag_detected.png](tiles/SQ7/slag_detected.png)

全部漏检框（每组第一个运行）列在 missed_boxes.csv，可按文件名回看原图核对标注。


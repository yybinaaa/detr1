# 误差分解：漏检、误检从哪里来

验证集 349 张，weld 为合格焊缝。每个运行取各自 F1 最优阈值，同类 IoU ≥ 0.5 贪心匹配；分类规则见 error_breakdown.py 开头。组内为均值 ± 样本标准差。

| 运行 | 阈值 | F1 |
|---|---|---|
| A6/s42 | 0.50 | 0.5705 |
| V3K/s42 | 0.50 | 0.5647 |
| KC5/s42 | 0.45 | 0.5223 |
| KG4/s42 | 0.45 | 0.5402 |
| KD2/s42 | 0.50 | 0.5593 |
| KL3/s42 | 0.50 | 0.5629 |
| KQ2/s42 | 0.50 | 0.5623 |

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

## V3K（1 个运行）

### 每类 GT 的去向（占该类 GT 的 %）

| 类别 | GT 数 | 检对 | 分数低于阈值 | 被大框合并 | 框不准 | 错类 | 完全没框 |
|---|---|---|---|---|---|---|---|
| overlap | 112 | 85.7 | 12.5 | 0.0 | 1.8 | 0.0 | 0.0 |
| porosity | 1636 | 45.7 | 34.0 | 2.3 | 7.1 | 0.0 | 10.8 |
| slag | 453 | 63.4 | 34.2 | 0.0 | 1.3 | 0.0 | 1.1 |
| spatter | 130 | 36.9 | 55.4 | 0.8 | 1.5 | 0.0 | 5.4 |
| undercut | 77 | 97.4 | 2.6 | 0.0 | 0.0 | 0.0 | 0.0 |
| weld | 106 | 100.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |

### 每类误检的来源（个数）

| 类别 | 检对 | 重复框 | 被大框合并 | 框不准 | 错类 | 背景误检 |
|---|---|---|---|---|---|---|
| overlap | 96 | 4 | 0 | 8 | 0 | 20 |
| porosity | 748 | 8 | 21 | 422 | 0 | 148 |
| slag | 287 | 5 | 0 | 86 | 0 | 143 |
| spatter | 48 | 4 | 2 | 38 | 0 | 31 |
| undercut | 75 | 0 | 0 | 0 | 1 | 0 |
| weld | 106 | 0 | 0 | 0 | 2 | 0 |

### 召回率按目标大小（1280 长边下的 √面积，单元格为召回 % 与 GT 数）

| 类别 | <8 | 8-16 | 16-32 | 32-96 | >=96 |
|---|---|---|---|---|---|
| overlap | — | — | 0 (2) | 87 (94) | 88 (16) |
| porosity | 27 (460) | 54 (933) | 51 (236) | 57 (7) | — |
| slag | — | 83 (6) | 62 (226) | 65 (220) | 0 (1) |
| spatter | — | — | — | 43 (51) | 33 (79) |
| undercut | — | — | — | — | 97 (77) |
| weld | — | — | — | — | 100 (106) |

## KC5（1 个运行）

### 每类 GT 的去向（占该类 GT 的 %）

| 类别 | GT 数 | 检对 | 分数低于阈值 | 被大框合并 | 框不准 | 错类 | 完全没框 |
|---|---|---|---|---|---|---|---|
| overlap | 112 | 83.9 | 12.5 | 0.0 | 1.8 | 0.0 | 1.8 |
| porosity | 1636 | 36.1 | 45.8 | 1.4 | 5.0 | 0.0 | 11.6 |
| slag | 453 | 56.1 | 39.5 | 0.0 | 1.5 | 0.0 | 2.9 |
| spatter | 130 | 29.2 | 63.8 | 1.5 | 0.0 | 0.0 | 5.4 |
| undercut | 77 | 98.7 | 1.3 | 0.0 | 0.0 | 0.0 | 0.0 |
| weld | 106 | 100.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |

### 每类误检的来源（个数）

| 类别 | 检对 | 重复框 | 被大框合并 | 框不准 | 错类 | 背景误检 |
|---|---|---|---|---|---|---|
| overlap | 94 | 2 | 0 | 8 | 0 | 16 |
| porosity | 591 | 73 | 28 | 352 | 0 | 74 |
| slag | 254 | 11 | 1 | 54 | 0 | 97 |
| spatter | 38 | 0 | 2 | 22 | 0 | 21 |
| undercut | 76 | 0 | 0 | 0 | 0 | 0 |
| weld | 106 | 1 | 0 | 0 | 3 | 0 |

### 召回率按目标大小（1280 长边下的 √面积，单元格为召回 % 与 GT 数）

| 类别 | <8 | 8-16 | 16-32 | 32-96 | >=96 |
|---|---|---|---|---|---|
| overlap | — | — | 0 (2) | 87 (94) | 75 (16) |
| porosity | 19 (460) | 41 (933) | 48 (236) | 43 (7) | — |
| slag | — | 83 (6) | 50 (226) | 62 (220) | 0 (1) |
| spatter | — | — | — | 35 (51) | 25 (79) |
| undercut | — | — | — | — | 99 (77) |
| weld | — | — | — | — | 100 (106) |

## KG4（1 个运行）

### 每类 GT 的去向（占该类 GT 的 %）

| 类别 | GT 数 | 检对 | 分数低于阈值 | 被大框合并 | 框不准 | 错类 | 完全没框 |
|---|---|---|---|---|---|---|---|
| overlap | 112 | 85.7 | 12.5 | 0.0 | 1.8 | 0.0 | 0.0 |
| porosity | 1636 | 39.7 | 42.8 | 0.9 | 5.3 | 0.0 | 11.3 |
| slag | 453 | 57.2 | 38.2 | 0.0 | 1.8 | 0.0 | 2.9 |
| spatter | 130 | 32.3 | 61.5 | 1.5 | 1.5 | 0.0 | 3.1 |
| undercut | 77 | 98.7 | 1.3 | 0.0 | 0.0 | 0.0 | 0.0 |
| weld | 106 | 100.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |

### 每类误检的来源（个数）

| 类别 | 检对 | 重复框 | 被大框合并 | 框不准 | 错类 | 背景误检 |
|---|---|---|---|---|---|---|
| overlap | 96 | 0 | 0 | 8 | 0 | 17 |
| porosity | 650 | 48 | 23 | 401 | 0 | 95 |
| slag | 259 | 11 | 0 | 54 | 0 | 89 |
| spatter | 42 | 2 | 3 | 29 | 0 | 24 |
| undercut | 76 | 0 | 0 | 0 | 0 | 0 |
| weld | 106 | 0 | 0 | 0 | 3 | 0 |

### 召回率按目标大小（1280 长边下的 √面积，单元格为召回 % 与 GT 数）

| 类别 | <8 | 8-16 | 16-32 | 32-96 | >=96 |
|---|---|---|---|---|---|
| overlap | — | — | 0 (2) | 87 (94) | 88 (16) |
| porosity | 22 (460) | 45 (933) | 51 (236) | 71 (7) | — |
| slag | — | 83 (6) | 55 (226) | 59 (220) | 0 (1) |
| spatter | — | — | — | 41 (51) | 27 (79) |
| undercut | — | — | — | — | 99 (77) |
| weld | — | — | — | — | 100 (106) |

## KD2（1 个运行）

### 每类 GT 的去向（占该类 GT 的 %）

| 类别 | GT 数 | 检对 | 分数低于阈值 | 被大框合并 | 框不准 | 错类 | 完全没框 |
|---|---|---|---|---|---|---|---|
| overlap | 112 | 85.7 | 12.5 | 0.0 | 1.8 | 0.0 | 0.0 |
| porosity | 1636 | 46.7 | 32.8 | 1.7 | 9.5 | 0.0 | 9.4 |
| slag | 453 | 62.3 | 34.4 | 0.4 | 1.1 | 0.0 | 1.8 |
| spatter | 130 | 36.2 | 57.7 | 0.8 | 1.5 | 0.0 | 3.8 |
| undercut | 77 | 100.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| weld | 106 | 100.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |

### 每类误检的来源（个数）

| 类别 | 检对 | 重复框 | 被大框合并 | 框不准 | 错类 | 背景误检 |
|---|---|---|---|---|---|---|
| overlap | 96 | 0 | 0 | 8 | 0 | 15 |
| porosity | 764 | 11 | 13 | 470 | 0 | 177 |
| slag | 282 | 3 | 2 | 81 | 0 | 150 |
| spatter | 47 | 5 | 4 | 42 | 0 | 38 |
| undercut | 77 | 0 | 0 | 0 | 0 | 0 |
| weld | 106 | 0 | 0 | 0 | 1 | 0 |

### 召回率按目标大小（1280 长边下的 √面积，单元格为召回 % 与 GT 数）

| 类别 | <8 | 8-16 | 16-32 | 32-96 | >=96 |
|---|---|---|---|---|---|
| overlap | — | — | 0 (2) | 87 (94) | 88 (16) |
| porosity | 32 (460) | 53 (933) | 49 (236) | 57 (7) | — |
| slag | — | 83 (6) | 61 (226) | 63 (220) | 100 (1) |
| spatter | — | — | — | 45 (51) | 30 (79) |
| undercut | — | — | — | — | 100 (77) |
| weld | — | — | — | — | 100 (106) |

## KL3（1 个运行）

### 每类 GT 的去向（占该类 GT 的 %）

| 类别 | GT 数 | 检对 | 分数低于阈值 | 被大框合并 | 框不准 | 错类 | 完全没框 |
|---|---|---|---|---|---|---|---|
| overlap | 112 | 89.3 | 10.7 | 0.0 | 0.0 | 0.0 | 0.0 |
| porosity | 1636 | 44.5 | 35.8 | 1.5 | 7.2 | 0.0 | 11.1 |
| slag | 453 | 62.0 | 34.7 | 0.2 | 1.1 | 0.0 | 2.0 |
| spatter | 130 | 36.2 | 54.6 | 3.1 | 2.3 | 0.0 | 3.8 |
| undercut | 77 | 98.7 | 1.3 | 0.0 | 0.0 | 0.0 | 0.0 |
| weld | 106 | 100.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |

### 每类误检的来源（个数）

| 类别 | 检对 | 重复框 | 被大框合并 | 框不准 | 错类 | 背景误检 |
|---|---|---|---|---|---|---|
| overlap | 100 | 0 | 0 | 6 | 0 | 25 |
| porosity | 728 | 8 | 21 | 400 | 0 | 139 |
| slag | 281 | 4 | 1 | 75 | 0 | 134 |
| spatter | 47 | 3 | 2 | 46 | 0 | 35 |
| undercut | 76 | 1 | 0 | 0 | 0 | 0 |
| weld | 106 | 0 | 0 | 0 | 2 | 0 |

### 召回率按目标大小（1280 长边下的 √面积，单元格为召回 % 与 GT 数）

| 类别 | <8 | 8-16 | 16-32 | 32-96 | >=96 |
|---|---|---|---|---|---|
| overlap | — | — | 0 (2) | 89 (94) | 100 (16) |
| porosity | 27 (460) | 52 (933) | 47 (236) | 43 (7) | — |
| slag | — | 50 (6) | 63 (226) | 62 (220) | 0 (1) |
| spatter | — | — | — | 47 (51) | 29 (79) |
| undercut | — | — | — | — | 99 (77) |
| weld | — | — | — | — | 100 (106) |

## KQ2（1 个运行）

### 每类 GT 的去向（占该类 GT 的 %）

| 类别 | GT 数 | 检对 | 分数低于阈值 | 被大框合并 | 框不准 | 错类 | 完全没框 |
|---|---|---|---|---|---|---|---|
| overlap | 112 | 83.9 | 14.3 | 0.0 | 1.8 | 0.0 | 0.0 |
| porosity | 1636 | 46.3 | 31.3 | 1.9 | 9.3 | 0.0 | 11.2 |
| slag | 453 | 61.4 | 34.2 | 0.0 | 1.3 | 0.0 | 3.1 |
| spatter | 130 | 39.2 | 51.5 | 2.3 | 2.3 | 0.0 | 4.6 |
| undercut | 77 | 97.4 | 2.6 | 0.0 | 0.0 | 0.0 | 0.0 |
| weld | 106 | 100.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |

### 每类误检的来源（个数）

| 类别 | 检对 | 重复框 | 被大框合并 | 框不准 | 错类 | 背景误检 |
|---|---|---|---|---|---|---|
| overlap | 94 | 2 | 0 | 8 | 0 | 14 |
| porosity | 757 | 16 | 20 | 439 | 0 | 155 |
| slag | 278 | 4 | 0 | 77 | 0 | 136 |
| spatter | 51 | 1 | 1 | 42 | 0 | 44 |
| undercut | 75 | 0 | 0 | 0 | 0 | 0 |
| weld | 106 | 1 | 0 | 1 | 4 | 1 |

### 召回率按目标大小（1280 长边下的 √面积，单元格为召回 % 与 GT 数）

| 类别 | <8 | 8-16 | 16-32 | 32-96 | >=96 |
|---|---|---|---|---|---|
| overlap | — | — | 0 (2) | 85 (94) | 88 (16) |
| porosity | 28 (460) | 54 (933) | 49 (236) | 57 (7) | — |
| slag | — | 83 (6) | 59 (226) | 63 (220) | 100 (1) |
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

- A6 / porosity（A6/s42）：漏检 840 个，拼图 48 个 [tiles/A6/porosity_missed.png](tiles/A6/porosity_missed.png)，检对参照 16 个 [tiles/A6/porosity_detected.png](tiles/A6/porosity_detected.png)
- A6 / spatter（A6/s42）：漏检 80 个，拼图 48 个 [tiles/A6/spatter_missed.png](tiles/A6/spatter_missed.png)，检对参照 16 个 [tiles/A6/spatter_detected.png](tiles/A6/spatter_detected.png)
- A6 / slag（A6/s42）：漏检 162 个，拼图 48 个 [tiles/A6/slag_missed.png](tiles/A6/slag_missed.png)，检对参照 16 个 [tiles/A6/slag_detected.png](tiles/A6/slag_detected.png)
- V3K / porosity（V3K/s42）：漏检 888 个，拼图 48 个 [tiles/V3K/porosity_missed.png](tiles/V3K/porosity_missed.png)，检对参照 16 个 [tiles/V3K/porosity_detected.png](tiles/V3K/porosity_detected.png)
- V3K / spatter（V3K/s42）：漏检 82 个，拼图 48 个 [tiles/V3K/spatter_missed.png](tiles/V3K/spatter_missed.png)，检对参照 16 个 [tiles/V3K/spatter_detected.png](tiles/V3K/spatter_detected.png)
- V3K / slag（V3K/s42）：漏检 166 个，拼图 48 个 [tiles/V3K/slag_missed.png](tiles/V3K/slag_missed.png)，检对参照 16 个 [tiles/V3K/slag_detected.png](tiles/V3K/slag_detected.png)
- KC5 / porosity（KC5/s42）：漏检 1045 个，拼图 48 个 [tiles/KC5/porosity_missed.png](tiles/KC5/porosity_missed.png)，检对参照 16 个 [tiles/KC5/porosity_detected.png](tiles/KC5/porosity_detected.png)
- KC5 / spatter（KC5/s42）：漏检 92 个，拼图 48 个 [tiles/KC5/spatter_missed.png](tiles/KC5/spatter_missed.png)，检对参照 16 个 [tiles/KC5/spatter_detected.png](tiles/KC5/spatter_detected.png)
- KC5 / slag（KC5/s42）：漏检 199 个，拼图 48 个 [tiles/KC5/slag_missed.png](tiles/KC5/slag_missed.png)，检对参照 16 个 [tiles/KC5/slag_detected.png](tiles/KC5/slag_detected.png)
- KG4 / porosity（KG4/s42）：漏检 986 个，拼图 48 个 [tiles/KG4/porosity_missed.png](tiles/KG4/porosity_missed.png)，检对参照 16 个 [tiles/KG4/porosity_detected.png](tiles/KG4/porosity_detected.png)
- KG4 / spatter（KG4/s42）：漏检 88 个，拼图 48 个 [tiles/KG4/spatter_missed.png](tiles/KG4/spatter_missed.png)，检对参照 16 个 [tiles/KG4/spatter_detected.png](tiles/KG4/spatter_detected.png)
- KG4 / slag（KG4/s42）：漏检 194 个，拼图 48 个 [tiles/KG4/slag_missed.png](tiles/KG4/slag_missed.png)，检对参照 16 个 [tiles/KG4/slag_detected.png](tiles/KG4/slag_detected.png)
- KD2 / porosity（KD2/s42）：漏检 872 个，拼图 48 个 [tiles/KD2/porosity_missed.png](tiles/KD2/porosity_missed.png)，检对参照 16 个 [tiles/KD2/porosity_detected.png](tiles/KD2/porosity_detected.png)
- KD2 / spatter（KD2/s42）：漏检 83 个，拼图 48 个 [tiles/KD2/spatter_missed.png](tiles/KD2/spatter_missed.png)，检对参照 16 个 [tiles/KD2/spatter_detected.png](tiles/KD2/spatter_detected.png)
- KD2 / slag（KD2/s42）：漏检 171 个，拼图 48 个 [tiles/KD2/slag_missed.png](tiles/KD2/slag_missed.png)，检对参照 16 个 [tiles/KD2/slag_detected.png](tiles/KD2/slag_detected.png)
- KL3 / porosity（KL3/s42）：漏检 908 个，拼图 48 个 [tiles/KL3/porosity_missed.png](tiles/KL3/porosity_missed.png)，检对参照 16 个 [tiles/KL3/porosity_detected.png](tiles/KL3/porosity_detected.png)
- KL3 / spatter（KL3/s42）：漏检 83 个，拼图 48 个 [tiles/KL3/spatter_missed.png](tiles/KL3/spatter_missed.png)，检对参照 16 个 [tiles/KL3/spatter_detected.png](tiles/KL3/spatter_detected.png)
- KL3 / slag（KL3/s42）：漏检 172 个，拼图 48 个 [tiles/KL3/slag_missed.png](tiles/KL3/slag_missed.png)，检对参照 16 个 [tiles/KL3/slag_detected.png](tiles/KL3/slag_detected.png)
- KQ2 / porosity（KQ2/s42）：漏检 879 个，拼图 48 个 [tiles/KQ2/porosity_missed.png](tiles/KQ2/porosity_missed.png)，检对参照 16 个 [tiles/KQ2/porosity_detected.png](tiles/KQ2/porosity_detected.png)
- KQ2 / spatter（KQ2/s42）：漏检 79 个，拼图 48 个 [tiles/KQ2/spatter_missed.png](tiles/KQ2/spatter_missed.png)，检对参照 16 个 [tiles/KQ2/spatter_detected.png](tiles/KQ2/spatter_detected.png)
- KQ2 / slag（KQ2/s42）：漏检 175 个，拼图 48 个 [tiles/KQ2/slag_missed.png](tiles/KQ2/slag_missed.png)，检对参照 16 个 [tiles/KQ2/slag_detected.png](tiles/KQ2/slag_detected.png)

全部漏检框（每组第一个运行）列在 missed_boxes.csv，可按文件名回看原图核对标注。


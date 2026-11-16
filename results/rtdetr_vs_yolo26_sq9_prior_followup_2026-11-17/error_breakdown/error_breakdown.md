# 误差分解：漏检、误检从哪里来

验证集 349 张，weld 为合格焊缝。每个运行取各自 F1 最优阈值，同类 IoU ≥ 0.5 贪心匹配；分类规则见 error_breakdown.py 开头。组内为均值 ± 样本标准差。

| 运行 | 阈值 | F1 |
|---|---|---|
| A6/s42 | 0.50 | 0.5705 |
| SQ1/s42 | 0.50 | 0.5625 |
| SQ9/s42 | 0.50 | 0.5681 |
| SQ9-ClsOnly/s42 | 0.50 | 0.5668 |
| SQ9-OwnE/s42 | 0.50 | 0.5735 |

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

## SQ1（1 个运行）

### 每类 GT 的去向（占该类 GT 的 %）

| 类别 | GT 数 | 检对 | 分数低于阈值 | 被大框合并 | 框不准 | 错类 | 完全没框 |
|---|---|---|---|---|---|---|---|
| overlap | 112 | 83.9 | 12.5 | 0.0 | 1.8 | 0.0 | 1.8 |
| porosity | 1636 | 45.7 | 29.0 | 2.5 | 11.4 | 0.0 | 11.4 |
| slag | 453 | 60.5 | 34.7 | 0.0 | 2.6 | 0.0 | 2.2 |
| spatter | 130 | 35.4 | 53.1 | 1.5 | 3.1 | 0.0 | 6.9 |
| undercut | 77 | 100.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| weld | 106 | 100.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |

### 每类误检的来源（个数）

| 类别 | 检对 | 重复框 | 被大框合并 | 框不准 | 错类 | 背景误检 |
|---|---|---|---|---|---|---|
| overlap | 94 | 0 | 0 | 6 | 0 | 19 |
| porosity | 748 | 8 | 13 | 454 | 0 | 149 |
| slag | 274 | 2 | 2 | 73 | 0 | 124 |
| spatter | 46 | 2 | 4 | 28 | 0 | 35 |
| undercut | 77 | 0 | 0 | 0 | 1 | 0 |
| weld | 106 | 1 | 0 | 0 | 1 | 1 |

### 召回率按目标大小（1280 长边下的 √面积，单元格为召回 % 与 GT 数）

| 类别 | <8 | 8-16 | 16-32 | 32-96 | >=96 |
|---|---|---|---|---|---|
| overlap | — | — | 0 (2) | 85 (94) | 88 (16) |
| porosity | 29 (460) | 53 (933) | 50 (236) | 71 (7) | — |
| slag | — | 67 (6) | 55 (226) | 66 (220) | 0 (1) |
| spatter | — | — | — | 45 (51) | 29 (79) |
| undercut | — | — | — | — | 100 (77) |
| weld | — | — | — | — | 100 (106) |

## SQ9（1 个运行）

### 每类 GT 的去向（占该类 GT 的 %）

| 类别 | GT 数 | 检对 | 分数低于阈值 | 被大框合并 | 框不准 | 错类 | 完全没框 |
|---|---|---|---|---|---|---|---|
| overlap | 112 | 82.1 | 16.1 | 0.0 | 1.8 | 0.0 | 0.0 |
| porosity | 1636 | 49.3 | 24.9 | 2.6 | 12.3 | 0.0 | 10.9 |
| slag | 453 | 64.7 | 29.1 | 0.9 | 3.1 | 0.0 | 2.2 |
| spatter | 130 | 41.5 | 52.3 | 0.8 | 3.1 | 0.0 | 2.3 |
| undercut | 77 | 98.7 | 1.3 | 0.0 | 0.0 | 0.0 | 0.0 |
| weld | 106 | 100.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |

### 每类误检的来源（个数）

| 类别 | 检对 | 重复框 | 被大框合并 | 框不准 | 错类 | 背景误检 |
|---|---|---|---|---|---|---|
| overlap | 92 | 2 | 0 | 8 | 0 | 22 |
| porosity | 806 | 3 | 15 | 494 | 0 | 200 |
| slag | 293 | 1 | 4 | 84 | 0 | 148 |
| spatter | 54 | 2 | 3 | 45 | 0 | 48 |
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

## SQ9-ClsOnly（1 个运行）

### 每类 GT 的去向（占该类 GT 的 %）

| 类别 | GT 数 | 检对 | 分数低于阈值 | 被大框合并 | 框不准 | 错类 | 完全没框 |
|---|---|---|---|---|---|---|---|
| overlap | 112 | 85.7 | 12.5 | 0.0 | 0.0 | 0.0 | 1.8 |
| porosity | 1636 | 47.2 | 27.9 | 2.1 | 10.7 | 0.0 | 12.0 |
| slag | 453 | 62.7 | 31.1 | 0.4 | 4.2 | 0.0 | 1.5 |
| spatter | 130 | 40.8 | 51.5 | 1.5 | 1.5 | 0.0 | 4.6 |
| undercut | 77 | 98.7 | 1.3 | 0.0 | 0.0 | 0.0 | 0.0 |
| weld | 106 | 100.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |

### 每类误检的来源（个数）

| 类别 | 检对 | 重复框 | 被大框合并 | 框不准 | 错类 | 背景误检 |
|---|---|---|---|---|---|---|
| overlap | 96 | 2 | 0 | 6 | 0 | 24 |
| porosity | 773 | 13 | 17 | 449 | 0 | 167 |
| slag | 284 | 3 | 2 | 84 | 0 | 132 |
| spatter | 53 | 2 | 5 | 38 | 0 | 47 |
| undercut | 76 | 1 | 0 | 0 | 0 | 0 |
| weld | 106 | 0 | 0 | 0 | 3 | 1 |

### 召回率按目标大小（1280 长边下的 √面积，单元格为召回 % 与 GT 数）

| 类别 | <8 | 8-16 | 16-32 | 32-96 | >=96 |
|---|---|---|---|---|---|
| overlap | — | — | 0 (2) | 87 (94) | 88 (16) |
| porosity | 29 (460) | 55 (933) | 50 (236) | 71 (7) | — |
| slag | — | 50 (6) | 60 (226) | 66 (220) | 0 (1) |
| spatter | — | — | — | 49 (51) | 35 (79) |
| undercut | — | — | — | — | 99 (77) |
| weld | — | — | — | — | 100 (106) |

## SQ9-OwnE（1 个运行）

### 每类 GT 的去向（占该类 GT 的 %）

| 类别 | GT 数 | 检对 | 分数低于阈值 | 被大框合并 | 框不准 | 错类 | 完全没框 |
|---|---|---|---|---|---|---|---|
| overlap | 112 | 82.1 | 14.3 | 0.0 | 0.0 | 0.0 | 3.6 |
| porosity | 1636 | 47.5 | 27.3 | 2.6 | 10.9 | 0.0 | 11.6 |
| slag | 453 | 62.7 | 31.8 | 0.0 | 2.9 | 0.0 | 2.6 |
| spatter | 130 | 36.2 | 56.2 | 2.3 | 0.8 | 0.0 | 4.6 |
| undercut | 77 | 97.4 | 2.6 | 0.0 | 0.0 | 0.0 | 0.0 |
| weld | 106 | 100.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |

### 每类误检的来源（个数）

| 类别 | 检对 | 重复框 | 被大框合并 | 框不准 | 错类 | 背景误检 |
|---|---|---|---|---|---|---|
| overlap | 92 | 0 | 0 | 6 | 0 | 22 |
| porosity | 777 | 7 | 21 | 437 | 0 | 154 |
| slag | 284 | 3 | 0 | 76 | 0 | 115 |
| spatter | 47 | 0 | 2 | 25 | 0 | 45 |
| undercut | 75 | 0 | 0 | 0 | 1 | 0 |
| weld | 106 | 0 | 0 | 0 | 4 | 3 |

### 召回率按目标大小（1280 长边下的 √面积，单元格为召回 % 与 GT 数）

| 类别 | <8 | 8-16 | 16-32 | 32-96 | >=96 |
|---|---|---|---|---|---|
| overlap | — | — | 0 (2) | 83 (94) | 88 (16) |
| porosity | 29 (460) | 56 (933) | 50 (236) | 57 (7) | — |
| slag | — | 83 (6) | 60 (226) | 65 (220) | 0 (1) |
| spatter | — | — | — | 45 (51) | 30 (79) |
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
- SQ1 / porosity（SQ1/s42）：漏检 888 个，拼图 48 个 [tiles/SQ1/porosity_missed.png](tiles/SQ1/porosity_missed.png)，检对参照 16 个 [tiles/SQ1/porosity_detected.png](tiles/SQ1/porosity_detected.png)
- SQ1 / spatter（SQ1/s42）：漏检 84 个，拼图 48 个 [tiles/SQ1/spatter_missed.png](tiles/SQ1/spatter_missed.png)，检对参照 16 个 [tiles/SQ1/spatter_detected.png](tiles/SQ1/spatter_detected.png)
- SQ1 / slag（SQ1/s42）：漏检 179 个，拼图 48 个 [tiles/SQ1/slag_missed.png](tiles/SQ1/slag_missed.png)，检对参照 16 个 [tiles/SQ1/slag_detected.png](tiles/SQ1/slag_detected.png)
- SQ9 / porosity（SQ9/s42）：漏检 830 个，拼图 48 个 [tiles/SQ9/porosity_missed.png](tiles/SQ9/porosity_missed.png)，检对参照 16 个 [tiles/SQ9/porosity_detected.png](tiles/SQ9/porosity_detected.png)
- SQ9 / spatter（SQ9/s42）：漏检 76 个，拼图 48 个 [tiles/SQ9/spatter_missed.png](tiles/SQ9/spatter_missed.png)，检对参照 16 个 [tiles/SQ9/spatter_detected.png](tiles/SQ9/spatter_detected.png)
- SQ9 / slag（SQ9/s42）：漏检 160 个，拼图 48 个 [tiles/SQ9/slag_missed.png](tiles/SQ9/slag_missed.png)，检对参照 16 个 [tiles/SQ9/slag_detected.png](tiles/SQ9/slag_detected.png)
- SQ9-ClsOnly / porosity（SQ9-ClsOnly/s42）：漏检 863 个，拼图 48 个 [tiles/SQ9-ClsOnly/porosity_missed.png](tiles/SQ9-ClsOnly/porosity_missed.png)，检对参照 16 个 [tiles/SQ9-ClsOnly/porosity_detected.png](tiles/SQ9-ClsOnly/porosity_detected.png)
- SQ9-ClsOnly / spatter（SQ9-ClsOnly/s42）：漏检 77 个，拼图 48 个 [tiles/SQ9-ClsOnly/spatter_missed.png](tiles/SQ9-ClsOnly/spatter_missed.png)，检对参照 16 个 [tiles/SQ9-ClsOnly/spatter_detected.png](tiles/SQ9-ClsOnly/spatter_detected.png)
- SQ9-ClsOnly / slag（SQ9-ClsOnly/s42）：漏检 169 个，拼图 48 个 [tiles/SQ9-ClsOnly/slag_missed.png](tiles/SQ9-ClsOnly/slag_missed.png)，检对参照 16 个 [tiles/SQ9-ClsOnly/slag_detected.png](tiles/SQ9-ClsOnly/slag_detected.png)
- SQ9-OwnE / porosity（SQ9-OwnE/s42）：漏检 859 个，拼图 48 个 [tiles/SQ9-OwnE/porosity_missed.png](tiles/SQ9-OwnE/porosity_missed.png)，检对参照 16 个 [tiles/SQ9-OwnE/porosity_detected.png](tiles/SQ9-OwnE/porosity_detected.png)
- SQ9-OwnE / spatter（SQ9-OwnE/s42）：漏检 83 个，拼图 48 个 [tiles/SQ9-OwnE/spatter_missed.png](tiles/SQ9-OwnE/spatter_missed.png)，检对参照 16 个 [tiles/SQ9-OwnE/spatter_detected.png](tiles/SQ9-OwnE/spatter_detected.png)
- SQ9-OwnE / slag（SQ9-OwnE/s42）：漏检 169 个，拼图 48 个 [tiles/SQ9-OwnE/slag_missed.png](tiles/SQ9-OwnE/slag_missed.png)，检对参照 16 个 [tiles/SQ9-OwnE/slag_detected.png](tiles/SQ9-OwnE/slag_detected.png)

全部漏检框（每组第一个运行）列在 missed_boxes.csv，可按文件名回看原图核对标注。


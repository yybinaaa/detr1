# 误差分解：漏检、误检从哪里来

验证集 349 张，weld 为合格焊缝。每个运行取各自 F1 最优阈值，同类 IoU ≥ 0.5 贪心匹配；分类规则见 error_breakdown.py 开头。组内为均值 ± 样本标准差。

| 运行 | 阈值 | F1 |
|---|---|---|
| A6/s42 | 0.50 | 0.5705 |
| A6-nms/s42 | 0.50 | 0.5710 |
| A6-tiles2/s42 | 0.60 | 0.5348 |
| A6-tiles3/s42 | 0.65 | 0.4841 |
| H1/s42 | 0.50 | 0.5773 |
| H1-tiles2/s42 | 0.60 | 0.5381 |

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

## A6-nms（1 个运行）

### 每类 GT 的去向（占该类 GT 的 %）

| 类别 | GT 数 | 检对 | 分数低于阈值 | 被大框合并 | 框不准 | 错类 | 完全没框 |
|---|---|---|---|---|---|---|---|
| overlap | 112 | 78.6 | 17.9 | 0.0 | 3.6 | 0.0 | 0.0 |
| porosity | 1636 | 48.5 | 23.7 | 2.4 | 13.0 | 0.0 | 12.3 |
| slag | 453 | 64.2 | 25.8 | 1.3 | 5.7 | 0.0 | 2.9 |
| spatter | 130 | 38.5 | 54.6 | 2.3 | 1.5 | 0.0 | 3.1 |
| undercut | 77 | 97.4 | 2.6 | 0.0 | 0.0 | 0.0 | 0.0 |
| weld | 106 | 100.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |

### 每类误检的来源（个数）

| 类别 | 检对 | 重复框 | 被大框合并 | 框不准 | 错类 | 背景误检 |
|---|---|---|---|---|---|---|
| overlap | 88 | 0 | 0 | 6 | 0 | 8 |
| porosity | 794 | 1 | 20 | 431 | 0 | 185 |
| slag | 291 | 1 | 2 | 87 | 0 | 159 |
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

## A6-tiles2（1 个运行）

### 每类 GT 的去向（占该类 GT 的 %）

| 类别 | GT 数 | 检对 | 分数低于阈值 | 被大框合并 | 框不准 | 错类 | 完全没框 |
|---|---|---|---|---|---|---|---|
| overlap | 112 | 75.0 | 21.4 | 0.0 | 1.8 | 0.0 | 1.8 |
| porosity | 1636 | 46.3 | 28.5 | 1.1 | 14.4 | 0.0 | 9.7 |
| slag | 453 | 64.2 | 28.7 | 0.0 | 4.4 | 0.0 | 2.6 |
| spatter | 130 | 30.8 | 62.3 | 2.3 | 1.5 | 0.0 | 3.1 |
| undercut | 77 | 97.4 | 2.6 | 0.0 | 0.0 | 0.0 | 0.0 |
| weld | 106 | 100.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |

### 每类误检的来源（个数）

| 类别 | 检对 | 重复框 | 被大框合并 | 框不准 | 错类 | 背景误检 |
|---|---|---|---|---|---|---|
| overlap | 84 | 0 | 0 | 4 | 0 | 6 |
| porosity | 757 | 2 | 12 | 591 | 0 | 182 |
| slag | 291 | 3 | 1 | 107 | 0 | 235 |
| spatter | 40 | 0 | 3 | 23 | 0 | 22 |
| undercut | 75 | 0 | 0 | 0 | 0 | 0 |
| weld | 106 | 0 | 0 | 0 | 2 | 0 |

### 召回率按目标大小（1280 长边下的 √面积，单元格为召回 % 与 GT 数）

| 类别 | <8 | 8-16 | 16-32 | 32-96 | >=96 |
|---|---|---|---|---|---|
| overlap | — | — | 0 (2) | 74 (94) | 88 (16) |
| porosity | 38 (460) | 51 (933) | 44 (236) | 57 (7) | — |
| slag | — | 67 (6) | 63 (226) | 65 (220) | 0 (1) |
| spatter | — | — | — | 35 (51) | 28 (79) |
| undercut | — | — | — | — | 97 (77) |
| weld | — | — | — | — | 100 (106) |

## A6-tiles3（1 个运行）

### 每类 GT 的去向（占该类 GT 的 %）

| 类别 | GT 数 | 检对 | 分数低于阈值 | 被大框合并 | 框不准 | 错类 | 完全没框 |
|---|---|---|---|---|---|---|---|
| overlap | 112 | 73.2 | 21.4 | 0.0 | 1.8 | 0.0 | 3.6 |
| porosity | 1636 | 36.4 | 36.9 | 0.3 | 13.0 | 0.0 | 13.4 |
| slag | 453 | 60.9 | 30.9 | 0.0 | 4.2 | 0.0 | 4.0 |
| spatter | 130 | 26.2 | 65.4 | 2.3 | 2.3 | 0.0 | 3.8 |
| undercut | 77 | 97.4 | 2.6 | 0.0 | 0.0 | 0.0 | 0.0 |
| weld | 106 | 100.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |

### 每类误检的来源（个数）

| 类别 | 检对 | 重复框 | 被大框合并 | 框不准 | 错类 | 背景误检 |
|---|---|---|---|---|---|---|
| overlap | 82 | 0 | 0 | 4 | 0 | 4 |
| porosity | 596 | 4 | 8 | 508 | 0 | 141 |
| slag | 276 | 3 | 1 | 98 | 3 | 339 |
| spatter | 34 | 0 | 2 | 20 | 0 | 10 |
| undercut | 75 | 0 | 0 | 0 | 0 | 0 |
| weld | 106 | 0 | 0 | 0 | 2 | 0 |

### 召回率按目标大小（1280 长边下的 √面积，单元格为召回 % 与 GT 数）

| 类别 | <8 | 8-16 | 16-32 | 32-96 | >=96 |
|---|---|---|---|---|---|
| overlap | — | — | 0 (2) | 72 (94) | 88 (16) |
| porosity | 29 (460) | 40 (933) | 37 (236) | 57 (7) | — |
| slag | — | 67 (6) | 60 (226) | 62 (220) | 0 (1) |
| spatter | — | — | — | 29 (51) | 24 (79) |
| undercut | — | — | — | — | 97 (77) |
| weld | — | — | — | — | 100 (106) |

## H1（1 个运行）

### 每类 GT 的去向（占该类 GT 的 %）

| 类别 | GT 数 | 检对 | 分数低于阈值 | 被大框合并 | 框不准 | 错类 | 完全没框 |
|---|---|---|---|---|---|---|---|
| overlap | 112 | 82.1 | 16.1 | 0.0 | 1.8 | 0.0 | 0.0 |
| porosity | 1636 | 51.3 | 28.2 | 1.8 | 10.6 | 0.0 | 8.1 |
| slag | 453 | 66.0 | 27.4 | 0.0 | 4.6 | 0.0 | 2.0 |
| spatter | 130 | 31.5 | 60.8 | 1.5 | 2.3 | 0.0 | 3.8 |
| undercut | 77 | 98.7 | 1.3 | 0.0 | 0.0 | 0.0 | 0.0 |
| weld | 106 | 99.1 | 0.9 | 0.0 | 0.0 | 0.0 | 0.0 |

### 每类误检的来源（个数）

| 类别 | 检对 | 重复框 | 被大框合并 | 框不准 | 错类 | 背景误检 |
|---|---|---|---|---|---|---|
| overlap | 92 | 0 | 0 | 2 | 0 | 14 |
| porosity | 839 | 8 | 25 | 517 | 0 | 189 |
| slag | 299 | 0 | 0 | 84 | 0 | 139 |
| spatter | 41 | 3 | 5 | 39 | 0 | 35 |
| undercut | 76 | 0 | 0 | 0 | 2 | 0 |
| weld | 105 | 0 | 0 | 0 | 2 | 0 |

### 召回率按目标大小（1280 长边下的 √面积，单元格为召回 % 与 GT 数）

| 类别 | <8 | 8-16 | 16-32 | 32-96 | >=96 |
|---|---|---|---|---|---|
| overlap | — | — | 100 (2) | 81 (94) | 88 (16) |
| porosity | 36 (460) | 59 (933) | 53 (236) | 43 (7) | — |
| slag | — | 67 (6) | 63 (226) | 69 (220) | 0 (1) |
| spatter | — | — | — | 43 (51) | 24 (79) |
| undercut | — | — | — | — | 99 (77) |
| weld | — | — | — | — | 99 (106) |

## H1-tiles2（1 个运行）

### 每类 GT 的去向（占该类 GT 的 %）

| 类别 | GT 数 | 检对 | 分数低于阈值 | 被大框合并 | 框不准 | 错类 | 完全没框 |
|---|---|---|---|---|---|---|---|
| overlap | 112 | 82.1 | 16.1 | 0.0 | 1.8 | 0.0 | 0.0 |
| porosity | 1636 | 44.1 | 34.0 | 0.8 | 11.4 | 0.0 | 9.7 |
| slag | 453 | 64.7 | 28.0 | 0.0 | 4.6 | 0.0 | 2.6 |
| spatter | 130 | 23.8 | 67.7 | 0.0 | 2.3 | 0.0 | 6.2 |
| undercut | 77 | 98.7 | 1.3 | 0.0 | 0.0 | 0.0 | 0.0 |
| weld | 106 | 99.1 | 0.9 | 0.0 | 0.0 | 0.0 | 0.0 |

### 每类误检的来源（个数）

| 类别 | 检对 | 重复框 | 被大框合并 | 框不准 | 错类 | 背景误检 |
|---|---|---|---|---|---|---|
| overlap | 92 | 0 | 0 | 2 | 0 | 14 |
| porosity | 721 | 3 | 16 | 517 | 0 | 155 |
| slag | 293 | 3 | 0 | 105 | 2 | 210 |
| spatter | 31 | 0 | 2 | 16 | 0 | 18 |
| undercut | 76 | 0 | 0 | 0 | 2 | 0 |
| weld | 105 | 0 | 0 | 0 | 2 | 0 |

### 召回率按目标大小（1280 长边下的 √面积，单元格为召回 % 与 GT 数）

| 类别 | <8 | 8-16 | 16-32 | 32-96 | >=96 |
|---|---|---|---|---|---|
| overlap | — | — | 100 (2) | 81 (94) | 88 (16) |
| porosity | 32 (460) | 50 (933) | 43 (236) | 43 (7) | — |
| slag | — | 83 (6) | 62 (226) | 67 (220) | 0 (1) |
| spatter | — | — | — | 27 (51) | 22 (79) |
| undercut | — | — | — | — | 99 (77) |
| weld | — | — | — | — | 99 (106) |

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
- A6-nms / porosity（A6-nms/s42）：漏检 842 个，拼图 48 个 [tiles/A6-nms/porosity_missed.png](tiles/A6-nms/porosity_missed.png)，检对参照 16 个 [tiles/A6-nms/porosity_detected.png](tiles/A6-nms/porosity_detected.png)
- A6-nms / spatter（A6-nms/s42）：漏检 80 个，拼图 48 个 [tiles/A6-nms/spatter_missed.png](tiles/A6-nms/spatter_missed.png)，检对参照 16 个 [tiles/A6-nms/spatter_detected.png](tiles/A6-nms/spatter_detected.png)
- A6-nms / slag（A6-nms/s42）：漏检 162 个，拼图 48 个 [tiles/A6-nms/slag_missed.png](tiles/A6-nms/slag_missed.png)，检对参照 16 个 [tiles/A6-nms/slag_detected.png](tiles/A6-nms/slag_detected.png)
- A6-tiles2 / porosity（A6-tiles2/s42）：漏检 879 个，拼图 48 个 [tiles/A6-tiles2/porosity_missed.png](tiles/A6-tiles2/porosity_missed.png)，检对参照 16 个 [tiles/A6-tiles2/porosity_detected.png](tiles/A6-tiles2/porosity_detected.png)
- A6-tiles2 / spatter（A6-tiles2/s42）：漏检 90 个，拼图 48 个 [tiles/A6-tiles2/spatter_missed.png](tiles/A6-tiles2/spatter_missed.png)，检对参照 16 个 [tiles/A6-tiles2/spatter_detected.png](tiles/A6-tiles2/spatter_detected.png)
- A6-tiles2 / slag（A6-tiles2/s42）：漏检 162 个，拼图 48 个 [tiles/A6-tiles2/slag_missed.png](tiles/A6-tiles2/slag_missed.png)，检对参照 16 个 [tiles/A6-tiles2/slag_detected.png](tiles/A6-tiles2/slag_detected.png)
- A6-tiles3 / porosity（A6-tiles3/s42）：漏检 1040 个，拼图 48 个 [tiles/A6-tiles3/porosity_missed.png](tiles/A6-tiles3/porosity_missed.png)，检对参照 16 个 [tiles/A6-tiles3/porosity_detected.png](tiles/A6-tiles3/porosity_detected.png)
- A6-tiles3 / spatter（A6-tiles3/s42）：漏检 96 个，拼图 48 个 [tiles/A6-tiles3/spatter_missed.png](tiles/A6-tiles3/spatter_missed.png)，检对参照 16 个 [tiles/A6-tiles3/spatter_detected.png](tiles/A6-tiles3/spatter_detected.png)
- A6-tiles3 / slag（A6-tiles3/s42）：漏检 177 个，拼图 48 个 [tiles/A6-tiles3/slag_missed.png](tiles/A6-tiles3/slag_missed.png)，检对参照 16 个 [tiles/A6-tiles3/slag_detected.png](tiles/A6-tiles3/slag_detected.png)
- H1 / porosity（H1/s42）：漏检 797 个，拼图 48 个 [tiles/H1/porosity_missed.png](tiles/H1/porosity_missed.png)，检对参照 16 个 [tiles/H1/porosity_detected.png](tiles/H1/porosity_detected.png)
- H1 / spatter（H1/s42）：漏检 89 个，拼图 48 个 [tiles/H1/spatter_missed.png](tiles/H1/spatter_missed.png)，检对参照 16 个 [tiles/H1/spatter_detected.png](tiles/H1/spatter_detected.png)
- H1 / slag（H1/s42）：漏检 154 个，拼图 48 个 [tiles/H1/slag_missed.png](tiles/H1/slag_missed.png)，检对参照 16 个 [tiles/H1/slag_detected.png](tiles/H1/slag_detected.png)
- H1-tiles2 / porosity（H1-tiles2/s42）：漏检 915 个，拼图 48 个 [tiles/H1-tiles2/porosity_missed.png](tiles/H1-tiles2/porosity_missed.png)，检对参照 16 个 [tiles/H1-tiles2/porosity_detected.png](tiles/H1-tiles2/porosity_detected.png)
- H1-tiles2 / spatter（H1-tiles2/s42）：漏检 99 个，拼图 48 个 [tiles/H1-tiles2/spatter_missed.png](tiles/H1-tiles2/spatter_missed.png)，检对参照 16 个 [tiles/H1-tiles2/spatter_detected.png](tiles/H1-tiles2/spatter_detected.png)
- H1-tiles2 / slag（H1-tiles2/s42）：漏检 160 个，拼图 48 个 [tiles/H1-tiles2/slag_missed.png](tiles/H1-tiles2/slag_missed.png)，检对参照 16 个 [tiles/H1-tiles2/slag_detected.png](tiles/H1-tiles2/slag_detected.png)

全部漏检框（每组第一个运行）列在 missed_boxes.csv，可按文件名回看原图核对标注。


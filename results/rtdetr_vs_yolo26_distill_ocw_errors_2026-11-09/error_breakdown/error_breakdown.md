# 误差分解：漏检、误检从哪里来

验证集 349 张，weld 为合格焊缝。每个运行取各自 F1 最优阈值，同类 IoU ≥ 0.5 贪心匹配；分类规则见 error_breakdown.py 开头。组内为均值 ± 样本标准差。

| 运行 | 阈值 | F1 |
|---|---|---|
| A6/s42 | 0.50 | 0.5705 |
| R18A/s42 | 0.50 | 0.5404 |
| KDG18/s42 | 0.50 | 0.5538 |
| KDGF18/s42 | 0.50 | 0.5528 |
| OCW18/s42 | 0.50 | 0.5473 |
| OCW18W/s42 | 0.50 | 0.5461 |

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

## R18A（1 个运行）

### 每类 GT 的去向（占该类 GT 的 %）

| 类别 | GT 数 | 检对 | 分数低于阈值 | 被大框合并 | 框不准 | 错类 | 完全没框 |
|---|---|---|---|---|---|---|---|
| overlap | 112 | 85.7 | 14.3 | 0.0 | 0.0 | 0.0 | 0.0 |
| porosity | 1636 | 43.5 | 32.6 | 2.3 | 9.5 | 0.0 | 12.0 |
| slag | 453 | 62.9 | 31.8 | 0.4 | 2.6 | 0.0 | 2.2 |
| spatter | 130 | 31.5 | 60.0 | 1.5 | 2.3 | 0.0 | 4.6 |
| undercut | 77 | 96.1 | 3.9 | 0.0 | 0.0 | 0.0 | 0.0 |
| weld | 106 | 100.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |

### 每类误检的来源（个数）

| 类别 | 检对 | 重复框 | 被大框合并 | 框不准 | 错类 | 背景误检 |
|---|---|---|---|---|---|---|
| overlap | 96 | 0 | 0 | 6 | 0 | 20 |
| porosity | 712 | 11 | 25 | 446 | 0 | 175 |
| slag | 285 | 3 | 3 | 85 | 0 | 145 |
| spatter | 41 | 4 | 4 | 55 | 0 | 44 |
| undercut | 74 | 0 | 0 | 0 | 0 | 0 |
| weld | 106 | 1 | 0 | 0 | 3 | 5 |

### 召回率按目标大小（1280 长边下的 √面积，单元格为召回 % 与 GT 数）

| 类别 | <8 | 8-16 | 16-32 | 32-96 | >=96 |
|---|---|---|---|---|---|
| overlap | — | — | 100 (2) | 85 (94) | 88 (16) |
| porosity | 25 (460) | 52 (933) | 47 (236) | 71 (7) | — |
| slag | — | 67 (6) | 59 (226) | 67 (220) | 0 (1) |
| spatter | — | — | — | 35 (51) | 29 (79) |
| undercut | — | — | — | — | 96 (77) |
| weld | — | — | — | — | 100 (106) |

## KDG18（1 个运行）

### 每类 GT 的去向（占该类 GT 的 %）

| 类别 | GT 数 | 检对 | 分数低于阈值 | 被大框合并 | 框不准 | 错类 | 完全没框 |
|---|---|---|---|---|---|---|---|
| overlap | 112 | 78.6 | 21.4 | 0.0 | 0.0 | 0.0 | 0.0 |
| porosity | 1636 | 43.2 | 31.0 | 3.1 | 11.2 | 0.0 | 11.5 |
| slag | 453 | 66.4 | 29.1 | 0.4 | 2.2 | 0.0 | 1.8 |
| spatter | 130 | 38.5 | 55.4 | 2.3 | 0.8 | 0.0 | 3.1 |
| undercut | 77 | 98.7 | 1.3 | 0.0 | 0.0 | 0.0 | 0.0 |
| weld | 106 | 99.1 | 0.9 | 0.0 | 0.0 | 0.0 | 0.0 |

### 每类误检的来源（个数）

| 类别 | 检对 | 重复框 | 被大框合并 | 框不准 | 错类 | 背景误检 |
|---|---|---|---|---|---|---|
| overlap | 88 | 0 | 0 | 4 | 0 | 16 |
| porosity | 707 | 14 | 28 | 455 | 0 | 147 |
| slag | 301 | 0 | 2 | 60 | 0 | 135 |
| spatter | 50 | 4 | 2 | 48 | 0 | 31 |
| undercut | 76 | 0 | 0 | 0 | 0 | 0 |
| weld | 105 | 1 | 0 | 0 | 2 | 2 |

### 召回率按目标大小（1280 长边下的 √面积，单元格为召回 % 与 GT 数）

| 类别 | <8 | 8-16 | 16-32 | 32-96 | >=96 |
|---|---|---|---|---|---|
| overlap | — | — | 100 (2) | 77 (94) | 88 (16) |
| porosity | 27 (460) | 51 (933) | 47 (236) | 43 (7) | — |
| slag | — | 67 (6) | 64 (226) | 70 (220) | 0 (1) |
| spatter | — | — | — | 41 (51) | 37 (79) |
| undercut | — | — | — | — | 99 (77) |
| weld | — | — | — | — | 99 (106) |

## KDGF18（1 个运行）

### 每类 GT 的去向（占该类 GT 的 %）

| 类别 | GT 数 | 检对 | 分数低于阈值 | 被大框合并 | 框不准 | 错类 | 完全没框 |
|---|---|---|---|---|---|---|---|
| overlap | 112 | 78.6 | 21.4 | 0.0 | 0.0 | 0.0 | 0.0 |
| porosity | 1636 | 42.6 | 32.2 | 2.8 | 10.0 | 0.0 | 12.4 |
| slag | 453 | 61.6 | 35.3 | 0.4 | 1.3 | 0.0 | 1.3 |
| spatter | 130 | 42.3 | 51.5 | 2.3 | 0.8 | 0.0 | 3.1 |
| undercut | 77 | 98.7 | 1.3 | 0.0 | 0.0 | 0.0 | 0.0 |
| weld | 106 | 99.1 | 0.9 | 0.0 | 0.0 | 0.0 | 0.0 |

### 每类误检的来源（个数）

| 类别 | 检对 | 重复框 | 被大框合并 | 框不准 | 错类 | 背景误检 |
|---|---|---|---|---|---|---|
| overlap | 88 | 0 | 0 | 6 | 0 | 20 |
| porosity | 697 | 18 | 27 | 403 | 0 | 139 |
| slag | 279 | 1 | 3 | 65 | 0 | 115 |
| spatter | 55 | 10 | 2 | 47 | 0 | 28 |
| undercut | 76 | 0 | 0 | 0 | 0 | 0 |
| weld | 105 | 0 | 0 | 0 | 3 | 2 |

### 召回率按目标大小（1280 长边下的 √面积，单元格为召回 % 与 GT 数）

| 类别 | <8 | 8-16 | 16-32 | 32-96 | >=96 |
|---|---|---|---|---|---|
| overlap | — | — | 0 (2) | 79 (94) | 88 (16) |
| porosity | 22 (460) | 51 (933) | 47 (236) | 57 (7) | — |
| slag | — | 67 (6) | 58 (226) | 66 (220) | 0 (1) |
| spatter | — | — | — | 41 (51) | 43 (79) |
| undercut | — | — | — | — | 99 (77) |
| weld | — | — | — | — | 99 (106) |

## OCW18（1 个运行）

### 每类 GT 的去向（占该类 GT 的 %）

| 类别 | GT 数 | 检对 | 分数低于阈值 | 被大框合并 | 框不准 | 错类 | 完全没框 |
|---|---|---|---|---|---|---|---|
| overlap | 112 | 78.6 | 21.4 | 0.0 | 0.0 | 0.0 | 0.0 |
| porosity | 1636 | 41.7 | 33.3 | 2.6 | 9.4 | 0.0 | 13.1 |
| slag | 453 | 63.8 | 32.5 | 0.2 | 1.3 | 0.0 | 2.2 |
| spatter | 130 | 36.9 | 56.2 | 1.5 | 0.8 | 0.0 | 4.6 |
| undercut | 77 | 98.7 | 1.3 | 0.0 | 0.0 | 0.0 | 0.0 |
| weld | 106 | 100.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |

### 每类误检的来源（个数）

| 类别 | 检对 | 重复框 | 被大框合并 | 框不准 | 错类 | 背景误检 |
|---|---|---|---|---|---|---|
| overlap | 88 | 0 | 0 | 4 | 0 | 16 |
| porosity | 682 | 19 | 30 | 408 | 0 | 143 |
| slag | 289 | 3 | 4 | 60 | 0 | 119 |
| spatter | 48 | 3 | 3 | 44 | 0 | 45 |
| undercut | 76 | 1 | 0 | 0 | 0 | 0 |
| weld | 106 | 0 | 0 | 0 | 3 | 2 |

### 召回率按目标大小（1280 长边下的 √面积，单元格为召回 % 与 GT 数）

| 类别 | <8 | 8-16 | 16-32 | 32-96 | >=96 |
|---|---|---|---|---|---|
| overlap | — | — | 100 (2) | 77 (94) | 88 (16) |
| porosity | 22 (460) | 50 (933) | 45 (236) | 57 (7) | — |
| slag | — | 67 (6) | 60 (226) | 68 (220) | 0 (1) |
| spatter | — | — | — | 41 (51) | 34 (79) |
| undercut | — | — | — | — | 99 (77) |
| weld | — | — | — | — | 100 (106) |

## OCW18W（1 个运行）

### 每类 GT 的去向（占该类 GT 的 %）

| 类别 | GT 数 | 检对 | 分数低于阈值 | 被大框合并 | 框不准 | 错类 | 完全没框 |
|---|---|---|---|---|---|---|---|
| overlap | 112 | 80.4 | 19.6 | 0.0 | 0.0 | 0.0 | 0.0 |
| porosity | 1636 | 40.8 | 31.0 | 2.6 | 10.5 | 0.0 | 15.1 |
| slag | 453 | 62.7 | 32.9 | 0.2 | 2.4 | 0.0 | 1.8 |
| spatter | 130 | 31.5 | 60.8 | 1.5 | 1.5 | 0.0 | 4.6 |
| undercut | 77 | 100.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| weld | 106 | 99.1 | 0.9 | 0.0 | 0.0 | 0.0 | 0.0 |

### 每类误检的来源（个数）

| 类别 | 检对 | 重复框 | 被大框合并 | 框不准 | 错类 | 背景误检 |
|---|---|---|---|---|---|---|
| overlap | 90 | 0 | 0 | 4 | 0 | 18 |
| porosity | 668 | 13 | 25 | 410 | 0 | 128 |
| slag | 284 | 6 | 3 | 53 | 0 | 104 |
| spatter | 41 | 1 | 2 | 41 | 0 | 35 |
| undercut | 77 | 2 | 0 | 0 | 1 | 0 |
| weld | 105 | 1 | 0 | 0 | 4 | 3 |

### 召回率按目标大小（1280 长边下的 √面积，单元格为召回 % 与 GT 数）

| 类别 | <8 | 8-16 | 16-32 | 32-96 | >=96 |
|---|---|---|---|---|---|
| overlap | — | — | 0 (2) | 81 (94) | 88 (16) |
| porosity | 21 (460) | 49 (933) | 46 (236) | 43 (7) | — |
| slag | — | 67 (6) | 58 (226) | 68 (220) | 0 (1) |
| spatter | — | — | — | 31 (51) | 32 (79) |
| undercut | — | — | — | — | 100 (77) |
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
- R18A / porosity（R18A/s42）：漏检 924 个，拼图 48 个 [tiles/R18A/porosity_missed.png](tiles/R18A/porosity_missed.png)，检对参照 16 个 [tiles/R18A/porosity_detected.png](tiles/R18A/porosity_detected.png)
- R18A / spatter（R18A/s42）：漏检 89 个，拼图 48 个 [tiles/R18A/spatter_missed.png](tiles/R18A/spatter_missed.png)，检对参照 16 个 [tiles/R18A/spatter_detected.png](tiles/R18A/spatter_detected.png)
- R18A / slag（R18A/s42）：漏检 168 个，拼图 48 个 [tiles/R18A/slag_missed.png](tiles/R18A/slag_missed.png)，检对参照 16 个 [tiles/R18A/slag_detected.png](tiles/R18A/slag_detected.png)
- KDG18 / porosity（KDG18/s42）：漏检 929 个，拼图 48 个 [tiles/KDG18/porosity_missed.png](tiles/KDG18/porosity_missed.png)，检对参照 16 个 [tiles/KDG18/porosity_detected.png](tiles/KDG18/porosity_detected.png)
- KDG18 / spatter（KDG18/s42）：漏检 80 个，拼图 48 个 [tiles/KDG18/spatter_missed.png](tiles/KDG18/spatter_missed.png)，检对参照 16 个 [tiles/KDG18/spatter_detected.png](tiles/KDG18/spatter_detected.png)
- KDG18 / slag（KDG18/s42）：漏检 152 个，拼图 48 个 [tiles/KDG18/slag_missed.png](tiles/KDG18/slag_missed.png)，检对参照 16 个 [tiles/KDG18/slag_detected.png](tiles/KDG18/slag_detected.png)
- KDGF18 / porosity（KDGF18/s42）：漏检 939 个，拼图 48 个 [tiles/KDGF18/porosity_missed.png](tiles/KDGF18/porosity_missed.png)，检对参照 16 个 [tiles/KDGF18/porosity_detected.png](tiles/KDGF18/porosity_detected.png)
- KDGF18 / spatter（KDGF18/s42）：漏检 75 个，拼图 48 个 [tiles/KDGF18/spatter_missed.png](tiles/KDGF18/spatter_missed.png)，检对参照 16 个 [tiles/KDGF18/spatter_detected.png](tiles/KDGF18/spatter_detected.png)
- KDGF18 / slag（KDGF18/s42）：漏检 174 个，拼图 48 个 [tiles/KDGF18/slag_missed.png](tiles/KDGF18/slag_missed.png)，检对参照 16 个 [tiles/KDGF18/slag_detected.png](tiles/KDGF18/slag_detected.png)
- OCW18 / porosity（OCW18/s42）：漏检 954 个，拼图 48 个 [tiles/OCW18/porosity_missed.png](tiles/OCW18/porosity_missed.png)，检对参照 16 个 [tiles/OCW18/porosity_detected.png](tiles/OCW18/porosity_detected.png)
- OCW18 / spatter（OCW18/s42）：漏检 82 个，拼图 48 个 [tiles/OCW18/spatter_missed.png](tiles/OCW18/spatter_missed.png)，检对参照 16 个 [tiles/OCW18/spatter_detected.png](tiles/OCW18/spatter_detected.png)
- OCW18 / slag（OCW18/s42）：漏检 164 个，拼图 48 个 [tiles/OCW18/slag_missed.png](tiles/OCW18/slag_missed.png)，检对参照 16 个 [tiles/OCW18/slag_detected.png](tiles/OCW18/slag_detected.png)
- OCW18W / porosity（OCW18W/s42）：漏检 968 个，拼图 48 个 [tiles/OCW18W/porosity_missed.png](tiles/OCW18W/porosity_missed.png)，检对参照 16 个 [tiles/OCW18W/porosity_detected.png](tiles/OCW18W/porosity_detected.png)
- OCW18W / spatter（OCW18W/s42）：漏检 89 个，拼图 48 个 [tiles/OCW18W/spatter_missed.png](tiles/OCW18W/spatter_missed.png)，检对参照 16 个 [tiles/OCW18W/spatter_detected.png](tiles/OCW18W/spatter_detected.png)
- OCW18W / slag（OCW18W/s42）：漏检 169 个，拼图 48 个 [tiles/OCW18W/slag_missed.png](tiles/OCW18W/slag_missed.png)，检对参照 16 个 [tiles/OCW18W/slag_detected.png](tiles/OCW18W/slag_detected.png)

全部漏检框（每组第一个运行）列在 missed_boxes.csv，可按文件名回看原图核对标注。


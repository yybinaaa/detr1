# 误差分解：漏检、误检从哪里来

验证集 349 张，weld 为合格焊缝。每个运行取各自 F1 最优阈值，同类 IoU ≥ 0.5 贪心匹配；分类规则见 error_breakdown.py 开头。组内为均值 ± 样本标准差。

| 运行 | 阈值 | F1 |
|---|---|---|
| A6/s42 | 0.50 | 0.5705 |
| R18A/s42 | 0.50 | 0.5404 |
| KDG18/s42 | 0.50 | 0.5538 |
| KDGF18/s42 | 0.50 | 0.5528 |
| TQI18/s42 | 0.50 | 0.5446 |
| TQS18/s42 | 0.55 | 0.5545 |
| TQIF18/s42 | 0.55 | 0.5478 |
| FLI18/s42 | 0.55 | 0.5476 |
| FLS18/s42 | 0.55 | 0.5502 |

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

## TQI18（1 个运行）

### 每类 GT 的去向（占该类 GT 的 %）

| 类别 | GT 数 | 检对 | 分数低于阈值 | 被大框合并 | 框不准 | 错类 | 完全没框 |
|---|---|---|---|---|---|---|---|
| overlap | 112 | 85.7 | 14.3 | 0.0 | 0.0 | 0.0 | 0.0 |
| porosity | 1636 | 46.5 | 27.1 | 3.1 | 11.6 | 0.0 | 11.9 |
| slag | 453 | 65.8 | 28.9 | 0.0 | 2.9 | 0.0 | 2.4 |
| spatter | 130 | 37.7 | 56.9 | 1.5 | 0.8 | 0.0 | 3.1 |
| undercut | 77 | 97.4 | 2.6 | 0.0 | 0.0 | 0.0 | 0.0 |
| weld | 106 | 98.1 | 1.9 | 0.0 | 0.0 | 0.0 | 0.0 |

### 每类误检的来源（个数）

| 类别 | 检对 | 重复框 | 被大框合并 | 框不准 | 错类 | 背景误检 |
|---|---|---|---|---|---|---|
| overlap | 96 | 0 | 0 | 2 | 0 | 22 |
| porosity | 760 | 20 | 31 | 523 | 0 | 234 |
| slag | 298 | 6 | 3 | 74 | 0 | 166 |
| spatter | 49 | 3 | 0 | 43 | 0 | 42 |
| undercut | 75 | 0 | 0 | 0 | 1 | 0 |
| weld | 104 | 1 | 0 | 0 | 4 | 4 |

### 召回率按目标大小（1280 长边下的 √面积，单元格为召回 % 与 GT 数）

| 类别 | <8 | 8-16 | 16-32 | 32-96 | >=96 |
|---|---|---|---|---|---|
| overlap | — | — | 0 (2) | 87 (94) | 88 (16) |
| porosity | 27 (460) | 56 (933) | 48 (236) | 57 (7) | — |
| slag | — | 67 (6) | 61 (226) | 71 (220) | 0 (1) |
| spatter | — | — | — | 41 (51) | 35 (79) |
| undercut | — | — | — | — | 97 (77) |
| weld | — | — | — | — | 98 (106) |

## TQS18（1 个运行）

### 每类 GT 的去向（占该类 GT 的 %）

| 类别 | GT 数 | 检对 | 分数低于阈值 | 被大框合并 | 框不准 | 错类 | 完全没框 |
|---|---|---|---|---|---|---|---|
| overlap | 112 | 83.9 | 16.1 | 0.0 | 0.0 | 0.0 | 0.0 |
| porosity | 1636 | 39.6 | 35.6 | 2.6 | 8.8 | 0.0 | 13.4 |
| slag | 453 | 61.4 | 33.6 | 0.2 | 2.0 | 0.0 | 2.9 |
| spatter | 130 | 36.2 | 56.2 | 0.8 | 2.3 | 0.0 | 4.6 |
| undercut | 77 | 98.7 | 1.3 | 0.0 | 0.0 | 0.0 | 0.0 |
| weld | 106 | 100.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |

### 每类误检的来源（个数）

| 类别 | 检对 | 重复框 | 被大框合并 | 框不准 | 错类 | 背景误检 |
|---|---|---|---|---|---|---|
| overlap | 94 | 0 | 0 | 4 | 0 | 20 |
| porosity | 648 | 8 | 20 | 355 | 0 | 100 |
| slag | 278 | 0 | 2 | 57 | 0 | 98 |
| spatter | 47 | 3 | 2 | 44 | 0 | 24 |
| undercut | 76 | 0 | 0 | 0 | 0 | 0 |
| weld | 106 | 0 | 0 | 0 | 3 | 2 |

### 召回率按目标大小（1280 长边下的 √面积，单元格为召回 % 与 GT 数）

| 类别 | <8 | 8-16 | 16-32 | 32-96 | >=96 |
|---|---|---|---|---|---|
| overlap | — | — | 0 (2) | 85 (94) | 88 (16) |
| porosity | 21 (460) | 48 (933) | 43 (236) | 57 (7) | — |
| slag | — | 67 (6) | 59 (226) | 64 (220) | 0 (1) |
| spatter | — | — | — | 39 (51) | 34 (79) |
| undercut | — | — | — | — | 99 (77) |
| weld | — | — | — | — | 100 (106) |

## TQIF18（1 个运行）

### 每类 GT 的去向（占该类 GT 的 %）

| 类别 | GT 数 | 检对 | 分数低于阈值 | 被大框合并 | 框不准 | 错类 | 完全没框 |
|---|---|---|---|---|---|---|---|
| overlap | 112 | 82.1 | 16.1 | 0.0 | 0.0 | 0.0 | 1.8 |
| porosity | 1636 | 40.2 | 33.7 | 2.9 | 9.8 | 0.0 | 13.4 |
| slag | 453 | 62.0 | 33.6 | 0.2 | 2.4 | 0.0 | 1.8 |
| spatter | 130 | 36.2 | 59.2 | 1.5 | 0.0 | 0.0 | 3.1 |
| undercut | 77 | 96.1 | 3.9 | 0.0 | 0.0 | 0.0 | 0.0 |
| weld | 106 | 99.1 | 0.9 | 0.0 | 0.0 | 0.0 | 0.0 |

### 每类误检的来源（个数）

| 类别 | 检对 | 重复框 | 被大框合并 | 框不准 | 错类 | 背景误检 |
|---|---|---|---|---|---|---|
| overlap | 92 | 0 | 0 | 4 | 0 | 16 |
| porosity | 658 | 9 | 28 | 383 | 0 | 123 |
| slag | 281 | 5 | 3 | 58 | 0 | 100 |
| spatter | 47 | 1 | 1 | 45 | 0 | 32 |
| undercut | 74 | 1 | 0 | 0 | 0 | 0 |
| weld | 105 | 3 | 0 | 0 | 5 | 1 |

### 召回率按目标大小（1280 长边下的 √面积，单元格为召回 % 与 GT 数）

| 类别 | <8 | 8-16 | 16-32 | 32-96 | >=96 |
|---|---|---|---|---|---|
| overlap | — | — | 100 (2) | 81 (94) | 88 (16) |
| porosity | 22 (460) | 47 (933) | 48 (236) | 43 (7) | — |
| slag | — | 67 (6) | 57 (226) | 67 (220) | 0 (1) |
| spatter | — | — | — | 37 (51) | 35 (79) |
| undercut | — | — | — | — | 96 (77) |
| weld | — | — | — | — | 99 (106) |

## FLI18（1 个运行）

### 每类 GT 的去向（占该类 GT 的 %）

| 类别 | GT 数 | 检对 | 分数低于阈值 | 被大框合并 | 框不准 | 错类 | 完全没框 |
|---|---|---|---|---|---|---|---|
| overlap | 112 | 80.4 | 19.6 | 0.0 | 0.0 | 0.0 | 0.0 |
| porosity | 1636 | 42.2 | 32.3 | 3.0 | 9.6 | 0.0 | 12.8 |
| slag | 453 | 62.0 | 32.7 | 0.2 | 2.6 | 0.0 | 2.4 |
| spatter | 130 | 37.7 | 54.6 | 0.8 | 3.1 | 0.0 | 3.8 |
| undercut | 77 | 96.1 | 3.9 | 0.0 | 0.0 | 0.0 | 0.0 |
| weld | 106 | 100.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |

### 每类误检的来源（个数）

| 类别 | 检对 | 重复框 | 被大框合并 | 框不准 | 错类 | 背景误检 |
|---|---|---|---|---|---|---|
| overlap | 90 | 0 | 0 | 8 | 0 | 18 |
| porosity | 691 | 5 | 26 | 424 | 0 | 153 |
| slag | 281 | 1 | 3 | 58 | 0 | 111 |
| spatter | 49 | 5 | 4 | 47 | 0 | 40 |
| undercut | 74 | 0 | 0 | 0 | 0 | 0 |
| weld | 106 | 0 | 0 | 0 | 4 | 3 |

### 召回率按目标大小（1280 长边下的 √面积，单元格为召回 % 与 GT 数）

| 类别 | <8 | 8-16 | 16-32 | 32-96 | >=96 |
|---|---|---|---|---|---|
| overlap | — | — | 0 (2) | 81 (94) | 88 (16) |
| porosity | 26 (460) | 50 (933) | 44 (236) | 57 (7) | — |
| slag | — | 67 (6) | 56 (226) | 68 (220) | 0 (1) |
| spatter | — | — | — | 35 (51) | 39 (79) |
| undercut | — | — | — | — | 96 (77) |
| weld | — | — | — | — | 100 (106) |

## FLS18（1 个运行）

### 每类 GT 的去向（占该类 GT 的 %）

| 类别 | GT 数 | 检对 | 分数低于阈值 | 被大框合并 | 框不准 | 错类 | 完全没框 |
|---|---|---|---|---|---|---|---|
| overlap | 112 | 80.4 | 19.6 | 0.0 | 0.0 | 0.0 | 0.0 |
| porosity | 1636 | 40.1 | 34.9 | 2.8 | 8.7 | 0.0 | 13.5 |
| slag | 453 | 60.0 | 33.3 | 0.2 | 3.8 | 0.0 | 2.6 |
| spatter | 130 | 33.1 | 58.5 | 0.8 | 0.8 | 0.0 | 6.9 |
| undercut | 77 | 98.7 | 1.3 | 0.0 | 0.0 | 0.0 | 0.0 |
| weld | 106 | 100.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |

### 每类误检的来源（个数）

| 类别 | 检对 | 重复框 | 被大框合并 | 框不准 | 错类 | 背景误检 |
|---|---|---|---|---|---|---|
| overlap | 90 | 2 | 0 | 4 | 0 | 10 |
| porosity | 656 | 4 | 18 | 363 | 0 | 116 |
| slag | 272 | 3 | 2 | 64 | 0 | 102 |
| spatter | 43 | 1 | 1 | 38 | 0 | 27 |
| undercut | 76 | 0 | 0 | 0 | 0 | 0 |
| weld | 106 | 0 | 0 | 0 | 3 | 3 |

### 召回率按目标大小（1280 长边下的 √面积，单元格为召回 % 与 GT 数）

| 类别 | <8 | 8-16 | 16-32 | 32-96 | >=96 |
|---|---|---|---|---|---|
| overlap | — | — | 0 (2) | 81 (94) | 88 (16) |
| porosity | 23 (460) | 47 (933) | 44 (236) | 57 (7) | — |
| slag | — | 83 (6) | 56 (226) | 64 (220) | 0 (1) |
| spatter | — | — | — | 33 (51) | 33 (79) |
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
- R18A / porosity（R18A/s42）：漏检 924 个，拼图 48 个 [tiles/R18A/porosity_missed.png](tiles/R18A/porosity_missed.png)，检对参照 16 个 [tiles/R18A/porosity_detected.png](tiles/R18A/porosity_detected.png)
- R18A / spatter（R18A/s42）：漏检 89 个，拼图 48 个 [tiles/R18A/spatter_missed.png](tiles/R18A/spatter_missed.png)，检对参照 16 个 [tiles/R18A/spatter_detected.png](tiles/R18A/spatter_detected.png)
- R18A / slag（R18A/s42）：漏检 168 个，拼图 48 个 [tiles/R18A/slag_missed.png](tiles/R18A/slag_missed.png)，检对参照 16 个 [tiles/R18A/slag_detected.png](tiles/R18A/slag_detected.png)
- KDG18 / porosity（KDG18/s42）：漏检 929 个，拼图 48 个 [tiles/KDG18/porosity_missed.png](tiles/KDG18/porosity_missed.png)，检对参照 16 个 [tiles/KDG18/porosity_detected.png](tiles/KDG18/porosity_detected.png)
- KDG18 / spatter（KDG18/s42）：漏检 80 个，拼图 48 个 [tiles/KDG18/spatter_missed.png](tiles/KDG18/spatter_missed.png)，检对参照 16 个 [tiles/KDG18/spatter_detected.png](tiles/KDG18/spatter_detected.png)
- KDG18 / slag（KDG18/s42）：漏检 152 个，拼图 48 个 [tiles/KDG18/slag_missed.png](tiles/KDG18/slag_missed.png)，检对参照 16 个 [tiles/KDG18/slag_detected.png](tiles/KDG18/slag_detected.png)
- KDGF18 / porosity（KDGF18/s42）：漏检 939 个，拼图 48 个 [tiles/KDGF18/porosity_missed.png](tiles/KDGF18/porosity_missed.png)，检对参照 16 个 [tiles/KDGF18/porosity_detected.png](tiles/KDGF18/porosity_detected.png)
- KDGF18 / spatter（KDGF18/s42）：漏检 75 个，拼图 48 个 [tiles/KDGF18/spatter_missed.png](tiles/KDGF18/spatter_missed.png)，检对参照 16 个 [tiles/KDGF18/spatter_detected.png](tiles/KDGF18/spatter_detected.png)
- KDGF18 / slag（KDGF18/s42）：漏检 174 个，拼图 48 个 [tiles/KDGF18/slag_missed.png](tiles/KDGF18/slag_missed.png)，检对参照 16 个 [tiles/KDGF18/slag_detected.png](tiles/KDGF18/slag_detected.png)
- TQI18 / porosity（TQI18/s42）：漏检 876 个，拼图 48 个 [tiles/TQI18/porosity_missed.png](tiles/TQI18/porosity_missed.png)，检对参照 16 个 [tiles/TQI18/porosity_detected.png](tiles/TQI18/porosity_detected.png)
- TQI18 / spatter（TQI18/s42）：漏检 81 个，拼图 48 个 [tiles/TQI18/spatter_missed.png](tiles/TQI18/spatter_missed.png)，检对参照 16 个 [tiles/TQI18/spatter_detected.png](tiles/TQI18/spatter_detected.png)
- TQI18 / slag（TQI18/s42）：漏检 155 个，拼图 48 个 [tiles/TQI18/slag_missed.png](tiles/TQI18/slag_missed.png)，检对参照 16 个 [tiles/TQI18/slag_detected.png](tiles/TQI18/slag_detected.png)
- TQS18 / porosity（TQS18/s42）：漏检 988 个，拼图 48 个 [tiles/TQS18/porosity_missed.png](tiles/TQS18/porosity_missed.png)，检对参照 16 个 [tiles/TQS18/porosity_detected.png](tiles/TQS18/porosity_detected.png)
- TQS18 / spatter（TQS18/s42）：漏检 83 个，拼图 48 个 [tiles/TQS18/spatter_missed.png](tiles/TQS18/spatter_missed.png)，检对参照 16 个 [tiles/TQS18/spatter_detected.png](tiles/TQS18/spatter_detected.png)
- TQS18 / slag（TQS18/s42）：漏检 175 个，拼图 48 个 [tiles/TQS18/slag_missed.png](tiles/TQS18/slag_missed.png)，检对参照 16 个 [tiles/TQS18/slag_detected.png](tiles/TQS18/slag_detected.png)
- TQIF18 / porosity（TQIF18/s42）：漏检 978 个，拼图 48 个 [tiles/TQIF18/porosity_missed.png](tiles/TQIF18/porosity_missed.png)，检对参照 16 个 [tiles/TQIF18/porosity_detected.png](tiles/TQIF18/porosity_detected.png)
- TQIF18 / spatter（TQIF18/s42）：漏检 83 个，拼图 48 个 [tiles/TQIF18/spatter_missed.png](tiles/TQIF18/spatter_missed.png)，检对参照 16 个 [tiles/TQIF18/spatter_detected.png](tiles/TQIF18/spatter_detected.png)
- TQIF18 / slag（TQIF18/s42）：漏检 172 个，拼图 48 个 [tiles/TQIF18/slag_missed.png](tiles/TQIF18/slag_missed.png)，检对参照 16 个 [tiles/TQIF18/slag_detected.png](tiles/TQIF18/slag_detected.png)
- FLI18 / porosity（FLI18/s42）：漏检 945 个，拼图 48 个 [tiles/FLI18/porosity_missed.png](tiles/FLI18/porosity_missed.png)，检对参照 16 个 [tiles/FLI18/porosity_detected.png](tiles/FLI18/porosity_detected.png)
- FLI18 / spatter（FLI18/s42）：漏检 81 个，拼图 48 个 [tiles/FLI18/spatter_missed.png](tiles/FLI18/spatter_missed.png)，检对参照 16 个 [tiles/FLI18/spatter_detected.png](tiles/FLI18/spatter_detected.png)
- FLI18 / slag（FLI18/s42）：漏检 172 个，拼图 48 个 [tiles/FLI18/slag_missed.png](tiles/FLI18/slag_missed.png)，检对参照 16 个 [tiles/FLI18/slag_detected.png](tiles/FLI18/slag_detected.png)
- FLS18 / porosity（FLS18/s42）：漏检 980 个，拼图 48 个 [tiles/FLS18/porosity_missed.png](tiles/FLS18/porosity_missed.png)，检对参照 16 个 [tiles/FLS18/porosity_detected.png](tiles/FLS18/porosity_detected.png)
- FLS18 / spatter（FLS18/s42）：漏检 87 个，拼图 48 个 [tiles/FLS18/spatter_missed.png](tiles/FLS18/spatter_missed.png)，检对参照 16 个 [tiles/FLS18/spatter_detected.png](tiles/FLS18/spatter_detected.png)
- FLS18 / slag（FLS18/s42）：漏检 181 个，拼图 48 个 [tiles/FLS18/slag_missed.png](tiles/FLS18/slag_missed.png)，检对参照 16 个 [tiles/FLS18/slag_detected.png](tiles/FLS18/slag_detected.png)

全部漏检框（每组第一个运行）列在 missed_boxes.csv，可按文件名回看原图核对标注。


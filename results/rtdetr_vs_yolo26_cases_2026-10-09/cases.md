# R50 vs YOLO26-n case comparison

IoU >= 0.5, same class; thresholds are each model's F1-optimal score threshold.
Green = TP, red = FP, yellow = missed GT; panels are GT | R50 | YOLO26-n.

| model | threshold | F1 | TP | FP | FN |
|---|---|---|---|---|---|
| R50 | 0.55 | 0.5732 | 1341 | 824 | 1173 |
| YOLO26-n | 0.20 | 0.5595 | 1396 | 1080 | 1118 |

Per-image F1: R50_better 96, YOLO26-n_better 80, tie 173

## R50_better

| # | image | GT | R50 TP/FP/FN | YOLO26-n TP/FP/FN | locIoU A/B | file |
|---|---|---|---|---|---|---|
| 1 | undercut_IMG_7277.jpg | 1 | 1/0/0 | 0/1/1 | 0.989/None | [R50_better/01_undercut_IMG_7277.png](R50_better/01_undercut_IMG_7277.png) |
| 2 | spatter_IMG_7124.jpg | 2 | 1/0/1 | 0/1/2 | None/None | [R50_better/02_spatter_IMG_7124.png](R50_better/02_spatter_IMG_7124.png) |
| 3 | slag_IMG_20251104_155718.jpg | 2 | 1/1/1 | 0/0/2 | None/None | [R50_better/03_slag_IMG_20251104_155718.png](R50_better/03_slag_IMG_20251104_155718.png) |
| 4 | undercut_IMG_20251104_153006.jpg | 1 | 1/0/0 | 1/2/0 | 0.802/0.811 | [R50_better/04_undercut_IMG_20251104_153006.png](R50_better/04_undercut_IMG_20251104_153006.png) |
| 5 | spatter_IMG_7123.jpg | 2 | 1/2/1 | 0/0/2 | None/None | [R50_better/05_spatter_IMG_7123.png](R50_better/05_spatter_IMG_7123.png) |

## YOLO26-n_better

| # | image | GT | R50 TP/FP/FN | YOLO26-n TP/FP/FN | locIoU A/B | file |
|---|---|---|---|---|---|---|
| 1 | undercut_IMG_7293.jpg | 1 | 0/1/1 | 1/0/0 | None/0.919 | [YOLO26-n_better/01_undercut_IMG_7293.png](YOLO26-n_better/01_undercut_IMG_7293.png) |
| 2 | spatter_IMG_6320.jpg | 2 | 1/1/1 | 2/0/0 | 0.974/0.908 | [YOLO26-n_better/02_spatter_IMG_6320.png](YOLO26-n_better/02_spatter_IMG_6320.png) |
| 3 | spatter_IMG_6317.jpg | 3 | 1/5/2 | 2/1/1 | 0.97/0.958 | [YOLO26-n_better/03_spatter_IMG_6317.png](YOLO26-n_better/03_spatter_IMG_6317.png) |
| 4 | slag_IMG_20251104_163931.jpg | 7 | 4/7/3 | 6/1/1 | None/None | [YOLO26-n_better/04_slag_IMG_20251104_163931.png](YOLO26-n_better/04_slag_IMG_20251104_163931.png) |
| 5 | slag_IMG_20251104_163537.jpg | 4 | 2/2/2 | 3/0/1 | None/None | [YOLO26-n_better/05_slag_IMG_20251104_163537.png](YOLO26-n_better/05_slag_IMG_20251104_163537.png) |

## both_bad

| # | image | GT | R50 TP/FP/FN | YOLO26-n TP/FP/FN | locIoU A/B | file |
|---|---|---|---|---|---|---|
| 1 | porosity_IMG_20251104_151907.jpg | 2 | 0/2/2 | 0/2/2 | None/None | [both_bad/01_porosity_IMG_20251104_151907.png](both_bad/01_porosity_IMG_20251104_151907.png) |
| 2 | slag_IMG_20251104_155552.jpg | 3 | 0/1/3 | 0/0/3 | None/None | [both_bad/02_slag_IMG_20251104_155552.png](both_bad/02_slag_IMG_20251104_155552.png) |
| 3 | slag_IMG_20251104_155756.jpg | 1 | 0/9/1 | 0/2/1 | None/None | [both_bad/03_slag_IMG_20251104_155756.png](both_bad/03_slag_IMG_20251104_155756.png) |
| 4 | undercut_IMG_6450.jpg | 1 | 0/2/1 | 0/1/1 | None/None | [both_bad/04_undercut_IMG_6450.png](both_bad/04_undercut_IMG_6450.png) |
| 5 | porosity_IMG_20251104_151756.jpg | 11 | 1/7/10 | 1/21/10 | None/None | [both_bad/05_porosity_IMG_20251104_151756.png](both_bad/05_porosity_IMG_20251104_151756.png) |

## localization

| # | image | GT | R50 TP/FP/FN | YOLO26-n TP/FP/FN | locIoU A/B | file |
|---|---|---|---|---|---|---|
| 1 | weld_IMG_7020.jpg | 1 | 1/0/0 | 1/0/0 | 0.977/0.79 | [localization/01_weld_IMG_7020.png](localization/01_weld_IMG_7020.png) |
| 2 | weld_IMG_20251104_145643.jpg | 1 | 1/0/0 | 1/0/0 | 0.967/0.793 | [localization/02_weld_IMG_20251104_145643.png](localization/02_weld_IMG_20251104_145643.png) |
| 3 | weld_IMG_20251104_163209.jpg | 1 | 1/0/0 | 1/1/0 | 0.972/0.801 | [localization/03_weld_IMG_20251104_163209.png](localization/03_weld_IMG_20251104_163209.png) |
| 4 | undercut_IMG_20251104_152819.jpg | 1 | 1/0/0 | 1/0/0 | 0.942/0.771 | [localization/04_undercut_IMG_20251104_152819.png](localization/04_undercut_IMG_20251104_152819.png) |
| 5 | weld_IMG_20251104_163344.jpg | 1 | 1/0/0 | 1/0/0 | 0.936/0.779 | [localization/05_weld_IMG_20251104_163344.png](localization/05_weld_IMG_20251104_163344.png) |

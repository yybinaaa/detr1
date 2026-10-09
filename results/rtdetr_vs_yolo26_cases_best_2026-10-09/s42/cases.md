# R50 vs YOLO26-n case comparison

IoU >= 0.5, same class; thresholds are each model's F1-optimal score threshold.
Green = TP, red = FP, yellow = missed GT; panels are GT | R50 | YOLO26-n.

| model | threshold | F1 | TP | FP | FN |
|---|---|---|---|---|---|
| R50 | 0.50 | 0.5705 | 1406 | 1009 | 1108 |
| YOLO26-n | 0.20 | 0.5493 | 1419 | 1234 | 1095 |

Per-image F1: R50_better 93, YOLO26-n_better 88, tie 168

## R50_better

| # | image | GT | R50 TP/FP/FN | YOLO26-n TP/FP/FN | locIoU A/B | file |
|---|---|---|---|---|---|---|
| 1 | undercut_IMG_7277.jpg | 1 | 1/0/0 | 0/1/1 | 0.988/None | [R50_better/01_undercut_IMG_7277.png](R50_better/01_undercut_IMG_7277.png) |
| 2 | weld_IMG_7015.jpg | 1 | 1/0/0 | 0/0/1 | 0.957/None | [R50_better/02_weld_IMG_7015.png](R50_better/02_weld_IMG_7015.png) |
| 3 | spatter_IMG_7123.jpg | 2 | 1/0/1 | 0/1/2 | None/None | [R50_better/03_spatter_IMG_7123.png](R50_better/03_spatter_IMG_7123.png) |
| 4 | spatter_IMG_7124.jpg | 2 | 1/0/1 | 0/2/2 | None/None | [R50_better/04_spatter_IMG_7124.png](R50_better/04_spatter_IMG_7124.png) |
| 5 | spatter_IMG_7145.jpg | 5 | 4/1/1 | 2/3/3 | 0.933/0.83 | [R50_better/05_spatter_IMG_7145.png](R50_better/05_spatter_IMG_7145.png) |

## YOLO26-n_better

| # | image | GT | R50 TP/FP/FN | YOLO26-n TP/FP/FN | locIoU A/B | file |
|---|---|---|---|---|---|---|
| 1 | IMG_20251104_164518.jpg | 2 | 0/1/2 | 2/0/0 | None/None | [YOLO26-n_better/01_IMG_20251104_164518.png](YOLO26-n_better/01_IMG_20251104_164518.png) |
| 2 | overlap_IMG_20251104_164518.jpg | 2 | 0/1/2 | 2/0/0 | None/None | [YOLO26-n_better/02_overlap_IMG_20251104_164518.png](YOLO26-n_better/02_overlap_IMG_20251104_164518.png) |
| 3 | undercut_IMG_7293.jpg | 1 | 0/1/1 | 1/0/0 | None/0.924 | [YOLO26-n_better/03_undercut_IMG_7293.png](YOLO26-n_better/03_undercut_IMG_7293.png) |
| 4 | spatter_IMG_6320.jpg | 2 | 1/4/1 | 2/0/0 | 0.947/0.907 | [YOLO26-n_better/04_spatter_IMG_6320.png](YOLO26-n_better/04_spatter_IMG_6320.png) |
| 5 | spatter_IMG_6317.jpg | 3 | 1/6/2 | 2/1/1 | 0.964/0.956 | [YOLO26-n_better/05_spatter_IMG_6317.png](YOLO26-n_better/05_spatter_IMG_6317.png) |

## both_bad

| # | image | GT | R50 TP/FP/FN | YOLO26-n TP/FP/FN | locIoU A/B | file |
|---|---|---|---|---|---|---|
| 1 | porosity_IMG_20251104_151907.jpg | 2 | 0/2/2 | 0/3/2 | None/None | [both_bad/01_porosity_IMG_20251104_151907.png](both_bad/01_porosity_IMG_20251104_151907.png) |
| 2 | slag_IMG_20251104_155552.jpg | 3 | 0/3/3 | 0/0/3 | None/None | [both_bad/02_slag_IMG_20251104_155552.png](both_bad/02_slag_IMG_20251104_155552.png) |
| 3 | slag_IMG_20251104_155756.jpg | 1 | 0/10/1 | 0/2/1 | None/None | [both_bad/03_slag_IMG_20251104_155756.png](both_bad/03_slag_IMG_20251104_155756.png) |
| 4 | spatter_IMG_6408.jpg | 11 | 0/2/11 | 0/0/11 | None/None | [both_bad/04_spatter_IMG_6408.png](both_bad/04_spatter_IMG_6408.png) |
| 5 | spatter_IMG_7125.jpg | 4 | 0/5/4 | 0/2/4 | None/None | [both_bad/05_spatter_IMG_7125.png](both_bad/05_spatter_IMG_7125.png) |

## localization

| # | image | GT | R50 TP/FP/FN | YOLO26-n TP/FP/FN | locIoU A/B | file |
|---|---|---|---|---|---|---|
| 1 | weld_IMG_20251104_145643.jpg | 1 | 1/0/0 | 1/0/0 | 0.964/0.759 | [localization/01_weld_IMG_20251104_145643.png](localization/01_weld_IMG_20251104_145643.png) |
| 2 | undercut_IMG_6489.jpg | 1 | 1/0/0 | 1/0/0 | 0.978/0.787 | [localization/02_undercut_IMG_6489.png](localization/02_undercut_IMG_6489.png) |
| 3 | weld_IMG_20251104_145440.jpg | 1 | 1/0/0 | 1/0/0 | 0.966/0.788 | [localization/03_weld_IMG_20251104_145440.png](localization/03_weld_IMG_20251104_145440.png) |
| 4 | weld_IMG_20251104_163209.jpg | 1 | 1/0/0 | 1/0/0 | 0.958/0.783 | [localization/04_weld_IMG_20251104_163209.png](localization/04_weld_IMG_20251104_163209.png) |
| 5 | weld_IMG_7020.jpg | 1 | 1/0/0 | 1/0/0 | 0.919/0.759 | [localization/05_weld_IMG_7020.png](localization/05_weld_IMG_7020.png) |

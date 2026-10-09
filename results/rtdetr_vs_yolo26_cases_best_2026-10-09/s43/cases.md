# R50 vs YOLO26-n case comparison

IoU >= 0.5, same class; thresholds are each model's F1-optimal score threshold.
Green = TP, red = FP, yellow = missed GT; panels are GT | R50 | YOLO26-n.

| model | threshold | F1 | TP | FP | FN |
|---|---|---|---|---|---|
| R50 | 0.55 | 0.5585 | 1258 | 733 | 1256 |
| YOLO26-n | 0.25 | 0.5471 | 1289 | 909 | 1225 |

Per-image F1: R50_better 96, YOLO26-n_better 99, tie 154

## R50_better

| # | image | GT | R50 TP/FP/FN | YOLO26-n TP/FP/FN | locIoU A/B | file |
|---|---|---|---|---|---|---|
| 1 | undercut_IMG_20251104_153023.jpg | 1 | 1/0/0 | 0/2/1 | 0.779/None | [R50_better/01_undercut_IMG_20251104_153023.png](R50_better/01_undercut_IMG_20251104_153023.png) |
| 2 | undercut_IMG_6450.jpg | 1 | 1/0/0 | 0/3/1 | 0.946/None | [R50_better/02_undercut_IMG_6450.png](R50_better/02_undercut_IMG_6450.png) |
| 3 | undercut_IMG_6503.jpg | 1 | 1/0/0 | 0/0/1 | 0.895/None | [R50_better/03_undercut_IMG_6503.png](R50_better/03_undercut_IMG_6503.png) |
| 4 | undercut_IMG_7276.jpg | 1 | 1/0/0 | 0/1/1 | 0.944/None | [R50_better/04_undercut_IMG_7276.png](R50_better/04_undercut_IMG_7276.png) |
| 5 | undercut_IMG_7277.jpg | 1 | 1/0/0 | 0/1/1 | 0.981/None | [R50_better/05_undercut_IMG_7277.png](R50_better/05_undercut_IMG_7277.png) |

## YOLO26-n_better

| # | image | GT | R50 TP/FP/FN | YOLO26-n TP/FP/FN | locIoU A/B | file |
|---|---|---|---|---|---|---|
| 1 | undercut_IMG_7293.jpg | 1 | 0/1/1 | 1/0/0 | None/0.903 | [YOLO26-n_better/01_undercut_IMG_7293.png](YOLO26-n_better/01_undercut_IMG_7293.png) |
| 2 | spatter_IMG_6360.jpg | 8 | 1/3/7 | 4/2/4 | 0.938/0.956 | [YOLO26-n_better/02_spatter_IMG_6360.png](YOLO26-n_better/02_spatter_IMG_6360.png) |
| 3 | spatter_IMG_6320.jpg | 2 | 1/2/1 | 2/1/0 | 0.973/0.951 | [YOLO26-n_better/03_spatter_IMG_6320.png](YOLO26-n_better/03_spatter_IMG_6320.png) |
| 4 | slag_IMG_20251104_163931.jpg | 7 | 4/6/3 | 6/1/1 | None/None | [YOLO26-n_better/04_slag_IMG_20251104_163931.png](YOLO26-n_better/04_slag_IMG_20251104_163931.png) |
| 5 | slag_IMG_6933.jpg | 4 | 2/5/2 | 3/1/1 | None/None | [YOLO26-n_better/05_slag_IMG_6933.png](YOLO26-n_better/05_slag_IMG_6933.png) |

## both_bad

| # | image | GT | R50 TP/FP/FN | YOLO26-n TP/FP/FN | locIoU A/B | file |
|---|---|---|---|---|---|---|
| 1 | porosity_IMG_20251104_151907.jpg | 2 | 0/2/2 | 0/2/2 | None/None | [both_bad/01_porosity_IMG_20251104_151907.png](both_bad/01_porosity_IMG_20251104_151907.png) |
| 2 | slag_IMG_20251104_155756.jpg | 1 | 0/3/1 | 0/1/1 | None/None | [both_bad/02_slag_IMG_20251104_155756.png](both_bad/02_slag_IMG_20251104_155756.png) |
| 3 | spatter_IMG_7123.jpg | 2 | 0/1/2 | 0/0/2 | None/None | [both_bad/03_spatter_IMG_7123.png](both_bad/03_spatter_IMG_7123.png) |
| 4 | spatter_IMG_7125.jpg | 4 | 0/2/4 | 0/2/4 | None/None | [both_bad/04_spatter_IMG_7125.png](both_bad/04_spatter_IMG_7125.png) |
| 5 | porosity_IMG_20251104_151235.jpg | 30 | 0/0/30 | 2/0/28 | None/None | [both_bad/05_porosity_IMG_20251104_151235.png](both_bad/05_porosity_IMG_20251104_151235.png) |

## localization

| # | image | GT | R50 TP/FP/FN | YOLO26-n TP/FP/FN | locIoU A/B | file |
|---|---|---|---|---|---|---|
| 1 | undercut_IMG_6461.jpg | 1 | 1/0/0 | 1/0/0 | 0.96/0.765 | [localization/01_undercut_IMG_6461.png](localization/01_undercut_IMG_6461.png) |
| 2 | weld_IMG_7022.jpg | 1 | 1/0/0 | 1/0/0 | 0.929/0.736 | [localization/02_weld_IMG_7022.png](localization/02_weld_IMG_7022.png) |
| 3 | weld_IMG_20251104_145643.jpg | 1 | 1/0/0 | 1/0/0 | 0.963/0.779 | [localization/03_weld_IMG_20251104_145643.png](localization/03_weld_IMG_20251104_145643.png) |
| 4 | weld_IMG_7026.jpg | 1 | 1/0/0 | 1/0/0 | 0.943/0.765 | [localization/04_weld_IMG_7026.png](localization/04_weld_IMG_7026.png) |
| 5 | weld_IMG_7020.jpg | 1 | 1/0/0 | 1/0/0 | 0.938/0.764 | [localization/05_weld_IMG_7020.png](localization/05_weld_IMG_7020.png) |

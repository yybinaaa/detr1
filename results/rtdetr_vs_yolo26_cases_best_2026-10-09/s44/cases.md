# R50 vs YOLO26-n case comparison

IoU >= 0.5, same class; thresholds are each model's F1-optimal score threshold.
Green = TP, red = FP, yellow = missed GT; panels are GT | R50 | YOLO26-n.

| model | threshold | F1 | TP | FP | FN |
|---|---|---|---|---|---|
| R50 | 0.55 | 0.5626 | 1317 | 851 | 1197 |
| YOLO26-n | 0.25 | 0.5407 | 1293 | 976 | 1221 |

Per-image F1: R50_better 109, YOLO26-n_better 78, tie 162

## R50_better

| # | image | GT | R50 TP/FP/FN | YOLO26-n TP/FP/FN | locIoU A/B | file |
|---|---|---|---|---|---|---|
| 1 | undercut_IMG_6450.jpg | 1 | 1/0/0 | 0/1/1 | 0.939/None | [R50_better/01_undercut_IMG_6450.png](R50_better/01_undercut_IMG_6450.png) |
| 2 | undercut_IMG_7276.jpg | 1 | 1/0/0 | 0/1/1 | 0.952/None | [R50_better/02_undercut_IMG_7276.png](R50_better/02_undercut_IMG_7276.png) |
| 3 | weld_IMG_20251104_145440.jpg | 1 | 1/0/0 | 0/0/1 | 0.972/None | [R50_better/03_weld_IMG_20251104_145440.png](R50_better/03_weld_IMG_20251104_145440.png) |
| 4 | weld_IMG_6294.jpg | 1 | 1/0/0 | 0/0/1 | 0.986/None | [R50_better/04_weld_IMG_6294.png](R50_better/04_weld_IMG_6294.png) |
| 5 | weld_IMG_6991.jpg | 1 | 1/0/0 | 0/1/1 | 0.878/None | [R50_better/05_weld_IMG_6991.png](R50_better/05_weld_IMG_6991.png) |

## YOLO26-n_better

| # | image | GT | R50 TP/FP/FN | YOLO26-n TP/FP/FN | locIoU A/B | file |
|---|---|---|---|---|---|---|
| 1 | undercut_IMG_7293.jpg | 1 | 0/1/1 | 1/0/0 | None/0.729 | [YOLO26-n_better/01_undercut_IMG_7293.png](YOLO26-n_better/01_undercut_IMG_7293.png) |
| 2 | spatter_IMG_6324.jpg | 2 | 1/4/1 | 2/0/0 | 0.985/0.979 | [YOLO26-n_better/02_spatter_IMG_6324.png](YOLO26-n_better/02_spatter_IMG_6324.png) |
| 3 | porosity_IMG_6650.jpg | 6 | 0/2/6 | 3/2/3 | None/None | [YOLO26-n_better/03_porosity_IMG_6650.png](YOLO26-n_better/03_porosity_IMG_6650.png) |
| 4 | porosity_IMG_6560.jpg | 9 | 3/14/6 | 7/4/2 | None/None | [YOLO26-n_better/04_porosity_IMG_6560.png](YOLO26-n_better/04_porosity_IMG_6560.png) |
| 5 | IMG_6782.jpg | 3 | 2/2/1 | 3/0/0 | None/None | [YOLO26-n_better/05_IMG_6782.png](YOLO26-n_better/05_IMG_6782.png) |

## both_bad

| # | image | GT | R50 TP/FP/FN | YOLO26-n TP/FP/FN | locIoU A/B | file |
|---|---|---|---|---|---|---|
| 1 | porosity_IMG_20251104_151907.jpg | 2 | 0/3/2 | 0/2/2 | None/None | [both_bad/01_porosity_IMG_20251104_151907.png](both_bad/01_porosity_IMG_20251104_151907.png) |
| 2 | slag_IMG_20251104_155756.jpg | 1 | 0/3/1 | 0/3/1 | None/None | [both_bad/02_slag_IMG_20251104_155756.png](both_bad/02_slag_IMG_20251104_155756.png) |
| 3 | spatter_IMG_7123.jpg | 2 | 0/1/2 | 0/1/2 | None/None | [both_bad/03_spatter_IMG_7123.png](both_bad/03_spatter_IMG_7123.png) |
| 4 | spatter_IMG_7125.jpg | 4 | 0/1/4 | 0/1/4 | None/None | [both_bad/04_spatter_IMG_7125.png](both_bad/04_spatter_IMG_7125.png) |
| 5 | porosity_IMG_20251104_151645.jpg | 9 | 0/9/9 | 2/8/7 | None/None | [both_bad/05_porosity_IMG_20251104_151645.png](both_bad/05_porosity_IMG_20251104_151645.png) |

## localization

| # | image | GT | R50 TP/FP/FN | YOLO26-n TP/FP/FN | locIoU A/B | file |
|---|---|---|---|---|---|---|
| 1 | weld_IMG_6994.jpg | 1 | 1/0/0 | 1/0/0 | 0.95/0.524 | [localization/01_weld_IMG_6994.png](localization/01_weld_IMG_6994.png) |
| 2 | undercut_IMG_6488.jpg | 1 | 1/0/0 | 1/1/0 | 0.97/0.734 | [localization/02_undercut_IMG_6488.png](localization/02_undercut_IMG_6488.png) |
| 3 | weld_IMG_7018.jpg | 1 | 1/0/0 | 1/0/0 | 0.962/0.733 | [localization/03_weld_IMG_7018.png](localization/03_weld_IMG_7018.png) |
| 4 | undercut_IMG_20251104_165615.jpg | 1 | 1/0/0 | 1/0/0 | 0.885/0.703 | [localization/04_undercut_IMG_20251104_165615.png](localization/04_undercut_IMG_20251104_165615.png) |
| 5 | spatter_IMG_6419.jpg | 5 | 3/3/2 | 1/3/4 | 0.972/0.82 | [localization/05_spatter_IMG_6419.png](localization/05_spatter_IMG_6419.png) |

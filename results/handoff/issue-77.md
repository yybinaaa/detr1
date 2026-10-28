# A6、H1 切片推理探测（issue #77）

评估结论：直接执行。PR #76 已合并；仅使用已有 seed 42 的 EMA best 权重，不训练。运行代码 `e38be89388a86f46e49bcd55c4fe6bfe33692555`。四次原生推理各执行一次并 RC0；H1 辅助验证器 v1 因错误假定1920返回 RC1，独立 v2 按原始训练配置1600重新核验后 RC0，原失败源/输出保留且强绑定；独立 CPU 验证和前后保护检查均通过；旧整图指标、预测、权重及训练产物字节未变。

## 正式指标

AP 均为百分数；六类中 weld 表示合格焊缝。预测耗时来自各预测文件实际 `elapsed_seconds / 349`，包括该预测路径的整图/切片推理与合并，不含统一 COCO 评分。

| 预测 | AP50:95 | AP50 | AP75 | overlap | porosity | slag | spatter | undercut | weld | 气孔AP50 | 夹渣AP50 | 秒/图 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A6 | 49.7136 | 71.1063 | 47.1558 | 51.2233 | 14.7790 | 28.3164 | 13.3503 | 94.6344 | 95.9779 | 46.1824 | 63.1249 | 0.034868 |
| A6-nms | 49.6562 | 71.0572 | 47.1128 | 51.2187 | 14.6749 | 28.0853 | 13.3499 | 94.6306 | 95.9780 | 45.8932 | 63.1307 | 0.072077 |
| A6-tiles2 | 48.6125 | 68.8260 | 46.2972 | 51.2506 | 11.8664 | 24.5829 | 13.3473 | 94.6386 | 95.9892 | 38.8616 | 56.7433 | 0.163105 |
| A6-tiles3 | 47.7351 | 66.7680 | 45.8570 | 51.2395 | 9.9562 | 21.3168 | 13.3694 | 94.5838 | 95.9446 | 33.4948 | 49.7898 | 0.318932 |
| H1 | 50.2047 | 71.0194 | 50.3251 | 55.1795 | 14.9275 | 28.9933 | 12.2410 | 95.1598 | 94.7273 | 46.2081 | 64.3746 | 0.049845 |
| H1-tiles2 | 49.1672 | 68.6260 | 49.5472 | 55.2171 | 12.1853 | 25.4656 | 12.2421 | 95.1613 | 94.7316 | 39.3781 | 56.7984 | 0.240048 |

## 切片原始统计

```text
TILES {"grid": 1, "overlap": 0.2, "tiles": 349, "classes": ["porosity", "slag"], "merge_iou": 0.5, "edge_canvas_px": 2.0, "full_image_detections": 104700, "tile_detections": 104700}
TILES {"grid": 2, "overlap": 0.2, "tiles": 1396, "classes": ["porosity", "slag"], "merge_iou": 0.5, "edge_canvas_px": 2.0, "full_image_detections": 104700, "tile_detections": 418800}
TILES {"grid": 3, "overlap": 0.2, "tiles": 3141, "classes": ["porosity", "slag"], "merge_iou": 0.5, "edge_canvas_px": 2.0, "full_image_detections": 104700, "tile_detections": 942300}
TILES {"grid": 2, "overlap": 0.2, "tiles": 1396, "classes": ["porosity", "slag"], "merge_iou": 0.5, "edge_canvas_px": 2.0, "full_image_detections": 104700, "tile_detections": 418800}
```

## 气孔与夹渣诊断

阈值为各预测各自的 F1 最优阈值（搜索 0.05–0.95），不是统一置信度。尺寸按同一 1280 分析画布分档。下表四种比例均以该类全部 GT 为分母；grouped 与 cls 仍属于六个互斥类别，另列保留，不凑成四项之和 100%。尺寸召回为该档 tp / 全部该档 GT；空档记未定义。

| 预测 | 类别 | 阈值 | 全部GT | 检对% | 低分% | 框不准% | 完全没框% | grouped% | cls% | <8召回 | 8–16召回 | 16–32召回 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A6 | porosity | 0.5 | 1636 | 48.6553 | 26.2836 | 11.4914 | 11.5526 | 2.0171 | 0.0000 | 32.3913% (149/460) | 55.9486% (522/933) | 50.8475% (120/236) |
| A6 | slag | 0.5 | 453 | 64.2384 | 29.8013 | 3.5320 | 1.7660 | 0.6623 | 0.0000 | 未定义 (0/0) | 83.3333% (5/6) | 62.8319% (142/226) |
| A6-nms | porosity | 0.5 | 1636 | 48.5330 | 23.7164 | 13.0196 | 12.3472 | 2.3839 | 0.0000 | 32.3913% (149/460) | 55.7342% (520/933) | 50.8475% (120/236) |
| A6-nms | slag | 0.5 | 453 | 64.2384 | 25.8278 | 5.7395 | 2.8698 | 1.3245 | 0.0000 | 未定义 (0/0) | 83.3333% (5/6) | 62.8319% (142/226) |
| A6-tiles2 | porosity | 0.6 | 1636 | 46.2714 | 28.5452 | 14.4254 | 9.6577 | 1.1002 | 0.0000 | 37.6087% (173/460) | 51.0182% (476/933) | 44.0678% (104/236) |
| A6-tiles2 | slag | 0.6 | 453 | 64.2384 | 28.6976 | 4.4150 | 2.6490 | 0.0000 | 0.0000 | 未定义 (0/0) | 66.6667% (4/6) | 63.2743% (143/226) |
| A6-tiles3 | porosity | 0.65 | 1636 | 36.4303 | 36.9193 | 12.9584 | 13.3863 | 0.3056 | 0.0000 | 28.9130% (133/460) | 39.8714% (372/933) | 36.8644% (87/236) |
| A6-tiles3 | slag | 0.65 | 453 | 60.9272 | 30.9051 | 4.1943 | 3.9735 | 0.0000 | 0.0000 | 未定义 (0/0) | 66.6667% (4/6) | 59.7345% (135/226) |
| H1 | porosity | 0.5 | 1636 | 51.2836 | 28.1785 | 10.5746 | 8.1296 | 1.8337 | 0.0000 | 35.6522% (164/460) | 58.5209% (546/933) | 53.3898% (126/236) |
| H1 | slag | 0.5 | 453 | 66.0044 | 27.3731 | 4.6358 | 1.9868 | 0.0000 | 0.0000 | 未定义 (0/0) | 66.6667% (4/6) | 63.2743% (143/226) |
| H1-tiles2 | porosity | 0.6 | 1636 | 44.0709 | 34.0465 | 11.4303 | 9.6577 | 0.7946 | 0.0000 | 32.1739% (148/460) | 50.2680% (469/933) | 42.7966% (101/236) |
| H1-tiles2 | slag | 0.6 | 453 | 64.6799 | 28.0353 | 4.6358 | 2.6490 | 0.0000 | 0.0000 | 未定义 (0/0) | 83.3333% (5/6) | 62.3894% (141/226) |

## 实际命令

```bash
bash rtdetr_vs_yolo26/run.sh checks
bash rtdetr_vs_yolo26/run.sh evaluate A6 --seed 42 --weights best --tiles 1
bash rtdetr_vs_yolo26/run.sh evaluate A6 --seed 42 --weights best --tiles 2
bash rtdetr_vs_yolo26/run.sh evaluate A6 --seed 42 --weights best --tiles 3
bash rtdetr_vs_yolo26/run.sh evaluate H1 --seed 42 --weights best --tiles 2
bash rtdetr_vs_yolo26/run.sh error-breakdown --output /home/seu/Desktop/detr/outputs/rtdetr_vs_yolo26/tile_probe/error_breakdown --pred A6/s42=/home/seu/Desktop/detr/outputs/rtdetr_vs_yolo26/A6_s42/eval/best_predictions.json --pred A6-nms/s42=/home/seu/Desktop/detr/outputs/rtdetr_vs_yolo26/A6_s42/eval/best_tiles1_predictions.json --pred A6-tiles2/s42=/home/seu/Desktop/detr/outputs/rtdetr_vs_yolo26/A6_s42/eval/best_tiles2_predictions.json --pred A6-tiles3/s42=/home/seu/Desktop/detr/outputs/rtdetr_vs_yolo26/A6_s42/eval/best_tiles3_predictions.json --pred H1/s42=/home/seu/Desktop/detr/outputs/rtdetr_vs_yolo26/H1_s42/eval/best_predictions.json --pred H1-tiles2/s42=/home/seu/Desktop/detr/outputs/rtdetr_vs_yolo26/H1_s42/eval/best_tiles2_predictions.json
```

四次推理合计实际命令时间 360.64118576189503 秒；各命令完整日志、返回码、独立验证证明及 GPU 整卡采样保留于服务器控制根。GPU 采样不等同框架 allocated；本次不推算 FPS、FLOPs 或统计显著性。

本任务不产生新训练运行目录，按 issue #77 不运行 inspect/catalog；改进台账及科研解释交由 Claude。原训练目录不运行任何 Git 命令，保护依据为原始 Git 元文件字节与 SHA 核对。所有原始预测及权重仅保留服务器；Git 归档只含四个新指标、诊断、此说明及证据。


归档路径 `results/rtdetr_vs_yolo26_tile_probe_2026-10-28`；原生执行代码 `e38be89388a86f46e49bcd55c4fe6bfe33692555`，机械归档提交 `bca46a95fdb58277667fa48f9d438d66b2ee1b38`。官方远端逐blob核验、本地完整证据及最终guard/退出锁释放尚待实际完成，不据此声明整个队列交付。

# YOLO26 BN / FP16 诊断

验证集 349 张；mAP50-95 单位 %。原生列取自 results.csv 中该断点所在轮（Ultralytics 训练时的 FP16 验证）。

| 断点 | 轮 | 原生 mAP50-95 | 原生 val cls loss | 存储 inf/NaN 数 | BN 最大 running_var | 分类卷积最大 |w| | fp32 mAP50-95 | fp16 mAP50-95 | bn_recal mAP50-95 | 判读 |
|---|---|---|---|---|---|---|---|---|---|---|
| /home/seu/Desktop/detr/outputs/rtdetr_vs_yolo26/diagnostics/A4_b6_e300_s44:last | 300 | 36.83 | 1.21 | 0 | 6.71e+03 | 13.1 | 29.13 | 29.11 | 31.49 | BN re-estimation recovers +2.36 pts -> running statistics are broken |
| /home/seu/Desktop/detr/outputs/rtdetr_vs_yolo26/diagnostics/A4_b6_e300_s44:best | 300 | 36.83 | 1.21 | 0 | 6.8e+03 | 13.1 | 29.47 | 29.40 | 31.30 | no BN/FP16 effect above 2 pts |
| /home/seu/Desktop/detr/outputs/rtdetr_vs_yolo26/diagnostics/A4_b6_e300_s43:last | 300 | 46.09 | 1 | 0 | 6.16e+03 | 14.8 | 43.83 | 43.81 | 41.40 | no BN/FP16 effect above 2 pts |

bn_recal：BN 统计量清零后用训练集干净图片（letterbox 1280，无增强）重估，再以 FP32 推理。健康断点上它可能小幅升降；只有大幅回升才说明运行统计量损坏。

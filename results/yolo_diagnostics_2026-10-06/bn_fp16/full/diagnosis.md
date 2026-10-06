# YOLO26 BN / FP16 诊断

验证集 349 张；mAP50-95 单位 %。原生列取自 results.csv 中该断点所在轮（Ultralytics 训练时的 FP16 验证）。

| 断点 | 轮 | 原生 mAP50-95 | 原生 val cls loss | 存储 inf/NaN 数 | BN 最大 running_var | 分类卷积最大 |w| | fp32 mAP50-95 | fp16 mAP50-95 | bn_recal mAP50-95 | 判读 |
|---|---|---|---|---|---|---|---|---|---|---|
| B1_l_s42:epoch100 | 101 | 41.49 | 3.28 | 0 | 1.01e+04 | 12.9 | 39.41 | 39.35 | 40.93 | no BN/FP16 effect above 2 pts |
| B1_l_s42:epoch110 | 111 | 45.00 | 183 | 0 | 1.06e+04 | 12.9 | 27.63 | 27.79 | 41.31 | BN re-estimation recovers +13.69 pts -> running statistics are broken |
| B1_l_s42:epoch120 | 121 | 0.00 | inf | 0 | 1.1e+04 | 12.9 | 0.00 | 0.00 | 42.20 | BN re-estimation recovers +42.20 pts -> running statistics are broken |
| B1_l_s42:last | 200 | 16.21 | 449 | 0 | 1.22e+04 | 12.9 | 7.24 | 7.88 | 43.13 | BN re-estimation recovers +35.89 pts -> running statistics are broken |
| B1_x_s42:epoch110 | 111 | 41.71 | 1.22 | 0 | 3.26e+04 | 12.4 | 40.60 | 40.46 | 41.36 | no BN/FP16 effect above 2 pts |
| B1_x_s42:epoch130 | 131 | 0.00 | inf | 0 | 3.49e+04 | 12.4 | 0.00 | 0.00 | 42.25 | BN re-estimation recovers +42.25 pts -> running statistics are broken |
| B1_x_s42:last | 200 | 39.63 | 5.07 | 0 | 3.7e+04 | 12.4 | 37.99 | 37.98 | 41.76 | BN re-estimation recovers +3.77 pts -> running statistics are broken |
| A4_s42:epoch110 | 111 | 40.47 | 1.18 | 0 | 2.41e+03 | 12.8 | 37.98 | 37.77 | 34.90 | no BN/FP16 effect above 2 pts |
| A4_s42:epoch120 | 121 | 42.37 | 1.14 | 0 | 2.5e+03 | 12.8 | 40.29 | 40.30 | 36.70 | no BN/FP16 effect above 2 pts |
| A4_s42:last | 200 | 45.12 | 1.01 | 0 | 4.18e+03 | 12.8 | 43.07 | 42.98 | 41.38 | no BN/FP16 effect above 2 pts |
| A5_s42:epoch120 | 121 | 40.10 | 1.55 | 0 | 1.2e+04 | 12.2 | 36.00 | 35.87 | 35.31 | no BN/FP16 effect above 2 pts |
| A5_s42:last | 200 | 44.27 | 1.12 | 0 | 1.65e+04 | 12.2 | 42.15 | 42.00 | 41.75 | no BN/FP16 effect above 2 pts |
| A3_s42:last | 200 | 46.03 | 0.993 | 0 | 1.63e+03 | 13.9 | 43.78 | 43.76 | 41.05 | no BN/FP16 effect above 2 pts |

bn_recal：BN 统计量清零后用训练集干净图片（letterbox 1280，无增强）重估，再以 FP32 推理。健康断点上它可能小幅升降；只有大幅回升才说明运行统计量损坏。

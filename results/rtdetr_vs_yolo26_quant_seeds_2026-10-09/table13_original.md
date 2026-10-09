# 表 13 导出与量化结果（验证集）

| 模型 | 精度 | AP50:95 | AP50 | 相对 FP32 | porosity | undercut | weld | 未用 INT8 层数 | 引擎 MiB | FP32 一致性 |
|---|---|---|---|---|---|---|---|---|---|---|
| RT-DETR-R50 + 官方增强 (A6_s42) | PyTorch FP32 | 49.71 | 71.11 | — | 14.78 | 94.63 | 95.98 | — | — | reference |
|  | ONNX Runtime FP32 | 49.71 | 71.12 | -0.00 | 14.77 | 94.50 | 96.00 | — | — | passed |
|  | TRT FP16 | 49.40 | 70.81 | -0.31 | 14.33 | 94.38 | 96.09 | — | 89.00 | passed |
|  | TRT INT8 | 49.64 | 70.91 | -0.07 | 14.43 | 94.22 | 95.64 | 181 | 58.36 | passed |
| RT-DETR-R18 (A2_s42) | PyTorch FP32 | 46.21 | 64.92 | — | 11.59 | 91.98 | 92.60 | — | — | reference |
|  | ONNX Runtime FP32 | 46.13 | 64.76 | -0.08 | 11.59 | 92.01 | 92.23 | — | — | passed |
|  | TRT FP16 | 45.94 | 64.70 | -0.27 | 11.49 | 91.82 | 91.80 | — | 46.06 | passed |
|  | TRT INT8 | 46.36 | 65.27 | +0.15 | 11.34 | 92.14 | 92.15 | 156 | 32.64 | passed |
| YOLO26-l (diagnostics/A4_b6_e300_s42) | PyTorch FP32 | 45.38 | 68.85 | — | 14.31 | 86.79 | 86.13 | — | — | reference |
|  | ONNX Runtime FP32 | 45.38 | 68.86 | -0.00 | 14.32 | 86.78 | 86.13 | — | — | passed |
|  | TRT FP16 | 45.36 | 68.92 | -0.01 | 14.40 | 86.73 | 86.11 | — | 53.17 | passed |
|  | TRT INT8 | 41.79 | 63.69 | -3.59 | 9.24 | 84.12 | 82.02 | 46 | 32.69 | passed |
| YOLO26-n (diagnostics/A3_b6_e300_s42) | PyTorch FP32 | 45.79 | 69.79 | — | 12.54 | 84.24 | 83.91 | — | — | reference |
|  | ONNX Runtime FP32 | 45.76 | 69.76 | -0.02 | 12.54 | 84.22 | 83.94 | — | — | passed |
|  | TRT FP16 | 45.68 | 69.76 | -0.11 | 12.38 | 83.90 | 83.96 | — | 8.91 | passed |
|  | TRT INT8 | 40.11 | 59.11 | -5.68 | 3.45 | 73.65 | 79.80 | 60 | 8.55 | passed |
| YOLO26-n (A3_s42) | PyTorch FP32 | 43.93 | 68.92 | — | 11.48 | 82.46 | 81.21 | — | — | reference |
|  | ONNX Runtime FP32 | 43.93 | 68.92 | -0.00 | 11.48 | 82.47 | 81.19 | — | — | passed |
|  | TRT FP16 | 43.88 | 68.84 | -0.05 | 11.50 | 82.48 | 81.00 | — | 8.90 | passed |
|  | TRT INT8 | 36.52 | 56.03 | -7.41 | 3.11 | 70.43 | 74.79 | 46 | 8.99 | passed |
| YOLO26-l (A4_s42) | PyTorch FP32 | 43.07 | 67.61 | — | 12.91 | 80.78 | 81.08 | — | — | reference |
|  | ONNX Runtime FP32 | 43.06 | 67.62 | -0.01 | 12.91 | 80.79 | 81.07 | — | — | passed |
|  | TRT FP16 | 43.10 | 67.69 | +0.03 | 12.87 | 80.97 | 81.09 | — | 53.60 | passed |
|  | TRT INT8 | 39.23 | 62.45 | -3.84 | 8.96 | 77.21 | 72.92 | 46 | 33.17 | passed |
| YOLO26-x (A5_s42) | PyTorch FP32 | 41.17 | 64.06 | — | 11.74 | 77.49 | 77.62 | — | — | reference |
|  | ONNX Runtime FP32 | 41.17 | 64.10 | +0.00 | 11.74 | 77.49 | 77.63 | — | — | passed |
|  | TRT FP16 | 41.17 | 64.25 | +0.00 | 11.72 | 77.40 | 77.46 | — | 112.33 | passed |
|  | TRT INT8 | 27.77 | 42.09 | -13.39 | 5.52 | 71.18 | 64.20 | 44 | 62.21 | passed |

| 模型 | 导出损失 FP32→FP16 | 量化损失 FP16→INT8 |
|---|---|---|
| A6_s42 | 0.31 | -0.24 |
| A2_s42 | 0.27 | -0.42 |
| diagnostics/A4_b6_e300_s42 | 0.01 | 3.57 |
| diagnostics/A3_b6_e300_s42 | 0.11 | 5.57 |
| A3_s42 | 0.05 | 7.36 |
| A4_s42 | -0.03 | 3.87 |
| A5_s42 | -0.00 | 13.40 |

## 推理性能

| 实验 | 后端 | 计时范围 | 均值 ms | P95 ms | FPS | NVML 基线 MiB | NVML 峰值 MiB | NVML 增量 MiB | Torch allocated 峰值 MiB | Torch reserved 峰值 MiB | 计时样本 | NVML 样本 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A6_s42 | ONNX Runtime FP32 | pure execution | 18.29 | 18.39 | 54.69 | 1516.00 | 1516.00 | 0.00 | — | — | 300 | 1036 |
| A6_s42 | ONNX Runtime FP32 | H2D + execute + D2H | 20.88 | 24.33 | 47.90 | 1516.00 | 1516.00 | 0.00 | — | — | 300 | 1179 |
| A6_s42 | ONNX Runtime FP32 | decode + preprocess + inference + postprocess | 126.33 | 179.07 | 7.92 | 1452.00 | 1452.00 | 0.00 | — | — | 349 | 8145 |
| A6_s42 | TRT FP16 | pure execution | 3.67 | 3.73 | 272.17 | 814.00 | 814.00 | 0.00 | 18.76 | 22.00 | 300 | 208 |
| A6_s42 | TRT FP16 | H2D + execute + D2H | 4.77 | 4.81 | 209.65 | 814.00 | 814.00 | 0.00 | 18.76 | 22.00 | 300 | 268 |
| A6_s42 | TRT FP16 | decode + preprocess + inference + postprocess | 111.38 | 161.98 | 8.98 | 814.00 | 814.00 | 0.00 | 18.76 | 22.00 | 349 | 7141 |
| A6_s42 | TRT INT8 | pure execution | 2.50 | 2.51 | 400.10 | 724.00 | 724.00 | 0.00 | 18.76 | 22.00 | 300 | 143 |
| A6_s42 | TRT INT8 | H2D + execute + D2H | 3.66 | 3.70 | 272.91 | 724.00 | 724.00 | 0.00 | 18.76 | 22.00 | 300 | 206 |
| A6_s42 | TRT INT8 | decode + preprocess + inference + postprocess | 107.01 | 157.29 | 9.34 | 724.00 | 724.00 | 0.00 | 18.76 | 22.00 | 349 | 6873 |
| A2_s42 | ONNX Runtime FP32 | pure execution | 7.47 | 7.54 | 133.87 | 1000.00 | 1000.00 | 0.00 | — | — | 300 | 424 |
| A2_s42 | ONNX Runtime FP32 | H2D + execute + D2H | 10.33 | 10.72 | 96.78 | 1000.00 | 1000.00 | 0.00 | — | — | 300 | 582 |
| A2_s42 | ONNX Runtime FP32 | decode + preprocess + inference + postprocess | 114.47 | 165.72 | 8.74 | 936.00 | 936.00 | 0.00 | — | — | 349 | 7345 |
| A2_s42 | TRT FP16 | pure execution | 1.88 | 2.02 | 531.71 | 724.00 | 724.00 | 0.00 | 18.76 | 22.00 | 300 | 107 |
| A2_s42 | TRT FP16 | H2D + execute + D2H | 2.97 | 3.00 | 337.07 | 724.00 | 724.00 | 0.00 | 18.76 | 22.00 | 300 | 167 |
| A2_s42 | TRT FP16 | decode + preprocess + inference + postprocess | 106.93 | 157.56 | 9.35 | 724.00 | 724.00 | 0.00 | 18.76 | 22.00 | 349 | 6872 |
| A2_s42 | TRT INT8 | pure execution | 1.44 | 1.54 | 692.19 | 658.00 | 658.00 | 0.00 | 18.76 | 22.00 | 300 | 83 |
| A2_s42 | TRT INT8 | H2D + execute + D2H | 2.47 | 2.49 | 405.02 | 658.00 | 658.00 | 0.00 | 18.76 | 22.00 | 300 | 137 |
| A2_s42 | TRT INT8 | decode + preprocess + inference + postprocess | 107.87 | 158.01 | 9.27 | 658.00 | 658.00 | 0.00 | 18.76 | 22.00 | 349 | 6939 |
| diagnostics/A4_b6_e300_s42 | ONNX Runtime FP32 | pure execution | 12.11 | 12.17 | 82.55 | 2540.00 | 2540.00 | 0.00 | — | — | 300 | 686 |
| diagnostics/A4_b6_e300_s42 | ONNX Runtime FP32 | H2D + execute + D2H | 13.11 | 13.22 | 76.27 | 2540.00 | 2540.00 | 0.00 | — | — | 300 | 737 |
| diagnostics/A4_b6_e300_s42 | ONNX Runtime FP32 | decode + preprocess + inference + postprocess | 75.95 | 102.65 | 13.17 | 2476.00 | 2476.00 | 0.00 | — | — | 349 | 4948 |
| diagnostics/A4_b6_e300_s42 | TRT FP16 | pure execution | 3.35 | 3.58 | 298.29 | 684.00 | 684.00 | 0.00 | 18.76 | 22.00 | 300 | 192 |
| diagnostics/A4_b6_e300_s42 | TRT FP16 | H2D + execute + D2H | 4.42 | 4.48 | 226.49 | 684.00 | 684.00 | 0.00 | 18.76 | 22.00 | 300 | 247 |
| diagnostics/A4_b6_e300_s42 | TRT FP16 | decode + preprocess + inference + postprocess | 66.92 | 95.60 | 14.94 | 684.00 | 684.00 | 0.00 | 18.76 | 22.00 | 349 | 4358 |
| diagnostics/A4_b6_e300_s42 | TRT INT8 | pure execution | 2.23 | 2.24 | 448.47 | 560.00 | 560.00 | 0.00 | 18.76 | 22.00 | 300 | 124 |
| diagnostics/A4_b6_e300_s42 | TRT INT8 | H2D + execute + D2H | 3.35 | 3.38 | 298.33 | 560.00 | 560.00 | 0.00 | 18.76 | 22.00 | 300 | 186 |
| diagnostics/A4_b6_e300_s42 | TRT INT8 | decode + preprocess + inference + postprocess | 64.71 | 93.15 | 15.45 | 560.00 | 560.00 | 0.00 | 18.76 | 22.00 | 349 | 4203 |
| diagnostics/A3_b6_e300_s42 | ONNX Runtime FP32 | pure execution | 2.79 | 3.01 | 358.93 | 1016.00 | 1016.00 | 0.00 | — | — | 300 | 157 |
| diagnostics/A3_b6_e300_s42 | ONNX Runtime FP32 | H2D + execute + D2H | 3.77 | 3.79 | 265.52 | 1016.00 | 1016.00 | 0.00 | — | — | 300 | 212 |
| diagnostics/A3_b6_e300_s42 | ONNX Runtime FP32 | decode + preprocess + inference + postprocess | 66.53 | 95.32 | 15.03 | 952.00 | 952.00 | 0.00 | — | — | 349 | 4332 |
| diagnostics/A3_b6_e300_s42 | TRT FP16 | pure execution | 0.97 | 1.02 | 1034.60 | 542.00 | 542.00 | 0.00 | 18.76 | 22.00 | 300 | 56 |
| diagnostics/A3_b6_e300_s42 | TRT FP16 | H2D + execute + D2H | 2.02 | 2.08 | 495.81 | 542.00 | 542.00 | 0.00 | 18.76 | 22.00 | 300 | 114 |
| diagnostics/A3_b6_e300_s42 | TRT FP16 | decode + preprocess + inference + postprocess | 64.07 | 91.93 | 15.61 | 542.00 | 542.00 | 0.00 | 18.76 | 22.00 | 349 | 4152 |
| diagnostics/A3_b6_e300_s42 | TRT INT8 | pure execution | 0.85 | 0.88 | 1176.30 | 468.00 | 468.00 | 0.00 | 18.76 | 22.00 | 300 | 47 |
| diagnostics/A3_b6_e300_s42 | TRT INT8 | H2D + execute + D2H | 1.90 | 1.94 | 525.16 | 468.00 | 468.00 | 0.00 | 18.76 | 22.00 | 300 | 107 |
| diagnostics/A3_b6_e300_s42 | TRT INT8 | decode + preprocess + inference + postprocess | 63.77 | 91.31 | 15.68 | 468.00 | 468.00 | 0.00 | 18.76 | 22.00 | 349 | 4150 |
| A3_s42 | ONNX Runtime FP32 | pure execution | 2.74 | 2.78 | 364.31 | 1016.00 | 1016.00 | 0.00 | — | — | 300 | 158 |
| A3_s42 | ONNX Runtime FP32 | H2D + execute + D2H | 3.79 | 3.87 | 264.05 | 1016.00 | 1016.00 | 0.00 | — | — | 300 | 214 |
| A3_s42 | ONNX Runtime FP32 | decode + preprocess + inference + postprocess | 66.53 | 95.28 | 15.03 | 952.00 | 952.00 | 0.00 | — | — | 349 | 4320 |
| A3_s42 | TRT FP16 | pure execution | 1.26 | 1.30 | 790.98 | 540.00 | 540.00 | 0.00 | 18.76 | 22.00 | 300 | 72 |
| A3_s42 | TRT FP16 | H2D + execute + D2H | 2.13 | 2.19 | 469.26 | 540.00 | 540.00 | 0.00 | 18.76 | 22.00 | 300 | 118 |
| A3_s42 | TRT FP16 | decode + preprocess + inference + postprocess | 63.97 | 92.50 | 15.63 | 540.00 | 540.00 | 0.00 | 18.76 | 22.00 | 349 | 4171 |
| A3_s42 | TRT INT8 | pure execution | 0.80 | 0.81 | 1247.80 | 468.00 | 468.00 | 0.00 | 18.76 | 22.00 | 300 | 46 |
| A3_s42 | TRT INT8 | H2D + execute + D2H | 1.90 | 1.93 | 527.08 | 468.00 | 468.00 | 0.00 | 18.76 | 22.00 | 300 | 106 |
| A3_s42 | TRT INT8 | decode + preprocess + inference + postprocess | 64.01 | 92.05 | 15.62 | 468.00 | 468.00 | 0.00 | 18.76 | 22.00 | 349 | 4158 |
| A4_s42 | ONNX Runtime FP32 | pure execution | 12.07 | 12.12 | 82.88 | 2538.00 | 2538.00 | 0.00 | — | — | 300 | 684 |
| A4_s42 | ONNX Runtime FP32 | H2D + execute + D2H | 13.07 | 13.14 | 76.49 | 2538.00 | 2538.00 | 0.00 | — | — | 300 | 736 |
| A4_s42 | ONNX Runtime FP32 | decode + preprocess + inference + postprocess | 76.40 | 106.09 | 13.09 | 2474.00 | 2474.00 | 0.00 | — | — | 349 | 4974 |
| A4_s42 | TRT FP16 | pure execution | 3.34 | 3.38 | 299.28 | 684.00 | 684.00 | 0.00 | 18.76 | 22.00 | 300 | 188 |
| A4_s42 | TRT FP16 | H2D + execute + D2H | 4.44 | 4.49 | 225.44 | 684.00 | 684.00 | 0.00 | 18.76 | 22.00 | 300 | 250 |
| A4_s42 | TRT FP16 | decode + preprocess + inference + postprocess | 66.50 | 94.09 | 15.04 | 684.00 | 684.00 | 0.00 | 18.76 | 22.00 | 349 | 4312 |
| A4_s42 | TRT INT8 | pure execution | 2.22 | 2.23 | 450.70 | 566.00 | 566.00 | 0.00 | 18.76 | 22.00 | 300 | 127 |
| A4_s42 | TRT INT8 | H2D + execute + D2H | 3.58 | 3.84 | 279.04 | 566.00 | 566.00 | 0.00 | 18.76 | 22.00 | 300 | 201 |
| A4_s42 | TRT INT8 | decode + preprocess + inference + postprocess | 64.76 | 91.99 | 15.44 | 566.00 | 566.00 | 0.00 | 18.76 | 22.00 | 349 | 4212 |
| A5_s42 | ONNX Runtime FP32 | pure execution | 21.72 | 21.77 | 46.04 | 2538.00 | 2538.00 | 0.00 | — | — | 300 | 1233 |
| A5_s42 | ONNX Runtime FP32 | H2D + execute + D2H | 24.68 | 28.33 | 40.51 | 2538.00 | 2538.00 | 0.00 | — | — | 300 | 1389 |
| A5_s42 | ONNX Runtime FP32 | decode + preprocess + inference + postprocess | 84.13 | 114.35 | 11.89 | 2474.00 | 2474.00 | 0.00 | — | — | 349 | 5483 |
| A5_s42 | TRT FP16 | pure execution | 6.08 | 6.16 | 164.49 | 816.00 | 816.00 | 0.00 | 18.76 | 22.00 | 300 | 345 |
| A5_s42 | TRT FP16 | H2D + execute + D2H | 7.09 | 7.13 | 141.05 | 816.00 | 816.00 | 0.00 | 18.76 | 22.00 | 300 | 398 |
| A5_s42 | TRT FP16 | decode + preprocess + inference + postprocess | 69.29 | 97.12 | 14.43 | 816.00 | 816.00 | 0.00 | 18.76 | 22.00 | 349 | 4512 |
| A5_s42 | TRT INT8 | pure execution | 3.64 | 3.81 | 274.90 | 630.00 | 630.00 | 0.00 | 18.76 | 22.00 | 300 | 204 |
| A5_s42 | TRT INT8 | H2D + execute + D2H | 4.74 | 4.82 | 211.10 | 630.00 | 630.00 | 0.00 | 18.76 | 22.00 | 300 | 265 |
| A5_s42 | TRT INT8 | decode + preprocess + inference + postprocess | 66.72 | 94.22 | 14.99 | 630.00 | 630.00 | 0.00 | 18.76 | 22.00 | 349 | 4337 |

FPS = batch × 1000 / 平均同步延迟；P95 使用线性分位数。纯执行先把输入和输出缓冲放到设备上；传输计时另含 H2D/D2H。

NVML 只采样本进程 PID，数值为该 PID 各物理 GPU 显存之和；5 ms 采样峰值是下界。基线为预热后推理前，增量为峰值减基线。

Torch allocated/reserved 仅覆盖 PyTorch 分配器，不能代表 ORT/TRT 引擎、上下文的总显存。引擎加载显存单列在 JSON loading_memory，不充当推理峰值；CPU/不可测字段为 null。

PyTorch 性能来自对应架构的 FP32 profile；准确率来自本实验选中的 last/best 权重。验证流程计时包括读盘、解码与各张验证图，不能与预加载纯执行直接比较。

延迟仅表示测量设备上的结果，Jetson 型号未定。历史报告若未记录计时范围或推理显存，不补造数值。
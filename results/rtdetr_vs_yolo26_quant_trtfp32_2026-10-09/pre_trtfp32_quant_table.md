# 表 13 导出与量化结果（验证集）

| 模型 | 精度 | AP50:95 | AP50 | 相对 FP32 | porosity | undercut | weld | 未用 INT8 层数 | 引擎 MiB | FP32 一致性 |
|---|---|---|---|---|---|---|---|---|---|---|
| RT-DETR-R50 + 官方增强 (A6_s42) | PyTorch FP32 | 49.71 | 71.11 | — | 14.78 | 94.63 | 95.98 | — | — | reference |
|  | ONNX Runtime FP32 | 49.71 | 71.12 | -0.00 | 14.77 | 94.50 | 96.00 | — | — | passed |
|  | TRT FP16 | 49.40 | 70.81 | -0.31 | 14.33 | 94.38 | 96.09 | — | 89.00 | passed |
|  | TRT INT8 | 49.64 | 70.91 | -0.07 | 14.43 | 94.22 | 95.64 | 181 | 58.36 | passed |
| RT-DETR-R50 + 官方增强 (A6_s43) | PyTorch FP32 | 50.17 | 70.56 | — | 13.56 | 94.58 | 94.67 | — | — | reference |
|  | ONNX Runtime FP32 | 50.08 | 70.42 | -0.09 | 13.55 | 93.84 | 94.67 | — | — | failed |
|  | TRT FP16 | — | — | — | — | — | — | — | — | failed |
|  | TRT INT8 | — | — | — | — | — | — | — | — | failed |
| RT-DETR-R50 + 官方增强 (A6_s44) | PyTorch FP32 | 50.22 | 70.17 | — | 13.28 | 94.84 | 94.63 | — | — | reference |
|  | ONNX Runtime FP32 | 50.23 | 70.18 | +0.01 | 13.33 | 94.84 | 94.63 | — | — | passed |
|  | TRT FP16 | 50.00 | 70.28 | -0.22 | 13.05 | 94.46 | 94.49 | — | 89.07 | passed |
|  | TRT INT8 | 50.35 | 70.60 | +0.13 | 13.56 | 94.59 | 94.55 | 181 | 58.29 | passed |
| YOLO26-n (diagnostics/A3_b6_e300_s42) | PyTorch FP32 | 45.79 | 69.79 | — | 12.54 | 84.24 | 83.91 | — | — | reference |
|  | ONNX Runtime FP32 | 45.76 | 69.76 | -0.02 | 12.54 | 84.22 | 83.94 | — | — | passed |
|  | TRT FP16 | 45.68 | 69.76 | -0.11 | 12.38 | 83.90 | 83.96 | — | 8.91 | passed |
|  | TRT INT8 | 40.11 | 59.11 | -5.68 | 3.45 | 73.65 | 79.80 | 60 | 8.55 | passed |
| YOLO26-n (diagnostics/A3_b6_e300_s43) | PyTorch FP32 | 45.18 | 69.20 | — | 12.33 | 83.50 | 84.43 | — | — | reference |
|  | ONNX Runtime FP32 | 45.16 | 69.22 | -0.02 | 12.33 | 83.59 | 84.46 | — | — | passed |
|  | TRT FP16 | 45.07 | 69.16 | -0.11 | 12.33 | 83.39 | 84.40 | — | 8.84 | passed |
|  | TRT INT8 | 38.37 | 58.21 | -6.82 | 4.24 | 78.70 | 73.05 | 62 | 8.69 | passed |
| YOLO26-n (diagnostics/A3_b6_e300_s44) | PyTorch FP32 | 44.45 | 69.33 | — | 11.93 | 85.21 | 81.25 | — | — | reference |
|  | ONNX Runtime FP32 | 44.48 | 69.32 | +0.03 | 11.93 | 85.24 | 81.25 | — | — | passed |
|  | TRT FP16 | 44.32 | 69.35 | -0.13 | 11.82 | 85.26 | 80.80 | — | 8.68 | passed |
|  | TRT INT8 | 39.03 | 62.11 | -5.42 | 5.00 | 72.92 | 73.75 | 62 | 8.57 | passed |

| 模型 | 导出损失 FP32→FP16 | 量化损失 FP16→INT8 |
|---|---|---|
| A6_s42 | 0.31 | -0.24 |
| A6_s43 | — | — |
| A6_s44 | 0.22 | -0.35 |
| diagnostics/A3_b6_e300_s42 | 0.11 | 5.57 |
| diagnostics/A3_b6_e300_s43 | 0.11 | 6.70 |
| diagnostics/A3_b6_e300_s44 | 0.13 | 5.29 |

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
| A6_s44 | ONNX Runtime FP32 | pure execution | 18.33 | 18.40 | 54.57 | 1516.00 | 1516.00 | 0.00 | — | — | 300 | 1025 |
| A6_s44 | ONNX Runtime FP32 | H2D + execute + D2H | 20.15 | 24.35 | 49.62 | 1516.00 | 1516.00 | 0.00 | — | — | 300 | 1137 |
| A6_s44 | ONNX Runtime FP32 | decode + preprocess + inference + postprocess | 125.81 | 177.68 | 7.95 | 1452.00 | 1452.00 | 0.00 | — | — | 349 | 8082 |
| A6_s44 | TRT FP16 | pure execution | 3.67 | 3.73 | 272.57 | 814.00 | 814.00 | 0.00 | 18.76 | 22.00 | 300 | 209 |
| A6_s44 | TRT FP16 | H2D + execute + D2H | 4.81 | 5.26 | 207.81 | 814.00 | 814.00 | 0.00 | 18.76 | 22.00 | 300 | 267 |
| A6_s44 | TRT FP16 | decode + preprocess + inference + postprocess | 110.27 | 159.02 | 9.07 | 814.00 | 814.00 | 0.00 | 18.76 | 22.00 | 349 | 7032 |
| A6_s44 | TRT INT8 | pure execution | 2.78 | 3.18 | 359.18 | 726.00 | 726.00 | 0.00 | 18.76 | 22.00 | 300 | 155 |
| A6_s44 | TRT INT8 | H2D + execute + D2H | 3.62 | 3.72 | 276.38 | 726.00 | 726.00 | 0.00 | 18.76 | 22.00 | 300 | 204 |
| A6_s44 | TRT INT8 | decode + preprocess + inference + postprocess | 108.46 | 159.42 | 9.22 | 726.00 | 726.00 | 0.00 | 18.76 | 22.00 | 349 | 6936 |
| diagnostics/A3_b6_e300_s42 | ONNX Runtime FP32 | pure execution | 2.79 | 3.01 | 358.93 | 1016.00 | 1016.00 | 0.00 | — | — | 300 | 157 |
| diagnostics/A3_b6_e300_s42 | ONNX Runtime FP32 | H2D + execute + D2H | 3.77 | 3.79 | 265.52 | 1016.00 | 1016.00 | 0.00 | — | — | 300 | 212 |
| diagnostics/A3_b6_e300_s42 | ONNX Runtime FP32 | decode + preprocess + inference + postprocess | 66.53 | 95.32 | 15.03 | 952.00 | 952.00 | 0.00 | — | — | 349 | 4332 |
| diagnostics/A3_b6_e300_s42 | TRT FP16 | pure execution | 0.97 | 1.02 | 1034.60 | 542.00 | 542.00 | 0.00 | 18.76 | 22.00 | 300 | 56 |
| diagnostics/A3_b6_e300_s42 | TRT FP16 | H2D + execute + D2H | 2.02 | 2.08 | 495.81 | 542.00 | 542.00 | 0.00 | 18.76 | 22.00 | 300 | 114 |
| diagnostics/A3_b6_e300_s42 | TRT FP16 | decode + preprocess + inference + postprocess | 64.07 | 91.93 | 15.61 | 542.00 | 542.00 | 0.00 | 18.76 | 22.00 | 349 | 4152 |
| diagnostics/A3_b6_e300_s42 | TRT INT8 | pure execution | 0.85 | 0.88 | 1176.30 | 468.00 | 468.00 | 0.00 | 18.76 | 22.00 | 300 | 47 |
| diagnostics/A3_b6_e300_s42 | TRT INT8 | H2D + execute + D2H | 1.90 | 1.94 | 525.16 | 468.00 | 468.00 | 0.00 | 18.76 | 22.00 | 300 | 107 |
| diagnostics/A3_b6_e300_s42 | TRT INT8 | decode + preprocess + inference + postprocess | 63.77 | 91.31 | 15.68 | 468.00 | 468.00 | 0.00 | 18.76 | 22.00 | 349 | 4150 |
| diagnostics/A3_b6_e300_s43 | ONNX Runtime FP32 | pure execution | 3.06 | 5.19 | 326.99 | 1016.00 | 1016.00 | 0.00 | — | — | 300 | 174 |
| diagnostics/A3_b6_e300_s43 | ONNX Runtime FP32 | H2D + execute + D2H | 3.75 | 3.82 | 266.36 | 1016.00 | 1016.00 | 0.00 | — | — | 300 | 212 |
| diagnostics/A3_b6_e300_s43 | ONNX Runtime FP32 | decode + preprocess + inference + postprocess | 66.03 | 94.66 | 15.15 | 952.00 | 952.00 | 0.00 | — | — | 349 | 4286 |
| diagnostics/A3_b6_e300_s43 | TRT FP16 | pure execution | 0.97 | 1.01 | 1034.70 | 542.00 | 542.00 | 0.00 | 18.76 | 22.00 | 300 | 56 |
| diagnostics/A3_b6_e300_s43 | TRT FP16 | H2D + execute + D2H | 2.02 | 2.08 | 495.79 | 542.00 | 542.00 | 0.00 | 18.76 | 22.00 | 300 | 111 |
| diagnostics/A3_b6_e300_s43 | TRT FP16 | decode + preprocess + inference + postprocess | 64.04 | 92.50 | 15.62 | 542.00 | 542.00 | 0.00 | 18.76 | 22.00 | 349 | 4156 |
| diagnostics/A3_b6_e300_s43 | TRT INT8 | pure execution | 0.82 | 0.87 | 1219.60 | 468.00 | 468.00 | 0.00 | 18.76 | 22.00 | 300 | 48 |
| diagnostics/A3_b6_e300_s43 | TRT INT8 | H2D + execute + D2H | 1.86 | 1.88 | 538.04 | 468.00 | 468.00 | 0.00 | 18.76 | 22.00 | 300 | 104 |
| diagnostics/A3_b6_e300_s43 | TRT INT8 | decode + preprocess + inference + postprocess | 63.91 | 91.23 | 15.65 | 468.00 | 468.00 | 0.00 | 18.76 | 22.00 | 349 | 4143 |
| diagnostics/A3_b6_e300_s44 | ONNX Runtime FP32 | pure execution | 2.83 | 3.03 | 353.86 | 1016.00 | 1016.00 | 0.00 | — | — | 300 | 160 |
| diagnostics/A3_b6_e300_s44 | ONNX Runtime FP32 | H2D + execute + D2H | 3.83 | 3.87 | 260.93 | 1016.00 | 1016.00 | 0.00 | — | — | 300 | 216 |
| diagnostics/A3_b6_e300_s44 | ONNX Runtime FP32 | decode + preprocess + inference + postprocess | 66.15 | 94.92 | 15.12 | 952.00 | 952.00 | 0.00 | — | — | 349 | 4297 |
| diagnostics/A3_b6_e300_s44 | TRT FP16 | pure execution | 1.25 | 1.30 | 800.68 | 540.00 | 540.00 | 0.00 | 18.76 | 22.00 | 300 | 71 |
| diagnostics/A3_b6_e300_s44 | TRT FP16 | H2D + execute + D2H | 2.05 | 2.15 | 488.90 | 540.00 | 540.00 | 0.00 | 18.76 | 22.00 | 300 | 111 |
| diagnostics/A3_b6_e300_s44 | TRT FP16 | decode + preprocess + inference + postprocess | 64.35 | 92.02 | 15.54 | 540.00 | 540.00 | 0.00 | 18.76 | 22.00 | 349 | 4173 |
| diagnostics/A3_b6_e300_s44 | TRT INT8 | pure execution | 0.80 | 0.80 | 1253.48 | 470.00 | 470.00 | 0.00 | 18.76 | 22.00 | 300 | 46 |
| diagnostics/A3_b6_e300_s44 | TRT INT8 | H2D + execute + D2H | 1.87 | 1.90 | 535.09 | 470.00 | 470.00 | 0.00 | 18.76 | 22.00 | 300 | 105 |
| diagnostics/A3_b6_e300_s44 | TRT INT8 | decode + preprocess + inference + postprocess | 63.84 | 90.64 | 15.66 | 470.00 | 470.00 | 0.00 | 18.76 | 22.00 | 349 | 4140 |

FPS = batch × 1000 / 平均同步延迟；P95 使用线性分位数。纯执行先把输入和输出缓冲放到设备上；传输计时另含 H2D/D2H。

NVML 只采样本进程 PID，数值为该 PID 各物理 GPU 显存之和；5 ms 采样峰值是下界。基线为预热后推理前，增量为峰值减基线。

Torch allocated/reserved 仅覆盖 PyTorch 分配器，不能代表 ORT/TRT 引擎、上下文的总显存。引擎加载显存单列在 JSON loading_memory，不充当推理峰值；CPU/不可测字段为 null。

PyTorch 性能来自对应架构的 FP32 profile；准确率来自本实验选中的 last/best 权重。验证流程计时包括读盘、解码与各张验证图，不能与预加载纯执行直接比较。

延迟仅表示测量设备上的结果，Jetson 型号未定。历史报告若未记录计时范围或推理显存，不补造数值。
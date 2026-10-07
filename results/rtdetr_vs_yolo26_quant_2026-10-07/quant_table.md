# 表 13 导出与量化结果（验证集）

| 模型 | 精度 | AP50:95 | AP50 | 相对 FP32 | porosity | undercut | weld | 未用 INT8 层数 | 引擎 MiB | FP32 一致性 |
|---|---|---|---|---|---|---|---|---|---|---|
| RT-DETR-R50 + 官方增强 (A6_s42) | PyTorch FP32 | 49.71 | 71.11 | — | 14.78 | 94.63 | 95.98 | — | — | reference |
|  | ONNX Runtime FP32 | 49.71 | 71.12 | -0.00 | 14.77 | 94.50 | 96.00 | — | — | passed |
|  | TRT FP16 | — | — | — | — | — | — | — | 87.48 | passed |
|  | TRT INT8 | — | — | — | — | — | — | — | — | passed |
| RT-DETR-R18 (A2_s42) | PyTorch FP32 | 46.21 | 64.92 | — | 11.59 | 91.98 | 92.60 | — | — | reference |
|  | ONNX Runtime FP32 | 46.15 | 64.79 | -0.07 | 11.59 | 91.91 | 92.39 | — | — | failed |
|  | TRT FP16 | — | — | — | — | — | — | — | — | failed |
|  | TRT INT8 | — | — | — | — | — | — | — | — | failed |
| YOLO26-l (diagnostics/A4_b6_e300_s42) | PyTorch FP32 | 45.38 | 68.85 | — | 14.31 | 86.79 | 86.13 | — | — | reference |
|  | ONNX Runtime FP32 | 45.38 | 68.86 | -0.00 | 14.32 | 86.78 | 86.13 | — | — | passed |
|  | TRT FP16 | — | — | — | — | — | — | — | 52.23 | passed |
|  | TRT INT8 | — | — | — | — | — | — | — | — | passed |
| YOLO26-n (diagnostics/A3_b6_e300_s42) | PyTorch FP32 | 45.79 | 69.79 | — | 12.54 | 84.24 | 83.91 | — | — | reference |
|  | ONNX Runtime FP32 | 45.76 | 69.76 | -0.02 | 12.54 | 84.22 | 83.94 | — | — | passed |
|  | TRT FP16 | — | — | — | — | — | — | — | 8.61 | passed |
|  | TRT INT8 | — | — | — | — | — | — | — | — | passed |
| YOLO26-n (A3_s42) | PyTorch FP32 | 43.93 | 68.92 | — | 11.48 | 82.46 | 81.21 | — | — | reference |
|  | ONNX Runtime FP32 | 43.93 | 68.92 | -0.00 | 11.48 | 82.47 | 81.19 | — | — | passed |
|  | TRT FP16 | — | — | — | — | — | — | — | 8.31 | passed |
|  | TRT INT8 | — | — | — | — | — | — | — | — | passed |
| YOLO26-l (A4_s42) | PyTorch FP32 | 43.07 | 67.61 | — | 12.91 | 80.78 | 81.08 | — | — | reference |
|  | ONNX Runtime FP32 | 43.06 | 67.62 | -0.01 | 12.91 | 80.79 | 81.07 | — | — | passed |
|  | TRT FP16 | — | — | — | — | — | — | — | 51.98 | passed |
|  | TRT INT8 | — | — | — | — | — | — | — | — | passed |
| YOLO26-x (A5_s42) | PyTorch FP32 | 41.17 | 64.06 | — | 11.74 | 77.49 | 77.62 | — | — | reference |
|  | ONNX Runtime FP32 | 41.17 | 64.10 | +0.00 | 11.74 | 77.49 | 77.63 | — | — | passed |
|  | TRT FP16 | — | — | — | — | — | — | — | 111.44 | passed |
|  | TRT INT8 | — | — | — | — | — | — | — | — | passed |

| 模型 | 导出损失 FP32→FP16 | 量化损失 FP16→INT8 |
|---|---|---|
| A6_s42 | — | — |
| A2_s42 | — | — |
| diagnostics/A4_b6_e300_s42 | — | — |
| diagnostics/A3_b6_e300_s42 | — | — |
| A3_s42 | — | — |
| A4_s42 | — | — |
| A5_s42 | — | — |

## 推理性能

| 实验 | 后端 | 计时范围 | 均值 ms | P95 ms | FPS | NVML 基线 MiB | NVML 峰值 MiB | NVML 增量 MiB | Torch allocated 峰值 MiB | Torch reserved 峰值 MiB | 计时样本 | NVML 样本 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A6_s42 | ONNX Runtime FP32 | pure execution | 18.29 | 18.39 | 54.69 | 1516.00 | 1516.00 | 0.00 | — | — | 300 | 1036 |
| A6_s42 | ONNX Runtime FP32 | H2D + execute + D2H | 20.88 | 24.33 | 47.90 | 1516.00 | 1516.00 | 0.00 | — | — | 300 | 1179 |
| A6_s42 | ONNX Runtime FP32 | decode + preprocess + inference + postprocess | 126.33 | 179.07 | 7.92 | 1452.00 | 1452.00 | 0.00 | — | — | 349 | 8145 |
| diagnostics/A4_b6_e300_s42 | ONNX Runtime FP32 | pure execution | 12.11 | 12.17 | 82.55 | 2540.00 | 2540.00 | 0.00 | — | — | 300 | 686 |
| diagnostics/A4_b6_e300_s42 | ONNX Runtime FP32 | H2D + execute + D2H | 13.11 | 13.22 | 76.27 | 2540.00 | 2540.00 | 0.00 | — | — | 300 | 737 |
| diagnostics/A4_b6_e300_s42 | ONNX Runtime FP32 | decode + preprocess + inference + postprocess | 75.95 | 102.65 | 13.17 | 2476.00 | 2476.00 | 0.00 | — | — | 349 | 4948 |
| diagnostics/A3_b6_e300_s42 | ONNX Runtime FP32 | pure execution | 2.79 | 3.01 | 358.93 | 1016.00 | 1016.00 | 0.00 | — | — | 300 | 157 |
| diagnostics/A3_b6_e300_s42 | ONNX Runtime FP32 | H2D + execute + D2H | 3.77 | 3.79 | 265.52 | 1016.00 | 1016.00 | 0.00 | — | — | 300 | 212 |
| diagnostics/A3_b6_e300_s42 | ONNX Runtime FP32 | decode + preprocess + inference + postprocess | 66.53 | 95.32 | 15.03 | 952.00 | 952.00 | 0.00 | — | — | 349 | 4332 |
| A3_s42 | ONNX Runtime FP32 | pure execution | 2.74 | 2.78 | 364.31 | 1016.00 | 1016.00 | 0.00 | — | — | 300 | 158 |
| A3_s42 | ONNX Runtime FP32 | H2D + execute + D2H | 3.79 | 3.87 | 264.05 | 1016.00 | 1016.00 | 0.00 | — | — | 300 | 214 |
| A3_s42 | ONNX Runtime FP32 | decode + preprocess + inference + postprocess | 66.53 | 95.28 | 15.03 | 952.00 | 952.00 | 0.00 | — | — | 349 | 4320 |
| A4_s42 | ONNX Runtime FP32 | pure execution | 12.07 | 12.12 | 82.88 | 2538.00 | 2538.00 | 0.00 | — | — | 300 | 684 |
| A4_s42 | ONNX Runtime FP32 | H2D + execute + D2H | 13.07 | 13.14 | 76.49 | 2538.00 | 2538.00 | 0.00 | — | — | 300 | 736 |
| A4_s42 | ONNX Runtime FP32 | decode + preprocess + inference + postprocess | 76.40 | 106.09 | 13.09 | 2474.00 | 2474.00 | 0.00 | — | — | 349 | 4974 |
| A5_s42 | ONNX Runtime FP32 | pure execution | 21.72 | 21.77 | 46.04 | 2538.00 | 2538.00 | 0.00 | — | — | 300 | 1233 |
| A5_s42 | ONNX Runtime FP32 | H2D + execute + D2H | 24.68 | 28.33 | 40.51 | 2538.00 | 2538.00 | 0.00 | — | — | 300 | 1389 |
| A5_s42 | ONNX Runtime FP32 | decode + preprocess + inference + postprocess | 84.13 | 114.35 | 11.89 | 2474.00 | 2474.00 | 0.00 | — | — | 349 | 5483 |

FPS = batch × 1000 / 平均同步延迟；P95 使用线性分位数。纯执行先把输入和输出缓冲放到设备上；传输计时另含 H2D/D2H。

NVML 只采样本进程 PID，数值为该 PID 各物理 GPU 显存之和；5 ms 采样峰值是下界。基线为预热后推理前，增量为峰值减基线。

Torch allocated/reserved 仅覆盖 PyTorch 分配器，不能代表 ORT/TRT 引擎、上下文的总显存。引擎加载显存单列在 JSON loading_memory，不充当推理峰值；CPU/不可测字段为 null。

PyTorch 性能来自对应架构的 FP32 profile；准确率来自本实验选中的 last/best 权重。验证流程计时包括读盘、解码与各张验证图，不能与预加载纯执行直接比较。

延迟仅表示测量设备上的结果，Jetson 型号未定。历史报告若未记录计时范围或推理显存，不补造数值。
# 表 13 导出与量化结果（验证集）

| 模型 | 精度 | AP50:95 | AP50 | 相对 FP32 | porosity | undercut | weld | 未用 INT8 层数 | 引擎 MiB | FP32 一致性 |
|---|---|---|---|---|---|---|---|---|---|---|
| RT-DETR-R50 + 官方增强 (A6_s42) | PyTorch FP32 | 49.71 | 71.11 | — | 14.78 | 94.63 | 95.98 | — | — | reference |
|  | ONNX Runtime FP32 | 49.71 | 71.12 | -0.00 | 14.77 | 94.50 | 96.00 | — | — | passed |
|  | TRT FP32 | 49.70 | 71.12 | -0.01 | 14.80 | 94.50 | 95.98 | — | 216.17 | passed |
|  | TRT FP16 | 49.40 | 70.81 | -0.31 | 14.33 | 94.38 | 96.09 | — | 89.00 | passed |
|  | TRT INT8 | 49.64 | 70.91 | -0.07 | 14.43 | 94.22 | 95.64 | 181 | 58.36 | passed |
| YOLO26-n (diagnostics/A3_b6_e300_s42) | PyTorch FP32 | 45.79 | 69.79 | — | 12.54 | 84.24 | 83.91 | — | — | reference |
|  | ONNX Runtime FP32 | 45.76 | 69.76 | -0.02 | 12.54 | 84.22 | 83.94 | — | — | passed |
|  | TRT FP32 | 45.78 | 69.78 | -0.01 | 12.55 | 84.26 | 83.94 | — | 16.74 | passed |
|  | TRT FP16 | 45.68 | 69.76 | -0.11 | 12.38 | 83.90 | 83.96 | — | 8.91 | passed |
|  | TRT INT8 | 40.11 | 59.11 | -5.68 | 3.45 | 73.65 | 79.80 | 60 | 8.55 | passed |

| 模型 | 导出损失 FP32→FP16 | 量化损失 FP16→INT8 | 后端变化 ORT FP32→TRT FP32 | 精度损失 TRT FP32→FP16 |
|---|---|---|---|---|
| A6_s42 | 0.31 | -0.24 | -0.00 | 0.30 |
| diagnostics/A3_b6_e300_s42 | 0.11 | 5.57 | +0.01 | 0.10 |

## 推理性能

| 实验 | 后端 | 计时范围 | 均值 ms | P95 ms | FPS | NVML 基线 MiB | NVML 峰值 MiB | NVML 增量 MiB | Torch allocated 峰值 MiB | Torch reserved 峰值 MiB | 计时样本 | NVML 样本 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A6_s42 | ONNX Runtime FP32 | pure execution | 18.29 | 18.39 | 54.69 | 1516.00 | 1516.00 | 0.00 | — | — | 300 | 1036 |
| A6_s42 | ONNX Runtime FP32 | H2D + execute + D2H | 20.88 | 24.33 | 47.90 | 1516.00 | 1516.00 | 0.00 | — | — | 300 | 1179 |
| A6_s42 | ONNX Runtime FP32 | decode + preprocess + inference + postprocess | 126.33 | 179.07 | 7.92 | 1452.00 | 1452.00 | 0.00 | — | — | 349 | 8145 |
| A6_s42 | TRT FP32 | pure execution | 11.26 | 11.42 | 88.81 | 1242.00 | 1242.00 | 0.00 | 18.76 | 22.00 | 300 | 632 |
| A6_s42 | TRT FP32 | H2D + execute + D2H | 12.23 | 12.36 | 81.76 | 1242.00 | 1242.00 | 0.00 | 18.76 | 22.00 | 300 | 690 |
| A6_s42 | TRT FP32 | decode + preprocess + inference + postprocess | 127.56 | 178.56 | 7.84 | 1242.00 | 1242.00 | 0.00 | 18.76 | 22.00 | 349 | 8199 |
| A6_s42 | TRT FP16 | pure execution | 3.67 | 3.73 | 272.17 | 814.00 | 814.00 | 0.00 | 18.76 | 22.00 | 300 | 208 |
| A6_s42 | TRT FP16 | H2D + execute + D2H | 4.77 | 4.81 | 209.65 | 814.00 | 814.00 | 0.00 | 18.76 | 22.00 | 300 | 268 |
| A6_s42 | TRT FP16 | decode + preprocess + inference + postprocess | 111.38 | 161.98 | 8.98 | 814.00 | 814.00 | 0.00 | 18.76 | 22.00 | 349 | 7141 |
| A6_s42 | TRT INT8 | pure execution | 2.50 | 2.51 | 400.10 | 724.00 | 724.00 | 0.00 | 18.76 | 22.00 | 300 | 143 |
| A6_s42 | TRT INT8 | H2D + execute + D2H | 3.66 | 3.70 | 272.91 | 724.00 | 724.00 | 0.00 | 18.76 | 22.00 | 300 | 206 |
| A6_s42 | TRT INT8 | decode + preprocess + inference + postprocess | 107.01 | 157.29 | 9.34 | 724.00 | 724.00 | 0.00 | 18.76 | 22.00 | 349 | 6873 |
| diagnostics/A3_b6_e300_s42 | ONNX Runtime FP32 | pure execution | 2.79 | 3.01 | 358.93 | 1016.00 | 1016.00 | 0.00 | — | — | 300 | 157 |
| diagnostics/A3_b6_e300_s42 | ONNX Runtime FP32 | H2D + execute + D2H | 3.77 | 3.79 | 265.52 | 1016.00 | 1016.00 | 0.00 | — | — | 300 | 212 |
| diagnostics/A3_b6_e300_s42 | ONNX Runtime FP32 | decode + preprocess + inference + postprocess | 66.53 | 95.32 | 15.03 | 952.00 | 952.00 | 0.00 | — | — | 349 | 4332 |
| diagnostics/A3_b6_e300_s42 | TRT FP32 | pure execution | 1.69 | 1.82 | 590.45 | 530.00 | 530.00 | 0.00 | 18.76 | 22.00 | 300 | 95 |
| diagnostics/A3_b6_e300_s42 | TRT FP32 | H2D + execute + D2H | 2.74 | 2.78 | 364.46 | 530.00 | 530.00 | 0.00 | 18.76 | 22.00 | 300 | 156 |
| diagnostics/A3_b6_e300_s42 | TRT FP32 | decode + preprocess + inference + postprocess | 65.09 | 92.68 | 15.36 | 530.00 | 530.00 | 0.00 | 18.76 | 22.00 | 349 | 4227 |
| diagnostics/A3_b6_e300_s42 | TRT FP16 | pure execution | 0.97 | 1.02 | 1034.60 | 542.00 | 542.00 | 0.00 | 18.76 | 22.00 | 300 | 56 |
| diagnostics/A3_b6_e300_s42 | TRT FP16 | H2D + execute + D2H | 2.02 | 2.08 | 495.81 | 542.00 | 542.00 | 0.00 | 18.76 | 22.00 | 300 | 114 |
| diagnostics/A3_b6_e300_s42 | TRT FP16 | decode + preprocess + inference + postprocess | 64.07 | 91.93 | 15.61 | 542.00 | 542.00 | 0.00 | 18.76 | 22.00 | 349 | 4152 |
| diagnostics/A3_b6_e300_s42 | TRT INT8 | pure execution | 0.85 | 0.88 | 1176.30 | 468.00 | 468.00 | 0.00 | 18.76 | 22.00 | 300 | 47 |
| diagnostics/A3_b6_e300_s42 | TRT INT8 | H2D + execute + D2H | 1.90 | 1.94 | 525.16 | 468.00 | 468.00 | 0.00 | 18.76 | 22.00 | 300 | 107 |
| diagnostics/A3_b6_e300_s42 | TRT INT8 | decode + preprocess + inference + postprocess | 63.77 | 91.31 | 15.68 | 468.00 | 468.00 | 0.00 | 18.76 | 22.00 | 349 | 4150 |

FPS = batch × 1000 / 平均同步延迟；P95 使用线性分位数。纯执行先把输入和输出缓冲放到设备上；传输计时另含 H2D/D2H。

NVML 只采样本进程 PID，数值为该 PID 各物理 GPU 显存之和；5 ms 采样峰值是下界。基线为预热后推理前，增量为峰值减基线。

Torch allocated/reserved 仅覆盖 PyTorch 分配器，不能代表 ORT/TRT 引擎、上下文的总显存。引擎加载显存单列在 JSON loading_memory，不充当推理峰值；CPU/不可测字段为 null。

PyTorch 性能来自对应架构的 FP32 profile；准确率来自本实验选中的 last/best 权重。验证流程计时包括读盘、解码与各张验证图，不能与预加载纯执行直接比较。

延迟仅表示测量设备上的结果，Jetson 型号未定。历史报告若未记录计时范围或推理显存，不补造数值。
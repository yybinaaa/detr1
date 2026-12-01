# #186 输入量化假设检验

固定原始 ONNX、校准缓存及划分。ORT 模拟保持模型 FP32，TensorRT 变体只删网络输入的尺度。

ORT 完成 27/27，输入变体完成 3/3。NEU ORT none 对照门通过。对照门要求同种子 TRT FP16 的 AP50:95 绝对差 ≤0.2 个百分点。

| 模型 | ORT 模式 | 三种子平均 AP50:95 (%) | 相对 none 掉点 (pp) |
|---|---|---:|---:|
| NEU-KDG18 | none | 45.097 | — |
| NEU-KDG18 | int8-unsigned | 44.905 | +0.192 |
| NEU-KDG18 | int8-signed | 44.958 | +0.139 |
| LW-KDG18 | none | 28.462 | — |
| LW-KDG18 | int8-unsigned | 28.347 | +0.115 |
| LW-KDG18 | int8-signed | 28.436 | +0.026 |
| KDG18 | none | 50.558 | — |
| KDG18 | int8-unsigned | 50.443 | +0.115 |
| KDG18 | int8-signed | 50.550 | +0.008 |

逐种子 AP、输入尺度、缓存和实际格式，以及三种子判据见 summary.json。

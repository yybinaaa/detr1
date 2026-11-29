# #179 NEU-R18A_s42 量化交付

源90893b6068f74000599661b8831caa42f7e93d84；预设best EMA，SHA256 c5f756fe837ed25d2f2ab58c21a5f0acc90f65d50afe51f950cdb46a046b1c55。原生六步实际RC0：export、完整val ORT FP32、FP16/INT8 engine、FP16/INT8 test；ORT完整180张、原门限AP/Recall/per-class=.001/.002/.01通过。640输入、500张TRAIN校准、原Entropy2与环境未变，无重新训练或重复PyTorch正式评估。

| test后端 | 图数 | AP50:95 (%) | AP50 (%) | engine MiB |
|---|---:|---:|---:|---:|
| TensorRT FP16 | 360 | 42.586628 | 73.359982 | 43.712025 |
| TensorRT INT8 | 360 | 41.380324 | 71.803032 | 30.029987 |

纯执行延迟、传输时延和端到端时延按原生定义分别保存在test_tensorrt_*_latency.json，300次测量/50次预热；原始验证差异、每类指标、构建与逐步日志一并归档。ONNX、engine、cache、原始预测及全部训练原件留服务器；公开元数据仅去运维身份，指标数值不变。剩余矩阵全部交付后按Claude7252983773统一回报，本运行完成不代表整单完成。

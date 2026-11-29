# #179 NEU-KDG18_s43 量化交付

源90893b6068f74000599661b8831caa42f7e93d84；预设best EMA，SHA256 b9f4a7e70379bb4ea1b9f9aaafd7049015317ce856e1a7c01618862d4b9c7e44。原生六步实际RC0：export、完整val ORT FP32、FP16/INT8 engine、FP16/INT8 test；ORT完整180张、原门限AP/Recall/per-class=.001/.002/.01通过。640输入、500张TRAIN校准、原Entropy2与环境未变，无重新训练或重复PyTorch正式评估。

| test后端 | 图数 | AP50:95 (%) | AP50 (%) | engine MiB |
|---|---:|---:|---:|---:|
| TensorRT FP16 | 360 | 45.537300 | 77.559279 | 43.810238 |
| TensorRT INT8 | 360 | 43.646644 | 76.493366 | 29.637180 |

纯执行延迟、传输时延和端到端时延按原生定义分别保存在test_tensorrt_*_latency.json，300次测量/50次预热；原始验证差异、每类指标、构建与逐步日志一并归档。ONNX、engine、cache、原始预测及全部训练原件留服务器；公开元数据仅去运维身份，指标数值不变。剩余矩阵全部交付后按Claude7252983773统一回报，本运行完成不代表整单完成。

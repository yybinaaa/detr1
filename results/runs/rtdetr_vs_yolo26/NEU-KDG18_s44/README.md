本运行已按明确修订完成量化，见[完整量化及原失败记录](quant/README.md)。<!-- issue179-revised-quant-delivered -->

以下为原训练与首次量化交接的历史记录。

本运行量化在完整val的ONNX FP32校验处按原协议停止，见[原始差异与日志](quant/README.md)。<!-- issue179-quant-fp32-failed -->

以下为原训练交付记录。

# #179 公开集学生训练：NEU-KDG18_s44

执行源码 90893b6068f74000599661b8831caa42f7e93d84；neu_det，R18、官方增强、640、seed44、batch6/effective6、120轮/lr_drop100、20轮早停。train/best val/best test三步原生RC0，实际89轮、best69，checkpoint严格回读通过。

| 独立评估 | 图数 | AP50:95 (%) | AP50 (%) |
|---|---:|---:|---:|
| best val | 180 | 50.140224 | 81.769835 |
| best test | 360 | 45.729403 | 76.591221 |

训练best轮AP50:95=50.150016%，与上表独立评估分开记录。训练耗时2380.264880秒，PyTorch峰值allocated/reserved 3309.177246/3770.000000MiB，NVML采样峰值4710.000000MiB。best.pth SHA256：`4eab5d83ab212c84fe3f915ac454fe44430f7788aef4508bc3255db6d9236bf1`。

查询蒸馏沿用原KDG18配方，老师NEU-A6 seed42 best，SHA256 `f56059bf28def079c6c0f52a78a8111dbd2b4ce75ef4250e9f57f6d9ea04de45`，由90893b6固定。

本提交只归档训练和best评估；该运行阶段6量化仍待执行，三种子与最终结论待完整矩阵。沿用原生autogit collect/copy_log，仅归档小结果；权重、原始预测和数据保留服务器。公开worker CPU字典键匿名化保留每个数值与总值，私有原件不改；源/发布SHA及转换见delivery_verification.json。按#179不运行weld-only recorder/catalog。按Claude评论7252983773，剩余运行全部完成后统一回报汇总，中间不逐运行成功评论。

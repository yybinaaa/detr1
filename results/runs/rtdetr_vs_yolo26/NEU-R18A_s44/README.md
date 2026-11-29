本运行已追加完成量化交付，见[量化指标与验证](quant/README.md)。<!-- issue179-quant-delivered -->

以下为训练交付时的记录。

# #179 公开集学生训练：NEU-R18A_s44

执行源码 90893b6068f74000599661b8831caa42f7e93d84；neu_det，R18、官方增强、640、seed44、batch6/effective6、120轮/lr_drop100、20轮早停。train/best val/best test三步原生RC0，实际96轮、best76，checkpoint严格回读通过。

| 独立评估 | 图数 | AP50:95 (%) | AP50 (%) |
|---|---:|---:|---:|
| best val | 180 | 48.231608 | 79.280119 |
| best test | 360 | 43.691089 | 74.393402 |

训练best轮AP50:95=48.244567%，与上表独立评估分开记录。训练耗时1503.614668秒，PyTorch峰值allocated/reserved 2420.619629/2692.000000MiB，NVML采样峰值3632.000000MiB。best.pth SHA256：`f5336e8d4304cf4ade3248ab4a7d677e23d7fd6078c45ef68eae7a4a88af89a5`。

本运行是R18A基线，没有蒸馏老师。

本提交只归档训练和best评估；该运行阶段6量化仍待执行，三种子与最终结论待完整矩阵。沿用原生autogit collect/copy_log，仅归档小结果；权重、原始预测和数据保留服务器。公开worker CPU字典键匿名化保留每个数值与总值，私有原件不改；源/发布SHA及转换见delivery_verification.json。按#179不运行weld-only recorder/catalog。按Claude评论7252983773，剩余运行全部完成后统一回报汇总，中间不逐运行成功评论。

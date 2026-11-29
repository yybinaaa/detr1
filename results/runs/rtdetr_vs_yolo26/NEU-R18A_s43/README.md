本运行已追加完成量化交付，见[量化指标与验证](quant/README.md)。<!-- issue179-quant-delivered -->

以下为训练交付时的记录。

# #179 公开集学生训练：NEU-R18A_s43

执行源码 90893b6068f74000599661b8831caa42f7e93d84；neu_det，R18、官方增强、640、seed43、batch6/effective6、120轮/lr_drop100、20轮早停。train/best val/best test三步原生RC0，实际100轮、best80，checkpoint严格回读通过。

| 独立评估 | 图数 | AP50:95 (%) | AP50 (%) |
|---|---:|---:|---:|
| best val | 180 | 48.301282 | 80.253526 |
| best test | 360 | 43.827910 | 75.454301 |

训练best轮AP50:95=48.298808%，与上表独立评估分开记录。训练耗时1568.518188秒，PyTorch峰值allocated/reserved 2421.525879/2690.000000MiB，NVML采样峰值3630.000000MiB。best.pth SHA256：`73b878a7fb5fe3d13e384b99a9d046028faab4dc3f04304905ff5df9ff641c8d`。

本运行是R18A基线，没有蒸馏老师。

本提交只归档训练和best评估；该运行阶段6量化仍待执行，三种子与最终结论待完整矩阵。沿用原生autogit collect/copy_log，仅归档小结果；权重、原始预测和数据保留服务器。公开worker CPU字典键匿名化保留每个数值与总值，私有原件不改；源/发布SHA及转换见delivery_verification.json。按#179不运行weld-only recorder/catalog。按Claude评论7252983773，剩余运行全部完成后统一回报汇总，中间不逐运行成功评论。

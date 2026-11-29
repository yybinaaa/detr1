本运行已追加完成量化交付，见[量化指标与验证](quant/README.md)。<!-- issue179-quant-delivered -->

以下为训练交付时的记录。

# #179 公开集学生训练：NEU-R18A_s42

执行源码 90893b6068f74000599661b8831caa42f7e93d84；neu_det，R18、官方增强、640、seed42、batch6/effective6、120轮/lr_drop100、20轮早停。train/best val/best test三步原生RC0，实际56轮、best36，checkpoint严格回读通过。

| 独立评估 | 图数 | AP50:95 (%) | AP50 (%) |
|---|---:|---:|---:|
| best val | 180 | 46.849792 | 77.046979 |
| best test | 360 | 42.579034 | 73.146956 |

训练best轮AP50:95=46.858700%，与上表独立评估分开记录。训练耗时874.385716秒，PyTorch峰值allocated/reserved 2421.650391/2690.000000MiB，NVML采样峰值3630.000000MiB。best.pth SHA256：`c5f756fe837ed25d2f2ab58c21a5f0acc90f65d50afe51f950cdb46a046b1c55`。

本运行是R18A基线，没有蒸馏老师。

本提交只归档训练和best评估；该运行阶段6量化仍待执行，三种子与最终结论待完整矩阵。沿用原生autogit collect/copy_log，仅归档小结果；权重、原始预测和数据保留服务器。公开worker CPU字典键匿名化保留每个数值与总值，私有原件不改；源/发布SHA及转换见delivery_verification.json。按#179不运行weld-only recorder/catalog。按Claude评论7252983773，剩余运行全部完成后统一回报汇总，中间不逐运行成功评论。

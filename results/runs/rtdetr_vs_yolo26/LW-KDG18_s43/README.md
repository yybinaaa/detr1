本运行已追加完成量化交付，见[量化指标与验证](quant/README.md)。<!-- issue179-quant-delivered -->

以下为训练交付时的记录。

# #179 公开集学生训练：LW-KDG18_s43

执行源码 90893b6068f74000599661b8831caa42f7e93d84；lohi_weld，R18、官方增强、640、seed43、batch6/effective6、120轮/lr_drop100、20轮早停。train/best val/best test三步原生RC0，实际67轮、best47，checkpoint严格回读通过。

| 独立评估 | 图数 | AP50:95 (%) | AP50 (%) |
|---|---:|---:|---:|
| best val | 484 | 27.229565 | 65.328024 |
| best test | 605 | 28.596744 | 66.013673 |

训练best轮AP50:95=27.231562%，与上表独立评估分开记录。训练耗时2922.464414秒，PyTorch峰值allocated/reserved 3311.622070/3762.000000MiB，NVML采样峰值4702.000000MiB。best.pth SHA256：`c8df881d8078f6aa4cac184fbf452d1aa61a5ae5d096bc8d398659d827fa1d0e`。

查询蒸馏沿用原KDG18配方，老师LW-A6 seed42 best，SHA256 `6528354e9ed62d71c93a0cd6fe9902d5d1bffb748db23fda6c0daf00f86c5ce1`，由90893b6固定。

本提交只归档训练和best评估；该运行阶段6量化仍待执行，三种子与最终结论待完整矩阵。沿用原生autogit collect/copy_log，仅归档小结果；权重、原始预测和数据保留服务器。公开worker CPU字典键匿名化保留每个数值与总值，私有原件不改；源/发布SHA及转换见delivery_verification.json。按#179不运行weld-only recorder/catalog。按Claude评论7252983773，剩余运行全部完成后统一回报汇总，中间不逐运行成功评论。

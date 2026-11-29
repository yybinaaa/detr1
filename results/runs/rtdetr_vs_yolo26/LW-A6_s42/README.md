# #179 LoHi-WELD 老师：LW-A6 seed 42

执行源码 180730f9419798f0b7c754ad86afbf8ff3487829；R50、官方增强、640、seed42、batch6/effective6、120轮/lr_drop100、20轮早停，LoHi-WELD作者fold0与固定test。train、best val、best test三步原生RC0；实际46轮、best26，checkpoint严格回读通过。

| 评估 | 图数 | AP50:95 (%) | AP50 (%) |
|---|---:|---:|---:|
| best val | 484 | 27.074270 | 64.864479 |
| best test | 605 | 27.924356 | 66.038677 |

训练best轮AP50:95=27.073760%，与上表独立best评估分开记录。训练耗时2239.232985秒，PyTorch峰值allocated 5342.779297MiB、reserved 6060.000000MiB，NVML采样峰值7000.000000MiB。

best.pth SHA256：`6528354e9ed62d71c93a0cd6fe9902d5d1bffb748db23fda6c0daf00f86c5ce1`。两老师交付后按#179单独固定到KDG18配置；本提交只归档这一老师，未运行老师量化，也未完成整个矩阵，不作蒸馏或多种子结论。

沿用原生autogit collect/copy_log，仅归档小结果与说明；权重、原始预测和数据保留服务器。公开副本的worker CPU字典键匿名化，保留每个数值及总值，私有原件未改；转换及源/发布SHA见delivery_verification.json。按#179跳过仅适用私有六类焊缝的recorder/catalog。

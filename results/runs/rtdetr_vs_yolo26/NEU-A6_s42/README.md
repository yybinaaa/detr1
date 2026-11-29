# #179 NEU-DET 老师：NEU-A6 seed 42

执行源码 180730f9419798f0b7c754ad86afbf8ff3487829；R50、官方增强、640、seed42、batch6/effective6、120轮/lr_drop100、20轮早停，NEU-DET每类seed0的70/10/20固定划分。train、best val、best test三步原生RC0；实际63轮、best43，checkpoint严格回读通过。

| 评估 | 图数 | AP50:95 (%) | AP50 (%) |
|---|---:|---:|---:|
| best val | 180 | 50.481266 | 81.789081 |
| best test | 360 | 44.129098 | 76.908792 |

训练best轮AP50:95=50.446214%，与上表独立best评估分开记录。训练耗时1883.288425秒，PyTorch峰值allocated 5344.423828MiB、reserved 6072.000000MiB，NVML采样峰值7012.000000MiB。

best.pth SHA256：`f56059bf28def079c6c0f52a78a8111dbd2b4ce75ef4250e9f57f6d9ea04de45`。两老师交付后按#179单独固定到KDG18配置；本提交只归档NEU老师，LoHi老师已在97b1e06归档，未运行老师量化，也未完成整个矩阵，不作蒸馏或多种子结论。

沿用原生autogit collect/copy_log，仅归档小结果与说明；权重、原始预测和数据保留服务器。公开副本的worker CPU字典键匿名化，保留每个数值及总值，私有原件未改；转换及源/发布SHA见delivery_verification.json。按#179跳过仅适用私有六类焊缝的recorder/catalog。

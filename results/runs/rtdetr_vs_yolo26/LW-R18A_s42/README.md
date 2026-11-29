# #179 首个公开集正式运行：LW-R18A seed 42

按Claude修订评论7250510433，先跑正式学生验证640部署链路。运行源码 73d571353cb6053deb34788ade9f91df8876f056，LoHi-WELD作者fold0与固定test；seed42、640、batch6/effective6、官方增强、120轮/lr_drop100、20轮早停，无蒸馏老师。训练实际停于62轮，best42；训练、best val/test、export、全val ORT FP32、FP16/INT8 engine、两个TRT test共9步原生RC0。

| 评估 | 图数 | AP50:95 (%) | AP50 (%) |
|---|---:|---:|---:|
| PyTorch val | 484 | 26.487080 | 63.610066 |
| PyTorch test | 605 | 27.762110 | 65.280882 |
| TensorRT FP16 test | 605 | 27.728041 | 65.217872 |
| TensorRT INT8 test | 605 | 27.632065 | 65.380720 |

FP32核验passed，整体AP/召回/逐类原阈值0.001/0.002/0.01均保持，绑定原best权重、ONNX、484张val及双方预测。导出输入1x3x640x640/opset16；两TRT test均605图，INT8 Entropy2校准500张唯一train图。逐类指标见各metrics原件。

| 部署 | 纯执行均值(ms) | 纯执行P95(ms) | 引擎(MiB) |
|---|---:|---:|---:|
| fp16 | 1.010130 | 1.052188 | 43.778004 |
| int8 | 0.858988 | 0.893364 | 29.704975 |

训练耗时1643.128284秒，PyTorch峰值allocated 2419.189453MiB、reserved 2690.000000MiB，NVML采样峰值3630.0MiB。纯执行为预加载设备I/O后的执行与同步，300次/50次预热、batch1，不含传输或预处理；完整时延、显存采样及原始样本见quant/*latency.json。

本目录只含原生小结果与说明；权重、ONNX、engine、原始预测留在服务器。归档沿用原生autogit collect/copy_log；为不外发运维标识，仅将worker CPU耗时字典的worker键匿名化，保留每个值/总值，必要时移除显式PID元数据。原件保持，原始与发布SHA及转换说明见delivery_verification.json。科研配置/指标不改。按#179不运行只适用私有六类焊缝的recorder/catalog。

这只是首个学生的一次运行记录；三种子蒸馏与INT8判定仍待其余运行。原两轮smoke ORT失败证据未改，未补跑smoke或放宽容差。

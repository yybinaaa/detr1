# #179 NEU-KDG18_s44 修订后量化交付

原固定逐类1pp门失败（eacbca5）；Claude评论7264855718明确修订逐类召回上限为 max(0.01,1/n)，只影响 AR100/AR50@100。新源 ed52749ec810801dc9a8b6a03fd0098f29830624 单元16项全通过；原best EMA69和export复用，五步续接实际RC0。新完整180张val核对通过；整体AP/Recall=.001/.002、逐类AP=.01和科研性能验收未变。原失败JSON、指标、日志及README均保留，不能将原门写成通过。

| test后端 | 图数 | AP50:95 (%) | AP50 (%) | engine MiB |
|---|---:|---:|---:|---:|
| TensorRT FP16 | 360 | 45.607459 | 76.510961 | 43.740749 |
| TensorRT INT8 | 360 | 43.708074 | 76.058880 | 29.679432 |

仍用640输入、500张冻结TRAIN校准、原Entropy2与现有环境；300次纯执行测量、50次预热，完整延迟样本在test_tensorrt_*_latency.json。无重新训练/重复PyTorch正式test/重复export；原始预测、ONNX、engine、cache留服务器。首次U启动缺忽略的split_manifest，在推理前预检退出，已原样保留私有控制证据；新隔离源只补入原冻结manifest/calib字节并验证全部划分，不重新生成。完整issue汇总另行统一回报，本条目交付不表示科研近无损判据通过。

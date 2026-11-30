# #180 修订后 NEU-DET INT8 分段定位

旧方案的对照失败保留在 df7a550。修订 80a4972 改用独立过滤缓存。审计逐条比较源缓存，保留项的尺度字节一致，核对所请求各段移除数和 Missing scale 日志。

执行源 80a49727ac0ca0a2bb1388bb6f6eb41c7cc9992a。复用 #179 同种子 best EMA 的 ONNX、通过的完整 FP32 核对、FP16/INT8 基线和校准缓存。控制器退出码 1，完成 0/25 个变体。命令与实际耗时见 [summary.json](summary.json)。

seed 42 修订对照在 TensorRT 构建阶段退出（RC 1），没有生成引擎、test 指标或启动 24 项矩阵。IBuilder::buildSerializedNetwork: Error Code 10: Internal Error (Could not find any implementation for node /model/encoder/lateral_convs.0/conv/Conv + PWN(PWN(/model/encoder/lateral_convs.0/act/Sigmoid), PWN(/model/encoder/lateral_convs.0/act/Mul)). In computeCosts at optimizer/common/tactic/optimizer.cpp:4115)。原校准缓存及 #179 输入哈希复核通过。见 [构建失败诊断](failure_diagnostic.json)、[构建日志](00_s42_int8_fp16-backbone-encoder-decoder-heads_build.log) 和 [回执](summary.json)。

引擎、权重、校准缓存和逐框预测留存于服务器。公开集按 #180 豁免 paper-experiment-recorder。

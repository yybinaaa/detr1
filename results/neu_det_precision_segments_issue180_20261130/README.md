# #180 NEU-DET INT8 分段定位

执行源 b72ad48f4434910c6efc1ce5cabcc38c5363f588。复用 #179 同种子 best EMA 的 ONNX、通过的完整 FP32 核对、FP16/INT8 基线和校准缓存。控制器退出码 2，完成 1/25 个变体。命令与实际耗时见 [summary.json](summary.json)。

## seed 42 对照门

- 四个命名段的 INT8 层都为零：未通过。
- 原校准缓存复用且字节哈希一致：通过。
- 完整 360 张 test 的 AP50:95 为 44.232837%，原 FP16 为 44.101056%，差 +0.131780 pp。绝对差 ≤0.10 pp：未通过。

[对照构建原生记录](variants/s42/int8_fp16-backbone-encoder-decoder-heads/int8_fp16-backbone-encoder-decoder-heads_build.json)。

按预设在对照处停止，后续 24 个变体未启动。当前结果不足以定位各段对 INT8 精度损失的贡献。

A 为单段保留 FP16，B 为仅所列段使用 INT8。分段层数写为 INT8 层数/总层数，R 按同种子的 FP16 和 INT8 基线计算。

| 种子 | 组 | 段 | AP50:95 / AP50 (%) | ΔINT8 / ΔFP16 (pp) | R | MiB | 纯执行均值 / P95 (ms) | Backbone / Encoder / Decoder / Heads / Mixed / None |
|---:|---|---|---:|---:|---:|---:|---:|---|
| 42 | control | 四段 | 44.232837 / 76.761918 | +1.333666 / +0.131780 | 1.109645 | 41.683552 | 1.019061 / 1.066348 | 0/28 / 37/59 / 3/39 / 0/10 / — / 0/105 |

请求 FP16 仍出现 INT8 的变体：s42 int8_fp16-backbone-encoder-decoder-heads（encoder, decoder）。

引擎、权重、校准缓存和逐框预测留存于服务器。公开集按 #180 豁免 paper-experiment-recorder。

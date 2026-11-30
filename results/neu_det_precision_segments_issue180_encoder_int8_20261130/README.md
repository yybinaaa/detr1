# #180 编码器保持 INT8 的 NEU-DET 分段量化

执行源 9c3280f29979fec82e9f163ca6ce40c121a40a1b，遵循 [对照 C 与 21 项矩阵修订](https://github.com/yybinaaa/detr1/issues/180#issuecomment-7268998769)。

复用 #179 同种子 best EMA 的 ONNX、通过的 FP32 核对、FP16/INT8 基线和 Entropy2 校准缓存。两个 CPU 测试模块共 20 项通过，执行前后校验了原始文件。

seed 42 对照 C 未通过。共尝试 1/21 项，完整评估 0 项。受保护三段须均未观测到 INT8 层，且复用原缓存。对照 C 的 AP 只记录。

A 组仅保留所列段为 FP16。B 组允许所列段和编码器使用 INT8，另两段保留 FP16。C 为骨干、解码器、检测头三段保留 FP16。

[完整数据](summary.json) / [逐项 CSV](variants.csv) / [旧融合节点 CPU 检查与构建诊断](previous_fusion_diagnostic.json)

| 种子 | 组 | 目标段 | AP50:95 / AP50 (%) | ΔINT8 / ΔFP16 (pp) | R | MiB | 纯执行均值 / P95 (ms) | 骨干 / 编码器 / 解码器 / 头 / Mixed（INT8/总数） |
|---:|---|---|---:|---:|---:|---:|---:|---|
| 42 | C | 三段 | [未完成评估](variants/s42/int8_fp16-backbone-decoder-heads/build.log) | — | — | — | — | — |

- seed 42 C 的精度或缓存校验失败。分段 INT8 计数为 {'backbone': {'layers': 28, 'int8': 0}, 'none': {'layers': 107, 'int8': 0}, 'encoder': {'layers': 46, 'int8': 40}, 'decoder': {'layers': 37, 'int8': 3}, 'heads': {'layers': 10, 'int8': 0}}，缓存复用=True。

引擎、权重、缓存与逐框预测留存在服务器。

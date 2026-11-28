# 结构化剪枝与蒸馏恢复（论文贡献二的“减脂”部分）

目的：INT8 量化只让引擎从 118 MiB 降到 33 MiB；精度损失约 0.3，QAT 补不回来（#165）。剪枝直接减少参数和计算量，再用蒸馏把精度拉回来，然后照常做 INT8。

## 方法（`prune.py`）

- **剪哪里**：只剪每个块内部的通道，残差相加、拼接、编码器隐藏宽度（256）和 Transformer 维度都不动。
  - 主干的 8 个 BasicBlock：`branch2a` 的输出通道，也就是 `branch2b` 的输入。
  - 编码器的 4 个 CSPRepLayer：隐藏通道，包括 `conv1`、`conv2` 的输出，每个 RepVGG 瓶颈的输入、输出（两个分支），以及 `conv3` 的输入。
- **按什么剪**：按 BN 缩放系数的绝对值 |γ|（network slimming，Liu 等，ICCV 2017）。CSPRepLayer 的一个通道按它所在的 8 个 BN 的 |γ| 打分，每个 BN 先除以自身的 |γ| 均值，再求和。
- **剪多少**：每组保留同样比例（`prune.keep`），取 8 的倍数，保留分数最高的通道，保持原顺序。
- **起点与恢复训练**：从 KDG18 seed 42 的 best EMA（SHA256 已登记）出发，先剪枝，再按 KDG18 的配方恢复训练：120 轮、lr_drop 100、20 轮早停，按 best 比较。
- **剪枝发生在哪一步**：在训练入口加载 COCO 权重的那一步完成，此时优化器和 EMA 还没建，剪完写出 `experiment_config/prune_plan.json`。之后续训、评估、导出、测速和 INT8 引擎，都按这份计划重建剪枝后的结构，再严格加载权重。

## 条目（seed 42）

| 条目 | 保留 | 恢复训练 | 作用 |
|---|---|---|---|
| `PR18-K50` | 50% | KDG18 的 A6 查询蒸馏 | 主行 |
| `PR18-K25` | 25% | 同上 | 高剪枝率点，给出精度与体积的取舍 |
| `PR18-N50` | 50% | 只用检测损失 | 蒸馏在恢复中的作用 |

参照（已归档）：KDG18 s42 best 50.97；R18A 三种子 49.64 ± 0.14；KDG18 INT8 50.66（s42）。

## 预注册判定（单种子，按 best）

1. **剪枝后仍优于完整 R18**：`PR18-K50` ≥ 49.64 + 0.30 = 49.94。
2. **与未剪枝的蒸馏学生分不出**：`PR18-K50` − 50.97 ≥ −0.45（单种子配对噪声约 0.45）；否则如实写损失多少。
3. **蒸馏的恢复作用**：`PR18-K50` − `PR18-N50` ≥ +0.30 为有效，≤ −0.30 为变差，其余为无差别。
4. `PR18-K25` 只描述性报告，不另设门槛。
5. 第 1 条通过时，另开任务给 `PR18-K50` 补 seed 43、44（起点用 KDG18_s43、s44）供论文主表使用；不通过就不补。

每个条目都报告：参数量、GFLOPs、PyTorch 纯前向时延（`run.sh benchmark`）、TensorRT FP16 / INT8 的 AP、纯推理时延、引擎 MiB 和进程显存（与 #151 同一套流程）。

## 每个运行的命令

```bash
E=PR18-K50   # 依次 PR18-K50、PR18-N50、PR18-K25
bash rtdetr_vs_yolo26/run.sh train $E --seed 42
bash rtdetr_vs_yolo26/run.sh evaluate $E --seed 42 --weights best
bash rtdetr_vs_yolo26/run.sh evaluate $E --seed 42 --weights last   # 只作对照
bash rtdetr_vs_yolo26/run.sh benchmark --exp $E --seed 42 --weights best
bash rtdetr_vs_yolo26/run.sh export $E --seed 42 --weights best
bash rtdetr_vs_yolo26/run.sh quant-eval $E --seed 42 --backend onnxruntime --precision fp32
bash rtdetr_vs_yolo26/run.sh engine $E --seed 42 --precision fp16
bash rtdetr_vs_yolo26/run.sh engine $E --seed 42 --precision int8
bash rtdetr_vs_yolo26/run.sh quant-eval $E --seed 42 --backend tensorrt --precision fp16
bash rtdetr_vs_yolo26/run.sh quant-eval $E --seed 42 --backend tensorrt --precision int8
```

剪枝后的模型不带 Q/DQ，走普通的 ORT FP32 校验和 Entropy2 校准，与 #151 相同。

## 调整（2026-11-28）

`PR18-K50` 的结果（`eb6cd28`）：best 48.99，比 KDG18 s42 低 1.98，比 R18A 三种子均值低 0.65。第 1 条判据未过，第 2 条为有损，所以不补种子。

部署收益也很小：INT8 引擎 26.0 MiB（KDG18 33.5），纯推理 1.33 ms（1.42），进程显存 652 MiB（658）。用户把取舍交给 Claude 后，在 `PR18-K25` 开始之前取消了这一组：保留 25% 只会更差，对“显存更小”的目的没有帮助，可以省约 3 GPU 小时。`PR18-N50` 照常完成，作为剪枝恢复中的蒸馏消融，第 3 条判据照算。

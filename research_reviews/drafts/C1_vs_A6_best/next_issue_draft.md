# 下一轮 issue 草案：A6 以 1600 输入重新训练（编号暂定 S2）

> 草案，未开 issue。需要用户先在决策卡片上确认方向；代码改动合并后，再按“服务器任务”模板开 issue。

## 背景与先验证据

- A6 上已试的三个方向都和 A6 打平：S1600/S1920 只放大推理尺寸、D1/D2 换 D-FINE-L、C1 换 MAL 损失（见 [C1 分析稿](review.md) 与 `results/improvements/README.md`）。
- 最弱的类是气孔（AP50:95 约 13.9）和飞溅（约 14.5）。A6 的气孔里有 28% 小于 8 px（1280 口径，460/1636）。
- #32 只换推理尺寸的结果（`results/rtdetr_vs_yolo26_size_probe_2026-10-10/README.md`）：
  - 1600 下气孔小于 8 px 的召回从 26.9% 升到 34.7%，完全没框的气孔从 13.3% 降到 8.8%；
  - 同时 16–32 px 气孔召回从 46.0% 降到 40.1%，飞溅 AP 降了 2.5，总体 AP50:95 降 0.55。
  - 推断：模型只在 1280 上见过这些尺度，推理时放大让中等目标的尺度落到了训练分布外。重训能否保住小目标的增益、同时补回中等目标，**待验证**。

## 一次改动的假设

- 唯一自变量：训练和推理的输入尺寸从 1280 改为 1600（仍为拉伸）。
- 其余全部同 A6：官方增强、120 轮、第 100 轮降学习率、有效 batch 6、AdamW 1e-4 / 骨干 1e-5、AMP、EMA、同一 COCO 初始权重。
- 预期：气孔 AP 上升，16–32 px 气孔召回不低于 A6。反例：若气孔和飞溅都不升，说明瓶颈不在分辨率。

## 实验矩阵与冻结条件

| 编号 | 基线 | 改动 | 种子 | 主口径 |
|---|---|---|---|---|
| S2 | A6 | 输入 1600×1600（训练与评估） | 42 | best，last 对照 |

- 冻结划分：1865 训练 / 349 验证，与 A6 相同指纹。
- 评估：统一评估在 1600 输入下运行；AP_S 仍按 1280 长边口径分档，和 A6 可比。

## 需要先合并的代码改动（未实现）

本仓库目前不能直接跑：`rtdetr_vs_yolo26/common.py` 把 `INPUT_SIZE = 1280` 写成全局常量，原生配置 `rtdetr_native.yml` 的训练尺寸和 `eval_spatial_size` 也写死为 1280。需要一个 PR 完成以下改动后才能开 issue：

1. `experiments.yaml` 的 `improvements` 增加 S2，带 `input_size: 1600`；训练、预测、统一评估都读实验自己的尺寸，A6 及已有实验不受影响。
2. 新增 `rtdetr_vs_yolo26/configs/rtdetr_native_1600.yml`，只改输入尺寸和 `eval_spatial_size`。
3. 显存按面积估算约为 A6 的 1.56 倍：A6 峰值 allocated 16719 MiB，估计约 26 GiB，超过 4090 的 24 GiB。因此物理 batch 改为 3、梯度累积 2，有效 batch 仍为 6；现有 `--batch-size` 已支持梯度累积。
4. CPU 冒烟测试（`--max-train-batches 2 --max-val-images 4`）和单元测试。在 GPU 上的显存要在服务器上用冒烟运行确认。

## 资源上限与停止条件

- 预计耗时：A6 约 4.4 小时，按面积估算约 7 小时（推断）。超过 10 小时就在回报里说明。
- 显存：冒烟运行物理 batch 3 时峰值超过 23 GiB，就改为 batch 2、累积 3，并在回报写明；batch 2 仍 OOM 则停止。
- 中途断电：从断点续训，回报写明续训轮次（同 C1、D1 的做法）。
- 开训前确认 GPU 空闲；BIOS 改为 Intel 默认设置后再开训更稳妥（#37）。

## 具体命令（代码合并后，在本仓库核对后填写）

```bash
# 在临时克隆中执行，不在原训练目录做 git 操作
export DETR_ROOT=/home/seu/Desktop/detr
bash rtdetr_vs_yolo26/run.sh train S2 --seed 42 --batch-size 3 --max-train-batches 2 --max-val-images 4 --output <冒烟目录>   # 先冒烟看显存
bash rtdetr_vs_yolo26/run.sh train S2 --seed 42 --batch-size 3
bash rtdetr_vs_yolo26/run.sh evaluate S2 --seed 42 --weights best
bash rtdetr_vs_yolo26/run.sh evaluate S2 --seed 42 --weights last
```

## 验收规则

- 按台账单种子规则：与 A6 seed 42（best 49.71）的差值 ≥ 0.8 为有效提升，≤ 0.3 为无提升，中间为待定，看气孔分档召回和误差分解。
- 另外报告：气孔与飞溅 AP、气孔小于 8 px 和 16–32 px 的召回（需要对 S2 和 A6 的 best 预测各运行一次 `error-breakdown`）、单张推理耗时。

## 归档要求

- 训练结果由自动提交归档到 `results/runs/rtdetr_vs_yolo26/S2_s42/`。
- 按模板「归档核对」运行 recorder 的 `inspect`，提交 `research_index/records/S2_s42.json`，status 须为 complete。
- 误差分解归档到 `results/rtdetr_vs_yolo26_errors_<日期>/`。
- Claude 拿到结果后登记台账 S2 条目并更新看板。

## 备选：A6 加保比例填充（从 Codex 历史索引中发现）

- 依据：`research_index/records/` 中 A1_s42（拉伸）与 B2_s42（保比例填充）都是 complete，两者只差 `experiment.resize`。按 best 权重，B2 比 A1 高 0.97（48.36 对 47.39）。选型报告当时按 last 比较，只差 0.09，所以没有继续；在官方增强配方（A6）下从未做过缩放对照。
- 保留意见：增益主要来自 overlap（+5.2，只有 112 个 GT，波动大），气孔反而下降 1.0，咬边下降 1.1；而且是原增强配方下的单种子结果。优先级排在 1600 重训之后。

## 用户确认点

1. 方向：是否做 1600 重训（决策卡片）。
2. 是否接受物理 batch 3 + 梯度累积 2（有效 batch 不变，但数值上与 A6 的 batch 6 不完全等价，骨干的 BatchNorm 是冻结的，但混合编码器里的 BatchNorm 会按每次 3 张图统计）。
3. 是否先做 BIOS 设置再开训。

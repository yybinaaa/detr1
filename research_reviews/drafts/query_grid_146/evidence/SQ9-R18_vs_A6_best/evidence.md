# SQ9-R18 对比 A6：自动证据汇总（非最终科研结论）

- 权重口径：**best**（不同口径不得混用）
- 预定种子：[42]；可成对比较：[42]；缺失：[]
- 状态：`needs_training_control_review`

## 总体指标

| 指标 | Baseline mean ± sample SD (%) | Candidate mean ± sample SD (%) | 配对平均变化 (pp) |
|---|---:|---:|---:|
| ap50_95 | 49.714 | 49.631 | -0.083 |
| ap50 | 71.106 | 69.391 | -1.715 |
| ap75 | 47.156 | 49.124 | +1.968 |
| ar100 | 62.749 | 63.538 | +0.789 |
| ar50_100 | 90.753 | 90.602 | -0.151 |
| ap_s_1280 | 22.928 | 34.972 | +12.044 |

## 逐种子配对结果（mAP50:95）

| Seed | Baseline (%) | Candidate (%) | Δ (pp) | 来源 |
|---:|---:|---:|---:|---|
| 42 | 49.714 | 49.631 | -0.083 | A6: `results/runs/rtdetr_vs_yolo26/A6_s42`; SQ9-R18: `results/runs/rtdetr_vs_yolo26/SQ9-R18_s42` |

## 六类 AP50:95 配对变化

| 类别 | Baseline 均值 (%) | Candidate 均值 (%) | 配对均值变化 (pp) |
|---|---:|---:|---:|
| overlap | 51.223 | 56.548 | +5.325 |
| porosity | 14.779 | 13.086 | -1.694 |
| slag | 28.316 | 28.087 | -0.229 |
| spatter | 13.350 | 12.409 | -0.941 |
| undercut | 94.634 | 93.445 | -1.189 |
| weld | 95.978 | 94.208 | -1.769 |

## 风险与完整性

### 训练控制变量差异（必须核对是否为预先设计的改动）
- seed 42 training.early_stop_patience: 0 → 20
- seed 42 experiment.weights_sha256: dfaafa5a3d29958a360c35f1fad553a6f287bfae9967e8ee007e65cff21ddf45 → 3ba8b5c909c9a1c4f21e96d0a7251ab1a485093955ca327d0061fef8d33c66f0
### 警告
- 有多个等价评估归档，已按资料完整度选择；来源列表请核对

### Codex 核对记录

- A6_s42: `complete`，`research_index/records/A6_s42.json`
- SQ9-R18_s42: `complete`，`research_index/records/SQ9-R18_s42.json`

## 预定义判断规则

- 阈值：无法计算/未提供 pp
- 来源：not_supplied；Baseline 共有 1 个已归档种子
- 结果：`not_assessed`（仅预先定义的经验规则，非统计显著性检验）

## 研究员待填：机制假设与替代解释

- 有哪些真实证据支持机制？
- 哪些因素可能造成混杂？
- 应分析哪几类错误样本？

## 下一轮实验草案（待 Claude 起草 / 用户批准）

- 假设与失败预期：待填
- 唯一受控改动：待填
- Baseline 与匹配数据版本：待填
- 种子、训练预算、评估、资源上限：待填
- 停止条件与验收标准：待填
- GitHub Issue 文本：待填（**不自动创建 Issue**）

## 固定局限

- best 权重由同一验证集的训练曲线选出，报告不是独立测试集性能
- AR@100 是 COCO IoU0.50:0.05:0.95 平均召回，不是固定分数阈值的 Recall
- weld 是合格焊缝，undercut 是咬边缺陷
- 多种子样本量有限：均值±样本标准差与阈值规则不能替代显著性或因果证明
- 原始结果只读；本文件为派生证据，科学解释和实验方案需 Claude 复核

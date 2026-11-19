# KDG18 对比 R18A：自动证据汇总（非最终科研结论）

- 权重口径：**best**（不同口径不得混用）
- 预定种子：[42, 43, 44]；可成对比较：[42, 43, 44]；缺失：[]
- 状态：`ready_for_scientific_review`

## 总体指标

| 指标 | Baseline mean ± sample SD (%) | Candidate mean ± sample SD (%) | 配对平均变化 (pp) |
|---|---:|---:|---:|
| ap50_95 | 49.642 ± 0.143 | 50.580 ± 0.369 | +0.938 |
| ap50 | 69.707 ± 0.637 | 70.874 ± 0.640 | +1.167 |
| ap75 | 48.702 ± 0.338 | 49.548 ± 0.251 | +0.847 |
| ar100 | 63.429 ± 0.207 | 64.666 ± 0.180 | +1.237 |
| ar50_100 | 90.825 ± 0.334 | 91.053 ± 0.174 | +0.228 |
| ap_s_1280 | 36.234 ± 1.861 | 34.680 ± 1.937 | -1.554 |

## 逐种子配对结果（mAP50:95）

| Seed | Baseline (%) | Candidate (%) | Δ (pp) | 来源 |
|---:|---:|---:|---:|---|
| 42 | 49.640 | 50.971 | +1.331 | R18A: `results/runs/rtdetr_vs_yolo26/R18A_s42`; KDG18: `results/runs/rtdetr_vs_yolo26/KDG18_s42` |
| 43 | 49.785 | 50.239 | +0.454 | R18A: `results/runs/rtdetr_vs_yolo26/R18A_s43`; KDG18: `results/runs/rtdetr_vs_yolo26/KDG18_s43` |
| 44 | 49.500 | 50.529 | +1.030 | R18A: `results/runs/rtdetr_vs_yolo26/R18A_s44`; KDG18: `results/runs/rtdetr_vs_yolo26/KDG18_s44` |

## 六类 AP50:95 配对变化

| 类别 | Baseline 均值 (%) | Candidate 均值 (%) | 配对均值变化 (pp) |
|---|---:|---:|---:|
| overlap | 55.138 | 55.786 | +0.647 |
| porosity | 13.085 | 13.329 | +0.244 |
| slag | 28.235 | 29.180 | +0.944 |
| spatter | 12.127 | 14.851 | +2.724 |
| undercut | 94.883 | 95.670 | +0.787 |
| weld | 94.382 | 94.663 | +0.281 |

## 风险与完整性

- 未发现自动校验风险。仍需人工检查设计、模型实现和可解释性。

### Codex 核对记录

- R18A_s42: `complete`，`research_index/records/R18A_s42.json`
- R18A_s43: `complete`，`research_index/records/R18A_s43.json`
- R18A_s44: `complete`，`research_index/records/R18A_s44.json`
- KDG18_s42: `complete`，`research_index/records/KDG18_s42.json`
- KDG18_s43: `complete`，`research_index/records/KDG18_s43.json`
- KDG18_s44: `complete`，`research_index/records/KDG18_s44.json`

## 预定义判断规则

- 阈值：无法计算/未提供 pp
- 来源：not_supplied；Baseline 共有 3 个已归档种子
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

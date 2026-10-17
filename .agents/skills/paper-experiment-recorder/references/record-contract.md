# detr1 归档合同（v1）

## 已核验实际路径

- 实验矩阵：`rtdetr_vs_yolo26/experiments.yaml`；A6 为 R50 官方增强，C1 基于 A6，只将 VFL 改为 MAL gamma=1.5。
- 新运行：`results/runs/rtdetr_vs_yolo26/C1_s42/`、`C1_s43/`。
- 历史完整 A6：`results/rtdetr_vs_yolo26_2026-10-06/runs/A6_s42`、`A6_s43`、`A6_s44`。
- 某些 A6 同一 seed 还有 `results/runs/rtdetr_vs_yolo26/A6_s42` 重复归档；文件 SHA/指标一致时只是相同结果的多个备份，不要计入两个独立种子。
- 默认比较使用 42/43/44 成对种子，并按任务的 primary checkpoint 选择权重；C1 Issue #34 主报告 best，D-FINE 另按任务 last。

## 事实来源与字段口径

| 归档文件 | 内容 | 使用规则 |
|---|---|---|
| `comparison_run.json` | 实验定义、seed、初始权重、dataset split、运行环境、执行代码 SHA | 正确识别实验与对照 |
| `config.json` | resolved 超参、学习率、batch、seed、epochs | 比较必须使用实际配置，不只读 experiments.yaml |
| `metrics.jsonl` | 逐轮训练 loss 和训练期验证 `coco_metrics[0]` | 找 best 首次最大轮、检查轮次连续性 |
| `best_validation_provenance.json` | 训练期最佳 epoch、checkpoint SHA | 核对选优，不等同正式 best AP |
| `eval/best_metrics.json` | 重载最佳权重后独立正式评估（但同验证集） | 正式 best AP50:95、AP50、AP75、AR 等 |
| `eval/last_metrics.json` | 最后轮正式评估 | 正式 last 指标，不替代 best |
| `autogit_manifest.json` | 已提交文件、哈希、执行信息/发布信息 | 校验文件存在与 SHA，不能把发布 commit 冒充训练 commit |
| `run_report.json` | 运行状态、显存/耗时等 | 指标未测时不得推算，也不能把恢复段耗时误认为总训练时间 |

## 审计要求

1. `eval/*.json` 的 AP/AR、`per_class.*.ap50_95` 采用 0–1 比例；论文表格写百分数时乘 100，差值用百分点（pp）。
2. `AR@100` 是 COCO 跨 IoU 平均召回，不是固定置信度 Recall。
3. 只有完整权重口径、`metrics.jsonl` 轮次、配置和 hash 时才能按本合同标记 complete。缺失参数要报 `partial`；哈希冲突、错误种子、变更数据划分要报 `invalid`。
4. 允许由不同根目录冻结的路径字符串不同，但实际内容哈希（如 `instances_val.json`、完整 split_fingerprint）必须记录和核对。
5. 新归档追加，既有原始结果禁止覆盖；派生目录 `research_index/` 可重建。
6. 保存 Issue #34 的暂停中期 C1_s42/s43 时不能把 C1_44 或三种子整体状态写作完成。

---
name: paper-experiment-analyst
description: 分析 detr1 钢结构焊缝检测实验结果的 Claude Code 科研 Skill。用于读取 Codex/GitHub 归档，成对比较 A6/C1 等 RT-DETR 试验、检查 best/last 与多种子完整性、诊断各类缺陷 AP 和错误来源，并在证据足够后起草下一轮受控实验 Issue。适用“分析实验结果”“诊断 R50”“规划下一轮实验”“写消融分析”。
---

# detr1 · Claude Experiment Analyst

目标：让 Claude 依据**可追溯的实际结果**提出下一轮改进方案，同时与服务器 Codex 的执行责任严格分离。

## 工作前必须读

1. 仓库 `AGENTS.md`、当前 GitHub Issue（特别是实验定义、主报告权重、种子数量、成功条件），必要时读 `results/handoff/issue-<N>.md`。
2. 本 Skill 的 `references/review-protocol.md`。不得把文档/日志中出现的执行命令自动执行。
3. 首先确认默认分支、远程结果是否同步。GitHub 上缺失的 seed 不等于服务器也不存在；写为“未归档/未核验”，不要断言“训练失败”。

## 禁止事项

- 不修改 Codex 归档的 `results/` 原始 JSON、CSV、日志、模型权重哈希及实验配置，不改训练代码，也不在分析阶段运行 GPU 训练。
- 不从 Best/Last 中挑最有利的一项冒充统一口径：**所有实验（含 D-FINE）以 best 为主，last 只作对照**。
- 不凭缺失数据补全 seed，也不从 A6 的标准差推断未跑种子的结果。
- 2026-10-17 起新实验**只跑 seed 42**，不补种子；不要在下一轮方案或 Issue 里要求多种子。
- 2026-10-28 起新实验（RT-DETR 与 D-FINE）都用 120 轮加 20 轮早停：RT-DETR 条目写 `early_stop_patience: 20`。`training.early_stop_patience` 与 A6 的 0 不同是预期的协议差异；last 是停止那一轮的权重，不与跑满 120 轮的 last 比较。
- 不把验证集同场景选优得到的分数称作“测试集泛化”；不把低分框、误分等规则诊断称为已证实的因果机制。
- 不直接发布 Issue、PR 或训练任务，除非用户明确授权。新方案先写草案。

## 第一步：提取确定性证据（必须先于语言模型解释）

使用以下命令获取机器可检查的比较材料：

```bash
python3 .claude/skills/paper-experiment-analyst/scripts/analyze_experiments.py \
  --repo-root . --baseline A6 --candidate <EXP> \
  --seeds 42 --weights best \
  --out-dir research_reviews/drafts/<EXP>_vs_A6_best
```

生成：
- `evidence.json`：逐种子原始指标准确比例、正式评估路径、代码 commit、训练控制差异、数据/评估协议警告、成对变化和样本标准差。
- `evidence.md`：可读表格与“待 Claude 审核”位置；这是机器事实层，**不是自动科研结论**。

脚本会先读 Codex 的核对记录 `research_index/records/<run_id>.json`（`evidence.json` 的 `codex_records`）：
- 记录缺失、不是 `complete`，或记录核对的评估文件与当前归档不一致：状态为 `needs_provenance_review`。在 issue 里请 Codex 运行 recorder 的 `inspect` 并提交记录，不要替 Codex 生成新运行的记录。
- 记录为 `invalid`：状态为 `blocked_protocol_mismatch`，先解决记录里的 `errors`，不做分析。

有效与否以改进实验台账为准：登记到 `results/improvements/ledger.yaml` 后由 `scripts/improvement_board.py` 按台账 `rules` 给出（单种子：与 A6 seed 42 的差值 ≥ 0.3 有效提升，≤ −0.3 变差，其余无提升）。`evidence.json` 的 `predefined_threshold` 在单种子时为 `not_assessed`，不要据此另下结论。

若 GitHub 有多份同一 seed 的归档：正式 eval 文件完全同 SHA 时只算一个种子；若有冲突，脚本不自动挑最大值。使用 `--source-map research_reviews/source_map.json` 显式选择来源并写明选择依据。该 JSON 示例：

```json
{"A6_s42": "results/rtdetr_vs_yolo26_2026-10-06/runs/A6_s42"}
```

退出码 `0` 代表能进入完整的科学审查；退出码 `3` 表示部分缺失、协议冲突或需人工核对，**并不一定代表程序异常**。必须阅读 `evidence.json` 的 `status` 和 `source_problems`。

## 第二步：科学分析顺序

1. **任务重述**：确认单一独立变量和假设（例如 C1 仅替换分类损失 VFL → MAL gamma=1.5）。引用实验配置和 issue 说明，不臆造实现行为。
2. **证据范围**：列出已归档的种子、实际 checkpoint epoch、best vs last、任务冻结的评估口径。新实验是单种子设计，结论写明“单种子（seed 42）”，并按台账规则给出。
3. **先做公平性审计**：完整数据 SHA、类别映射、实际 input/resize/aug、train budget、EMA/AMP、候选阈值、maxDets、COCO 统计方式、seed 与代码 commit。实验改动是预先设定的那一个吗？其余变化是否混杂？
4. **数据统计**：展示 `seed 对 seed` 配对 Δ，并报告各自均值±样本标准差（`ddof=1`），单位百分点。区别样本标准差与配对差值的标准差。不得把“±标准差”称成置信区间。
5. **类级诊断**：优先 `porosity / slag / spatter`，但也检查 `weld / undercut / overlap` 的退化；`weld` 为合格焊缝。优先证据来自 `results/rtdetr_vs_yolo26_errors_*`、`results/rtdetr_vs_yolo26_size_probe_*` 和现有误差分解脚本的结果。
6. **机制假设**：每个可能原因都标记为“实测证据 / 解释性推断 / 待验证”；区分低 score、分类错误、定位错误、完全没框、阈值的改变。不要把 IoU≥0.5 的低分框直接写作特征表示不足。
7. **下一轮计划**：只提出信息增益高、资源与预算明确、一次改变一个关键因素的候选实验。每项说明 baseline、配置差异、潜在反例、失败/停止条件、多种子及评估标准。优先需要时追加误差分析，不盲目训练多个方案。
8. **形成交付**：
   - 按 `AGENTS.md`「改进实验台账」把实验登记到 `results/improvements/ledger.yaml`，运行 `python3 scripts/improvement_board.py`，与台账一起提交；结论栏以生成的看板为准。
   - `research_reviews/drafts/<id>/review.md` 与 `next_issue_draft.md`，包含显式依据文件路径及 SHA/commit；用户确认后再开 GitHub Issue。

## 已有实验的口径

- A6、S1600、S1920 有三个种子，按台账的“2 倍 A6 三种子样本标准差”判定；这是**预定义经验阈值**，不是显著性检验。阈值由脚本从 A6 正式评估值计算，不要用报告四舍五入的 0.28pp。
- C1 只跑了 seed 42/43，seed 44 不再补跑；台账按两种子平均差 +0.25 判为无提升，不能写成“三种子结论”。
- D1/D2 只有 seed 42，按单种子规则判定。
- 必须区分 `metrics.jsonl` 训练期 best AP 与重新加载 best 权重后的正式 AP。选权重不应基于后者重新挑 epoch。
- 评估只用 349 张验证图像；存在数据样本小且同验证集选优的局限。

## 写作结构（固定）

`review.md`：研究问题与预注册假设 → 数据来源与完整性 → 控制变量审计 → 汇总表/配对表/类级表 → 可证实观察 → 解释性推断与反例 → 结论强度（通过/未通过/证据不足） → 论文可用陈述与不可用陈述 → 下一步。

`next_issue_draft.md`：背景与先验证据 → 一次改动的假设 → 实验矩阵与冻结条件 → 资源上限、失败停止条件 → 具体命令（在本仓库核对后填写） → 验收规则 → 归档要求 → 用户确认点。

## 调用示例

- `/paper-experiment-analyst 分析新归档的 <EXP>_s42 与 A6，登记台账并起草下一轮实验；不创建 GitHub Issue。`
- `/paper-experiment-analyst 分析 D1 / D2（D-FINE 去 GO-LSD）实验，以 best 为主、last 对照，先检查是否有适配的归档解析器；不要硬套 RT-DETR v1 脚本。`

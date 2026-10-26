# 研究评审合同（Claude Code）

## 当前具体来源

- GitHub 任务机制：`AGENTS.md`；`CLAUDE.md` 仅引用它。
- 主矩阵：`rtdetr_vs_yolo26/experiments.yaml`；C1 `improvements` 中指定 `base: A6`、`VFL → MAL gamma 1.5`。
- 改进实验台账：`results/improvements/ledger.yaml`（判定规则在 `rules`）与生成的看板 `results/improvements/README.md`。
- 种子策略（2026-10-17 起）：新实验只跑 seed 42，不补种子；所有实验 best 为主、last 参考。
- C1 Issue #34：原计划三种子，实际只跑 42/43，seed 44 不再补跑：`results/rtdetr_vs_yolo26_c1_mal_2026-10-17_seeds42_43/`。
- C1 原始归档：`results/runs/rtdetr_vs_yolo26/C1_s42` 和 `C1_s43`。
- A6 主实验归档：`results/rtdetr_vs_yolo26_2026-10-06/runs/A6_s42`、`A6_s43`、`A6_s44`。
- 失败案例、尺寸误差：`results/rtdetr_vs_yolo26_errors_2026-10-10/`、`results/rtdetr_vs_yolo26_size_probe_2026-10-10/`；禁止凭文件名代替实际内容阅读。

## 方法约束

- **paired seed**：相同 seed 的 Candidate–Baseline 差值 `Δ_s = AP_C_s − AP_B_s`。总体报告 `mean(Δ_s) × 100 pp`；不拿候选两个种子的均值直接与完整基线三个种子的均值判定最终结果。
- `mean ± sample std`：各方案的种子均值与样本标准差，N≥2 才有样本 SD。N=2 可描述，不可宣称满足 N=3 的验证计划。
- **单种子规则**（新实验，2026-10-26 起）：Δ_42 ≥ 0.3 pp 有效提升，≤ −0.3 pp 变差，其余无提升，没有待定区间。0.3 小于单次配对差噪声（√2 × A6 种子 SD ≈ 0.4；A6 自己的 seed 43、44 比 seed 42 高 0.46、0.51），所以单种子的有效提升只说明值得继续；review 中要写明这一不确定性。
- **三种子阈值**（A6、S1600、S1920 等已有条目）：需要来自完整 A6 三个 seed 的 `std(AP_best, ddof=1) × 100 × 2 pp`；规则并不是 p 值或统计显著性，且标准差存在估计不确定性。
- 同一验证集 best checkpoint 的 AP 与 last AP 分开呈报，建议绝不将同一方案的 best s42 + last s43 混成主结果。
- `COCO AP_S 1280` 是 GT 和预测映射到长边 1280 后的面积档，不能与原始 COCO 固定原图面积 AP_S 混用。
- 候选 conf 阈值和 maxDet 定义必须一致； `AR100` 非固定置信度下的 Recall。
- 只做科研推断不改训练配置；设计任何下一轮控制实验之前，应从代码确认是否已有功能、是否改变推理与训练协议、是否需要多组对照。

## 分层证据等级

1. **测量事实**：指标 JSON、评估设置、代码提交、数据指纹、逐轮历史、原始日志。
2. **统计加工**：由确定性 Python 脚本计算的均值±样本标准差、Δpp 与缺失矩阵。
3. **解释假设**：Claude 根据误差模式、源码和论文提出的潜在原因，必须显式标记为假设。
4. **下一轮实验决策**：在验证计划中落实唯一变量、成本、对照、验收和失败标准；提交之前取得用户批准。

## 结果陈述参考

可用："C1 只跑了种子 42/43，best 与 A6 的同种子平均差为 +0.25 pp，按台账规则判为无提升；这不是三种子结论。"

不可用："MAL 已经显著提高了焊缝识别性能"（缺种子及独立统计证据）；"模型的 recall 就是 AR100"；"weld 缺陷 AP ..."（weld 是正常焊缝类别）。

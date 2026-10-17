# 历史实验归档索引

本目录按 `paper-experiment-recorder` 整理，全部数字取自原始归档；`results/` 保持原字节。

- 结果快照：`913b7c811538b97a0d6a3ab10785ab9f02b1c273`；skill：`913b7c811538b97a0d6a3ab10785ab9f02b1c273`。
- 范围：24 个顶层归档目录、1091 个文件；35 份运行档案，涉及 29 个不同运行ID（不是独立种子数）。
- 标准交接记录：`records/<run_id>.json` 共29份；等价备份的另外6份路径记录保留于`archive_records/`。
- skill 状态：`{"complete": 13, "partial": 22}`。
- 严格合同复核：`{"complete": 2, "partial": 33}`。
- 6 组重复档案；当前各组 best/last 正式评估字节一致，重复副本不增加独立样本。
- 收录 170 份含 AP/AR 的评估JSON；其中 70 份属于上述运行档案，其余为分辨率或诊断等评估。文件数含备份，不代表独立实验数。

## 入口

- [skill 原始全局索引](experiment_catalog.json)
- [合同复核、缺失项与解析器限制](validation_report.json)
- [全部文件及 SHA256/Git blob 清单](archive_inventory.json)
- [包含诊断与分辨率探测的评估清单](evaluation_inventory.json)
- [读取快照及 skill 来源](source_snapshot.json)

- [标准交接记录与等价备份的来源映射](canonical_sources.json)

## 阅读口径

- `complete/partial/invalid` 原样来自 skill，不能把程序退出码 0 当成所有实验完整。
- 旧档案缺少原始逐文件 SHA 清单时，即使 recorder 标为 complete，严格复核仍为 partial；当前 Git 快照校验不能补造历史清单。
- 当前recorder已支持D-FINE的log.txt、execution.json和training_validation.json。YOLO使用results.csv/args.yaml，当前训练解析器未读取这些字段，partial不等于训练失败。
- best/last 取自对应统一评估JSON，表中显示百分数（原JSON保持0–1）。训练曲线用于轮次核对，不覆盖独立重载评估。
- C1 当前归档仅 seed42/43；没有把 seed44 或整个三种子任务标为完成。
- 资源消耗保留 run_report 的原字段和来源；恢复段耗时/显存不能冒充全程累计值。
- 本次范围是仓库已发布档案。服务器未发布 outputs、权重可读性和未归档运行不在本次核验范围。

## 运行档案总表

| 运行 | 原始目录 / 标准记录 | skill / 合同复核 | best AP50:95 (%) | last AP50:95 (%) | best轮 / 最后轮 |
|---|---|---|---:|---:|---|
| A1_s42 | [results/rtdetr_vs_yolo26_2026-10-06/runs/A1_s42](../results/rtdetr_vs_yolo26_2026-10-06/runs/A1_s42) · [JSON](records/A1_s42.json) | complete / partial | 47.3857 | 46.5684 | 21 / 120 |
| A2_s42 | [results/rtdetr_vs_yolo26_2026-10-06/runs/A2_s42](../results/rtdetr_vs_yolo26_2026-10-06/runs/A2_s42) · [JSON](records/A2_s42.json) | complete / partial | 46.2136 | 45.5830 | 65 / 120 |
| A2_s43 | [results/rtdetr_vs_yolo26_2026-10-06/runs/A2_s43](../results/rtdetr_vs_yolo26_2026-10-06/runs/A2_s43) · [JSON](records/A2_s43.json) | complete / partial | 46.0888 | 44.8103 | 28 / 120 |
| A2_s44 | [results/rtdetr_vs_yolo26_2026-10-06/runs/A2_s44](../results/rtdetr_vs_yolo26_2026-10-06/runs/A2_s44) · [JSON](records/A2_s44.json) | complete / partial | 46.5469 | 45.8158 | 48 / 120 |
| A3_s42 | [results/rtdetr_vs_yolo26_2026-10-06/runs/A3_s42](../results/rtdetr_vs_yolo26_2026-10-06/runs/A3_s42) · [JSON](records/A3_s42.json) | partial / partial | 43.9278 | 43.7836 | — / — |
| A4_s42 | [results/rtdetr_vs_yolo26_2026-10-06/runs/A4_s42](../results/rtdetr_vs_yolo26_2026-10-06/runs/A4_s42) · [JSON](records/A4_s42.json) | partial / partial | 43.0666 | 43.0666 | — / — |
| A4_s43 | [results/rtdetr_vs_yolo26_2026-10-06/runs/A4_s43](../results/rtdetr_vs_yolo26_2026-10-06/runs/A4_s43) · [JSON](records/A4_s43.json) | partial / partial | 43.3959 | 43.5174 | — / — |
| A4_s44 | [results/rtdetr_vs_yolo26_2026-10-06/runs/A4_s44](../results/rtdetr_vs_yolo26_2026-10-06/runs/A4_s44) · [JSON](records/A4_s44.json) | partial / partial | 41.5162 | 41.5162 | — / — |
| A5_s42 | [results/rtdetr_vs_yolo26_2026-10-06/runs/A5_s42](../results/rtdetr_vs_yolo26_2026-10-06/runs/A5_s42) · [JSON](records/A5_s42.json) | partial / partial | 41.1681 | 42.1549 | — / — |
| A5_s43 | [results/rtdetr_vs_yolo26_2026-10-06/runs/A5_s43](../results/rtdetr_vs_yolo26_2026-10-06/runs/A5_s43) · [JSON](records/A5_s43.json) | partial / partial | 42.1698 | 42.4729 | — / — |
| A5_s44 | [results/rtdetr_vs_yolo26_2026-10-06/runs/A5_s44](../results/rtdetr_vs_yolo26_2026-10-06/runs/A5_s44) · [JSON](records/A5_s44.json) | partial / partial | 42.3855 | 42.4443 | — / — |
| A6_s42 | [results/rtdetr_vs_yolo26_2026-10-06/runs/A6_s42](../results/rtdetr_vs_yolo26_2026-10-06/runs/A6_s42) · [JSON](records/A6_s42.json) | complete / partial | 49.7136 | 48.7210 | 59 / 120 |
| A6_s43 | [results/rtdetr_vs_yolo26_2026-10-06/runs/A6_s43](../results/rtdetr_vs_yolo26_2026-10-06/runs/A6_s43) · [JSON](records/A6_s43.json) | complete / partial | 50.1674 | 49.3836 | 76 / 120 |
| A6_s44 | [results/rtdetr_vs_yolo26_2026-10-06/runs/A6_s44](../results/rtdetr_vs_yolo26_2026-10-06/runs/A6_s44) · [JSON](records/A6_s44.json) | complete / partial | 50.2204 | 49.9788 | 114 / 120 |
| B1_l_s42 | [results/rtdetr_vs_yolo26_2026-10-06/runs/B1_l_s42](../results/rtdetr_vs_yolo26_2026-10-06/runs/B1_l_s42) · [JSON](records/B1_l_s42.json) | partial / partial | 27.6250 | 7.2418 | — / — |
| B1_x_s42 | [results/rtdetr_vs_yolo26_2026-10-06/runs/B1_x_s42](../results/rtdetr_vs_yolo26_2026-10-06/runs/B1_x_s42) · [JSON](records/B1_x_s42.json) | partial / partial | 40.7598 | 37.9919 | — / — |
| B2_s42 | [results/rtdetr_vs_yolo26_2026-10-06/runs/B2_s42](../results/rtdetr_vs_yolo26_2026-10-06/runs/B2_s42) · [JSON](records/B2_s42.json) | complete / partial | 48.3600 | 46.6648 | 20 / 120 |
| D1_s42 | [results/runs/dfine_weld/D1_s42](../results/runs/dfine_weld/D1_s42) · [JSON](records/D1_s42.json) | complete / partial | 49.5745 | 48.0642 | 32 / 120 |
| D2_s42 | [results/runs/dfine_weld/D2_s42](../results/runs/dfine_weld/D2_s42) · [JSON](records/D2_s42.json) | complete / partial | 49.9765 | 48.6552 | 40 / 120 |
| A3_b6_e300_s42 | [results/runs/rtdetr_vs_yolo26/A3_b6_e300_s42](../results/runs/rtdetr_vs_yolo26/A3_b6_e300_s42) · [JSON](records/A3_b6_e300_s42.json) | partial / partial | 45.7882 | 45.3126 | — / — |
| A3_s42 | [results/runs/rtdetr_vs_yolo26/A3_s42](../results/runs/rtdetr_vs_yolo26/A3_s42) · [JSON](archive_records/A3_s42__1bb3cf2016.json) | partial / partial | 43.9278 | 43.7836 | — / — |
| A4_b6_e300_s42 | [results/runs/rtdetr_vs_yolo26/A4_b6_e300_s42](../results/runs/rtdetr_vs_yolo26/A4_b6_e300_s42) · [JSON](records/A4_b6_e300_s42.json) | partial / partial | 45.3769 | 45.0089 | — / — |
| A4_s42 | [results/runs/rtdetr_vs_yolo26/A4_s42](../results/runs/rtdetr_vs_yolo26/A4_s42) · [JSON](archive_records/A4_s42__c57b59df53.json) | partial / partial | 43.0666 | 43.0666 | — / — |
| A5_s42 | [results/runs/rtdetr_vs_yolo26/A5_s42](../results/runs/rtdetr_vs_yolo26/A5_s42) · [JSON](archive_records/A5_s42__e0b4a7942a.json) | partial / partial | 41.1681 | 42.1549 | — / — |
| A6_s42 | [results/runs/rtdetr_vs_yolo26/A6_s42](../results/runs/rtdetr_vs_yolo26/A6_s42) · [JSON](archive_records/A6_s42__841bcc7055.json) | complete / partial | 49.7136 | 48.7210 | 59 / 120 |
| C1_s42 | [results/runs/rtdetr_vs_yolo26/C1_s42](../results/runs/rtdetr_vs_yolo26/C1_s42) · [JSON](records/C1_s42.json) | complete / complete | 50.4083 | 49.1334 | 65 / 120 |
| C1_s43 | [results/runs/rtdetr_vs_yolo26/C1_s43](../results/runs/rtdetr_vs_yolo26/C1_s43) · [JSON](records/C1_s43.json) | complete / complete | 49.9740 | 49.4446 | 82 / 120 |
| A3_b3_e300_s42 | [results/yolo_controls_300ep_2026-10-06/A3_b3_e300_s42](../results/yolo_controls_300ep_2026-10-06/A3_b3_e300_s42) · [JSON](records/A3_b3_e300_s42.json) | partial / partial | 44.3773 | 44.4205 | — / — |
| A3_b6_e300_s42 | [results/yolo_controls_300ep_2026-10-06/A3_b6_e300_s42](../results/yolo_controls_300ep_2026-10-06/A3_b6_e300_s42) · [JSON](archive_records/A3_b6_e300_s42__e727eb48c2.json) | partial / partial | 45.7882 | 45.3126 | — / — |
| A4_b3_e300_s42 | [results/yolo_controls_300ep_2026-10-06/A4_b3_e300_s42](../results/yolo_controls_300ep_2026-10-06/A4_b3_e300_s42) · [JSON](records/A4_b3_e300_s42.json) | partial / partial | 43.1350 | 43.4275 | — / — |
| A4_b6_e300_s42 | [results/yolo_controls_300ep_2026-10-06/A4_b6_e300_s42](../results/yolo_controls_300ep_2026-10-06/A4_b6_e300_s42) · [JSON](archive_records/A4_b6_e300_s42__2bca06646c.json) | partial / partial | 45.3769 | 45.0089 | — / — |
| A3_b6_e300_s43 | [results/yolo_controls_300ep_2026-10-09/A3_b6_e300_s43](../results/yolo_controls_300ep_2026-10-09/A3_b6_e300_s43) · [JSON](records/A3_b6_e300_s43.json) | partial / partial | 45.1831 | 44.7003 | — / — |
| A3_b6_e300_s44 | [results/yolo_controls_300ep_2026-10-09/A3_b6_e300_s44](../results/yolo_controls_300ep_2026-10-09/A3_b6_e300_s44) · [JSON](records/A3_b6_e300_s44.json) | partial / partial | 44.4526 | 44.0440 | — / — |
| A4_b6_e300_s43 | [results/yolo_controls_300ep_2026-10-09/A4_b6_e300_s43](../results/yolo_controls_300ep_2026-10-09/A4_b6_e300_s43) · [JSON](records/A4_b6_e300_s43.json) | partial / partial | 43.9417 | 43.8258 | — / — |
| A4_b6_e300_s44 | [results/yolo_controls_300ep_2026-10-09/A4_b6_e300_s44](../results/yolo_controls_300ep_2026-10-09/A4_b6_e300_s44) · [JSON](records/A4_b6_e300_s44.json) | partial / partial | 29.4700 | 29.1258 | — / — |

## 其他分析与历史汇总入口

| 目录 | 内容 | 文件数 | 说明入口 |
|---|---|---:|---|
| [results/detr_vs_yolo26_final_report_2026-10-09](../results/detr_vs_yolo26_final_report_2026-10-09) | 实验总结与选型报告 | 2 | [REPORT.md](../results/detr_vs_yolo26_final_report_2026-10-09/REPORT.md) |
| [results/dfine_weld_2026-10-11](../results/dfine_weld_2026-10-11) | D-FINE汇总与恢复记录 | 17 | [README.md](../results/dfine_weld_2026-10-11/README.md) |
| [results/handoff](../results/handoff) | 任务交接 | 9 | [issue-13.md](../results/handoff/issue-13.md)、[issue-14.md](../results/handoff/issue-14.md)、[issue-18.md](../results/handoff/issue-18.md)、[issue-21.md](../results/handoff/issue-21.md) |
| [results/improvements](../results/improvements) | 改进实验台账与看板 | 7 | [README.md](../results/improvements/README.md) |
| [results/rtdetr_vs_yolo26_2026-10-06](../results/rtdetr_vs_yolo26_2026-10-06) | 训练与统一评估 | 253 | [README.md](../results/rtdetr_vs_yolo26_2026-10-06/README.md) |
| [results/rtdetr_vs_yolo26_c1_mal_2026-10-17_seeds42_43](../results/rtdetr_vs_yolo26_c1_mal_2026-10-17_seeds42_43) | C1两种子阶段归档 | 10 | [README.md](../results/rtdetr_vs_yolo26_c1_mal_2026-10-17_seeds42_43/README.md) |
| [results/rtdetr_vs_yolo26_cases_2026-10-09](../results/rtdetr_vs_yolo26_cases_2026-10-09) | 案例与错误分析 | 25 | [cases.md](../results/rtdetr_vs_yolo26_cases_2026-10-09/cases.md) |
| [results/rtdetr_vs_yolo26_cases_best_2026-10-09](../results/rtdetr_vs_yolo26_cases_best_2026-10-09) | 案例与错误分析 | 70 | [README.md](../results/rtdetr_vs_yolo26_cases_best_2026-10-09/README.md) |
| [results/rtdetr_vs_yolo26_errors_2026-10-10](../results/rtdetr_vs_yolo26_errors_2026-10-10) | 案例与错误分析 | 27 | [README.md](../results/rtdetr_vs_yolo26_errors_2026-10-10/README.md) |
| [results/rtdetr_vs_yolo26_iou_2026-10-09](../results/rtdetr_vs_yolo26_iou_2026-10-09) | 案例与错误分析 | 4 | [iou_breakdown.md](../results/rtdetr_vs_yolo26_iou_2026-10-09/iou_breakdown.md) |
| [results/rtdetr_vs_yolo26_iou_best_2026-10-09](../results/rtdetr_vs_yolo26_iou_best_2026-10-09) | 案例与错误分析 | 13 | [README.md](../results/rtdetr_vs_yolo26_iou_best_2026-10-09/README.md) |
| [results/rtdetr_vs_yolo26_quant_2026-10-07](../results/rtdetr_vs_yolo26_quant_2026-10-07) | 量化与推理后端 | 3 | [quant_table.md](../results/rtdetr_vs_yolo26_quant_2026-10-07/quant_table.md) |
| [results/rtdetr_vs_yolo26_quant_2026-10-08](../results/rtdetr_vs_yolo26_quant_2026-10-08) | 量化与推理后端 | 5 | [quant_table.md](../results/rtdetr_vs_yolo26_quant_2026-10-08/quant_table.md) |
| [results/rtdetr_vs_yolo26_quant_seeds_2026-10-09](../results/rtdetr_vs_yolo26_quant_seeds_2026-10-09) | 量化与推理后端 | 9 | [README.md](../results/rtdetr_vs_yolo26_quant_seeds_2026-10-09/README.md)、[quant_table.md](../results/rtdetr_vs_yolo26_quant_seeds_2026-10-09/quant_table.md) |
| [results/rtdetr_vs_yolo26_quant_trtfp32_2026-10-09](../results/rtdetr_vs_yolo26_quant_trtfp32_2026-10-09) | 量化与推理后端 | 8 | [README.md](../results/rtdetr_vs_yolo26_quant_trtfp32_2026-10-09/README.md)、[quant_table.md](../results/rtdetr_vs_yolo26_quant_trtfp32_2026-10-09/quant_table.md) |
| [results/rtdetr_vs_yolo26_selection_report_2026-10-09](../results/rtdetr_vs_yolo26_selection_report_2026-10-09) | 实验总结与选型报告 | 2 | [REPORT.md](../results/rtdetr_vs_yolo26_selection_report_2026-10-09/REPORT.md) |
| [results/rtdetr_vs_yolo26_size_probe_2026-10-10](../results/rtdetr_vs_yolo26_size_probe_2026-10-10) | 推理分辨率探测 | 31 | [README.md](../results/rtdetr_vs_yolo26_size_probe_2026-10-10/README.md) |
| [results/runs](../results/runs) | 训练与统一评估 | 425 | [fp32_gap_report.md](../results/runs/rtdetr_vs_yolo26/A6_s42/quant/fp32_gap/fp32_gap_report.md)、[fp32_gap_report.md](../results/runs/rtdetr_vs_yolo26/A6_s43/quant/fp32_gap/fp32_gap_report.md)、[fp32_gap_report.md](../results/runs/rtdetr_vs_yolo26/A6_s44/quant/fp32_gap/fp32_gap_report.md) |
| [results/server_health_2026-10-17](../results/server_health_2026-10-17) | 硬件诊断 | 38 | [README.md](../results/server_health_2026-10-17/README.md) |
| [results/weld_only_2026-10-02](../results/weld_only_2026-10-02) | 旧焊缝实验汇总 | 3 | [final_comparison.md](../results/weld_only_2026-10-02/final_comparison.md) |
| [results/yolo_controls_300ep_2026-10-06](../results/yolo_controls_300ep_2026-10-06) | YOLO 300轮对照 | 30 | [README.md](../results/yolo_controls_300ep_2026-10-06/README.md) |
| [results/yolo_controls_300ep_2026-10-09](../results/yolo_controls_300ep_2026-10-09) | YOLO 300轮对照 | 23 | [README.md](../results/yolo_controls_300ep_2026-10-09/README.md) |
| [results/yolo_diagnostics_2026-10-06](../results/yolo_diagnostics_2026-10-06) | YOLO诊断评估 | 62 | [README.md](../results/yolo_diagnostics_2026-10-06/README.md)、[final_summary.md](../results/yolo_diagnostics_2026-10-06/bn_fp16/final_summary.md) |
| [results/yolo_diagnostics_2026-10-09](../results/yolo_diagnostics_2026-10-09) | YOLO诊断评估 | 15 | [README.md](../results/yolo_diagnostics_2026-10-09/README.md) |

## 重复与待补项

- `A3_b6_e300_s42`：正式best/last字节一致；[results/runs/rtdetr_vs_yolo26/A3_b6_e300_s42](../results/runs/rtdetr_vs_yolo26/A3_b6_e300_s42)、[results/yolo_controls_300ep_2026-10-06/A3_b6_e300_s42](../results/yolo_controls_300ep_2026-10-06/A3_b6_e300_s42)。
- `A3_s42`：正式best/last字节一致；[results/rtdetr_vs_yolo26_2026-10-06/runs/A3_s42](../results/rtdetr_vs_yolo26_2026-10-06/runs/A3_s42)、[results/runs/rtdetr_vs_yolo26/A3_s42](../results/runs/rtdetr_vs_yolo26/A3_s42)。
- `A4_b6_e300_s42`：正式best/last字节一致；[results/runs/rtdetr_vs_yolo26/A4_b6_e300_s42](../results/runs/rtdetr_vs_yolo26/A4_b6_e300_s42)、[results/yolo_controls_300ep_2026-10-06/A4_b6_e300_s42](../results/yolo_controls_300ep_2026-10-06/A4_b6_e300_s42)。
- `A4_s42`：正式best/last字节一致；[results/rtdetr_vs_yolo26_2026-10-06/runs/A4_s42](../results/rtdetr_vs_yolo26_2026-10-06/runs/A4_s42)、[results/runs/rtdetr_vs_yolo26/A4_s42](../results/runs/rtdetr_vs_yolo26/A4_s42)。
- `A5_s42`：正式best/last字节一致；[results/rtdetr_vs_yolo26_2026-10-06/runs/A5_s42](../results/rtdetr_vs_yolo26_2026-10-06/runs/A5_s42)、[results/runs/rtdetr_vs_yolo26/A5_s42](../results/runs/rtdetr_vs_yolo26/A5_s42)。
- `A6_s42`：正式best/last字节一致；[results/rtdetr_vs_yolo26_2026-10-06/runs/A6_s42](../results/rtdetr_vs_yolo26_2026-10-06/runs/A6_s42)、[results/runs/rtdetr_vs_yolo26/A6_s42](../results/runs/rtdetr_vs_yolo26/A6_s42)。

- recorder标为complete的11份旧档案没有可核验的原始逐文件SHA清单；保留原档案并标注复核限制。
- YOLO 的原生CSV轮次事实和 D-FINE 原生证明路径已写入 validation_report.json，不补造 config.json/metrics.jsonl。
- 缺失执行commit、数据绑定、权重证明等逐项见各记录的 contract_review_reasons；不静默合并或改写。

## 重建

```bash
python3 .agents/skills/paper-experiment-recorder/scripts/record_experiment.py catalog --repo-root . --out research_index/experiment_catalog.json
python3 research_index/build_history_review.py
python3 research_index/build_history_review.py --check
```

重建固定针对本页所列快照。追加新实验时先更新读取快照再重建；历史目录仍保持原样。

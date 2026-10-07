# YOLO BN/FP16 诊断与 300 轮对照启动检查

日期：2026-10-06（北京时间）。本目录仅归档日志、指标、说明与来源记录。

## 1. BN / FP16 诊断：已完成

- 源提交：`696d529fcf7480dfbf8b9347d1de7978988bdc4e`。
- 焊缝及五类焊接缺陷，共 6 类；每次评估完整 349 张验证图。
- 13 个检查点 × FP32 / FP16 / BN 重估后 FP32，共 39 次评估，均正常完成。
- BN 重估仅用 200 张训练图，seed 0、batch 6、1280 letterbox、无增强。
- 原权重未修改；13 个权重 SHA256 与诊断前相同，5 个最终权重的 FP32 复评与原正式指标一致。

最终权重 mAP50-95（seed 42）：

| 模型 / 组别 | FP32 | FP16 | BN 重估后 FP32 |
|---|---:|---:|---:|
| YOLO26-l 轻增强 | 7.24% | 7.88% | 43.13% |
| YOLO26-x 轻增强 | 37.99% | 37.98% | 41.76% |
| YOLO26-l 强增强 | 43.07% | 42.98% | 41.38% |
| YOLO26-x 强增强 | 42.15% | 42.00% | 41.75% |
| YOLO26-n 强增强 | 43.78% | 43.76% | 41.05% |

轻增强组的退化强烈指向 BN 运行统计量；FP32/FP16 的 mAP50-95 最大绝对差异为 0.637 个百分点。强增强组重估 BN 后未提高 mAP50-95，所以还不能用 BN 解释 l/x 整体低于 n。BN 漂移的具体更新原因尚未查明。

BN 重估只在内存中进行，未保存新权重。这些是诊断结果，原正式实验结果保持原评估口径。

- [完整诊断报告](bn_fp16/final_summary.md)
- [总体指标 CSV](bn_fp16/overall_metrics.csv)：39 行，含 mAP50-95、mAP50、AR100、AR@IoU50，单位 %。
- [分类别指标 CSV](bn_fp16/per_class_metrics.csv)：234 行，覆盖全部检查点、方案与六类，单位 %。
- [原始诊断 JSON](bn_fp16/full/diagnosis.json)
- [完整诊断日志](bn_fp16/logs/full.log)
- [权重与正式指标复现核验](bn_fp16/provenance/verification.json)

AR100 是 COCO IoU 0.50:0.05:0.95 下、最多 100 个框的平均最大召回率；不是固定置信度下的召回率。原脚本的自动 verdict 使用阈值判读，具体机制以完整报告中的证据和限制为准。

## 2. YOLO 300 轮对照：检查失败，训练未启动

- 已读完并同步指定分支的两个文件，固定源提交 `3ace75c2f47c43002a530b0f0cd237c1ec1c8634`。
- 已备份服务器原 `train_yolo.py`，diff 仅包含 `--epochs` 及相关改动；其余 49 个已跟踪源文件哈希未变化。
- 说明文档预期 61 个测试；服务器实际运行 98 个，97 个通过、1 个报错，退出码 1。
- 按用户要求立即停止，没有修复或绕过检查，没有启动任何一组 300 轮训练。

```text
ValueError: Frozen stage-2 selection belongs to a different experiment matrix

Ran 98 tests in 0.126s

FAILED (errors=1)
```

报错发生在 `test_main_markdown_csv_include_yolo_n_and_all_four_metrics` 调用 `summarize.main()` 时。

| 计划顺序 | 运行 | 状态 |
|---|---|---|
| 1 | A4_b6_e300_s42 | 未启动 |
| 2 | A4_b3_e300_s42 | 未启动 |
| 3 | A3_b6_e300_s42 | 未启动 |
| 4 | A3_b3_e300_s42 | 未启动 |

因此，本次没有这些 300 轮运行的 `results.csv`、训练 `comparison_run.json` 或 last/best 评估指标。

- [完整检查输出](control_300ep_preflight/checks.log)
- [训练入口 diff](control_300ep_preflight/train_yolo.diff)
- [机器可读检查状态](control_300ep_preflight/preflight_status.json)
- [指定文件来源与哈希](control_300ep_preflight/source_manifest.json)
- [300 轮说明文档快照](control_300ep_preflight/CONTROL_RUNS_300EP.md)

## 完整性

[upload_manifest.json](upload_manifest.json) 列出归档文件的 SHA256 与大小。未包含数据集、模型权重、虚拟环境、原始检测框预测文件或凭据。

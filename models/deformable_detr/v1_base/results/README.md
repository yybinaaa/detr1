# 最终结果

训练结束后执行 `python3 common/collect_results.py deformable_detr`，从服务器
`/home/seu/Desktop/detr/outputs/weld_only/deformable_detr_r50_1280_120ep/` 复制：

- `config.json`：本次训练的完整配置
- `metrics.jsonl`：每轮训练损失与 12 项 COCO 指标
- `run_report.json`：运行报告（最佳 mAP、轮次、早停、显存）
- `validation_metrics.json`：最后一次验证的 COCO 指标
- `upstream_args.json`：传给官方代码的参数
- `performance/deformable_detr.json`：推理性能报告（RTX 4090，1280 输入，batch 1）

模型权重（`best.pth` / `checkpoint.pth` / `weights/best.pt`）体积大，留在服务器，不进 Git。

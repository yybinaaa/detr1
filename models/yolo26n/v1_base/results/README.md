# 最终结果

训练结束后执行 `python3 common/collect_results.py yolo`，从服务器
`/home/seu/Desktop/detr/outputs/weld_only/yolo26n_1280_120ep/` 复制：

- `args.yaml`：Ultralytics 实际训练参数
- `results.csv`：每轮原生指标
- `run_report.json`：运行报告（含统一 COCO 指标）
- `unified_coco_metrics.json`：best.pt 的统一 COCO 指标
- `epoch_resources.jsonl`：每轮显存与耗时
- `performance/yolo.json`：推理性能报告（RTX 4090，1280 输入，batch 1）

模型权重（`best.pth` / `checkpoint.pth` / `weights/best.pt`）体积大，留在服务器，不进 Git。

# 六类焊接实验的汇总字段

执行 `python benchmarks/weld_only/perf_training_summary.py` 会生成四个汇总文件：
`reports/weld_only/{training_resources_summary,experiment_metrics_summary}.{json,csv}`。
默认只列正式七个模型，未开始或未完成的记录保留，尚未测量的数据为 null/CSV空值。
所有 smoke 结果均排除；性能只读取 `reports/weld_only/performance/`，不混入 `performance_smoke/`。

## 指标来源

- `comparison_map50_95`、`comparison_map50` 是用于模型间对照的同一份最佳权重的共享 StableCOCOeval 结果。二者对应同一权重，不表示 AP50 的独立最高值。
- 六个 DETR 模型的 `best_map50_95`、`best_map50` 从每轮 `metrics.jsonl` 独立取最大值，分别记录 epoch；`best_checkpoint_map50` 是按 AP50–95 选中权重的 AP50。`last_map50_95/last_map50` 来源最后成功评估轮次。
- YOLO 的 `best.pt` 由 Ultralytics 原生 fitness 选择，训练后以相同 StableCOCOeval 重新评估，读 `unified_coco_metrics.json`；这是最佳权重的共享评估，未建立每轮共享 COCO 曲线。因此 YOLO 的独立最高共享 AP50 和末轮共享指标保留 null。
- `yolo_native_*` 独立保存 `results.csv` 的原生最高值、对应轮次和末轮值，明确不能与共享 COCO 指标混写。
- `comparison_metric_source`、`comparison_checkpoint`、`checkpoint_selection`、`shared_coco_coverage` 可追踪上述差异。

## 显存与时间

训练 PyTorch 峰值读取 DETR 的 `peak_allocated_mib/peak_reserved_mib`，或 YOLO 的 `peak_torch_allocated_mib/peak_torch_reserved_mib` 与 `epoch_resources.jsonl`。峰值范围包括训练及原生验证；不声称是仅训练步骤的峰值。

YOLO 的监控源为 `resource_usage.json` 与 `resource_monitor_summary`；DETR 为 `resources.json`。采样 GPU 显存包含同 GPU 其他进程时的全局占用，并不是单进程 allocated。`resource_monitor_scope`、`resource_report_path` 保留范围和文件来源。

`training_elapsed_seconds` 对应最近一次运行报告的 elapsed_seconds，可能包括初始化和最终评估；不把它自动当作所有断点恢复阶段的累计训练时间。YOLO 另记每轮资源日志 elapsed_seconds 累计值。

## 推理性能与参数

Params、延迟、FPS、推理显存优先读取正式性能 JSON；失败精度不填成功数值。FP32/AMP FP16 分别记录纯 forward 与含预处理/后处理且输出至 CPU 的 pipeline 指标。性能报告、实际权重路径与 SHA256 均保留。

当前性能入口未调用 `.fuse()` 或 RT-DETR `.deploy()`，属于原生未融合模型测量。YOLO26 总 Params 包含检查点保留的训练检测分支；参数量是模型全部参数，并不是仅推理实际访问参数。不得把原生未融合结果描述成部署融合后 FPS。

完整 GFLOPs 未得到可核验统计时保留 null。另列部分 conv/matmul 算子计数并明确其不完整，不应填作完整模型 GFLOPs。

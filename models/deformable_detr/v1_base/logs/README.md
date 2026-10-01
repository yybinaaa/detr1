# 训练日志

日志不在 Git 里自动生成，训练在服务器上进行。训练结束后在仓库根目录执行：

```bash
python3 common/collect_results.py deformable_detr
```

会把以下文件复制到本目录：

- `weld_only_deformable_detr_1280_120ep.log`：完整训练日志（服务器 `logs/`）
- `weld_only_deformable_detr_performance.log`：推理性能测量日志（服务器 `logs/`）
- `deformable_detr.fp32.log / deformable_detr.autocast_fp16.log`：两种精度的性能测量子进程日志（服务器 `reports/weld_only/performance/`）

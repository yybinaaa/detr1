from pathlib import Path
import json, datetime, subprocess

r = Path(__file__).resolve().parents[1]
rows = []
for name in ["detr", "deformable_detr", "dab_detr", "dn_detr", "dino"]:
    out = r / "outputs/benchmarks" / ("smoke_" + name + "_full_v2")
    d = json.loads((out / "run_report.json").read_text())
    metrics = json.loads((out / "metrics.jsonl").read_text().splitlines()[-1])
    assert d["status"] == "success" and d["checkpoint_strict_reload"]
    assert metrics["train_images"] == 2064 and metrics["val_images"] == 517
    assert metrics["optimizer_updates"] > 0
    resource = d["resources"]
    assert resource["max_data_workers"] >= 8 and resource["total_worker_cpu_seconds"] > 0
    assert resource["max_gpu_used_mb"] < 24564
    rows.append(
        {
            "model": name,
            "status": "passed",
            "train_images_used": metrics["train_images"],
            "val_images": metrics["val_images"],
            "successful_optimizer_updates": metrics["optimizer_updates"],
            "gpu_peak_sampled_mib": resource["max_gpu_used_mb"],
            "torch_peak_reserved_mib": d["peak_reserved_mib"],
            "data_workers": resource["max_data_workers"],
            "worker_cpu_seconds": resource["total_worker_cpu_seconds"],
            "epoch_seconds": d["elapsed_seconds"],
            "output": str(out),
        }
    )
extras = json.loads((r / "reports/benchmark_extra_checks.json").read_text())
assert len(extras) == 2 and all(x["returncode"] == 0 for x in extras)
for row in extras:
    d = json.loads((Path(row["output"]) / "run_report.json").read_text())
    assert d["status"] == "success" and d["checkpoint_strict_reload"]
for name in ["deformable_detr", "dino"]:
    assert json.loads((r / "reports" / ("operator_" + name + ".json")).read_text())["amp_backward_finite"]
report = {
    "checked_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    "status": "ready",
    "data": {"train": 2065, "val": 517, "classes": 7, "independent_test": False},
    "formal_120_epoch_queue_started": False,
    "initialization": "shared ImageNet ResNet-50 V1; previous RT-DETR used full COCO pretraining",
    "full_epoch_checks": rows,
    "additional_checks": extras,
}
(r / "reports/benchmark_readiness.json").write_text(json.dumps(report, indent=2))
lines = [
    "# 五模型构建与试跑验收",
    "",
    "五个模型均通过单 epoch 训练、517 张全量验证、权重保存和严格重载。正式 120 epoch 队列未启动。",
    "",
    "| 模型 | 整卡采样显存峰值 GiB | PyTorch 保留峰值 GiB | CPU 数据进程 | 单轮秒数 |",
    "|---|---:|---:|---:|---:|",
]
for x in rows:
    lines.append(
        f"| {x['model']} | {x['gpu_peak_sampled_mib']/1024:.2f} | {x['torch_peak_reserved_mib']/1024:.2f} | {x['data_workers']} | {x['epoch_seconds']:.1f} |"
    )
lines += [
    "",
    "整卡峰值包含桌面等进程，按 2 秒间隔采样；PyTorch 峰值由训练进程记录。有效 batch 6，每轮训练实际使用 2064/2065 张，随机丢弃不足累积组的 1 张。",
    "",
    "另外通过 CUDA 自定义算子前向/梯度对照与 AMP 检查、DETR COCO 预训练加载短试跑，以及跨目录断点恢复短试跑。",
    "",
    "五模型默认 ImageNet 骨干初始化，与此前完整 COCO 初始化的 RT-DETR 不完全同条件。正式训练前请据此确定比较口径。",
]
(r / "benchmarks/验收结果.md").write_text("\n".join(lines) + "\n")
print(json.dumps(report, ensure_ascii=False, indent=2))

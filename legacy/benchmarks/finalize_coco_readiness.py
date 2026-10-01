from pathlib import Path
import json, shutil, datetime

R = Path(__file__).resolve().parents[1]
B = R / "benchmarks"
manifest = json.loads((B / "weights_manifest.json").read_text())
rows = []
for item in manifest:
    name = item["model"]
    out = Path(json.loads((R / "reports/benchmark_final_probe_paths.json").read_text())[name])
    d = json.loads((out / "run_report.json").read_text())
    assert d["status"] == "success" and d["checkpoint_strict_reload"] and d["optimizer_updates"] > 0
    assert d["config"]["initialization"] == "coco"
    assert d["coco_checkpoint_sha256"] == item["sha256"]
    assert (B / "configs" / (name + ".json")).exists()
    rows.append(
        {
            "model": name,
            "status": "passed",
            "micro_batch": d["config"]["batch_size"],
            "gradient_accumulation": d["config"]["gradient_accumulation"],
            "effective_batch": d["config"]["effective_batch_size"],
            "checkpoint_sha256": d["coco_checkpoint_sha256"],
            "loaded_keys": d["pretrained"]["matched_keys"],
            "reinitialized_class_keys": d["pretrained"]["reinitialized_keys"],
            "preserved_matching_query_embedding": d["pretrained"].get("preserved_matching_query_embedding"),
            "successful_optimizer_updates": d["optimizer_updates"],
            "peak_reserved_mib": d["peak_reserved_mib"],
            "report": str(out / "run_report.json"),
        }
    )
old = R / "reports/benchmark_readiness.json"
historical = R / "reports/benchmark_readiness_imagenet_smoke.json"
if not historical.exists():
    shutil.copy2(old, historical)
result = {
    "status": "ready",
    "checked_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    "default_initialization": "full COCO detection pretraining",
    "formal_120_epoch_queue_started": False,
    "data": {"classes": 7, "train": 2065, "val": 517},
    "coco_initialization_training_validation": rows,
    "full_dataset_pipeline_previous_smoke_report": str(historical),
    "weights_manifest": str(B / "weights_manifest.json"),
    "notes": [
        "DN checkpoint is official detrex R50 COCO 50-epoch release; source tensors renamed to original DN-DETR architecture.",
        "Official COCO pretraining durations and recipes differ across models.",
        "New COCO smoke checks are short training and 32-image validation, not completed 120-epoch training.",
    ],
}
old.write_text(json.dumps(result, indent=2))
previous = B / "验收结果.md"
copy = B / "验收结果_ImageNet历史.md"
if previous.exists() and not copy.exists():
    shutil.copy2(previous, copy)
lines = [
    "# COCO 预训练权重补齐与验收",
    "",
    "五个模型现已默认加载完整 COCO 检测预训练；骨干、Transformer、框回归模块完整对应，新 7 类输出层重新初始化。DN-DETR 的类别无关 matching-query 嵌入保留。",
    "",
    "| 模型 | 加载参数键数 | GPU 训练、验证与重载 |",
    "|---|---:|---|",
]
for x in rows:
    lines.append(f"| {x['model']} | {x['loaded_keys']} | 通过 |")
lines += [
    "",
    "新检查使用 72 个训练微批次和 32 张验证图，包含标注最密集的样本。此前完整单 epoch 与全量 517 张验证的流程检查保留于 `验收结果_ImageNet历史.md`。正式 120 epoch 队列尚未启动。",
    "",
    "DN-DETR 权重来自作者官方 detrex R50/50-epoch 发布（AP 44.7），不是最初 Google Drive AP 44.4 文件。DINO 使用原始 12-epoch 四尺度文件镜像，SHA-256 已核验。DAB、Deformable 使用作者组织 HF 发布并转换，已与源模型对齐验证输出。",
    "",
    "所有来源、SHA-256、转换映射与检查报告见 `weights_manifest.json` 和 `../reports/`。各模型官方 COCO 预训练轮次、配方不同，仍应在正式对比中记录。",
]
previous.write_text("\n".join(lines) + "\n")
print(json.dumps(result, indent=2))

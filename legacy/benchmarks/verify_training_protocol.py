from pathlib import Path
import json, yaml

R = Path(__file__).resolve().parents[1]
old = yaml.safe_load((R / "outputs/rtdetr_r50_weld_1280_120ep/resolved_config.yml").read_text())
expected = {
    "size": old["train_dataloader"]["dataset"]["transforms"]["ops"][0]["size"][0],
    "epochs": old["epoches"],
    "effective_batch_size": old["train_dataloader"]["batch_size"],
    "val_batch_size": old["val_dataloader"]["batch_size"],
    "workers": old["train_dataloader"]["num_workers"],
    "val_workers": old["val_dataloader"]["num_workers"],
    "lr": old["optimizer"]["lr"],
    "lr_backbone": old["optimizer"]["params"][0]["lr"],
    "betas": old["optimizer"]["betas"],
    "weight_decay": old["optimizer"]["weight_decay"],
    "lr_drop": old["lr_scheduler"]["milestones"][0],
    "lr_gamma": old["lr_scheduler"]["gamma"],
    "clip_max_norm": old["clip_max_norm"],
    "ema_decay": old["ema"]["decay"],
    "ema_warmups": old["ema"]["warmups"],
    "seed": 42,
    "initialization": "coco",
    "validation_precision": "fp32",
}
rows = []
for name in ["detr", "deformable_detr", "dab_detr", "dn_detr", "dino"]:
    cfg = json.loads((R / "benchmarks/configs" / (name + ".json")).read_text())
    differences = {k: {"expected": v, "actual": cfg.get(k)} for k, v in expected.items() if cfg.get(k) != v}
    assert not differences, (name, differences)
    assert cfg["zero_decay_patterns"] == [x["params"] for x in old["optimizer"]["params"][1:]]
    rows.append(
        {
            "model": name,
            "shared_training_parameters_match": True,
            "micro_batch": cfg["batch_size"],
            "gradient_accumulation": cfg["effective_batch_size"] // cfg["batch_size"],
            "validation_batch": cfg["val_batch_size"],
        }
    )
report = {
    "reference": "outputs/rtdetr_r50_weld_1280_120ep/resolved_config.yml",
    "shared_parameters": expected,
    "models": rows,
    "architecture_specific_differences": [
        "Official model architectures, query counts and losses retained",
        "ImageNet input normalization required by these official ResNet-50 pretrained backbones; original RT-DETR used its own input preprocessing",
        "Gradient accumulation where physical batch 6 exceeds 24GB; not bitwise identical to physical batch 6",
        "Official COCO pretraining durations and recipes differ",
    ],
}
(R / "reports/training_protocol_comparison.json").write_text(json.dumps(report, indent=2))
print(json.dumps(report, indent=2))
readme = R / "benchmarks/README_模型版本与运行说明.md"
s = readme.read_text()
start = s.index("| 模型 | 训练微批量")
end = s.index("### 预训练权重与可比性", start)
lines = ["| 模型 | 训练微批量 | 梯度累积次数 | 有效 batch | 验证 batch |", "|---|---:|---:|---:|---:|"]
for row in rows:
    lines.append(f"| {row['model']} | {row['micro_batch']} | {row['gradient_accumulation']} | 6 | 4 |")
lines += [
    "",
    "主要训练超参与此前 RT-DETR 的实际 resolved_config.yml 对齐；详细核对见 `../reports/training_protocol_comparison.json`。训练 AMP，验证 FP32；encoder/decoder bias 和 norm weight 不做权重衰减。数据进程 persistent_workers 与 prefetch_factor=2 对齐。模型结构、损失及所需输入归一化保留各官方实现。",
    "",
    "训练 8 个 CPU 数据进程，验证 4 个。有效 batch 6，每个 epoch 使用随机打乱后的 2064/2065 张训练图；验证覆盖全部 517 张。物理 batch 6 放不下的模型使用梯度累积，具体差异如上表。",
    "",
]
readme.write_text(s[:start] + "\n".join(lines) + "\n" + s[end:])

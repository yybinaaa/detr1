from pathlib import Path
import datetime, hashlib, json, os, shutil, zipfile
import yaml

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/training_configs_20261001"
OUT.mkdir(exist_ok=True)
(OUT / "raw").mkdir(exist_ok=True)


def read(p):
    return json.loads((ROOT / p).read_text())


def sha(p):
    h = hashlib.sha256()
    with Path(p).open("rb") as f:
        for b in iter(lambda: f.read(4194304), b""):
            h.update(b)
    return h.hexdigest()


labels = {
    "rtdetr": "RT-DETR",
    "detr": "DETR",
    "deformable_detr": "Deformable DETR",
    "dab_detr": "DAB-DETR",
    "dn_detr": "DN-DETR",
    "dino": "DINO",
}
weights = {x["model"]: x for x in read("benchmarks/weights_manifest.json")}
versions = {x["model"]: x for x in read("benchmarks/versions.json")}
shared = read("reports/training_protocol_comparison.json")["shared_parameters"]
metadata = read("reports/training_model_metadata.json")
rt = yaml.safe_load((ROOT / "outputs/rtdetr_r50_weld_1280_120ep/resolved_config.yml").read_text())
weights["rtdetr"] = {
    "initialization": "full COCO detection pretraining",
    "path": str(ROOT / "weights/rtdetr_r50vd_coco.pth"),
    "publisher": "lyuwenyu/RT-DETR",
    "source": "https://github.com/lyuwenyu/storage/releases/download/v0.1/rtdetr_r50vd_6x_coco_from_paddle.pth",
    "format": "official R50-vd COCO checkpoint converted from Paddle",
    "upstream_recipe": "6x COCO",
    "pretraining_epochs": None,
    "pretraining_epochs_note": "6x recipe confirmed in local upstream README; numeric epoch count not separately verified",
}
weights["detr"]["pretraining_epochs"] = 500
params = {x["model"]: x["total_parameters"] for x in read("reports/model_parameter_counts.json")["models"]}
params["rtdetr"] = read("reports/inference_memory_rtdetr.json")["parameters"]
ann = {s: read(f"data/weld/annotations/instances_{s}.json") for s in ["train", "val"]}
dataset = {
    "train_images": len(ann["train"]["images"]),
    "validation_images": len(ann["val"]["images"]),
    "separate_test_set_used": False,
    "classes": [x["name"] for x in ann["train"]["categories"]],
    "annotation_paths": {s: str(ROOT / f"data/weld/annotations/instances_{s}.json") for s in ann},
    "annotation_sha256": {s: sha(ROOT / f"data/weld/annotations/instances_{s}.json") for s in ann},
}
records = []
for name, label in labels.items():
    weight = weights[name]
    actual_sha = sha(weight["path"])
    if weight.get("sha256"):
        assert actual_sha == weight["sha256"], name
    weight["sha256"] = actual_sha
    if name == "rtdetr":
        rawpath = ROOT / "outputs/rtdetr_r50_weld_1280_120ep/resolved_config.yml"
        shutil.copy2(rawpath, OUT / "raw/rtdetr_resolved_config.yml")
        cfg = {
            **shared,
            "batch_size": 6,
            "gradient_accumulation": 1,
            "zero_decay_patterns": [
                p["params"] for p in rt["optimizer"]["params"] if p.get("weight_decay") == 0
            ],
        }
        network = {
            k: rt[k]
            for k in [
                "RTDETR",
                "PResNet",
                "HybridEncoder",
                "RTDETRTransformer",
                "SetCriterion",
                "RTDETRPostProcessor",
            ]
        }
        loading = metadata["rtdetr_coco_loading"]
        resume = None
        revision = {
            "remote": "https://github.com/lyuwenyu/RT-DETR.git",
            "source_commit_at_migration": read("reports/migration.json")["source_revision"],
        }
        command = "./.venv/bin/python scripts/run_training.py --config outputs/rtdetr_r50_weld_1280_120ep/resolved_config.yml --output outputs/reproduce_rtdetr_r50_1280_120ep"
        output = str(ROOT / "outputs/rtdetr_r50_weld_1280_120ep")
    else:
        rawpath = ROOT / f"outputs/benchmarks/{name}_r50_1280_120ep/config.json"
        cfg = json.loads(rawpath.read_text())
        shutil.copy2(rawpath, OUT / f"raw/{name}_actual_config.json")
        shutil.copy2(ROOT / f"benchmarks/configs/{name}.json", OUT / f"{name}_train_config.json")
        network = metadata[name]
        revision = versions[name]
        candidates = []
        for probe_path in (ROOT / "outputs/benchmarks").glob(f"smoke_{name}_coco_ready_*/run_report.json"):
            probe = json.loads(probe_path.read_text())
            if probe.get("status") == "success" and probe.get("pretrained", {}).get("path") == weight["path"]:
                candidates.append((probe_path, probe))
        assert candidates, name
        probe_path, probe = max(candidates, key=lambda x: x[0].stat().st_mtime)
        loading = probe["pretrained"]
        shutil.copy2(probe_path, OUT / f"raw/{name}_coco_loading_probe.json")
        report = read(f"outputs/benchmarks/{name}_r50_1280_120ep/run_report.json")
        resume = report.get("resumed_from")
        command = f"benchmarks/run.sh {name} --init coco --epochs 120 --output outputs/benchmarks/reproduce_{name}_r50_1280_120ep"
        output = cfg["output"]
    training = {
        k: cfg[k]
        for k in [
            "size",
            "epochs",
            "batch_size",
            "gradient_accumulation",
            "effective_batch_size",
            "val_batch_size",
            "workers",
            "val_workers",
            "lr",
            "lr_backbone",
            "betas",
            "weight_decay",
            "lr_drop",
            "lr_gamma",
            "clip_max_norm",
            "ema_decay",
            "ema_warmups",
            "seed",
            "validation_precision",
            "zero_decay_patterns",
        ]
    }
    training.update(
        optimizer="AdamW",
        scheduler="MultiStepLR",
        train_precision="FP16 autocast with FP32 parameters and GradScaler",
        ema=True,
        pin_memory=True,
        persistent_workers=True,
        prefetch_factor=2,
        cudnn_benchmark=False,
        cuda_matmul_tf32=True,
        train_drop_last=True,
        train_images_per_epoch=2064,
        validation_images_per_epoch=517,
    )
    preprocessing = {
        "scale_to_0_1": True,
        "imagenet_mean_std_normalization": name != "rtdetr",
        "augmentation_order": [
            "Resize(1280,1280)",
            "RandomPhotometricDistort(p=0.5)",
            "RandomHorizontalFlip(p=0.5)",
        ],
    }
    if name != "rtdetr":
        preprocessing.update(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    rec = {
        "model": label,
        "model_id": name,
        "backbone": "ResNet-50-vd (PResNet variant d)" if name == "rtdetr" else "ResNet-50",
        "parameters": params[name],
        "initialization": {
            "fine_tuning_start": "full_COCO_detector_checkpoint",
            "imagenet_only_start": False,
            "checkpoint": weight,
            "loading_evidence": loading,
            "latest_resume_checkpoint": resume,
            "resume_meaning": "Resume restores this weld experiment, retaining original COCO initialization",
        },
        "training": training,
        "preprocessing": preprocessing,
        "model_and_loss_settings": network,
        "repository": revision,
        "dataset": dataset,
        "actual_config_source": str(rawpath),
        "output_directory": output,
        "best_checkpoint_selection": "EMA validation COCO mAP50-95, not max mAP50",
        "fresh_run_command_on_server": command,
    }
    records.append(rec)
    (OUT / f"{name}_experiment.yaml").write_text(yaml.safe_dump(rec, allow_unicode=True, sort_keys=False))
    print("EXPORTED", name, "COCO", loading.get("matched_keys"), flush=True)
for name in ["weights_manifest.json", "versions.json"]:
    shutil.copy2(ROOT / "benchmarks" / name, OUT / "raw" / name)
for name in ["training_protocol_comparison.json", "training_model_metadata.json"]:
    shutil.copy2(ROOT / "reports" / name, OUT / "raw" / name)
summary = {
    "generated_at": datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat(),
    "kind": "actual_experiment_configuration_snapshot",
    "server_root": str(ROOT),
    "dataset": dataset,
    "models": records,
    "comparability_notes": [
        "All formal 120-epoch weld runs started from full COCO detector weights. Early ImageNet-only smoke tests are excluded.",
        "Shape-compatible backbone/encoder/decoder/box-regression weights were loaded. Class-specific incompatible tensors were initialized for seven classes.",
        "Official COCO pretraining durations/recipes differ: DETR 500 epochs, Deformable/DAB/DN 50 epochs, DINO 12 epochs, RT-DETR official 6x COCO release.",
        "RT-DETR uses ResNet-50-vd; others use standard ResNet-50. Query counts, losses, denoising, normalization differ.",
        "Microbatch 3 with accumulation 2 yields nominal effective batch 6 but is not bitwise identical to physical batch 6.",
        "DN-DETR uses official detrex 50-epoch release with converted tensor keys, distinct from early Google Drive checkpoint.",
        "YAML summaries are experiment records. Actual launch commands use the original harness.",
    ],
}
(OUT / "training_config_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2))
(OUT / "training_config_summary.yaml").write_text(
    yaml.safe_dump(summary, allow_unicode=True, sort_keys=False)
)
lines = [
    "DETR 系列训练配置汇总",
    "生成时间：" + summary["generated_at"],
    "",
    "初始化结论：六个正式实验全部从完整 COCO 检测预训练权重开始，在 7 类焊缝数据上微调 120 轮。",
    "早期 ImageNet-only 试跑不属于正式实验。模型构建时使用 ImageNet 骨干缓存，后续 COCO 权重覆盖匹配的检测网络参数；本次微调起点应记为 COCO。",
    "日志中的 resume 表示恢复本次焊缝训练的检查点，最初预训练起点仍为 COCO。",
    "",
    "数据：2065 张训练、517 张验证；7 类；没有使用独立测试集。",
    "类别：" + ", ".join(dataset["classes"]),
    "统一设置：1280×1280，120 epoch，seed=42，AdamW，主学习率 1e-4，骨干学习率 1e-5，betas=(0.9,0.999)，weight decay=1e-4。",
    "第 100 轮后学习率乘 0.1；梯度裁剪 0.1；训练 AMP、验证 FP32；EMA decay=0.9999、warmups=2000。",
    "有效 batch=6，验证 batch=4；训练 workers=8、验证 workers=4；每轮训练 2064 张，验证全部 517 张。",
    "匹配 encoder/decoder bias/norm 的参数 weight decay=0，精确正则见 YAML。",
    "增强：Resize → RandomPhotometricDistort(p=0.5) → RandomHorizontalFlip(p=0.5)。",
    "最佳权重依据 EMA 验证集 mAP50–95 选择，不依据 mAP50。",
    "",
]
for rec in records:
    w = rec["initialization"]["checkpoint"]
    t = rec["training"]
    load = rec["initialization"]["loading_evidence"]
    lines += [
        rec["model"],
        f"  骨干：{rec['backbone']}；总参数量：{rec['parameters']/1e6:.4f} M",
        "  本次起点：完整 COCO 检测预训练；ImageNet-only：否",
        f"  官方 COCO 预训练时长/配方：{w.get('pretraining_epochs') or w.get('upstream_recipe')}",
        f"  来源：{w['publisher']}",
        f"  权重路径：{w['path']}",
        f"  来源链接：{w['source']}",
        f"  SHA256：{w['sha256']}",
        f"  匹配加载：{load.get('matched_keys')} 个 state_dict 键（包含参数和 buffer，不是参数量）",
        f"  因 7 类重新初始化的键：{', '.join(load.get('reinitialized_keys',[]))}",
        f"  物理 batch={t['batch_size']}，梯度累积={t['gradient_accumulation']}，有效 batch={t['effective_batch_size']}",
        f"  ImageNet 均值/标准差归一化：{rec['preprocessing']['imagenet_mean_std_normalization']}",
        f"  断点恢复：{rec['initialization']['latest_resume_checkpoint'] or '未记录后续断点恢复'}",
        f"  结果目录：{rec['output_directory']}",
        f"  使用新输出目录从 COCO 重跑：{rec['fresh_run_command_on_server']}",
        "",
    ]
lines += [
    "比较限制：",
    "全部采用 COCO 预训练，但官方预训练时长和配方不同，不能写成所有模型使用完全相同的预训练条件。",
    "DN-DETR 使用官方 detrex 的 COCO 50 epoch 权重，经张量键转换后加载。DAB/Deformable 的官方 HF 权重经数值对齐验证。DINO 使用原始 checkpoint0011_4scale.pth（COCO 12 epoch）。",
    "DN-DETR 为防止 AMP 注意力分数溢出，QK 分数采用 FP32；Deformable/DINO 的自定义注意力算子采用必要的 FP32 计算。",
    "五模型评估采用相同 COCO 指标定义，偶发失败最多使用同一预测输入重试 3 次，不跳过失败评估。",
    "",
    "文件说明：",
    "*_experiment.yaml：包含预训练来源、架构、训练超参和数据记录的配置快照。",
    "*_train_config.json：五模型适配训练入口的原始超参副本。",
    "raw/rtdetr_resolved_config.yml：首次 RT-DETR 实际完整配置。",
    "training_config_summary.yaml/json：六模型完整汇总。",
    "raw/：实际运行配置、COCO 加载试跑证据、权重清单和 Git 版本。",
    "此导出包记录已执行的实验；YAML 汇总不是新的训练入口，复现使用记录中的原项目命令。",
]
(OUT / "DETR训练配置说明.txt").write_text("\n".join(lines) + "\n")
checks = {
    str(p.relative_to(OUT)): sha(p) for p in OUT.rglob("*") if p.is_file() and p.name != "file_sha256.json"
}
(OUT / "file_sha256.json").write_text(json.dumps(checks, indent=2))
archive = ROOT / "reports/training_configs_20261001.zip"
with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as z:
    for p in OUT.rglob("*"):
        if p.is_file():
            z.write(p, str(p.relative_to(OUT.parent)))
print("DONE", archive, archive.stat().st_size, flush=True)

from pathlib import Path
import json, hashlib, shutil, datetime

R = Path(__file__).resolve().parents[1]
B = R / "benchmarks"
names = ["detr", "deformable_detr", "dab_detr", "dn_detr", "dino"]
sources = {
    "detr": {
        "publisher": "facebookresearch/detr",
        "source": "https://dl.fbaipublicfiles.com/detr/detr-r50-e632da11.pth",
        "format": "original checkpoint",
    },
    "deformable_detr": {
        "publisher": "SenseTime",
        "source": "https://huggingface.co/SenseTime/deformable-detr/tree/83ecd26945199939cb82806f988debdb71e6f43e",
        "format": "official HF tensors converted back to native repository; numerical parity checked",
        "pretraining_epochs": 50,
    },
    "dab_detr": {
        "publisher": "IDEA-Research",
        "source": "https://huggingface.co/IDEA-Research/dab-detr-resnet-50/tree/d8e2856ee1f7a28088f0b8069ceebf2a44cb5042",
        "format": "official HF tensors converted back to native repository; numerical parity checked",
        "pretraining_epochs": 50,
    },
    "dn_detr": {
        "publisher": "IDEA-Research/detrex",
        "source": "https://github.com/IDEA-Research/detrex-storage/releases/download/v0.1.0/dn_detr_r50_50ep.pth",
        "format": "official detrex R50 checkpoint, exact tensor-key conversion to native DN-DETR",
        "pretraining_epochs": 50,
        "release_note": "detrex official 44.7 AP release, distinct from original DN-DETR Google Drive 44.4 AP release",
        "original_sha256": "c18131eec32e15e5901af9c453b64c10b2ff5191cb232eb8ff795c38a048b9dc",
    },
    "dino": {
        "publisher": "IDEA-Research/DINO",
        "source": "https://github.com/IDEA-Research/DINO",
        "download_mirror": "https://huggingface.co/wdy413/DINO/tree/1132611d793447e7768883e9403c120d29515cd5",
        "format": "original checkpoint0011_4scale.pth mirrored unchanged",
        "pretraining_epochs": 12,
        "original_sha256": "0bcd6b0c33d60ed33461ce6f02ce5797a819c7c02eb7e15b76adfb6df307955a",
    },
}
manifest = []
for name in names:
    p = R / "weights" / name / "coco_r50.pth"
    assert p.exists()
    row = {
        "model": name,
        "initialization": "full COCO detection pretraining",
        "path": str(p),
        "bytes": p.stat().st_size,
        "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
        **sources[name],
    }
    report = R / "reports" / ("conversion_" + name + ".json")
    if report.exists():
        row["conversion_report"] = str(report)
    manifest.append(row)
old = B / "weights_manifest.json"
if not (B / "weights_manifest_before_coco.json").exists():
    shutil.copy2(old, B / "weights_manifest_before_coco.json")
old.write_text(json.dumps(manifest, indent=2))
backup = B / "configs_imagenet_smoke"
backup.mkdir(exist_ok=True)
for name in names:
    p = B / "configs" / (name + ".json")
    if not (backup / p.name).exists():
        shutil.copy2(p, backup / p.name)
    cfg = json.loads(p.read_text())
    cfg["initialization"] = "coco"
    p.write_text(json.dumps(cfg, indent=2) + "\n")
readme = B / "README_模型版本与运行说明.md"
text = readme.read_text()
start = text.index("### 预训练权重与可比性")
end = text.index("## 环境复用和兼容修改", start)
section = "### 预训练权重与可比性\n\n五个模型现已默认使用完整 COCO 检测预训练，文件均为 `weights/<模型名>/coco_r50.pth`。7 类分类输出层、去噪标签嵌入按任务重新初始化；骨干、Transformer 和框回归模块加载预训练参数。\n\nDETR 使用官方原始文件；DAB-DETR 和 Deformable DETR 使用作者组织发布的 HF 版本，转换回原仓库参数名，并做数值输出对照。DINO 使用原始 `checkpoint0011_4scale.pth` 的镜像，SHA-256 已核验。DN-DETR 使用作者官方 detrex R50/50-epoch 发布（COCO AP 44.7），与最初 Google Drive AP 44.4 发布批次不同；转换只改参数名称并验证重复别名一致。\n\n来源与哈希见 `weights_manifest.json`，转换映射见 `../reports/conversion_*.json`。所有模型统一为 COCO 检测预训练；但各官方预训练轮次和配方不同，仍需在比较中说明，不能称所有预训练条件完全相同。DINO 本文件为 COCO 12 epoch；DAB、Deformable、DN 本文件为 COCO 50 epoch。\n\n此前 ImageNet 初始化的单 epoch 试跑作为流程检查历史保留，配置备份于 `configs_imagenet_smoke/`，不应当作新 COCO 配置的正式训练结果。新的 COCO 试跑记录单独保存。\n\n"
readme.write_text(text[:start] + section + text[end:])
(B / "COCO_weights_ready.json").write_text(
    json.dumps(
        {
            "configured_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "models": manifest,
            "formal_training_started": False,
        },
        indent=2,
    )
)
print("All five defaults now use COCO checkpoints")

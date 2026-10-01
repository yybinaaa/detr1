#!/usr/bin/env python
from pathlib import Path
import sys, json, time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "rtdetr_pytorch"))
import torch, torchvision, yaml, scipy, pycocotools, transformers, onnx, onnxruntime
from src.core import YAMLConfig
from src.misc import dist

assert torch.cuda.is_available()
torch.set_num_threads(4)
dist.set_seed(42)
x = torch.randn(1024, 1024, device="cuda")
y = x @ x
assert torch.isfinite(y).all()
torch.cuda.synchronize()
cfg = YAMLConfig(str(ROOT / "rtdetr_pytorch/configs/weld/rtdetr_r50_weld.yml"), use_amp=True)
report = {
    "torch": torch.__version__,
    "torchvision": torchvision.__version__,
    "cuda": torch.version.cuda,
    "device": torch.cuda.get_device_name(0),
    "cuda_matmul_finite": True,
    "loaders": {},
}
sizes = {
    name: next(
        op["size"]
        for op in cfg.yaml_cfg[name + "_dataloader"]["dataset"]["transforms"]["ops"]
        if op["type"] == "Resize"
    )
    for name in ("train", "val")
}
for name in ("train", "val"):
    size = sizes[name]
    loader = getattr(cfg, name + "_dataloader")
    it = iter(loader)
    rows = []
    for _ in range(4):
        start = time.perf_counter()
        images, targets = next(it)
        assert images.shape[1:] == (3, *size) and images.device.type == "cpu"
        assert torch.isfinite(images).all()
        assert all(t["labels"].min() >= 0 and t["labels"].max() < 7 for t in targets if len(t["labels"]))
        rows.append(
            {
                "seconds": time.perf_counter() - start,
                "shape": list(images.shape),
                "pinned": images.is_pinned(),
                "boxes": sum(len(t["labels"]) for t in targets),
            }
        )
    report["loaders"][name] = {
        "workers": loader.num_workers,
        "live_workers": sum(w.is_alive() for w in it._workers),
        "batches": rows,
    }
    print(name, report["loaders"][name], flush=True)
(ROOT / "reports/preflight.json").write_text(json.dumps(report, indent=2))
print("PREFLIGHT_SUCCESS", json.dumps(report), flush=True)

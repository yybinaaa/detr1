#!/usr/bin/env python
import gc, json, os, sys, time, traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "benchmarks"))
import torch, train

name = sys.argv[1]
original = train.repository_args


def cpu_args(name, repo):
    args = original(name, repo)
    args.device = "cpu"
    return args


train.repository_args = cpu_args
torch.set_num_threads(4)
torch.backends.cudnn.benchmark = False
torch.backends.cuda.matmul.allow_tf32 = True
free, total = torch.cuda.mem_get_info()
if free < 6 * 2**30:
    raise RuntimeError("Less than 6 GiB free; defer profiling until GPU is free")
if name == "rtdetr":
    sys.path.insert(0, str(ROOT / "rtdetr_pytorch"))
    from src.core import YAMLConfig

    cfg = YAMLConfig(str(ROOT / "outputs/rtdetr_r50_weld_1280_120ep/resolved_config.yml"))
    model = cfg.model
    ckpath = ROOT / "outputs/rtdetr_r50_weld_1280_120ep/best.pth"
    ck = torch.load(ckpath, map_location="cpu")
    model.load_state_dict(ck["ema"]["module"] if "ema" in ck else ck["model"], strict=True)
    del ck
    initialization = str(ckpath)
    args = None
else:
    model, criterion, post, args = train.build(name)
    del criterion, post
    ckpath = ROOT / "outputs/benchmarks" / f"{name}_r50_1280_120ep" / "best.pth"
    if ckpath.exists():
        ck = torch.load(ckpath, map_location="cpu")
        model.load_state_dict(ck.get("ema", ck["model"]), strict=True)
        del ck
        initialization = str(ckpath)
    else:
        ckpath = ROOT / "weights" / name / "coco_r50.pth"
        ck = torch.load(ckpath, map_location="cpu")
        state = ck.get("model", ck)
        expected = model.state_dict()
        matched = {k: v for k, v in state.items() if k in expected and v.shape == expected[k].shape}
        model.load_state_dict(matched, strict=False)
        del ck, state, matched
        initialization = str(ckpath)
model = model.cuda().eval()
if name == "rtdetr":
    from PIL import Image
    from torchvision.transforms import functional as TF

    meta = json.loads((ROOT / "data/weld/annotations/instances_val.json").read_text())
    image = TF.to_tensor(
        TF.resize(
            Image.open(ROOT / "data/weld/images/val" / meta["images"][0]["file_name"]).convert("RGB"),
            [1280, 1280],
        )
    )
else:
    image, _ = train.WeldDataset("val", 1280, False)[0]
images = image.unsqueeze(0).cuda()
del image
gc.collect()


def inference():
    return model(images) if name == "rtdetr" else train.forward(name, model, images, None, args, False)


measurements = []
with torch.inference_mode():
    for amp in [False, True]:
        for _ in range(2):
            with torch.cuda.amp.autocast(enabled=amp):
                output = inference()
            del output
        torch.cuda.synchronize()
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        baseline = torch.cuda.memory_allocated()
        for _ in range(3):
            with torch.cuda.amp.autocast(enabled=amp):
                output = inference()
            torch.cuda.synchronize()
            del output
        measurements.append(
            {
                "precision": "autocast_fp16" if amp else "fp32",
                "baseline_allocated_mib": baseline / 2**20,
                "peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
                "peak_reserved_mib": torch.cuda.max_memory_reserved() / 2**20,
            }
        )
row = {
    "model": name,
    "gpu": torch.cuda.get_device_name(0),
    "input": [1, 3, 1280, 1280],
    "parameters": sum(p.numel() for p in model.parameters()),
    "initialization": initialization,
    "measurements": measurements,
    "scope": "Model forward only; no optimizer or EMA replica; per-process PyTorch memory; CUDA context and other processes excluded; GPU shared with ongoing training",
}
p = ROOT / "reports" / f"inference_memory_{name}.json"
p.write_text(json.dumps(row, indent=2))
print(json.dumps(row), flush=True)

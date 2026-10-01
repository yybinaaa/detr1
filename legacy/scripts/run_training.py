#!/usr/bin/env python
"""Run the upstream RT-DETR solver with persistent resource evidence."""

from pathlib import Path
import argparse, json, os, sys, time, subprocess, traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "rtdetr_pytorch"))
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")
import torch, torchvision, yaml
from src.core import YAMLConfig
from src.solver import TASKS
from src.misc import dist


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default=str(ROOT / "rtdetr_pytorch/configs/weld/rtdetr_r50_weld.yml"))
    p.add_argument("--resume")
    p.add_argument("--output")
    p.add_argument("--eval-only", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    if args.resume:
        args.resume = str((ROOT / args.resume).resolve())
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; GPU training is required.")
    if args.eval_only and not args.resume:
        raise ValueError("--eval-only requires --resume")
    torch.set_num_threads(4)
    dist.set_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    weights = ROOT / "weights/rtdetr_r50vd_coco.pth"
    if not args.resume and not weights.is_file():
        raise FileNotFoundError(weights)
    cfg = YAMLConfig(
        args.config, use_amp=True, tuning=str(weights) if not args.resume else "", resume=args.resume or ""
    )
    torch.backends.cudnn.benchmark = bool(cfg.yaml_cfg.get("cudnn_benchmark", True))
    if args.output:
        cfg.output_dir = str((ROOT / args.output).resolve())
    cfg.yaml_cfg["output_dir"] = cfg.output_dir
    out = Path(cfg.output_dir)
    if not args.resume and (out / "log.txt").exists():
        raise RuntimeError(f"{out} already contains a completed run; use --resume or --output.")
    out.mkdir(parents=True, exist_ok=True)
    (out / "resolved_config.yml").write_text(
        yaml.safe_dump({k: v for k, v in cfg.yaml_cfg.items() if k != "__include__"}, sort_keys=False)
    )
    report = {
        "status": "running",
        "torch": torch.__version__,
        "torchvision": torchvision.__version__,
        "cuda_runtime": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0),
        "total_vram_mb": torch.cuda.get_device_properties(0).total_memory / 2**20,
        "config": str(Path(args.config).resolve()),
        "output": str(out),
        "seed": args.seed,
        "batch_size": cfg.yaml_cfg["train_dataloader"]["batch_size"],
        "train_workers": cfg.yaml_cfg["train_dataloader"]["num_workers"],
        "val_workers": cfg.yaml_cfg["val_dataloader"]["num_workers"],
        "mixed_precision": True,
        "cudnn_benchmark": torch.backends.cudnn.benchmark,
        "resolution": next(
            op["size"]
            for op in cfg.yaml_cfg["train_dataloader"]["dataset"]["transforms"]["ops"]
            if op["type"] == "Resize"
        ),
        "val_resolution": next(
            op["size"]
            for op in cfg.yaml_cfg["val_dataloader"]["dataset"]["transforms"]["ops"]
            if op["type"] == "Resize"
        ),
        "val_batch_size": cfg.yaml_cfg["val_dataloader"]["batch_size"],
    }
    print("RUN_METADATA", json.dumps(report), flush=True)
    mon = subprocess.Popen(
        [
            sys.executable,
            str(ROOT / "scripts/resource_monitor.py"),
            "--pid",
            str(os.getpid()),
            "--output",
            str(out / "resources.json"),
        ],
        stdin=subprocess.DEVNULL,
    )
    start = time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    try:
        solver = TASKS[cfg.yaml_cfg["task"]](cfg)
        if args.eval_only:
            solver.val()
        else:
            solver.fit()
        torch.cuda.synchronize()
        report["status"] = "success"
    except BaseException as e:
        report.update(status="failed", error=repr(e), traceback=traceback.format_exc())
        raise
    finally:
        report.update(
            elapsed_seconds=time.monotonic() - start,
            peak_torch_allocated_mb=torch.cuda.max_memory_allocated() / 2**20,
            peak_torch_reserved_mb=torch.cuda.max_memory_reserved() / 2**20,
        )
        mon.terminate()
        try:
            mon.wait(timeout=15)
        except subprocess.TimeoutExpired:
            mon.kill()
            mon.wait()
        if (out / "resources.json").exists():
            resources = json.loads((out / "resources.json").read_text())
            report["observed_gpu_used_mb"] = resources["max_gpu_used_mb"]
            report["observed_gpu_util_percent"] = resources["max_gpu_util_percent"]
            report["observed_data_workers"] = resources["max_data_workers"]
            report["data_worker_cpu_seconds"] = resources["total_worker_cpu_seconds"]
        (out / "run_report.json").write_text(json.dumps(report, indent=2))
        print("RUN_REPORT", json.dumps(report), flush=True)


if __name__ == "__main__":
    main()

#!/usr/bin/env python
"""Six-class weld-only YOLO26n, isolated from historical experiments."""

import argparse
import copy
import fcntl
import hashlib
import json
import os
import signal
import subprocess
import sys
import time
import traceback
from pathlib import Path

import torch
import ultralytics
import yaml
from ultralytics import YOLO
from ultralytics.models.yolo.detect import DetectionTrainer
from ultralytics.nn.tasks import DetectionModel

HERE = Path(__file__).resolve().parent  # models/yolo26n/<version>/code
VERSION_DIR = HERE.parent  # models/yolo26n/<version>
REPO_ROOT = HERE.parents[3]
sys.path.append(str(REPO_ROOT / "common"))
from project_paths import COMMON_DIR  # noqa: E402

MIB = 2**20


def save_json(path, data):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False, default=str))
    os.replace(tmp, path)


def checksum(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_record(source, target):
    old, new = source.state_dict(), target.state_dict()
    loaded = [k for k, v in new.items() if k in old and v.shape == old[k].shape]
    skipped = [k for k in new if k not in loaded]
    non_class = [k for k in skipped if "cv3" not in k]
    if non_class:
        raise RuntimeError(f"Unexpected non-classification tensors not loaded: {non_class}")
    unequal = [k for k in loaded if not torch.equal(new[k].cpu(), old[k].cpu().to(new[k].dtype))]
    if unequal:
        raise RuntimeError(f"Matching COCO tensors changed during initial load: {unequal[:10]}")
    return {
        "matched_tensors": len(loaded),
        "adapted_classification_tensors": skipped,
        "matched_parameter_elements": sum(new[k].numel() for k in loaded),
        "all_matching_tensors_identical_to_coco": True,
    }


class RecordedDetectionTrainer(DetectionTrainer):
    report = None
    report_path = None
    experiment = None

    def get_model(self, cfg=None, weights=None, verbose=True):
        model = super().get_model(cfg=cfg, weights=weights, verbose=verbose)
        if weights is not None:
            key = "resume_weight_load" if self.report.get("resumed") else "actual_training_weight_load"
            self.report[key] = load_record(weights.float(), model)
            save_json(self.report_path, self.report)
        return model

    def optimizer_step(self):
        before = self.scaler.get_scale()
        super().optimizer_step()
        key = "optimizer_updates" if self.scaler.get_scale() >= before else "amp_skipped_updates"
        self.report[key] = self.report.get(key, 0) + 1

    def get_dataloader(self, dataset_path, batch_size=16, rank=0, mode="train"):
        if mode == "val":
            batch_size = int(self.experiment["validation_batch_size"])
        return super().get_dataloader(dataset_path, batch_size=batch_size, rank=rank, mode=mode)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(VERSION_DIR / "yolo_config.yaml"))
    parser.add_argument("--output")
    parser.add_argument("--resume", nargs="?", const="auto", default=None)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="One epoch, 24 training and 16 validation images in separate output.",
    )
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--fraction", type=float, default=1.0)
    parser.add_argument(
        "--skip-coco-eval", action="store_true", help="For an explicitly separated smoke run only."
    )
    args = parser.parse_args()
    if args.smoke and not args.output:
        parser.error("--smoke requires a separate --output")
    cfg = yaml.safe_load(Path(args.config).read_text())
    ex, train_cfg = cfg["experiment"], dict(cfg["train"])
    output = Path(args.output or ex["output"]).resolve()
    output.mkdir(parents=True, exist_ok=True)
    lock = (output / ".run.lock").open("w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise RuntimeError(f"Another YOLO process is using {output}")
    report_path = output / "run_report.json"
    previous = json.loads(report_path.read_text()) if report_path.exists() else {}
    if args.resume and previous.get("status") == "completed":
        print("Already completed:", output, flush=True)
        return
    if args.resume and previous.get("training_completed"):
        subprocess.run(
            [
                sys.executable,
                str(HERE / "yolo_evaluate_coco.py"),
                "--checkpoint",
                str(output / "weights/best.pt"),
                "--output",
                str(output / "unified_coco_metrics.json"),
            ],
            check=True,
        )
        if previous.get("error"):
            previous["recovered_evaluation_error"] = previous["error"]
        for key in ["error", "traceback", "failed_at"]:
            previous.pop(key, None)
        previous.update(
            status="completed",
            finished_at=time.time(),
            unified_coco_metrics=json.loads((output / "unified_coco_metrics.json").read_text()),
        )
        save_json(report_path, previous)
        return
    if (output / "results.csv").exists() and not args.resume:
        raise RuntimeError(f"Existing training results require --resume: {output}")
    weight = Path(ex["checkpoint"])
    actual_sha = checksum(weight)
    if actual_sha != ex["checkpoint_sha256"]:
        raise RuntimeError("Original COCO checkpoint SHA256 mismatch")
    data = yaml.safe_load(Path(train_cfg["data"]).read_text())
    names = data["names"]
    names = list(names.values()) if isinstance(names, dict) else names
    if names != ex["classes"]:
        raise RuntimeError(f"Wrong dataset classes: {names}")
    dataset_root = Path(data["path"])
    counts = {
        split: len([p for p in (dataset_root / "images" / split).iterdir() if p.is_file()])
        for split in ["train", "val"]
    }
    source_counts = dict(counts)
    if args.smoke:
        smoke_data = copy.deepcopy(data)
        for split, count in [("train", 24), ("val", 16)]:
            images = sorted(p for p in (dataset_root / "images" / split).iterdir() if p.is_file())[:count]
            listing = output / f"smoke_{split}.txt"
            listing.write_text("\n".join(str(p) for p in images) + "\n")
            smoke_data[split] = str(listing)
            counts[split] = len(images)
        smoke_yaml = output / "smoke_data.yaml"
        smoke_yaml.write_text(yaml.safe_dump(smoke_data, sort_keys=False))
        train_cfg["data"] = str(smoke_yaml)
        train_cfg["epochs"] = 1
    source = YOLO(str(weight))
    if len(source.model.names) != 80:
        raise RuntimeError("Initial checkpoint is not the full 80-class COCO detector")
    target = DetectionModel(cfg=copy.deepcopy(source.model.yaml), nc=6, ch=3, verbose=False)
    target.load(source.model.float(), verbose=False)
    init = load_record(source.model, target)
    target.eval()
    with torch.inference_mode():
        prediction = target(torch.zeros(1, 3, 64, 64))
    tensors = []

    def collect(value):
        if isinstance(value, torch.Tensor):
            tensors.append(value)
        elif isinstance(value, (tuple, list)):
            [collect(x) for x in value]
        elif isinstance(value, dict):
            [collect(x) for x in value.values()]

    collect(prediction)
    if not tensors or not all(torch.isfinite(t).all().item() for t in tensors):
        raise RuntimeError("CPU forward returned nonfinite outputs")
    report = {
        "model": "yolo26n",
        "num_classes": 6,
        "classes": names,
        "status": "prepared",
        "pid": os.getpid(),
        "output": str(output),
        "initialization": "full_80_class_COCO_detection_pretrained_not_ImageNet_or_old_weld_checkpoint",
        "initial_checkpoint": str(weight),
        "initial_checkpoint_sha256": actual_sha,
        "official_source": "https://docs.ultralytics.com/models/yolo26/",
        "coco_checkpoint_metadata": {
            k: source.ckpt.get(k) for k in ["version", "date", "epoch", "train_metrics"]
        },
        "coco_checkpoint_training_data": source.ckpt.get("train_args", {}).get("data"),
        "initial_weight_load": init,
        "cpu_forward_verified": True,
        "params_total": sum(p.numel() for p in target.parameters()),
        "data": train_cfg["data"],
        "dataset_counts": counts,
        "source_dataset_counts": source_counts,
        "smoke": args.smoke,
        "annotation_sha256": {
            split: checksum(dataset_root / "annotations" / f"instances_{split}.json")
            for split in ["train", "val"]
        },
        "versions": {
            "python": sys.version.split()[0],
            "torch": torch.__version__,
            "torchvision": __import__("torchvision").__version__,
            "ultralytics": ultralytics.__version__,
            "cuda_runtime": torch.version.cuda,
        },
        "environment": str(Path(sys.executable).parent.parent),
        "environment_base_read_only": "/home/seu/anaconda3/envs/env1/lib/python3.11/site-packages",
        "train_settings": train_cfg,
        "validation_batch_size": ex["validation_batch_size"],
        "effective_batch_size": train_cfg["batch"],
        "gradient_accumulation": 1,
        "reference_old_args": ex["reference_old_args"],
        "native_metric_definition": "Ultralytics detection AP, separately labelled from unified COCO metric",
        "native_training_validation_precision": "Ultralytics AMP-dependent default",
        "unified_coco_evaluation_precision": "FP32",
        "unified_coco_best_weights": str(output / "weights/best.pt"),
    }
    if args.resume:
        for k in [
            "initial_weight_load",
            "coco_checkpoint_metadata",
            "optimizer_updates",
            "amp_skipped_updates",
            "peak_torch_allocated_mib",
            "peak_torch_reserved_mib",
            "epochs_completed",
            "last_epoch",
        ]:
            if k in previous:
                report[k] = previous[k]
    save_json(report_path, report)
    del target, source, prediction, tensors
    if args.prepare_only:
        print(
            "PREPARED",
            json.dumps(
                {
                    k: report[k]
                    for k in ["model", "dataset_counts", "params_total", "initial_weight_load", "versions"]
                },
                default=str,
            ),
            flush=True,
        )
        return
    if args.epochs:
        train_cfg["epochs"] = args.epochs
    train_cfg.update(project=str(output.parent), name=output.name, exist_ok=True, fraction=args.fraction)
    report["train_settings"] = train_cfg
    report.update(status="running", started_at=time.time(), resumed=args.resume)
    report["gpu_name"] = torch.cuda.get_device_name(0)
    report["gpu_total_memory_mib"] = torch.cuda.get_device_properties(0).total_memory / MIB
    report["resource_monitor_scope"] = (
        "training and native validation; excludes separate unified COCO inference"
    )
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = True
    monitor = subprocess.Popen(
        [
            sys.executable,
            str(COMMON_DIR / "resource_monitor.py"),
            "--pid",
            str(os.getpid()),
            "--output",
            str(output / "resource_usage.json"),
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    RecordedDetectionTrainer.report = report
    RecordedDetectionTrainer.report_path = report_path
    RecordedDetectionTrainer.experiment = ex
    state = {"epoch_start": time.time()}

    def epoch_start(trainer):
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        state["epoch_start"] = time.time()

    def epoch_end(trainer):
        torch.cuda.synchronize()
        row = {
            "epoch": trainer.epoch + 1,
            "elapsed_seconds": time.time() - state["epoch_start"],
            "torch_peak_allocated_mib": torch.cuda.max_memory_allocated() / MIB,
            "torch_peak_reserved_mib": torch.cuda.max_memory_reserved() / MIB,
            "amp": bool(trainer.amp),
            "gradient_accumulation": int(trainer.accumulate),
            "physical_batch_size": int(trainer.batch_size),
            "effective_batch_size": int(trainer.batch_size * trainer.accumulate),
            "native_metrics": {k: float(v) for k, v in trainer.metrics.items()},
        }
        with (output / "epoch_resources.jsonl").open("a") as handle:
            handle.write(json.dumps(row) + "\n")
        report.update(last_epoch=row["epoch"], latest_native_metrics=row["native_metrics"])
        report["epochs_completed"] = row["epoch"]
        report["peak_torch_allocated_mib"] = max(
            report.get("peak_torch_allocated_mib", 0), row["torch_peak_allocated_mib"]
        )
        report["peak_torch_reserved_mib"] = max(
            report.get("peak_torch_reserved_mib", 0), row["torch_peak_reserved_mib"]
        )
        save_json(report_path, report)

    save_json(report_path, report)
    try:
        checkpoint = (
            Path(args.resume) if args.resume and args.resume != "auto" else output / "weights/last.pt"
        )
        if args.resume and not checkpoint.exists():
            raise FileNotFoundError(f"Missing resume checkpoint: {checkpoint}")
        model = YOLO(str(checkpoint if args.resume else weight))
        if args.resume and list(model.names.values()) != ex["classes"]:
            raise RuntimeError("Resume checkpoint is not the new six-class weld experiment")
        model.add_callback("on_train_epoch_start", epoch_start)
        model.add_callback("on_fit_epoch_end", epoch_end)
        result = model.train(trainer=RecordedDetectionTrainer, resume=bool(args.resume), **train_cfg)
        report["native_final_results"] = result.results_dict if result is not None else {}
        report["training_completed"] = True
        save_json(report_path, report)
        monitor.terminate()
        try:
            monitor.wait(timeout=15)
        except subprocess.TimeoutExpired:
            monitor.kill()
            monitor.wait()
        del model
        torch.cuda.empty_cache()
        if not args.skip_coco_eval:
            subprocess.run(
                [
                    sys.executable,
                    str(HERE / "yolo_evaluate_coco.py"),
                    "--checkpoint",
                    str(output / "weights/best.pt"),
                    "--output",
                    str(output / "unified_coco_metrics.json"),
                ],
                check=True,
            )
            report["unified_coco_metrics"] = json.loads((output / "unified_coco_metrics.json").read_text())
        report.update(
            status="completed", finished_at=time.time(), elapsed_seconds=time.time() - report["started_at"]
        )
    except BaseException as error:
        report.update(
            status="failed" if not isinstance(error, KeyboardInterrupt) else "interrupted",
            failed_at=time.time(),
            error=repr(error),
            traceback=traceback.format_exc(),
        )
        raise
    finally:
        if monitor.poll() is None:
            monitor.terminate()
            try:
                monitor.wait(timeout=15)
            except subprocess.TimeoutExpired:
                monitor.kill()
                monitor.wait()
        resource = output / "resource_usage.json"
        if resource.exists():
            summary = {k: v for k, v in json.loads(resource.read_text()).items() if k != "samples"}
            if args.resume and previous.get("resource_monitor_summary"):
                history = previous.get("resource_monitor_history", []) + [
                    previous["resource_monitor_summary"]
                ]
                report["resource_monitor_history"] = history
                for key in [
                    "max_gpu_used_mb",
                    "max_gpu_util_percent",
                    "max_data_workers",
                    "max_process_tree_rss_mb",
                ]:
                    summary[key] = max(summary.get(key, 0), previous["resource_monitor_summary"].get(key, 0))
            report["resource_monitor_summary"] = summary
        save_json(report_path, report)


if __name__ == "__main__":

    def interrupt(signum, frame):
        raise KeyboardInterrupt(f"Signal {signum}")

    signal.signal(signal.SIGTERM, interrupt)
    main()

#!/usr/bin/env python
"""Batch-one native inference profiling; fresh process per precision, idle GPU."""

import argparse
import csv
import datetime
import fcntl
import hashlib
import json
import math
import os
import statistics
import subprocess
import sys
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
from project_paths import DATA_ROOT, REPORTS_ROOT, SERVER_ROOT, code_dir, version_dir

ROOT = SERVER_ROOT  # working directory of child processes, as before
NAMES = ["overlap", "porosity", "slag", "spatter", "undercut", "weld"]
MODELS = ["rtdetr", "detr", "deformable_detr", "dab_detr", "dn_detr", "dino", "yolo"]
DEFAULT_RESULTS = REPORTS_ROOT / "performance"


def atomic_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False))
    os.replace(tmp, path)


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def smi(fields, kind="gpu"):
    p = subprocess.run(
        ["nvidia-smi", "--query-" + kind + "=" + ",".join(fields), "--format=csv,noheader,nounits"],
        capture_output=True,
        text=True,
        timeout=10,
    )
    if p.returncode:
        raise RuntimeError(p.stderr.strip() or "nvidia-smi failed")
    return [[x.strip() for x in row.split(",")] for row in p.stdout.splitlines() if row.strip()]


def idle_check():
    started = time.monotonic()
    deadline = started + 30
    util = []
    consecutive = 0
    while True:
        others = [
            r
            for r in smi(["pid", "used_gpu_memory"], "compute-apps")
            if r[0].isdigit() and int(r[0]) != os.getpid()
        ]
        if others:
            raise RuntimeError("GPU has other compute processes: " + repr(others))
        sample = max(float(r[0]) for r in smi(["utilization.gpu"]))
        util.append(sample)
        consecutive = consecutive + 1 if sample <= 10 else 0
        if consecutive >= 3:
            return {
                "other_compute_processes": others,
                "utilization_samples_percent": util,
                "waited_seconds": time.monotonic() - started,
                "required_consecutive_idle_samples": 3,
            }
        if time.monotonic() >= deadline:
            raise RuntimeError(
                "GPU utilization did not settle within 30 seconds despite no other compute PIDs: "
                + repr(util)
            )
        time.sleep(min(1, max(0, deadline - time.monotonic())))


def process_memory():
    try:
        values = [
            float(r[1])
            for r in smi(["pid", "used_gpu_memory"], "compute-apps")
            if r[0].isdigit() and int(r[0]) == os.getpid() and r[1].replace(".", "", 1).isdigit()
        ]
        return sum(values) if values else None
    except Exception:
        return None


def percentile(values, p):
    values = sorted(values)
    rank = (len(values) - 1) * p / 100
    lo = int(math.floor(rank))
    hi = int(math.ceil(rank))
    return values[lo] + (values[hi] - values[lo]) * (rank - lo)


def summarize(values):
    mean = statistics.mean(values)
    return dict(
        samples=len(values),
        mean_ms=mean,
        p50_ms=percentile(values, 50),
        p95_ms=percentile(values, 95),
        min_ms=min(values),
        max_ms=max(values),
        std_ms=statistics.pstdev(values),
        fps=1000 / mean,
    )


def transform_tree(value, torch, cpu=False):
    if torch.is_tensor(value):
        return value.detach().cpu() if cpu else value.float() if value.is_floating_point() else value
    if isinstance(value, dict):
        return {k: transform_tree(v, torch, cpu) for k, v in value.items()}
    if isinstance(value, list):
        return [transform_tree(v, torch, cpu) for v in value]
    if isinstance(value, tuple):
        return tuple(transform_tree(v, torch, cpu) for v in value)
    return value


def require_finite(value, torch):
    if torch.is_tensor(value):
        if value.is_floating_point() and not torch.isfinite(value).all().item():
            raise RuntimeError("Non-finite inference output")
    elif isinstance(value, dict):
        for v in value.values():
            require_finite(v, torch)
    elif isinstance(value, (tuple, list)):
        for v in value:
            require_finite(v, torch)


def unwrap_ema(ck):
    state = ck.get("ema", ck.get("model"))
    if state is None:
        raise ValueError("Checkpoint has no EMA/model weights")
    if isinstance(state, dict) and isinstance(state.get("module"), dict):
        state = state["module"]
    if hasattr(state, "state_dict"):
        state = state.state_dict()
    if not isinstance(state, dict):
        raise ValueError("Unsupported checkpoint representation")
    return state, "ema" if "ema" in ck else "model"


def load_train():
    sys.path.insert(0, str(HERE))
    import model_factory

    return model_factory


def build_adapter(cli, torch, device="cuda"):
    import numpy as np
    from torchvision.transforms import functional as TF

    if cli.model == "yolo":
        import ultralytics
        from ultralytics import YOLO
        from ultralytics.data.augment import LetterBox
        from ultralytics.utils import ops

        try:
            from ultralytics.utils.nms import non_max_suppression
        except ImportError:
            non_max_suppression = ops.non_max_suppression
        wrapper = YOLO(str(cli.checkpoint))
        model = wrapper.model.float().eval()
        end2end = bool(getattr(model, "end2end", False))
        names = model.names
        ordered = [names[k] for k in sorted(names)] if isinstance(names, dict) else list(names)
        if ordered != NAMES:
            raise ValueError("YOLO checkpoint class mismatch: " + repr(ordered))
        letterbox = LetterBox(new_shape=(cli.size, cli.size), auto=False, stride=int(model.stride.max()))

        def preprocess(im):
            bgr = np.asarray(im)[:, :, ::-1]
            boxed = letterbox(image=bgr)
            tensor = (
                torch.from_numpy(np.ascontiguousarray(boxed[:, :, ::-1].transpose(2, 0, 1)))
                .float()
                .div_(255)
                .unsqueeze(0)
            )
            return tensor.cuda(non_blocking=False)

        def forward(images):
            return model(images)

        def post(outputs, sizes):
            predictions = non_max_suppression(
                outputs, conf_thres=0.25, iou_thres=0.7, nc=len(NAMES), max_det=300, end2end=end2end
            )
            for prediction in predictions:
                ops.scale_boxes(
                    (cli.size, cli.size), prediction[:, :4], tuple(int(x) for x in sizes[0].tolist())
                )
            return predictions

        metadata = {
            "engine": "ultralytics",
            "ultralytics_version": ultralytics.__version__,
            "architecture": str(getattr(model, "yaml", {}).get("yaml_file", "checkpoint architecture")),
            "checkpoint_state": "checkpoint EMA/model loaded by Ultralytics",
            "preprocessing": "decoded RGB PIL -> BGR ndarray -> CPU LetterBox(auto=False) -> RGB CHW float32/255 -> H2D",
            "postprocessing": {
                "type": (
                    "end2end confidence filter and original-coordinate scaling"
                    if end2end
                    else "Ultralytics NMS and original-coordinate scaling"
                ),
                "end2end": end2end,
                "confidence_threshold": 0.25,
                "iou_threshold": None if end2end else 0.7,
                "max_det": 300,
            },
        }
    elif cli.model == "rtdetr":
        sys.path.insert(0, str(code_dir("rtdetr", cli.version)))
        from src.core import YAMLConfig

        config = cli.config or version_dir("rtdetr", cli.version) / "rtdetr_native.yml"
        cfg = YAMLConfig(str(config))
        if int(cfg.yaml_cfg.get("num_classes", -1)) != len(NAMES):
            raise ValueError("RT-DETR config is not six-class")
        model = cfg.model
        post_module = cfg.postprocessor.to(device).eval()
        ck = torch.load(cli.checkpoint, map_location="cpu")
        if ck.get("config", {}).get("classes", NAMES) != NAMES:
            raise ValueError("RT-DETR checkpoint class mismatch")
        state, state_type = unwrap_ema(ck)
        model.load_state_dict(state, strict=True)
        del ck, state

        def preprocess(im):
            return (
                TF.to_tensor(im.resize((cli.size, cli.size), resample=2))
                .unsqueeze(0)
                .cuda(non_blocking=False)
            )

        def forward(images):
            return model(images)

        def post(outputs, sizes):
            return post_module(outputs, sizes.flip(-1))

        metadata = {
            "engine": "native RT-DETR PyTorch",
            "checkpoint_state": state_type,
            "config": str(config),
            "preprocessing": "decoded RGB PIL -> CPU PIL bilinear square resize -> CHW float32/255 -> H2D",
            "postprocessing": {
                "type": "RTDETRPostProcessor",
                "num_top_queries": post_module.num_top_queries,
                "target_size_order": "width,height",
            },
        }
    else:
        train = load_train()
        original = train.repository_args

        def cpu_args(name, repo, num_classes):
            args = original(name, repo, num_classes)
            args.device = "cpu"
            return args

        train.repository_args = cpu_args
        model, criterion, posts, args = train.build(cli.model, cli.version)
        del criterion
        ck = torch.load(cli.checkpoint, map_location="cpu")
        if ck.get("config", {}).get("classes") != NAMES:
            raise ValueError("Checkpoint is not six-class weld-only experiment")
        state, state_type = unwrap_ema(ck)
        model.load_state_dict(state, strict=True)
        del ck, state

        def preprocess(im):
            tensor = TF.normalize(
                TF.to_tensor(im.resize((cli.size, cli.size), resample=2)),
                [0.485, 0.456, 0.406],
                [0.229, 0.224, 0.225],
            )
            return tensor.unsqueeze(0).cuda(non_blocking=False)

        def forward(images):
            return train.forward(cli.model, model, images, None, args, False)[0]

        def post(outputs, sizes):
            return posts["bbox"](outputs, sizes)

        metadata = {
            "engine": "native official repository",
            "checkpoint_state": state_type,
            "preprocessing": "decoded RGB PIL -> CPU PIL bilinear square resize -> CHW float32/255 -> ImageNet normalization -> H2D",
            "postprocessing": {
                "type": type(posts["bbox"]).__name__,
                "parameters": repr(posts["bbox"]),
                "target_size_order": "height,width",
            },
        }
    model = model.to(device).eval()
    parameters = sum(p.numel() for p in model.parameters())
    metadata.update(
        parameters=parameters,
        parameters_million=parameters / 1e6,
        trainable_parameters_at_load=sum(p.numel() for p in model.parameters() if p.requires_grad),
        checkpoint_sha256=sha256(cli.checkpoint),
        deployment_fusion=False,
    )
    return model, preprocess, forward, post, metadata


def count_partial_flops(call, torch):
    result = {
        "gflops": None,
        "complete": False,
        "reason": "No validated complete counter for native graph; profiler omits normalization, activations, indexing, interpolation and custom deformable-attention work.",
        "definition": "Partial conv/matmul FLOPs follow installed PyTorch profiler (multiply plus add counts as two). Batch=1, model forward only.",
    }
    try:
        with torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
            with_flops=True,
        ) as prof:
            output = call()
            torch.cuda.synchronize()
            del output
        counted = [
            dict(operator=x.key, flops=int(x.flops), calls=x.count) for x in prof.key_averages() if x.flops
        ]
        result.update(
            partial_counted_operator_gflops=sum(x["flops"] for x in counted) / 1e9, counted_operators=counted
        )
    except Exception as error:
        result["profiler_error"] = repr(error)
    return result


def worker(cli):
    idle = idle_check()
    import gc

    import torch
    import torchvision
    from PIL import Image

    torch.set_num_threads(4)
    torch.manual_seed(42)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    annotation = DATA_ROOT / "annotations/instances_val.json"
    data = json.loads(annotation.read_text())
    if [c["name"] for c in data["categories"]] != NAMES:
        raise ValueError("Validation class mismatch")
    all_images = sorted(data["images"], key=lambda row: row["id"])
    count = min(cli.samples, len(all_images))
    if not count:
        raise ValueError("No validation images")
    selected = [
        all_images[i]
        for i in sorted(set(round(i * (len(all_images) - 1) / max(1, count - 1)) for i in range(count)))
    ]
    images = []
    for info in selected:
        with Image.open(DATA_ROOT / "images/val" / info["file_name"]) as source:
            images.append(source.convert("RGB").copy())
    model, preprocess, forward, post, metadata = build_adapter(cli, torch)
    gc.collect()
    torch.cuda.empty_cache()
    amp = cli.precision == "autocast_fp16"
    memory_samples = []
    scopes = []
    smi_fields = [
        "name",
        "driver_version",
        "memory.total",
        "power.limit",
        "clocks.current.graphics",
        "clocks.current.memory",
    ]
    try:
        gpu_smi = dict(zip(smi_fields, smi(smi_fields)[0]))
    except Exception as error:
        gpu_smi = {"error": repr(error)}

    def amp_context():
        return torch.cuda.amp.autocast(enabled=amp, dtype=torch.float16)

    with torch.inference_mode():
        for scope in ["model_forward", "decoded_image_to_cpu_detections"]:

            def operation(index):
                im = images[index % len(images)]
                tensor = preprocess(im)
                size = torch.tensor([[im.height, im.width]], device="cuda", dtype=torch.int64)
                with amp_context():
                    outputs = forward(tensor)
                if scope == "decoded_image_to_cpu_detections":
                    with torch.cuda.amp.autocast(enabled=False):
                        detections = post(transform_tree(outputs, torch), size)
                    return transform_tree(detections, torch, cpu=True)
                return outputs

            for i in range(cli.warmup):
                output = operation(i)
                require_finite(output, torch)
                del output
            torch.cuda.synchronize()
            gc.collect()
            baseline = torch.cuda.memory_allocated()
            torch.cuda.reset_peak_memory_stats()
            memory_samples.append(process_memory())
            wall_times = []
            gpu_times = []
            allocated_peak = baseline
            reserved_peak = torch.cuda.memory_reserved()
            start_event = torch.cuda.Event(enable_timing=True)
            end_event = torch.cuda.Event(enable_timing=True)
            for i in range(cli.samples):
                if scope == "model_forward":
                    tensor = preprocess(images[i % len(images)])

                    def measured():
                        with amp_context():
                            return forward(tensor)

                else:

                    def measured():
                        return operation(i)

                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                if scope == "model_forward":
                    start_event.record()
                start = time.perf_counter()
                output = measured()
                if scope == "model_forward":
                    end_event.record()
                torch.cuda.synchronize()
                wall_times.append((time.perf_counter() - start) * 1000)
                if scope == "model_forward":
                    gpu_times.append(start_event.elapsed_time(end_event))
                allocated_peak = max(allocated_peak, torch.cuda.max_memory_allocated())
                reserved_peak = max(reserved_peak, torch.cuda.max_memory_reserved())
                require_finite(output, torch)
                del output
                if scope == "model_forward":
                    del tensor
            memory_samples.append(process_memory())
            row = {
                "scope": scope,
                "wall_latency": summarize(wall_times),
                "wall_latency_samples_ms": wall_times,
                "baseline_allocated_mib": baseline / 2**20,
                "peak_allocated_mib": allocated_peak / 2**20,
                "peak_reserved_mib": reserved_peak / 2**20,
            }
            if gpu_times:
                row.update(cuda_event_latency=summarize(gpu_times), cuda_event_latency_samples_ms=gpu_times)
            scopes.append(row)
        tensor = preprocess(images[0])
        with amp_context():
            flops = count_partial_flops(lambda: forward(tensor), torch)
        del tensor
    sampled = [x for x in memory_samples if x is not None]
    return {
        "status": "success",
        "model": cli.model,
        "precision": cli.precision,
        "checkpoint": str(cli.checkpoint),
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "pid": os.getpid(),
        "python": sys.executable,
        "torch_version": torch.__version__,
        "torchvision_version": torchvision.__version__,
        "cuda_runtime": torch.version.cuda,
        "gpu_name": torch.cuda.get_device_name(0),
        "nvidia_smi_at_start": gpu_smi,
        "idle_check": idle,
        "classes": NAMES,
        "input_shape": [1, 3, cli.size, cli.size],
        "batch_size": 1,
        "warmup_per_scope": cli.warmup,
        "timed_iterations_per_scope": cli.samples,
        "tf32_allowed": False,
        "cudnn_benchmark": False,
        "cpu_threads": 4,
        "finite_check": "All nested floating outputs checked on warmup and every timed request outside timing window",
        "model_metadata": metadata,
        "measurements": scopes,
        "flops": flops,
        "validation_annotation_sha256": sha256(annotation),
        "validation_image_count": len(all_images),
        "sample_image_ids": [x["id"] for x in selected],
        "nvidia_smi_process_memory_observed_max_mib": max(sampled) if sampled else None,
        "nvidia_smi_process_memory_sampling": "before and after each timed scope; observed maximum, not a continuously measured true peak",
        "memory_definition": "PyTorch peak includes model, one input and temporaries; reserved includes allocator cache. CUDA context excluded from PyTorch and included in nvidia-smi. No optimizer or EMA replica.",
        "pipeline_definition": "Decoded RGB image in host RAM -> CPU preprocessing -> tensor H2D -> forward -> native bbox postprocess/YOLO NMS -> CPU detection tensors. Excludes disk I/O, image decoding, visualization, network and metric calculation.",
        "forward_definition": "Already preprocessed batch-one GPU tensor -> native model outputs; excludes CPU preprocessing, H2D, postprocess and D2H. Wall includes Python/launch overhead and CUDA synchronization; CUDA events give stream elapsed time.",
    }


def update_csv(directory):
    rows = []
    for path in sorted(Path(directory).glob("*.json")):
        if path.name.endswith(".worker.json"):
            continue
        try:
            report = json.loads(path.read_text())
        except (ValueError, OSError):
            continue
        for run in report.get("precisions", []):
            if run.get("status") != "success":
                continue
            for measure in run["measurements"]:
                latency = measure["wall_latency"]
                meta = run["model_metadata"]
                rows.append(
                    {
                        "model": run["model"],
                        "precision": run["precision"],
                        "scope": measure["scope"],
                        "parameters": meta["parameters"],
                        "parameters_million": meta["parameters_million"],
                        "input_size": run["input_shape"][-1],
                        "batch": 1,
                        "samples": latency["samples"],
                        "mean_ms": latency["mean_ms"],
                        "p50_ms": latency["p50_ms"],
                        "p95_ms": latency["p95_ms"],
                        "fps": latency["fps"],
                        "peak_allocated_mib": measure["peak_allocated_mib"],
                        "peak_reserved_mib": measure["peak_reserved_mib"],
                        "nvidia_smi_observed_max_mib": run["nvidia_smi_process_memory_observed_max_mib"],
                        "gflops_complete": "",
                        "partial_operator_gflops": run["flops"].get("partial_counted_operator_gflops", ""),
                        "checkpoint": run["checkpoint"],
                        "checkpoint_sha256": meta["checkpoint_sha256"],
                    }
                )
    if rows:
        target = Path(directory) / "summary.csv"
        tmp = target.with_suffix(".csv.tmp")
        with tmp.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        os.replace(tmp, target)
    return len(rows)


def check_inputs(cli):
    if cli.size != 1280:
        raise ValueError("Protocol requires 1280 square input")
    if cli.warmup < 20 or cli.samples < 100:
        raise ValueError("At least 20 warmups and 100 timed samples required")
    checkpoint = Path(cli.checkpoint).resolve()
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    annotation = DATA_ROOT / "annotations/instances_val.json"
    data = json.loads(annotation.read_text())
    if [c["name"] for c in data["categories"]] != NAMES:
        raise ValueError("Expected six weld-only classes")
    if cli.config and not cli.config.is_file():
        raise FileNotFoundError(cli.config)
    return {
        "model": cli.model,
        "checkpoint": str(checkpoint),
        "checkpoint_exists": True,
        "checkpoint_content_checked": False,
        "validation_images": len(data["images"]),
        "classes": NAMES,
        "gpu_used": False,
    }


def orchestrate(cli):
    check_inputs(cli)
    idle_check()
    directory = Path(cli.output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    lock = (REPORTS_ROOT / ".performance.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    results = []
    for precision in ["fp32", "autocast_fp16"]:
        target = directory / (cli.model + "." + precision + ".worker.json")
        if target.exists():
            target.unlink()
        command = [
            sys.executable,
            str(Path(__file__).resolve()),
            "--model",
            cli.model,
            "--checkpoint",
            str(cli.checkpoint),
            "--size",
            str(cli.size),
            "--warmup",
            str(cli.warmup),
            "--samples",
            str(cli.samples),
            "--version",
            cli.version,
            "--worker",
            "--precision",
            precision,
            "--worker-output",
            str(target),
        ]
        if cli.config:
            command.extend(["--config", str(cli.config)])
        with (directory / (cli.model + "." + precision + ".log")).open("w") as log:
            process = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, cwd=str(ROOT))
        result = (
            json.loads(target.read_text())
            if target.exists()
            else {"status": "failed", "error": "Worker did not write report", "precision": precision}
        )
        result["worker_exit_code"] = process.returncode
        results.append(result)
    report = {
        "status": (
            "success" if len(results) == 2 and all(r["status"] == "success" for r in results) else "failed"
        ),
        "model": cli.model,
        "checkpoint": str(cli.checkpoint),
        "precisions": results,
        "protocol": str(HERE / "performance_protocol.json"),
    }
    atomic_json(directory / (cli.model + ".json"), report)
    update_csv(directory)
    print(
        json.dumps(
            {"model": cli.model, "status": report["status"], "report": str(directory / (cli.model + ".json"))}
        ),
        flush=True,
    )
    if report["status"] != "success":
        raise RuntimeError("Inference profiling failed; inspect worker logs/report")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", choices=MODELS)
    p.add_argument("--version", default="v1_base", help="model version folder")
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--config", type=Path, help="RT-DETR native six-class YAML")
    p.add_argument(
        "--manifest",
        type=Path,
        help="JSON list or {models:[...]} containing model/checkpoint/config/python/environment",
    )
    p.add_argument("--output-dir", type=Path, default=DEFAULT_RESULTS)
    p.add_argument("--size", type=int, default=1280)
    p.add_argument("--warmup", type=int, default=20)
    p.add_argument("--samples", type=int, default=100)
    p.add_argument(
        "--check", action="store_true", help="CPU input checks only; no torch import or CUDA initialization"
    )
    p.add_argument(
        "--check-load",
        action="store_true",
        help="Together with --check: build six-class model and strict-load checkpoint entirely on CPU",
    )
    p.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--precision", choices=["fp32", "autocast_fp16"], help=argparse.SUPPRESS)
    p.add_argument("--worker-output", type=Path, help=argparse.SUPPRESS)
    cli = p.parse_args()
    if cli.manifest:
        manifest = json.loads(cli.manifest.read_text())
        entries = manifest.get("models", []) if isinstance(manifest, dict) else manifest
        if not entries:
            raise ValueError("Manifest has no models")
        for entry in entries:
            command = [
                entry.get("python", sys.executable),
                str(Path(__file__).resolve()),
                "--model",
                entry["model"],
                "--version",
                entry.get("version", "v1_base"),
                "--checkpoint",
                str(entry["checkpoint"]),
                "--output-dir",
                str(cli.output_dir),
                "--warmup",
                str(cli.warmup),
                "--samples",
                str(cli.samples),
            ]
            if entry.get("config"):
                command.extend(["--config", str(entry["config"])])
            if cli.check:
                command.append("--check")
            if cli.check_load:
                command.append("--check-load")
            env = os.environ.copy()
            env.update({str(k): str(v) for k, v in entry.get("environment", {}).items()})
            subprocess.run(command, check=True, env=env, cwd=str(ROOT))
        return
    if not cli.model or not cli.checkpoint:
        p.error("--model and --checkpoint required without --manifest")
    cli.checkpoint = cli.checkpoint.resolve()
    if cli.config:
        cli.config = cli.config.resolve()
    if cli.check:
        result = check_inputs(cli)
        if cli.check_load:
            import torch

            torch.set_num_threads(4)
            model, preprocess, forward, post, metadata = build_adapter(cli, torch, device="cpu")
            assert not torch.cuda.is_initialized(), "CPU check initialized CUDA unexpectedly"
            result.update(checkpoint_content_checked=True, strict_model_loaded=True, model_metadata=metadata)
        print(json.dumps(result))
        return
    if cli.worker:
        try:
            result = worker(cli)
        except Exception as error:
            result = {
                "status": "failed",
                "model": cli.model,
                "precision": cli.precision,
                "error": repr(error),
                "traceback": traceback.format_exc(),
            }
            atomic_json(cli.worker_output, result)
            raise
        atomic_json(cli.worker_output, result)
    else:
        orchestrate(cli)


if __name__ == "__main__":
    main()

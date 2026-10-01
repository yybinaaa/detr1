#!/usr/bin/env python
"""Join formal six-class training, shared COCO metrics and native inference profiles.
Missing measurements remain null. Smoke results are excluded by default.
"""

import argparse
import csv
import json
import os
from pathlib import Path

from project_paths import OUTPUTS_ROOT, REPORTS_ROOT

MODELS = ["rtdetr", "detr", "deformable_detr", "dab_detr", "dn_detr", "dino", "yolo26n"]


def read(path):
    try:
        return json.loads(path.read_text())
    except (FileNotFoundError, ValueError):
        return {}


def jsonl(path):
    rows = []
    if path.exists():
        for line in path.read_text().splitlines():
            try:
                rows.append(json.loads(line))
            except ValueError:
                continue
    return rows


def atomic_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False))
    os.replace(tmp, path)


def csv_rows(path):
    if not path.exists():
        return []
    with path.open(newline="") as f:
        return [{k.strip(): v.strip() for k, v in row.items()} for row in csv.DictReader(f)]


def num(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def epoch(value):
    number = num(value)
    return int(number) if number is not None else None


def best_row(rows, key):
    usable = [r for r in rows if num(r.get(key)) is not None]
    return max(usable, key=lambda r: float(r[key])) if usable else {}


def metric_values(row):
    values = row.get("coco_metrics", [])
    return (values[0], values[1]) if len(values) >= 2 else (None, None)


def native_yolo_metrics(directory, report):
    rows = csv_rows(directory / "results.csv")
    last = rows[-1] if rows else {}
    best_ap = best_row(rows, "metrics/mAP50-95(B)")
    best_ap50 = best_row(rows, "metrics/mAP50(B)")
    return {
        "definition": "Ultralytics native AP; not shared StableCOCOeval",
        "source": str(directory / "results.csv"),
        "last_epoch": epoch(last.get("epoch", report.get("last_epoch"))),
        "last_map50_95": num(last.get("metrics/mAP50-95(B)")),
        "last_map50": num(last.get("metrics/mAP50(B)")),
        "highest_native_map50_95": num(best_ap.get("metrics/mAP50-95(B)")),
        "highest_native_map50_95_epoch": epoch(best_ap.get("epoch")),
        "highest_native_map50": num(best_ap50.get("metrics/mAP50(B)")),
        "highest_native_map50_epoch": epoch(best_ap50.get("epoch")),
    }


def metric_record(model, directory, report):
    history = jsonl(directory / "metrics.jsonl")
    valid = [r for r in history if len(r.get("coco_metrics", [])) >= 2]
    if model == "yolo26n":
        source = directory / "unified_coco_metrics.json"
        shared = read(source) or report.get("unified_coco_metrics", {})
        native = native_yolo_metrics(directory, report)
        values = shared.get("metrics", [])
        ap = shared.get("map50_95", values[0] if len(values) > 0 else None)
        ap50 = shared.get("map50", values[1] if len(values) > 1 else None)
        return {
            "comparison_map50_95": ap,
            "comparison_map50": ap50,
            "comparison_metric_source": str(source),
            "comparison_checkpoint": shared.get("checkpoint", str(directory / "weights/best.pt")),
            "comparison_metric_definition": shared.get(
                "metric_definition", "shared StableCOCOeval on native-selected best checkpoint"
            ),
            "checkpoint_selection": "Ultralytics native fitness selects best.pt; shared COCO evaluates that checkpoint once after training",
            "shared_coco_coverage": "best checkpoint only; no complete per-epoch shared COCO history",
            "best_map50_95": None,
            "best_map50_95_epoch": None,
            "best_map50": None,
            "best_map50_epoch": None,
            "best_checkpoint_map50_95": ap,
            "best_checkpoint_map50": ap50,
            "last_map50_95": None,
            "last_map50": None,
            "last_completed_epoch": native["last_epoch"],
            "native_yolo_metrics": native,
        }
    last = valid[-1] if valid else {}
    best = max(valid, key=lambda r: r["coco_metrics"][0]) if valid else {}
    best50 = max(valid, key=lambda r: r["coco_metrics"][1]) if valid else {}
    last_ap, last_ap50 = metric_values(last)
    ap, ap50 = metric_values(best)
    return {
        "comparison_map50_95": ap,
        "comparison_map50": ap50,
        "comparison_metric_source": str(directory / "metrics.jsonl"),
        "comparison_checkpoint": str(directory / "best.pth"),
        "comparison_metric_definition": "shared StableCOCOeval mAP50-95/AP50, maxDets=100, all six classes",
        "checkpoint_selection": "highest shared validation mAP50-95, EMA checkpoint",
        "shared_coco_coverage": "each completed epoch",
        "best_map50_95": ap,
        "best_map50_95_epoch": best.get("epoch"),
        "best_map50": metric_values(best50)[1],
        "best_map50_epoch": best50.get("epoch"),
        "best_checkpoint_map50_95": ap,
        "best_checkpoint_map50": ap50,
        "last_map50_95": last_ap,
        "last_map50": last_ap50,
        "last_completed_epoch": last.get("epoch", report.get("last_epoch")),
    }


def inference_record(model, directory, performance_dir):
    key = "yolo" if model == "yolo26n" else model
    source = performance_dir / (key + ".json")
    report = read(source)
    result = {
        "inference_status": report.get("status", "not_measured"),
        "performance_report_path": str(source),
        "parameters": None,
        "parameters_million": None,
        "parameter_source": None,
        "inference_measurements": [],
        "gflops_complete": None,
        "gflops_note": "No validated complete counter; partial operator FLOPs must not be presented as complete GFLOPs",
    }
    scopes = ["forward", "pipeline"]
    for precision in ["fp32", "autocast_fp16"]:
        result[precision + "_status"] = "not_measured"
        result[precision + "_nvidia_smi_observed_max_mib"] = None
        for scope in scopes:
            for field in ["mean_ms", "p50_ms", "p95_ms", "fps", "peak_allocated_mib", "peak_reserved_mib"]:
                result[precision + "_" + scope + "_" + field] = None
    if not report:
        return result
    checkpoint = Path(report.get("checkpoint", "/nonexistent")).resolve()
    if not checkpoint.is_relative_to(directory.resolve()):
        result["inference_status"] = "checkpoint_output_mismatch"
        return result
    for run in report.get("precisions", []):
        precision = run.get("precision")
        if precision not in ["fp32", "autocast_fp16"]:
            continue
        result[precision + "_status"] = run.get("status", "unknown")
        if run.get("status") != "success":
            continue
        meta = run.get("model_metadata", {})
        result.update(
            parameters=meta.get("parameters"),
            parameters_million=meta.get("parameters_million"),
            parameter_source=str(source),
            benchmark_deployment_fusion=meta.get("deployment_fusion"),
            performance_checkpoint_sha256=meta.get("checkpoint_sha256"),
        )
        result[precision + "_nvidia_smi_observed_max_mib"] = run.get(
            "nvidia_smi_process_memory_observed_max_mib"
        )
        result[precision + "_partial_operator_gflops"] = run.get("flops", {}).get(
            "partial_counted_operator_gflops"
        )
        for measure in run.get("measurements", []):
            scope = "forward" if measure["scope"] == "model_forward" else "pipeline"
            latency = measure["wall_latency"]
            for field in ["mean_ms", "p50_ms", "p95_ms", "fps"]:
                result[precision + "_" + scope + "_" + field] = latency.get(field)
            for field in ["peak_allocated_mib", "peak_reserved_mib"]:
                result[precision + "_" + scope + "_" + field] = measure.get(field)
            result["inference_measurements"].append(
                {
                    "precision": precision,
                    "scope": measure["scope"],
                    "wall_latency": latency,
                    "peak_allocated_mib": measure.get("peak_allocated_mib"),
                    "peak_reserved_mib": measure.get("peak_reserved_mib"),
                    "source": str(source),
                    "checkpoint": run.get("checkpoint"),
                    "checkpoint_sha256": meta.get("checkpoint_sha256"),
                }
            )
    return result


def build_row(model, directory, performance_dir):
    report_path = directory / "run_report.json"
    report = read(report_path)
    cfg = read(directory / "config.json")
    resource_path = directory / "resource_usage.json" if model == "yolo26n" else directory / "resources.json"
    resources = (
        report.get("resource_monitor_summary", {}) or read(resource_path) or report.get("resources", {})
    )
    epoch_resources = jsonl(directory / "epoch_resources.jsonl")
    allocated = report.get("peak_allocated_mib", report.get("peak_torch_allocated_mib"))
    reserved = report.get("peak_reserved_mib", report.get("peak_torch_reserved_mib"))
    if epoch_resources:
        allocated = max(
            [
                x["torch_peak_allocated_mib"]
                for x in epoch_resources
                if x.get("torch_peak_allocated_mib") is not None
            ]
            + ([allocated] if allocated is not None else []),
            default=None,
        )
        reserved = max(
            [
                x["torch_peak_reserved_mib"]
                for x in epoch_resources
                if x.get("torch_peak_reserved_mib") is not None
            ]
            + ([reserved] if reserved is not None else []),
            default=None,
        )
    row = {
        "model": model,
        "output": str(directory),
        "status": report.get("status", "waiting"),
        "status_normalized": (
            "success" if report.get("status") in ["completed", "success"] else report.get("status", "waiting")
        ),
        "training_report_path": str(report_path),
        "training_config_path": str(
            directory / "args.yaml" if model == "yolo26n" else directory / "config.json"
        ),
        "resource_report_path": str(resource_path),
        "epoch_resources_path": str(directory / "epoch_resources.jsonl") if model == "yolo26n" else None,
        "training_elapsed_seconds": report.get("elapsed_seconds"),
        "elapsed_definition": "run_report elapsed_seconds for latest invocation; may include initialization and final evaluation",
        "training_epochs_elapsed_seconds": (
            sum(x.get("elapsed_seconds", 0) for x in epoch_resources) if epoch_resources else None
        ),
        "training_peak_allocated_mib": allocated,
        "training_peak_reserved_mib": reserved,
        "training_peak_source": (
            str(directory / "epoch_resources.jsonl")
            if model == "yolo26n" and epoch_resources
            else str(report_path)
        ),
        "training_peak_scope": "training plus native validation; no pure-training-only claim",
        "sampled_gpu_memory_peak_mib": resources.get("max_gpu_used_mb"),
        "sampled_process_tree_rss_peak_mib": resources.get("max_process_tree_rss_mb"),
        "data_workers_peak": resources.get("max_data_workers"),
        "worker_cpu_seconds": resources.get("total_worker_cpu_seconds"),
        "resource_monitor_scope": report.get(
            "resource_monitor_scope",
            "trainer process lifetime; sampled whole-GPU memory includes other processes if any",
        ),
        "initialization": report.get("initialization", cfg.get("initialization")),
    }
    row.update(metric_record(model, directory, report))
    row.update(inference_record(model, directory, performance_dir))
    if row["parameters"] is None and report.get("params_total") is not None:
        row.update(
            parameters=report["params_total"],
            parameters_million=report["params_total"] / 1e6,
            parameter_source=str(report_path),
        )
    native = row.get("native_yolo_metrics", {})
    for key in [
        "last_map50_95",
        "last_map50",
        "highest_native_map50_95",
        "highest_native_map50_95_epoch",
        "highest_native_map50",
        "highest_native_map50_epoch",
    ]:
        row["yolo_native_" + key] = native.get(key)
    return row


def write_csv(path, rows):
    leading = [
        "model",
        "status",
        "status_normalized",
        "last_completed_epoch",
        "comparison_map50_95",
        "comparison_map50",
        "best_map50_95",
        "best_map50_95_epoch",
        "best_map50",
        "best_map50_epoch",
        "last_map50_95",
        "last_map50",
        "parameters_million",
        "training_peak_allocated_mib",
        "training_peak_reserved_mib",
        "inference_status",
    ]
    fields = leading + [k for row in rows for k in row if k not in leading]
    fields = list(dict.fromkeys(fields))
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    k: json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list)) else v
                    for k, v in row.items()
                }
            )
    os.replace(tmp, path)


def summarize(output_root, report_dir, performance_dir=None):
    performance_dir = performance_dir or report_dir / "performance"
    report_dir.mkdir(parents=True, exist_ok=True)
    directories = {
        m: output_root / ("yolo26n_1280_120ep" if m == "yolo26n" else m + "_r50_1280_120ep") for m in MODELS
    }
    rows = [build_row(model, directory, performance_dir) for model, directory in directories.items()]
    for name in ["training_resources_summary", "experiment_metrics_summary"]:
        atomic_json(report_dir / (name + ".json"), rows)
        write_csv(report_dir / (name + ".csv"), rows)
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output-root", type=Path, default=OUTPUTS_ROOT)
    p.add_argument("--report-dir", type=Path, default=REPORTS_ROOT)
    p.add_argument("--performance-dir", type=Path)
    a = p.parse_args()
    rows = summarize(a.output_root, a.report_dir, a.performance_dir)
    print(
        json.dumps(
            {
                "models": len(rows),
                "complete_training": sum(r["status_normalized"] == "success" for r in rows),
                "reports": str(a.report_dir),
            }
        )
    )

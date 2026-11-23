"""Rebuild the #151 INT8 control and compare calibration algorithms and cohorts.

Run in the TensorRT environment. Inputs are read from the original server run.
Only export and verification metadata are copied; all builders, caches, engine
files and full-validation evaluations write into a new directory for this trial.
"""
import argparse
import hashlib
import json
import math
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import common
from quant.fp32_verification import require_verified_fp32


BASELINE_TOLERANCE_PP = 0.10
CALIBRATORS = {"baseline": "entropy2", "repeat_baseline": "entropy2", "minmax": "minmax",
               "cohort": "entropy2", "minmax_cohort": "minmax"}
COHORT_ARMS = {"cohort", "minmax_cohort"}
OPTIONAL_ARMS = tuple(name for name in CALIBRATORS if name != "baseline")
TRT_CALIBRATORS = {"entropy2": "IInt8EntropyCalibrator2", "minmax": "IInt8MinMaxCalibrator"}
BASELINE_LIST_SHA = "815b333621611519a157d5ac4e6ec47c00c5c561a878b42247fd52cea0183f39"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def verify_archived_receipts(qdir, experiment, seed):
    """Match the original server JSON bytes to the checked-in #151 Git blob IDs."""
    index = read_json(HERE / "ptq_151_references.json")
    key = f"{experiment}_s{seed}"
    if key not in index["git_blob_ids"]:
        raise ValueError(f"{key}: no pinned #151 reference")
    refs = index["git_blob_ids"][key]
    for filename, expected in refs.items():
        payload = (qdir / filename).read_bytes()
        header = f"blob {len(payload)}\0".encode("ascii")
        if hashlib.sha1(header + payload).hexdigest() != expected:
            raise ValueError(f"{key}: {filename} differs from the pinned #151 receipt {expected}")
    return {"commit": index["source_commit"], "directory": f"{index['source_root']}/{key}/quant",
            "git_blob_ids": refs}


def calibration_names(path):
    return [line.strip() for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.lstrip().startswith("#")]


def validate_lists(reference, cohort, allowed, count):
    """Keep training membership and image count fixed; comments/order alone are not a new cohort."""
    groups = []
    for path in [reference] + ([cohort] if cohort is not None else []):
        names = calibration_names(path)
        unique = set(names)
        if len(names) != count or len(unique) != count or not unique <= allowed:
            raise ValueError(f"{path}: expected {count} unique images from the frozen training split")
        groups.append(unique)
    if len(groups) == 2 and groups[0] == groups[1]:
        raise ValueError("The proposed cohort has exactly the same images as the baseline")


def reserve_output(run, output):
    if run == output or run in output.parents:
        raise ValueError("The trial output must be outside the source run")
    if any((p / "quant/export.json").is_file() for p in output.parents):
        raise ValueError("The trial output must be outside existing quantized runs")
    output.mkdir(parents=True, exist_ok=False)


def collect_result(qdir, precision, export, gate):
    """Bind a full evaluation and its timings to the actual engine and validation set."""
    tag = f"tensorrt_{precision}"
    paths = {name: qdir / f"{tag}_{name}.json" for name in ("metrics", "latency", "predictions")}
    paths["build"] = qdir / f"{precision}_build.json"
    metrics, latency = read_json(paths["metrics"]), read_json(paths["latency"])
    predictions, build = read_json(paths["predictions"]), read_json(paths["build"])
    engine_sha = common.sha256(qdir / f"{precision}.engine")
    val = read_json(common.annotation_path("val"))
    ids = sorted(im["id"] for im in val["images"])
    if (metrics["images"] != len(ids) or predictions["ids"] != ids
            or not isinstance(predictions["results"], list)
            or metrics["detections_in_file"] != len(predictions["results"])
            or metrics["annotations_sha256"] != gate["bindings"]["annotations"]["sha256"]
            or Path(metrics["predictions"]).resolve() != paths["predictions"].resolve()
            or metrics["split_fingerprint"] != gate["split_fingerprint"]):
        raise ValueError(f"{tag}: metrics or predictions do not match the verified full validation set")
    if (build["onnx_sha256"] != export["onnx_sha256"] or build["precision"] != precision
            or build["engine_sha256"] != engine_sha or build["experiment"] != export["experiment"]
            or any(record["engine_sha256"] != engine_sha or record["backend"] != "tensorrt"
                   or record["precision"] != precision or record["preprocess"] != "default"
                   for record in (latency, predictions))):
        raise ValueError(f"{tag}: engine, precision or preprocessing mismatch")
    if set(metrics["per_class"]) != set(common.CLASSES):
        raise ValueError(f"{tag}: missing per-class metrics")
    values = [metrics[key] for key in ("ap50_95", "ap50", "ap75", "ar100")]
    values.extend(row[key] for row in metrics["per_class"].values()
                  for key in ("ap50_95", "ap50", "ar100", "ar50_100"))
    if not all(type(v) in (float, int) and math.isfinite(v) and 0 <= v <= 1 for v in values):
        raise ValueError(f"{tag}: invalid accuracy metric")
    pure, end = latency["execute_only_ms"], latency["end_to_end_ms"]
    if (pure["runs"] != 300 or end["runs"] != len(ids) or end["images"] != len(ids)
            or any(x["warmup"] != 50 or x["batch"] != 1 for x in (pure, end))):
        raise ValueError(f"{tag}: latency receipt differs from the #151 measurement protocol")
    times = [scope[field] for scope in (pure, end) for field in ("mean", "p95")]
    if not all(type(v) in (float, int) and math.isfinite(v) and v > 0 for v in times):
        raise ValueError(f"{tag}: invalid latency")
    result = {k: metrics[k] for k in ("ap50_95", "ap50", "ap75", "ar100", "per_class", "images")}
    result.update(engine_mib=(qdir / f"{precision}.engine").stat().st_size / 2**20,
                  execute_mean_ms=latency["execute_only_ms"]["mean"],
                  execute_p95_ms=latency["execute_only_ms"]["p95"],
                  end_to_end_mean_ms=latency["end_to_end_ms"]["mean"],
                  end_to_end_p95_ms=latency["end_to_end_ms"]["p95"],
                  hashes={name: common.sha256(path) for name, path in paths.items()},
                  engine_sha256=engine_sha, onnx_sha256=build["onnx_sha256"],
                  calibration_list_sha256=build.get("calibration_list_sha256"),
                  calibrator=build.get("calibrator"), tensorrt=build["tensorrt"])
    return result


def check_recipe(build, method, list_sha):
    if (set(build["builder_flags"]) != {"INT8", "FP16"} or build["tf32"] is not True
            or build["profiling_verbosity"] != "detailed" or build["calibration_images"] != 500
            or build["calibrator"] != TRT_CALIBRATORS[method]
            or build["calibration_list_sha256"] != list_sha):
        raise ValueError("Builder recipe or calibration list differs from the intended trial arm")


def factorial_contrasts(arms):
    """Within one seed and rebuild, compare the effect of MinMax on both cohorts."""
    def effects(baseline, minmax, cohort, minmax_cohort):
        original_effect = 100 * (minmax - baseline)
        cohort_effect = 100 * (minmax_cohort - cohort)
        return {"minmax_minus_entropy2_original": original_effect,
                "minmax_minus_entropy2_stratified": cohort_effect,
                "stratified_minus_original_entropy2": 100 * (cohort - baseline),
                "stratified_minus_original_minmax": 100 * (minmax_cohort - minmax),
                "interaction": cohort_effect - original_effect}

    cells = [arms[name] for name in ("baseline", "minmax", "cohort", "minmax_cohort")]
    return {"overall": effects(*(cell["ap50_95"] for cell in cells)),
            "per_class": {c: effects(*(cell["per_class"][c]["ap50_95"] for cell in cells))
                          for c in common.CLASSES}}


def run_arm(name, run, output, list_path, eval_python, device):
    trial = output / name
    qdir = trial / "quant"
    qdir.mkdir(parents=True, exist_ok=False)
    for fname in ("export.json", "fp32_verification.json"):
        shutil.copyfile(run / "quant" / fname, qdir / fname)
    frozen_list = trial / "calibration_images.txt"
    shutil.copyfile(list_path, frozen_list)
    method = CALIBRATORS[name]
    build = [sys.executable, str(HERE / "build_engine.py"), "--run", str(trial),
             "--precision", "int8", "--calibrator", method, "--calib-list", str(frozen_list),
             "--profiling", "detailed", "--workspace-gb", "8"]
    evaluate = [sys.executable, str(HERE / "evaluate_backend.py"), "--run", str(trial),
                "--backend", "tensorrt", "--precision", "int8", "--preprocess", "default",
                "--eval-python", str(eval_python), "--device", device, "--warmup", "50", "--latency-runs", "300"]
    common.save_json(trial / "commands.json", {"build": build, "evaluate": evaluate})
    for step, cmd in (("build", build), ("evaluate", evaluate)):
        with (trial / f"{step}.log").open("wb") as log:
            subprocess.run(cmd, check=True, stdout=log, stderr=subprocess.STDOUT)
    return qdir


def execute(run, output, arms, cohort_list, baseline_list, eval_python):
    run, output = run.resolve(), output.resolve()
    if len(set(arms)) != len(arms) or not set(arms).issubset(OPTIONAL_ARMS):
        raise ValueError(f"Choose each optional arm at most once from {OPTIONAL_ARMS}")
    if bool(COHORT_ARMS.intersection(arms)) != (cohort_list is not None):
        raise ValueError("--cohort-list is required exactly when cohort or minmax_cohort is requested")
    qdir = run / "quant"
    export = read_json(qdir / "export.json")
    if export["family"] != "rtdetr" or export["weights_selection"] != "best":
        raise ValueError("Expected the #151 best RT-DETR export")
    reserve_output(run, output)
    step = "preflight"
    status = output / "status.json"
    try:
        common.save_json(status, {"state": "running", "step": step})
        references = verify_archived_receipts(qdir, export["experiment"], export["seed"])
        gate = require_verified_fp32(run, export["onnx"])
        if (gate["bindings"]["export"]["sha256"] != common.sha256(qdir / "export.json")
                or (gate["experiment"], gate["seed"]) != (export["experiment"], export["seed"])):
            raise ValueError("The gate does not belong to this export/run")
        archive = read_json(qdir / "int8_build.json")
        baseline_list = (baseline_list or Path(archive["calibration_list"])).resolve()
        baseline_sha = common.sha256(baseline_list)
        if baseline_sha != BASELINE_LIST_SHA:
            raise ValueError("Baseline calibration list SHA256 differs from #151")
        check_recipe(archive, "entropy2", baseline_sha)
        import tensorrt as trt
        if trt.__version__ != archive["tensorrt"]:
            raise ValueError(f"TensorRT {trt.__version__} differs from the archive {archive['tensorrt']}")
        train = read_json(common.annotation_path("train"))
        validate_lists(baseline_list, cohort_list, {im["file_name"] for im in train["images"]}, 500)
        cohort_sha = common.sha256(cohort_list) if cohort_list is not None else None
        archived = {p: collect_result(qdir, p, export, gate) for p in ("fp16", "int8")}
        summary = {"experiment": export["experiment"], "seed": export["seed"], "source_run": str(run),
                   "onnx_sha256": export["onnx_sha256"], "checkpoint_sha256": export["checkpoint_sha256"],
                   "validation_sha256": gate["bindings"]["annotations"]["sha256"],
                   "source_gate_sha256": common.sha256(qdir / "fp32_verification.json"),
                   "baseline_tolerance_pp": BASELINE_TOLERANCE_PP, "requested_arms": list(arms),
                   "archive_reference": references, "archived": archived, "arms": {}}
        order = ["baseline"]
        if "repeat_baseline" in arms:
            order.append("repeat_baseline")
        order.extend(name for name in arms if name != "repeat_baseline")
        summary["build_order"] = order
        for name in order:
            step = name
            common.save_json(status, {"state": "running", "step": name})
            use_cohort = name in COHORT_ARMS
            trial_qdir = run_arm(name, run, output, cohort_list if use_cohort else baseline_list,
                                 eval_python, "cuda:0")
            check_recipe(read_json(trial_qdir / "int8_build.json"), CALIBRATORS[name],
                         cohort_sha if use_cohort else baseline_sha)
            result = collect_result(trial_qdir, "int8", export, gate)
            summary["arms"][name] = result
            result["delta_vs_baseline_pp"] = 100 * (result["ap50_95"] - summary["arms"]["baseline"]["ap50_95"])
            if name == "baseline":
                delta = 100 * (result["ap50_95"] - archived["int8"]["ap50_95"])
                summary["baseline_delta_pp"] = delta
                common.save_json(output / "baseline_check.json",
                                 {"delta_pp": delta, "tolerance_pp": BASELINE_TOLERANCE_PP,
                                  "rebuilt": result, "archived": archived["int8"]})
                if abs(delta) > BASELINE_TOLERANCE_PP + 1e-12:
                    raise ValueError(f"Baseline drift {delta:+.4f} pp exceeds {BASELINE_TOLERANCE_PP} pp")
            elif name == "repeat_baseline":
                delta = result["delta_vs_baseline_pp"]
                repeat = {"delta_pp": delta, "tolerance_pp": BASELINE_TOLERANCE_PP,
                          "baseline": summary["arms"]["baseline"], "repeat_baseline": result}
                common.save_json(output / "repeat_baseline_check.json", repeat)
                summary["repeat_baseline_delta_pp"] = delta
                if abs(delta) > BASELINE_TOLERANCE_PP + 1e-12:
                    raise ValueError(f"Repeat baseline drift {delta:+.4f} pp exceeds {BASELINE_TOLERANCE_PP} pp")
        if {"minmax", "cohort", "minmax_cohort"}.issubset(arms):
            summary["factorial_ap50_95_pp"] = factorial_contrasts(summary["arms"])
        common.save_json(output / "summary.json", summary)
        common.save_json(status, {"state": "complete"})
    except (KeyboardInterrupt, Exception, SystemExit) as error:
        common.save_json(status, {"state": "failed", "step": step, "error": str(error)})
        raise
    print("PTQ_TRIAL_DONE", output / "summary.json", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True, help="Original #151 server run containing quant/")
    parser.add_argument("--output", type=Path, required=True, help="New trial directory outside historical runs")
    parser.add_argument("--arms", nargs="*", choices=OPTIONAL_ARMS, default=["minmax", "cohort"],
                        help="Optional arms; repeat_baseline runs before candidates. Empty for baseline only")
    parser.add_argument("--cohort-list", type=Path, help="Different 500-image training cohort shared by both cohort arms")
    parser.add_argument("--baseline-list", type=Path, help="Override path, with identical #151 SHA256")
    parser.add_argument("--eval-python", type=Path, default=common.ROOT / "benchmarks/.venv/bin/python")
    a = parser.parse_args()
    execute(a.run, a.output, a.arms, a.cohort_list, a.baseline_list, a.eval_python)


if __name__ == "__main__":
    main()

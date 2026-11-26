"""Run #161 C in the original quantization interpreter, with one ORT session per process."""
import argparse
import copy
from collections import Counter
import hashlib
import os
from pathlib import Path
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import common
from quant import pipeline
from quant.evaluate_backend import OnnxRuntimeBackend
from quant.kdg158_ort_worker import KEYS, checked_file, post, reserve
from quant.pa18_replay import read, runtime


JOBS = {"capture": ("T0", "T1"), "fresh": ("T2",),
        "no_tf32_1": ("no_tf32_1",), "no_tf32_2": ("no_tf32_2",),
        "cpu_1": ("cpu_1",), "cpu_2": ("cpu_2",)}


def tensor_hash(x):
    return hashlib.sha256(memoryview(x).cast("B")).hexdigest()


def expected_runtime(original, job):
    result = copy.deepcopy(original)
    if (result["version"] != "1.18.0" or result["providers"] != ["CUDAExecutionProvider", "CPUExecutionProvider"]
            or result["provider_options"]["CUDAExecutionProvider"]["use_tf32"] != "1"):
        raise ValueError("Unexpected original #156 ORT CUDA runtime")
    if job.startswith("cpu_"):
        result.update(device="cpu", providers=["CPUExecutionProvider"],
                      provider_options={"CPUExecutionProvider": result["provider_options"]["CPUExecutionProvider"]})
    elif job.startswith("no_tf32_"):
        result["provider_options"]["CUDAExecutionProvider"]["use_tf32"] = "0"
    return result


def native_session(onnx, expected, directory):
    import onnxruntime as ort
    options = ort.SessionOptions()
    options.enable_profiling = True
    options.profile_file_prefix = str(directory / "first_image_profile")
    cuda = expected["provider_options"].get("CUDAExecutionProvider", {})
    override = {"use_tf32": 0} if cuda.get("use_tf32") == "0" else None
    backend = OnnxRuntimeBackend(onnx, expected["device"], cuda_options=override, session_options=options)
    backend.session.disable_fallback()
    return backend


def device_evidence(session, expected):
    path = Path(session.end_profiling())
    events = read(path)
    kernels = Counter(e.get("args", {}).get("provider") for e in events
                      if e.get("cat") == "Node" and e.get("args", {}).get("provider"))
    required = expected["providers"][0]
    if not kernels[required] or set(kernels).difference(expected["providers"]):
        raise RuntimeError(f"No verified {required} node execution: {dict(kernels)}")
    return {"profile": str(path), "sha256": common.sha256(path), "nodes_by_provider": dict(kernels)}


def read_input(folder, iid, row):
    x = np.load(folder / "inputs" / f"{iid}.npy", mmap_mode="r", allow_pickle=False)
    if list(x.shape) != row["shape"] or str(x.dtype) != row["dtype"] or tensor_hash(x) != row["input_sha256"]:
        raise ValueError(f"Input changed for image {iid}")
    return x


def work(plan, plan_sha, job, output, capture=None, capture_sha=None, factory=native_session):
    ids = plan["ids"] if job in ("capture", "fresh") else plan["panel"]["ids"]
    expected = expected_runtime(plan["runtime"], job)
    backend = factory(checked_file(Path(plan["onnx"]["path"]), plan["onnx"]["sha256"]), expected, output)
    if runtime(backend) != expected:
        raise ValueError(f"Effective ORT runtime or provider options changed: {runtime(backend)}")
    if job == "capture":
        if capture is not None or capture_sha is not None:
            raise ValueError("A new capture cannot reuse an input directory")
        capture = output
        (capture / "inputs").mkdir()
        meta = {}
    else:
        source = read(checked_file(capture / "T0/round.json", capture_sha))
        if source["plan_sha256"] != plan_sha or list(map(int, source["images"])) != plan["ids"]:
            raise ValueError("T0 binding differs from the locked plan")
        meta = source["images"]
    evidence = None
    rounds = {}
    for name in JOBS[job]:
        folder = output / name
        folder.mkdir()
        rows, dets = {}, []
        begin = time.monotonic()
        for index, iid in enumerate(ids):
            key = str(iid)
            if name == "T0":
                im = plan["images"][key]
                data = (Path(plan["image_root"]) / im["file_name"]).read_bytes()
                if hashlib.sha256(data).hexdigest() != im["sha256"]:
                    raise ValueError(f"Image {iid}: encoded bytes changed")
                wh = [im["width"], im["height"]]
                x, transform, size = pipeline.transform_rtdetr(pipeline.decode_rtdetr(data))
                if list(size) != wh or x.shape != (1, 3, 1280, 1280) or x.dtype != np.float32:
                    raise ValueError(f"Image {iid}: decoded dimensions or tensor identity changed")
                meta[key] = {"transform": transform, "original_wh": wh, "input_sha256": tensor_hash(x),
                             "dtype": str(x.dtype), "shape": list(x.shape)}
                old = plan["old_probe_inputs"].get(key)
                if old is not None and old != meta[key]["input_sha256"]:
                    raise ValueError(f"Input differs from historical capture for image {iid}")
                np.save(capture / "inputs" / f"{iid}.npy", x, allow_pickle=False)
            else:
                x = read_input(capture, iid, meta[key])
            raw = backend(x)
            if evidence is None:
                evidence = device_evidence(backend.session, expected)
            if tensor_hash(x) != meta[key]["input_sha256"]:
                raise ValueError(f"Inference mutated the input for image {iid}")
            ordered = post(raw, meta[key], iid)
            arr = folder / f"{iid}.npz"
            np.savez(arr, **{k: raw[k] for k in KEYS})
            rows[key] = {**{k: meta[key][k] for k in ("input_sha256", "shape", "dtype", "transform", "original_wh")},
                         "raw_sha256": common.sha256(arr)}
            dets.extend(ordered)
            if name == "T0" and index == 19:
                elapsed = time.monotonic() - begin
                used = sum(p.stat().st_size for p in (capture / "inputs").glob("*.npy"))
                common.save_json(output / "first20_estimate.json",
                                 {"images": 20, "seconds": elapsed, "projected_t0_seconds": elapsed * len(ids) / 20,
                                  "estimated_input_bytes": int(used * len(ids) / 20)})
        preds = folder / "predictions.json"
        common.save_json(preds, {"ids": ids, "results": dets})
        manifest = folder / "round.json"
        common.save_json(manifest, {"name": name, "images": rows, "plan_sha256": plan_sha,
                                    "predictions_sha256": common.sha256(preds), "seconds": time.monotonic()-begin})
        rounds[name] = common.sha256(manifest)
    receipt = {"complete": True, "job": job, "pid": os.getpid(), "interpreter": sys.executable,
               "plan_sha256": plan_sha, "runtime": expected, "device_evidence": evidence, "rounds": rounds}
    common.save_json(output / "receipt.json", receipt)
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job", choices=JOBS, required=True)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--plan-sha", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--capture", type=Path)
    parser.add_argument("--capture-sha")
    a = parser.parse_args()
    try:
        plan = read(checked_file(a.plan, a.plan_sha))
        protected = [common.REPO / "results", common.DATA_ROOT, a.plan.parent, Path(plan["onnx"]["path"]).parents[1]]
        if a.capture:
            protected.append(a.capture)
        if a.job != "capture" and not (a.capture and a.capture_sha):
            raise ValueError("Replays require the bound T0 directory and SHA")
        destination = reserve(a.output, protected)
        work(plan, a.plan_sha, a.job, destination, a.capture, a.capture_sha)
        return 0
    except Exception as exc:
        print("KDG161_ORT_WORKER_ERROR", type(exc).__name__, exc, file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())

"""Issue 158 C. Diagnose captured ORT outputs at the original ordered tolerances and frozen working points."""
import argparse
from collections import Counter, defaultdict
import hashlib
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
from scipy import __version__ as scipy_version
from scipy.optimize import linear_sum_assignment

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import common
from pa18_metrics import indexed_predictions
from quant import paired_int8_errors as paired, pipeline
from quant import pa18_replay
from quant.pa18_replay import PROBE_IDS, check_graph_outputs, read, runtime
from quant.paired_replay import BOX_ATOL_PX, SCORE_ATOL, compare
from quant.evaluate_backend import OnnxRuntimeBackend


ARCHIVE155 = common.REPO / "results/rtdetr_vs_yolo26_ptq155_2026-11-23"
ARCHIVE156 = common.REPO / "results/rtdetr_vs_yolo26_pa18_2026-11-25"
KEYS = ("labels", "boxes", "scores")


def checked_file(path, digest):
    if common.sha256(path) != digest:
        raise ValueError(f"SHA256 mismatch: {path}")
    return path


def reserve(path, protected):
    path = Path(path).resolve()
    if any(path.is_relative_to(Path(other).resolve()) for other in protected):
        raise ValueError(f"Output inside a historical input: {path}")
    path.mkdir(parents=True, exist_ok=False)
    return path


def same_class_pairs(reference, observed):
    """Maximum total original-pixel IoU on eligible edges; zero weight denotes an unmatched edge.

    Rows and columns stay in original COCO order, including score ties. scipy's deterministic
    rectangular assignment sees that fixed order; never perturb the IoUs to prefer a near tie.
    """
    if not reference or not observed:
        return []
    a, b = (np.array([d["bbox"] for d in ds], dtype=np.float64) for ds in (reference, observed))
    left = np.maximum(a[:, None, :2], b[None, :, :2])
    right = np.minimum((a[:, :2] + a[:, 2:])[:, None], (b[:, :2] + b[:, 2:])[None])
    intersection = np.maximum(right - left, 0).prod(axis=2)
    union = a[:, 2:].prod(axis=1)[:, None] + b[:, 2:].prod(axis=1)[None] - intersection
    overlap = np.divide(intersection, union, out=np.zeros_like(union), where=union > 0)
    weights = np.where(overlap >= .5, overlap, 0.)
    rows, cols = linear_sum_assignment(weights, maximize=True)
    return [(int(i), int(j), float(weights[i, j])) for i, j in zip(rows, cols) if weights[i, j] > 0.]


def operating_counts(gt, detections, cutoff):
    active = [d for d in detections if paired.active(d["score"], cutoff)]
    events, hits = paired.classify(gt, active, .50)
    eligible = sum(not (x.get("ignore") or x.get("iscrowd")) for x in gt)
    counts = Counter(status for _, status in events)
    return {"tp": len(hits), "fp": counts["fp"], "fn": eligible - len(hits), "ignored": counts["ignored"]}, set(hits)


def diagnose(iid, before, after, gt, cuts):
    classes = {}
    ordered = compare(after, before)
    for cid, cutoff in cuts.items():
        ref = [(i, d) for i, d in enumerate(before) if d["category_id"] == cid]
        obs = [(i, d) for i, d in enumerate(after) if d["category_id"] == cid]
        a, b = [d for _, d in ref], [d for _, d in obs]
        pairs = same_class_pairs(a, b)
        ds = [abs(a[i]["score"] - b[j]["score"]) for i, j, _ in pairs]
        db = [max(abs(x-y) for x, y in zip(a[i]["bbox"], b[j]["bbox"])) for i, j, _ in pairs]
        crossings = [(paired.active(a[i]["score"], cutoff), paired.active(b[j]["score"], cutoff))
                     for i, j, _ in pairs]
        first, original_hits = operating_counts(gt[cid, iid], a, cutoff)
        second, current_hits = operating_counts(gt[cid, iid], b, cutoff)
        paired_a, paired_b = {i for i, _, _ in pairs}, {j for _, j, _ in pairs}
        classes[cid] = {"pairs": len(pairs), "unmatched_reference": len(a) - len(pairs),
                        "unmatched_observed": len(b) - len(pairs),
                        "unmatched_reference_active": sum(paired.active(d["score"], cutoff) for i, d in enumerate(a)
                                                          if i not in paired_a),
                        "unmatched_observed_active": sum(paired.active(d["score"], cutoff) for j, d in enumerate(b)
                                                         if j not in paired_b),
                        "moved_ranks": sum(ref[i][0] != obs[j][0] for i, j, _ in pairs),
                        "sum_iou": sum(v for _, _, v in pairs), "max_matched_score_diff": max(ds, default=None),
                        "max_matched_bbox_diff_px": max(db, default=None),
                        "outside_ordered_tolerances_after_matching":
                            sum(s > SCORE_ATOL or box > BOX_ATOL_PX for s, box in zip(ds, db)),
                        "crossed_up": crossings.count((False, True)), "crossed_down": crossings.count((True, False)),
                        "reference": first, "observed": second, "lost_gt_ids": sorted(original_hits - current_hits),
                        "gained_gt_ids": sorted(current_hits - original_hits)}
    return {"ordered": ordered, "classes": classes,
            "equivalent_after_matching_at_original_tolerances": all(
                not (c["unmatched_reference"] or c["unmatched_observed"] or c["outside_ordered_tolerances_after_matching"])
                for c in classes.values())}


def load_reference(pred_path, pred_sha, onnx_sha, ann_path, ann_sha):
    images, cats, gt, digest = paired.read_gt(ann_path)
    if (digest != ann_sha or len(images) != 349 or
            {i: c["name"] for i, c in cats.items()} != dict(enumerate(common.CLASSES))):
        raise ValueError("Expected the frozen 349-image six-class annotations")
    data, digest = paired.load(pred_path)
    if (digest != pred_sha or (data["backend"], data["precision"], data["preprocess"], data["engine_sha256"])
            != ("onnxruntime", "fp32", "default", onnx_sha)):
        raise ValueError("Default ORT FP32 predictions or ONNX binding changed")
    indexed = indexed_predictions(data, images, cats)
    cutoffs = {}
    for cid in cats:
        events = []
        for iid in images:
            events.extend(paired.classify(gt[cid, iid], indexed[cid, iid], .50)[0])
        cutoffs[cid] = paired.budget_threshold(events, len(images))
    original = defaultdict(list)
    for row in data["results"]:
        original[row["image_id"]].append(row)
    return images, gt, original, cutoffs


def raw_differences(old, new):
    return {k: {"equal": np.array_equal(new[k], old[k]), "different_values": int(np.count_nonzero(new[k] != old[k])),
                "max_abs_diff": float(np.abs(new[k].astype(np.float64) - old[k]).max())} for k in KEYS}


def post(raw, meta, iid):
    check_graph_outputs(raw)
    if (not np.issubdtype(raw["labels"].dtype, np.integer)
            or np.any((raw["labels"] < 0) | (raw["labels"] >= len(common.CLASSES)))
            or np.any((raw["scores"] < 0) | (raw["scores"] > 1))):
        raise ValueError(f"Invalid raw labels/scores for image {iid}")
    return pipeline.postprocess("rtdetr", raw, meta["transform"], *meta["original_wh"], iid)


def same_tolerances(receipt):
    if (receipt["score_atol"], receipt["bbox_atol_original_px"]) != (SCORE_ATOL, BOX_ATOL_PX):
        raise ValueError("Archived comparison tolerances changed")


def probe_arrays(capture, iid, row):
    path = checked_file(capture / f"{iid}_input_outputs.npz", row["arrays_sha256"])
    with np.load(path, allow_pickle=False) as z:
        x = z["input"]
        raw = {k: z[k] for k in KEYS}
    if (list(x.shape) != row["shape"] or str(x.dtype) != row["dtype"] or x.dtype != np.float32
            or hashlib.sha256(x.tobytes()).hexdigest() != row["input_sha256"]):
        raise ValueError(f"Capture input tensor changed for image {iid}")
    check_graph_outputs(raw)
    expected = read(checked_file(capture / f"{iid}_predictions.json", row["ordered_predictions_sha256"]))
    return x, raw, expected


def write_rounds(capture, manifest_sha, output, repeats, factory=OnnxRuntimeBackend):
    """One worker, one verified session; every result is derived from the same saved input bytes."""
    manifest = read(checked_file(capture / "manifest.json", manifest_sha))
    onnx = checked_file(Path(manifest["onnx"]), manifest["onnx_sha256"])
    backend = factory(onnx, manifest["runtime"]["device"])
    active_runtime = runtime(backend)
    if active_runtime != manifest["runtime"]:
        raise ValueError("ORT version, effective providers/options or device differ from first capture")
    probes = {iid: probe_arrays(capture, iid, manifest["images"][str(iid)]) for iid in PROBE_IDS}
    rows = []
    for n in range(1, repeats + 1):
        round_dir = output / f"round_{n}"
        round_dir.mkdir()
        images = {}
        for iid, (x, _, ordered) in probes.items():
            meta = manifest["images"][str(iid)]
            observed = backend(x)
            if hashlib.sha256(x.tobytes()).hexdigest() != meta["input_sha256"]:
                raise ValueError(f"ORT mutated input tensor for image {iid}")
            check = compare(post(observed, meta, iid), ordered)
            filename = round_dir / f"{iid}.npz"
            np.savez_compressed(filename, **{k: observed[k] for k in KEYS})
            images[str(iid)] = {"ordered": check, "raw_sha256": common.sha256(filename)}
        rows.append({"round": n, "images": images, "strict_rc": int(any(not x["ordered"]["passed"]
                                                                       for x in images.values()))})
    receipt = {"pid": os.getpid(), "manifest_sha256": manifest_sha, "runtime": active_runtime,
               "rounds": rows, "strict_rc": max(row["strict_rc"] for row in rows)}
    common.save_json(output / "receipt.json", receipt)
    return receipt["strict_rc"]


def validate_capture(manifest, images):
    if (manifest["state"], manifest["experiment"], manifest["seed"], manifest["preprocess"]) != (
            "captured", "PA18-B0", 42, "default"):
        raise ValueError("Expected the original #156 B0 seed 42 capture")
    if (manifest["probe_ids"] != list(PROBE_IDS) or set(manifest["images"]) != set(map(str, PROBE_IDS))
            or manifest["validation_ids"] != sorted(images)):
        raise ValueError("Probe IDs or validation image order changed")
    for iid in PROBE_IDS:
        if manifest["images"][str(iid)]["original_wh"] != [images[iid]["width"], images[iid]["height"]]:
            raise ValueError(f"Probe dimensions differ from annotation for image {iid}")


def receipt_command(rows, command):
    matches = [row for row in rows if command in row["argv"]]
    if len(matches) != 1:
        raise ValueError(f"Expected one original command for {command}")
    return matches[0]


def bindings(pred, pred_hash, ann, ann_hash, onnx, onnx_hash, ck, ck_hash, cuts):
    return {"predictions": {"path": str(pred), "sha256": pred_hash},
            "annotations": {"path": str(ann), "sha256": ann_hash},
            "onnx": {"path": str(onnx), "sha256": onnx_hash},
            "checkpoint": {"path": str(ck), "sha256": ck_hash},
            "frozen_cutoffs": {common.CLASSES[cid]: cut for cid, cut in cuts.items()},
            "working_point": "per class at <=1 FP/image on all 349 original default ORT FP32 outputs, IoU >=0.50",
            "assignment": "maximum sum of same-class IoU >=0.50, original row/column rank order, scipy " + scipy_version,
            "score_atol": SCORE_ATOL, "bbox_atol_original_px": BOX_ATOL_PX}


def totals(rows):
    result = {}
    for cid, name in enumerate(common.CLASSES):
        cells = [row["classes"][cid] for row in rows]
        counts = {k: sum(c[k] for c in cells) for k in (
            "pairs", "unmatched_reference", "unmatched_observed", "moved_ranks", "crossed_up", "crossed_down",
            "unmatched_reference_active", "unmatched_observed_active", "outside_ordered_tolerances_after_matching")}
        for side in ("reference", "observed"):
            counts[side] = {k: sum(c[side][k] for c in cells) for k in ("tp", "fp", "fn", "ignored")}
        for k in ("lost_gt_ids", "gained_gt_ids"):
            counts[k] = sorted(i for c in cells for i in c[k])
        for k in ("max_matched_score_diff", "max_matched_bbox_diff_px"):
            counts[k] = max((c[k] for c in cells if c[k] is not None), default=None)
        result[name] = counts
    return result


def archive155(output):
    archive = ARCHIVE155
    command = receipt_command(read(archive / "native_commands.json"), "ptq-replay")
    args = command["argv"]
    raw_dir = Path(args[args.index("--output") + 1])
    run = Path(args[args.index("--run") + 1])
    scope = read(archive / "checks/replay_identity_scope.json")
    receipt = read(checked_file(raw_dir / "replay.json", scope["replay_receipt_sha256"]))
    if receipt != read(archive / "native/replay_s43/replay.json"):
        raise ValueError("Historical replay receipt differs from the committed evidence")
    same_tolerances(receipt)
    if (receipt["experiment"], receipt["seed"], receipt["preprocess"]) != ("KDG18", 43, "default"):
        raise ValueError("Wrong #155 reference identity")
    ids = [r["image_id"] for r in receipt["images"]]
    probe = Path(args[args.index("--probe") + 1])
    if (len(set(ids)) != 60 or len(ids) != 60 or read(checked_file(probe, receipt["probe_sha256"]))["image_ids"] != ids):
        raise ValueError("Historical probe list changed")
    onnx = checked_file(Path(receipt["backends"]["fp32"]["engine_path"]), receipt["onnx_sha256"])
    ck = checked_file(run / "best.pth", receipt["checkpoint_sha256"])
    pred, ann = run / "quant/onnxruntime_fp32_predictions.json", common.annotation_path("val")
    pred_hash, ann_hash = receipt["backends"]["fp32"]["predictions_sha256"], receipt["annotations_sha256"]
    images, gt, original, cuts = load_reference(pred, pred_hash, receipt["onnx_sha256"], ann, ann_hash)
    reserve(output, [archive, ARCHIVE156, run, raw_dir.parent, ann.parent, common.DATA_ROOT])
    by_image = {}
    for row in receipt["images"]:
        iid = row["image_id"]
        if row["file_name"] != images[iid]["file_name"] or row["original_wh"] != [images[iid]["width"], images[iid]["height"]]:
            raise ValueError(f"Incorrect image identity in archive for {iid}")
        if row["raw_outputs"] != f"image_{iid}.npz":
            raise ValueError(f"Invalid NPZ reference for {iid}")
        path = checked_file(raw_dir / row["raw_outputs"], row["raw_outputs_sha256"])
        with np.load(path, allow_pickle=False) as z:
            observed = post({k: z["fp32_" + k] for k in KEYS}, row, iid)
        finding = diagnose(iid, original[iid], observed, gt, cuts)
        if finding["ordered"] != row["checks"]["fp32"]:
            raise ValueError(f"Current ordered comparison differs from original receipt for {iid}")
        by_image[iid] = {**finding, "raw_outputs_sha256": row["raw_outputs_sha256"],
                         "reconstructed_input_sha256": row["input_sha256"]}
    strict_rc = int(any(not r["ordered"]["passed"] for r in by_image.values()))
    if strict_rc != command["returncode"]:
        raise ValueError("Recomputed scientific status disagrees with archived command RC")
    common.save_json(output / "images.json", by_image)
    summary = bindings(pred, pred_hash, ann, ann_hash, onnx, receipt["onnx_sha256"], ck, receipt["checkpoint_sha256"], cuts)
    summary.update(source_issue=155, original_command=command, archive_reference=receipt["archive_reference"],
                   original_strict_rc=command["returncode"], strict_rc=strict_rc, images=len(by_image),
                   strict_passed=sum(r["ordered"]["passed"] for r in by_image.values()),
                   raw_reference_available=False, historical_input_tensor_dump_available=False,
                   earliest_observable_boundary="postprocessed COCO rows; #151 raw graph outputs and input dump unavailable",
                   replay_receipt_sha256=scope["replay_receipt_sha256"], probe_sha256=receipt["probe_sha256"],
                   historical_trt_passed={p: sum(r["checks"][p]["passed"] for r in receipt["images"])
                                          for p in ("fp16", "int8")}, per_class=totals(by_image.values()),
                   image_details_sha256=common.sha256(output / "images.json"))
    common.save_json(output / "summary.json", summary)
    return strict_rc


def worker_receipt(capture, manifest_sha, output, repeats):
    if repeats == 1:
        output.mkdir()
        path = output / "native_replay.json"
        command = [sys.executable, str(Path(pa18_replay.__file__).resolve()), "--capture", str(capture),
                   "--output", str(path), "--raw-output", str(output / "round_1")]
    else:
        path = output / "receipt.json"
        command = [sys.executable, str(Path(__file__).resolve()), "worker", "--capture", str(capture),
                   "--manifest-sha", manifest_sha, "--repeats", str(repeats), "--output", str(output)]
    process = subprocess.run(command, check=False)
    if process.returncode not in (0, 1) or not path.is_file():
        return {"command": command, "rc": process.returncode, "complete": False}
    receipt = read(path)
    if repeats == 1:
        if receipt.get("error") or receipt["status"] not in ("passed", "failed"):
            return {"command": command, "rc": process.returncode, "complete": False, "receipt_sha256": common.sha256(path)}
        same_tolerances(receipt)
        images = {iid: {"ordered": {k: v for k, v in check.items() if k not in ("raw_equal", "raw_sha256")},
                        "raw_sha256": check["raw_sha256"]} for iid, check in receipt["comparisons"].items()}
        rc = int(receipt["status"] == "failed")
        receipt = {"pid": receipt["pid"], "runtime": receipt["runtime"], "manifest_sha256": receipt["manifest_sha256"],
                   "strict_rc": rc, "rounds": [{"round": 1, "images": images, "strict_rc": rc}]}
    if (receipt["strict_rc"] != process.returncode or len(receipt["rounds"]) != repeats
            or receipt["manifest_sha256"] != manifest_sha):
        raise ValueError(f"Incomplete or inconsistent worker receipt in {output}")
    return {"command": command, "rc": process.returncode, "complete": True,
            "receipt_path": str(path), "receipt_sha256": common.sha256(path), "receipt": receipt}


def current_outputs(path, digest):
    with np.load(checked_file(path, digest), allow_pickle=False) as z:
        raw = {k: z[k] for k in KEYS}
    check_graph_outputs(raw)
    return raw


def archive156(output):
    archive = ARCHIVE156 / "native/deployment_B0"
    provenance = read(ARCHIVE156 / "checks/execution.json")["sources"]
    def original_file(name):
        binding = provenance["native/deployment_B0/" + name]
        return checked_file(Path(binding["path"]), binding["sha256"])
    source = original_file("ort_probe_manifest.json")
    capture, manifest_sha = source.parent, common.sha256(source)
    manifest = read(source)
    old = read(original_file("ort_probe_replay.json"))
    if (old["manifest_sha256"] != manifest_sha or old != read(archive / "ort_probe_replay.json")
            or manifest != read(archive / "ort_probe_manifest.json")):
        raise ValueError("Capture or original ORT replay differs from committed #156 evidence")
    same_tolerances(old)
    gate = read(archive / "fp32_verification.json")
    bound = gate["bindings"]
    if ((gate["experiment"], gate["seed"], gate["status"], gate["full_validation"], gate["weights_selection"])
            != ("PA18-B0", 42, "passed", True, "best")
            or bound["checkpoint"]["sha256"] != manifest["checkpoint_sha256"]
            or bound["onnx"]["sha256"] != manifest["onnx_sha256"]):
        raise ValueError("Initial capture and full validation gate describe different models")
    ck = checked_file(Path(bound["checkpoint"]["path"]), manifest["checkpoint_sha256"])
    onnx = checked_file(Path(manifest["onnx"]), manifest["onnx_sha256"])
    pred, ann = (Path(bound[k]["path"]) for k in ("candidate_predictions", "annotations"))
    pred_hash, ann_hash = (bound[k]["sha256"] for k in ("candidate_predictions", "annotations"))
    images, gt, original, cuts = load_reference(pred, pred_hash, manifest["onnx_sha256"], ann, ann_hash)
    validate_capture(manifest, images)
    command = receipt_command(read(ARCHIVE156 / "checks/commands.json")["commands"], "pa18-ort-replay")
    if Path(command["argv"][command["argv"].index("--capture") + 1]).resolve() != capture.resolve():
        raise ValueError("Original replay command used another capture")
    baseline, archived_post = {}, {}
    for iid in PROBE_IDS:
        meta = manifest["images"][str(iid)]
        _, raw, ordered = probe_arrays(capture, iid, meta)
        if ordered != original[iid]:
            raise ValueError(f"First capture differs from bound full ORT predictions for image {iid}")
        baseline[iid] = raw
        archived_post[iid] = compare(post(raw, meta, iid), ordered)
    reserve(output, [ARCHIVE155, ARCHIVE156, ck.parent, capture, ann.parent, common.DATA_ROOT])
    sessions, rounds, first_outputs = {}, [], {}
    for name, repetitions in (("same_session", 3), ("fresh_1", 1), ("fresh_2", 1), ("fresh_3", 1)):
        directory = output / name
        session = worker_receipt(capture, manifest_sha, directory, repetitions)
        sessions[name] = session
        if not session["complete"]:
            continue
        group = "same_session" if repetitions == 3 else "fresh_processes"
        for result in session["receipt"]["rounds"]:
            folder = directory / f"round_{result['round']}"
            findings = {}
            for iid in PROBE_IDS:
                meta = manifest["images"][str(iid)]
                captured = result["images"][str(iid)]
                raw = current_outputs(folder / f"{iid}.npz", captured["raw_sha256"])
                rows = post(raw, meta, iid)
                finding = diagnose(iid, original[iid], rows, gt, cuts)
                if finding["ordered"] != captured["ordered"]:
                    raise ValueError(f"Worker ordered result differs for image {iid}")
                diff = raw_differences(baseline[iid], raw)
                raw_changed = any(not d["equal"] for d in diff.values())
                first = first_outputs.setdefault((group, iid), raw)
                comparison = finding["ordered"]
                post_changed = (not comparison["passed"] or comparison["max_score_abs_diff"] > 0
                                or comparison["max_bbox_abs_diff_px"] > 0)
                finding.update(raw_vs_capture=diff, raw_vs_first_round=raw_differences(first, raw),
                               ordered_vs_first_round=compare(rows, post(first, meta, iid)),
                               raw_outputs_sha256=captured["raw_sha256"],
                               earliest_observed_difference=("graph_outputs" if raw_changed else
                                   "postprocess" if post_changed else "none"))
                findings[iid] = finding
            common.save_json(folder / "diagnostics.json", findings)
            rounds.append({"session": name, "pid": session["receipt"]["pid"], "round": result["round"],
                           "strict_rc": result["strict_rc"], "passed_images": sum(
                               f["ordered"]["passed"] for f in findings.values()),
                           "earliest_observed_difference": {i: f["earliest_observed_difference"] for i, f in findings.items()},
                           "per_class": totals(findings.values()),
                           "diagnostics_sha256": common.sha256(folder / "diagnostics.json")})
    complete = len(rounds) == 6
    strict_rc = max(r["strict_rc"] for r in rounds) if complete else None
    summary = bindings(pred, pred_hash, ann, ann_hash, onnx, manifest["onnx_sha256"], ck, manifest["checkpoint_sha256"], cuts)
    summary.update(source_issue=156, original_strict_rc=command["returncode"], original_command=command,
                   original_receipt_sha256=common.sha256(original_file("ort_probe_replay.json")),
                   original_comparisons=old["comparisons"], capture_manifest_sha256=manifest_sha,
                   captured_raw_postprocessed_today_vs_saved_order=archived_post, runtime=manifest["runtime"],
                   complete=complete, strict_rc=strict_rc, rounds=rounds, sessions=sessions)
    common.save_json(output / "summary.json", summary)
    return strict_rc if complete else 2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="source", required=True)
    for name in ("155", "156", "worker"):
        p = commands.add_parser(name)
        p.add_argument("--output", required=True, type=Path, help="new output directory outside all historical runs")
        if name == "worker":
            p.add_argument("--capture", required=True, type=Path)
            p.add_argument("--manifest-sha", required=True)
            p.add_argument("--repeats", required=True, choices=(1, 3), type=int)
    args = parser.parse_args()
    try:
        if args.source == "worker":
            reserve(args.output, [ARCHIVE155, ARCHIVE156, args.capture.resolve().parent.parent, common.DATA_ROOT])
            return write_rounds(args.capture, args.manifest_sha, args.output, args.repeats)
        return archive155(args.output) if args.source == "155" else archive156(args.output)
    except Exception as error:
        # Malformed archives, ONNX provider failures and filesystem errors are operational RC 2.
        # The scientific RC 1 is returned only after a complete set of strict comparisons.
        print("KDG158_REPLAY_ERROR", type(error).__name__, error, file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())

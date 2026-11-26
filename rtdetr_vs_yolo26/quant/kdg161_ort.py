"""Lock the #161 C panel, then measure numerical repeatability and its detection impact."""
import argparse
from collections import defaultdict
from pathlib import Path
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import common
import unified_eval
from quant import kdg158_replay as prior
from quant.kdg158_ort_worker import checked_file, post, probe_arrays, reserve
from quant.kdg161_ort_worker import JOBS, expected_runtime, tensor_hash
from quant.pa18_replay import PROBE_IDS, read
from quant.paired_replay import SCORE_ATOL, BOX_ATOL_PX


C156 = common.REPO / "results/rtdetr_vs_yolo26_kdg18_ort158_2026-11-26/native/C156/summary.json"
B_INPUT = prior.ARCHIVE158 / "native/B/input_manifest.json"
CRITICAL = ("spatter", "slag", "overlap", "porosity")


def choose_panel(images, historical, gt, cuts, anchors=PROBE_IDS):
    """Choose solely from archived information. A background has zero annotations of any kind."""
    ordered = sorted(images, key=lambda i: (images[i]["sha256"], i))
    selected = list(anchors)
    sources = [{"id": iid, "stratum": "historical_probe"} for iid in anchors]
    by_category = defaultdict(dict)
    for iid in ordered:
        for row in historical[iid]:
            cid = row["category_id"]
            if cuts[cid] is not None:
                diff = abs(row["score"] - cuts[cid])
                distances = by_category[cid]
                distances[iid] = min(distances.get(iid, float("inf")), diff)
    def take(ids, n, label):
        chosen = [i for i in ids if i not in selected][:n]
        selected.extend(chosen)
        sources.extend({"id": i, "stratum": label} for i in chosen)
        return len(chosen)
    for name in CRITICAL:
        distances = by_category[common.CLASSES.index(name)]
        ranked = sorted((i for i in ordered if i in distances), key=lambda i: (distances[i], images[i]["sha256"], i))
        take(ranked, 3, "near_cutoff_" + name)
    annotated = {iid for (_, iid), rows in gt.items() if rows}
    take((i for i in ordered if i in annotated), 4, "annotated")
    count = take((i for i in ordered if i not in annotated), 5, "background")
    take(ordered, 24-len(selected), "sha256_shortfall_fill")
    if len(selected) != 24 or len(set(selected)) != 24 or not set(selected).issubset(images):
        raise ValueError("Could not form 24 distinct bound panel images")
    return {"ids": selected, "strata": sources, "background_requested": 5, "background_selected": count,
            "background_available": len(set(images) - annotated)}


def historical_context():
    base = read(C156)
    if not (base["complete"] and base["source_issue"] == 156 and base["original_strict_rc"] == 1):
        raise ValueError("Missing the completed C156 diagnostic")
    prior.same_tolerances(base)
    for key in ("checkpoint", "onnx", "predictions", "annotations"):
        checked_file(Path(base[key]["path"]), base[key]["sha256"])
    pred, ann = base["predictions"], base["annotations"]
    images, gt, historical, cuts = prior.load_reference(Path(pred["path"]), pred["sha256"], base["onnx"]["sha256"],
                                                        Path(ann["path"]), ann["sha256"])
    if base["frozen_cutoffs"] != {common.CLASSES[c]: v for c, v in cuts.items()}:
        raise ValueError("Archived C156 working points changed")
    args = base["original_command"]["argv"]
    capture = Path(args[args.index("--capture") + 1])
    manifest = read(checked_file(capture / "manifest.json", base["capture_manifest_sha256"]))
    prior.validate_capture(manifest, images)
    if (manifest["runtime"] != base["runtime"] or manifest["onnx_sha256"] != base["onnx"]["sha256"]
            or manifest["checkpoint_sha256"] != base["checkpoint"]["sha256"]):
        raise ValueError("Historic runtime/model identity disagrees with C156")
    expected_runtime(base["runtime"], "capture")
    old_raw = {}
    for iid in PROBE_IDS:
        x, old_raw[iid], rows = probe_arrays(capture, iid, manifest["images"][str(iid)])
        if historical[iid] != rows or tensor_hash(x) != manifest["images"][str(iid)]["input_sha256"]:
            raise ValueError(f"Original C156 probe {iid} disagrees with the full historical reference")
    dataset = read(B_INPUT)["datasets"]["validation"]
    rows = {im["id"]: im for im in dataset["images"]}
    if (len(rows) != len(dataset["images"]) or set(rows) != set(images)
            or dataset["annotations_sha256"] != ann["sha256"]):
        raise ValueError("Cross-archive evaluation image list or annotations differ")
    image_root = Path(dataset["root"]).resolve()
    for iid, row in rows.items():
        if any(row[k] != images[iid][k] for k in ("file_name", "width", "height")):
            raise ValueError(f"Archived dimensions or filename changed for image {iid}")
        path = (image_root / row["file_name"]).resolve()
        if image_root not in path.parents:
            raise ValueError(f"Unexpected image path {path}")
        checked_file(path, row["sha256"])
    plan = {k: base[k] for k in ("predictions", "annotations", "onnx", "checkpoint", "runtime", "frozen_cutoffs")}
    plan.update(version=1, complete=True, image_root=str(image_root), ids=sorted(images),
                images={str(i): rows[i] for i in sorted(images)}, panel=choose_panel(rows, historical, gt, cuts),
                old_probe_inputs={i: meta["input_sha256"] for i, meta in manifest["images"].items()},
                old_capture_manifest_sha256=base["capture_manifest_sha256"], source_summary_sha256=common.sha256(C156),
                historical_image_list_sha256=common.sha256(B_INPUT))
    return plan, historical, gt, cuts, old_raw


def launch(plan_path, plan_sha, plan, job, output, capture_sha=None):
    folder = output / job
    cmd = ["bash", str(common.HERE / "run.sh"), "kdg161-ort-worker", "--job", job, "--plan", str(plan_path),
           "--plan-sha", plan_sha, "--output", str(folder)]
    if job != "capture":
        cmd.extend(["--capture", str(output / "capture"), "--capture-sha", capture_sha])
    proc = subprocess.run(cmd, env=prior.quant_environment(), check=False)
    common.save_json(output / (job + "_launch.json"), {"argv": cmd, "rc": proc.returncode})
    if proc.returncode:
        raise RuntimeError(f"{job} inference worker exited with RC {proc.returncode}")
    receipt = read(folder / "receipt.json")
    runtime = expected_runtime(plan["runtime"], job)
    if (receipt["complete"] is not True or receipt["job"] != job or receipt["plan_sha256"] != plan_sha
            or receipt["runtime"] != runtime or set(receipt["rounds"]) != set(JOBS[job])):
        raise ValueError(f"Incomplete or inconsistent {job} worker receipt")
    evidence = receipt["device_evidence"]
    checked_file(Path(evidence["profile"]), evidence["sha256"])
    if evidence["nodes_by_provider"].get(runtime["providers"][0], 0) < 1:
        raise ValueError("Missing actual provider execution evidence")
    return receipt


def load_round(folder, name, digest, plan_sha, ids, capture_rows=None):
    directory = folder / name
    manifest = read(checked_file(directory / "round.json", digest))
    if (manifest["name"] != name or manifest["plan_sha256"] != plan_sha
            or list(map(int, manifest["images"])) != ids):
        raise ValueError(f"{name} order or binding differs from registered plan")
    pred_path = checked_file(directory / "predictions.json", manifest["predictions_sha256"])
    data = read(pred_path)
    if data["ids"] != ids:
        raise ValueError("Prediction IDs differ from the bound inference order")
    predictions = defaultdict(list)
    for row in data["results"]:
        predictions[row["image_id"]].append(row)
    if set(predictions).difference(ids):
        raise ValueError("Unbound image in inference predictions")
    for iid in ids:
        meta = manifest["images"][str(iid)]
        if capture_rows is not None and any(meta[k] != capture_rows[str(iid)][k] for k in
                                            ("input_sha256", "shape", "dtype", "transform", "original_wh")):
            raise ValueError(f"{name} input identity differs from T0 for {iid}")
        raw = prior.current_outputs(directory / f"{iid}.npz", meta["raw_sha256"])
        if post(raw, meta, iid) != predictions[iid]:
            raise ValueError(f"Saved raw outputs no longer reproduce {name} predictions exactly for {iid}")
    return {"name": name, "folder": directory, "predictions": predictions, "pred_path": pred_path,
            "pred_sha256": manifest["predictions_sha256"], "images": manifest["images"]}


def ap(coco, predictions, ids):
    rows = [r for iid in ids for r in predictions[iid]]
    ev = unified_eval.run_eval(coco, rows, img_ids=ids)
    overall, per_class = unified_eval.standard_metrics(ev)
    return {"overall_ap50_95": overall["ap50_95"],
            "class_ap50_95": {common.CLASSES[i]: r["ap50_95"] for i, r in per_class.items()}}


def compare_streams(directory, reference, current, ids, gt, cuts, coco, archived_raw=None):
    label = current["name"] + "_vs_" + reference["name"]
    details = {}
    for iid in ids:
        row = prior.diagnose(iid, reference["predictions"][iid], current["predictions"][iid], gt, cuts)
        if archived_raw is not None:
            old = archived_raw.get(iid)
        else:
            meta = reference["images"][str(iid)]
            old = prior.current_outputs(reference["folder"] / f"{iid}.npz", meta["raw_sha256"])
        if old is not None:
            meta = current["images"][str(iid)]
            new = prior.current_outputs(current["folder"] / f"{iid}.npz", meta["raw_sha256"])
            row["raw"] = prior.raw_differences(old, new)
        details[iid] = row
    path = directory / (label + "_images.json")
    common.save_json(path, details)
    classes = prior.totals(details.values())
    ap_reference, ap_current = (ap(coco, stream["predictions"], ids) for stream in (reference, current))
    delta_ap = 100 * (ap_current["overall_ap50_95"] - ap_reference["overall_ap50_95"])
    changes = {}
    for name, c in classes.items():
        a, b = c["reference"], c["observed"]
        n = a["tp"] + a["fn"]
        changes[name] = {"reference": a, "observed": b, "gt": n,
                         "delta_recall_pp": 100 * (b["tp"] - a["tp"]) / n if n else None,
                         "delta_fp_per_image": (b["fp"] - a["fp"]) / len(ids),
                         "lost_gt_ids": c["lost_gt_ids"], "gained_gt_ids": c["gained_gt_ids"]}
    passed = sum(r["ordered"]["passed"] for r in details.values())
    return {"images": len(ids), "strict_passed": passed, "strict_rc": int(passed != len(ids)),
            "details_sha256": common.sha256(path), "raw_comparisons": sum("raw" in d for d in details.values()),
            "changed_gt_images": sum(any(c["lost_gt_ids"] or c["gained_gt_ids"] for c in d["classes"].values())
                                     for d in details.values()),
            "reference_ap": ap_reference, "observed_ap": ap_current, "delta_ap_pp": delta_ap,
            "class_counts": changes, "class_matching": classes}


def trigger(comparison):
    reasons = []
    if abs(comparison["delta_ap_pp"]) > 0.10 + 1e-12:
        reasons.append("overall_AP")
    for name in CRITICAL:
        c = comparison["class_counts"][name]
        if c["lost_gt_ids"] or c["gained_gt_ids"]:
            reasons.append(name + "_GT")
        if c["delta_recall_pp"] is not None and abs(c["delta_recall_pp"]) > 1 + 1e-12:
            reasons.append(name + "_recall")
        if abs(c["delta_fp_per_image"]) > .02 + 1e-12:
            reasons.append(name + "_FP_per_image")
    return reasons


def run(plan_path, output, context):
    from pycocotools.coco import COCO

    plan, historical, gt, cuts, old_raw = context
    if read(plan_path) != plan:
        raise ValueError("Locked pre-run C plan differs from validated historical data")
    digest = common.sha256(plan_path)
    ids = plan["ids"]
    coco = COCO(plan["annotations"]["path"])
    receipts, rounds, comparisons = {}, {}, {}

    def execute(job, use_ids):
        t0_digest = receipts["capture"]["rounds"]["T0"] if "capture" in receipts else None
        receipt = launch(plan_path, digest, plan, job, output, t0_digest)
        receipts[job] = receipt
        for name in JOBS[job]:
            source = rounds["T0"]["images"] if "T0" in rounds else None
            rounds[name] = load_round(output / job, name, receipt["rounds"][name], digest, use_ids, source)
    execute("capture", ids)
    execute("fresh", ids)
    t0 = rounds["T0"]
    for iid in PROBE_IDS:
        if t0["images"][str(iid)]["input_sha256"] != plan["old_probe_inputs"][str(iid)]:
            raise ValueError(f"No historical input identity for image {iid}")
    comparisons["T0_vs_historical"] = compare_streams(output, {"name": "historical", "predictions": historical},
                                                       t0, ids, gt, cuts, coco, old_raw)
    reasons = {}
    for name in ("T1", "T2"):
        comparison = compare_streams(output, t0, rounds[name], ids, gt, cuts, coco)
        comparisons[name + "_vs_T0"] = comparison
        reasons[name] = trigger(comparison)
    repeat_keys = ["T1_vs_T0", "T2_vs_T0"]
    if any(reasons.values()):
        panel = plan["panel"]["ids"]
        for mode in ("no_tf32", "cpu"):
            a, b = (mode + "_1", mode + "_2")
            execute(a, panel)
            execute(b, panel)
            for test, ref in ((a, "T0"), (b, "T0"), (b, a)):
                comparisons[test + "_vs_" + ref] = compare_streams(output, rounds[ref], rounds[test],
                                                                    panel, gt, cuts, coco)
            repeat_keys.append(b + "_vs_" + a)
    strict_rc = max(comparisons[key]["strict_rc"] for key in repeat_keys)
    stats_inputs = {"fold_ids": [ids], "streams": {
        name: {"predictions": str(rounds[name]["pred_path"]), "sha256": rounds[name]["pred_sha256"],
               "policies": {"fixed": {k: [v] for k, v in plan["frozen_cutoffs"].items()}}}
        for name in ("T0", "T1", "T2")}}
    common.save_json(output / "stats_inputs.json", stats_inputs)
    common.save_json(output / "summary.json",
                     {"complete": True, "strict_rc": strict_rc, "within_runtime_comparisons": repeat_keys,
                      "plan_sha256": digest, "mechanism_triggered": any(reasons.values()), "trigger_reasons": reasons,
                      "score_atol": SCORE_ATOL, "bbox_atol_original_px": BOX_ATOL_PX, "receipts": receipts,
                      "stats_inputs_sha256": common.sha256(output / "stats_inputs.json"),
                      "comparisons": comparisons})
    return strict_rc


def main():
    p = argparse.ArgumentParser(description=__doc__)
    commands = p.add_subparsers(dest="action", required=True)
    commands.add_parser("plan").add_argument("--output", required=True, type=Path)
    runner = commands.add_parser("run")
    runner.add_argument("--plan", required=True, type=Path)
    runner.add_argument("--output", required=True, type=Path)
    args = p.parse_args()
    destination = None
    try:
        context = historical_context()
        plan = context[0]
        protected = [common.REPO / "results", common.DATA_ROOT, Path(plan["checkpoint"]["path"]).parent]
        if args.action == "run":
            protected.append(args.plan.resolve().parent)
        destination = reserve(args.output, protected)
        if args.action == "plan":
            common.save_json(destination / "plan.json", plan)
            print("KDG161_ORT_PLAN", common.sha256(destination / "plan.json"), flush=True)
            return 0
        return run(args.plan.resolve(), destination, context)
    except Exception as exc:
        if destination is not None:
            common.save_json(destination / "error.json", {"complete": False, "error": str(exc)})
        print("KDG161_ORT_ERROR", type(exc).__name__, exc, file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())

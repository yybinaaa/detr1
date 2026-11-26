"""Issue 161 A/B. Cross-fit operating points, compose two JPEG routes, then verify and time eligible streams."""
import argparse
from collections import Counter, defaultdict
import csv
from pathlib import Path
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import common
from pa18_metrics import CRITICAL
from quant import kdg158_deploy as old
from quant import kdg161_points as points
from quant import kdg161_deploy_timing as timing
from quant.ptq_trial import read_json


ARCHIVE = common.REPO / "results/rtdetr_vs_yolo26_kdg18_followup_2026-11-26"


def fresh(path, *protected):
    path = Path(path).resolve()
    guards = [common.REPO / "results", common.DATA_ROOT, *protected]
    if any(path.is_relative_to(Path(guard).resolve()) for guard in guards):
        raise ValueError(f"Refusing output inside source: {path}")
    path.mkdir(parents=True, exist_ok=False)
    return path


def save_ap(python, annotation, prediction_file, metric_file, n):
    subprocess.run([str(python), str(common.HERE / "unified_eval.py"), "--annotations", str(annotation),
                    "--predictions", str(prediction_file), "--output", str(metric_file), "--fast"], check=True)
    metrics = read_json(metric_file)
    ap = metrics["metrics"][0]
    if metrics["images"] != n or not (ap == -1 or 0 <= ap <= 1):
        raise ValueError("Incomplete or invalid COCO evaluation")
    return None if ap == -1 else ap


def validate_inputs(args):
    inputs, data = old.prepare_inputs(args)
    source = read_json(ARCHIVE / "native/B/input_manifest.json")
    locked = inputs["datasets"]["validation"]
    if (inputs["fold_ids"] != source["fold_ids"] or inputs["engine"]["sha256"] != source["engine"]["sha256"]
            or locked["list_sha256"] != source["datasets"]["validation"]["list_sha256"]
            or locked["annotations_sha256"] != source["datasets"]["validation"]["annotations_sha256"]
            or inputs["split_sha256"] != source["split_sha256"]):
        raise ValueError("Validation bytes, engine, folds or annotations differ from #158")
    return inputs, data


def historical_streams():
    manifest = read_json(ARCHIVE / "checks/server_output_manifest.json")
    streams = {}
    for partner in old.CANDIDATES:
        for name in ("default", partner):
            binding = manifest["files"][f"B/validation/{partner}/{name}_predictions.json"]
            path = Path(binding["path"])
            if path.stat().st_size != binding["bytes"] or common.sha256(path) != binding["sha256"]:
                raise ValueError(f"Historical predictions changed: {path}")
            data = read_json(path)
            if (data["preprocess"], data["engine_sha256"]) != (name, old.ENGINE_SHA):
                raise ValueError(f"Wrong decoder or model: {path}")
            if name in streams:
                if binding["sha256"] != streams[name]["sha256"]:
                    raise ValueError("The two default prediction captures differ")
            else:
                streams[name] = {"path": str(path), "sha256": binding["sha256"], "data": data}
    return streams


def offline_routes(rows, root, streams, output):
    by_stream = {}
    for name in ("default", "pil_draft"):
        grouped = defaultdict(list)
        for box in streams[name]["data"]["results"]:
            grouped[box["image_id"]].append(box)
        by_stream[name] = grouped
    headers = {}
    for row in rows:
        path = Path(root) / row["file_name"]
        fmt, w, h = timing.header(path.read_bytes())
        if (w, h) != (row["width"], row["height"]):
            raise ValueError(f"Invalid image dimensions: {path}")
        headers[row["id"]] = (fmt, w, h)
    route_ids = {}
    for stream in timing.ROUTES:
        picks = {iid: timing.selected_variant(stream, *meta) for iid, meta in headers.items()}
        route_ids[stream] = picks
        data = {"ids": list(picks), "results": [box for iid, arm in picks.items() for box in by_stream[arm][iid]],
                "preprocess": stream, "engine_sha256": old.ENGINE_SHA}
        path = output / f"{stream}_predictions.json"
        common.save_json(path, data)
        streams[stream] = {"path": str(path), "sha256": common.sha256(path), "data": data}
    return route_ids


def grouped_folds(locked_images, mapping):
    """Keep entire workpieces and byte duplicates together, including hashes shared across workpieces."""
    if set(mapping) != {row["file_name"] for row in locked_images}:
        raise ValueError("Workpiece map must cover all validation filenames")
    components, owner = {}, {}
    for row in locked_images:
        work = mapping[row["file_name"]]
        if not isinstance(work, str) or not work.strip() or work != work.strip():
            raise ValueError("Invalid workpiece identity")
        components.setdefault(work, {work})
        identical = owner.setdefault(row["sha256"], work)
        if components[work] is not components[identical]:
            merged = components[work] | components[identical]
            for w in merged:
                components[w] = merged
    groups = defaultdict(list)
    for row in locked_images:
        groups[tuple(sorted(components[mapping[row["file_name"]]]))].append(row["id"])
    if len(groups) < 2:
        raise ValueError("Two-fold sensitivity requires at least two separable workpieces")
    folds = [[], []]
    for keys, ids in sorted(groups.items(), key=lambda kv: (-len(kv[1]), kv[0])):
        min(folds, key=len).extend(ids)
    return [sorted(ids) for ids in folds]


def assess_streams(raw_streams, data, folds, aps, dest):
    images, cats, gt, _ = data
    baseline = points.events_for_stream(images, cats, gt, raw_streams["default"]["data"])
    base_held, base_full = points.fit_cuts(baseline, folds, 1)
    _, base_details = points.evaluate_points(baseline, images, folds, base_held)
    streams, stats = {}, {"fold_ids": folds, "streams": {}}
    for name, src in raw_streams.items():
        events = baseline if name == "default" else points.events_for_stream(images, cats, gt, src["data"])
        policies = {}
        stats_stream = {"predictions": src["path"], "sha256": src["sha256"], "policies": {}}
        for policy, budget in points.BUDGETS.items():
            cuts, full = (base_held, base_full) if policy == "A0" else points.fit_cuts(events, folds, budget)
            classes, detail = points.evaluate_points(events, images, folds, cuts)
            out = dest / name / policy
            common.save_json(out / "image_details.json", detail)
            changes = points.transitions(base_details, detail, images)
            common.save_json(out / "transitions.json", changes)
            for cat, row in classes.items():
                for iid, change in changes[cat].items():
                    band = row["size_bands"][points.size_band(images[iid])]
                    for direction in ("lost", "gained"):
                        band[direction] = band.get(direction, 0) + len(change[direction])
            policies[policy] = {"classes": classes, "held": cuts, "full": full,
                                "quality": points.quality(aps[name], aps["default"], classes, points.ANCHOR)}
            stats_stream["policies"][policy] = cuts
        streams[name] = {"ap50_95": aps[name], "policies": policies}
        stats["streams"][name] = stats_stream
    for stream in streams.values():
        for policy, result in stream["policies"].items():
            for cat, row in result["classes"].items():
                default = streams["default"]["policies"][policy]["classes"][cat]["pooled"]
                pooled = row["pooled"]
                row["same_policy_default_delta"] = {
                    "recall_pp": 100*(pooled["recall"] - default["recall"]) if pooled["evaluable_gt"] else None,
                    "fp_per_image": pooled["fp_per_image"] - default["fp_per_image"]}
    return streams, stats


def verify_historical_anchor(raw, data, folds):
    images, cats, gt, _ = data
    table = ARCHIVE / "tables/critical_recall.csv"
    with table.open(encoding="utf-8-sig", newline="") as f:
        references = list(csv.DictReader(f))
    baseline = points.events_for_stream(images, cats, gt, raw["default"]["data"])
    held, _ = points.fit_cuts(baseline, folds, 1)
    for stream in ("default", *old.CANDIDATES):
        events = baseline if stream == "default" else points.events_for_stream(images, cats, gt, raw[stream]["data"])
        classes, _ = points.evaluate_points(events, images, folds, held)
        for row in references:
            if stream not in ("default", row["candidate"]):
                continue
            prefix = "default" if stream == "default" else "candidate"
            pooled = classes[row["category"]]["pooled"]
            if (pooled["tp"] != int(row[prefix + "_tp"]) or pooled["evaluable_gt"] != int(row["evaluable_gt"])
                    or abs(pooled["fp_per_image"] - float(row[prefix + "_fp_per_image"])) > 1e-10):
                raise ValueError(f"A0 failed #158 count reproduction for {stream}/{row['category']}")


def offline(args):
    inputs, data = validate_inputs(args)
    raw = historical_streams()
    source = read_json(ARCHIVE / "checks/server_output_manifest.json")
    dest = fresh(args.output, args.run, source["root"])
    verify_historical_anchor(raw, data, inputs["fold_ids"])
    locked = inputs["datasets"]["validation"]
    picks = offline_routes(locked["images"], locked["root"], raw, dest)
    if [sum(p == "pil_draft" for p in picks[n].values()) for n in timing.ROUTES] != [129, 286]:
        raise ValueError("B1/B2 route counts disagree with frozen JPEG manifest")
    common.save_json(dest / "routing.json", picks)
    common.save_json(dest / "input_manifest.json", inputs)
    aps = {name: save_ap(args.eval_python, data[3], record["path"], dest / f"{name}_metrics.json", len(data[0]))
           for name, record in raw.items()}
    results, stats = assess_streams(raw, data, inputs["fold_ids"], aps, dest)
    if abs(aps["default"] - inputs["engine"]["ap50_95"]) > 1e-10:
        raise ValueError("Default INT8 COCO AP disagrees with the archived engine")
    common.save_json(dest / "stats_inputs.json", stats)
    if args.workpieces:
        grouped = grouped_folds(locked["images"], read_json(args.workpieces)["val"])
        sensitivity, _ = assess_streams(raw, data, grouped, aps, dest / "workpiece_sensitivity")
        common.save_json(dest / "workpiece_sensitivity/summary.json", {"fold_ids": grouped, "streams": sensitivity,
                         "workpieces_sha256": common.sha256(args.workpieces)})
    report = {"complete": True, "engine_sha256": old.ENGINE_SHA, "streams": results,
              "stats_inputs_sha256": common.sha256(dest / "stats_inputs.json"),
              "routing_sha256": common.sha256(dest / "routing.json"),
              "input_manifest_sha256": common.sha256(dest / "input_manifest.json")}
    common.save_json(dest / "summary.json", report)
    return report



def image_thresholds(cats, folds, held):
    return {iid: {cid: held[cat["name"]][fold] for cid, cat in cats.items()}
            for fold, ids in enumerate(folds) for iid in ids}


def best_policy(stream):
    return next((p for p in points.POLICIES if stream["policies"][p]["quality"]["passed"]), None)


def select_winner(reports):
    eligible = [row for row in reports.values() if row.get("passed")]
    def rank(row):
        deltas = row["quality"]["critical"]
        return (points.POLICIES.index(row["policy"]), -deltas["spatter"]["recall_delta_pp"],
                -min(q["recall_delta_pp"] for q in deltas.values()), row["p95_ms"], row["stream"])
    return min(eligible, key=rank) if eligible else None


def exact_rows(expected, observed):
    """Return the first mismatch in image order, including missing rows and original rank."""
    expected_rows, actual_rows = defaultdict(list), defaultdict(list)
    for source, by_image in ((expected, expected_rows), (observed, actual_rows)):
        for d in source["results"]:
            by_image[d["image_id"]].append(d)
    if expected["ids"] != observed["ids"]:
        raise ValueError("Image order or coverage changed online")
    for iid in expected["ids"]:
        ref, actual = expected_rows[iid], actual_rows[iid]
        for rank, (left, right) in enumerate(zip(ref, actual)):
            if left != right:
                return {"image_id": iid, "rank": rank, "reference": left, "observed": right}
        if len(ref) != len(actual):
            return {"image_id": iid, "reference_count": len(ref), "observed_count": len(actual)}
    return None


def evaluate_pair(args, dataset, locked, dest, stream, policy, offline_report, backend, folds, validation,
                  *, engine_pair=None):
    images, cats, gt, ann = dataset
    arms = ("default", stream)
    if not cats:
        cats = {cid: {"name": name} for cid, name in enumerate(common.CLASSES)}
    cutoffs = {}
    held = {}
    for arm in arms:
        op = offline_report["streams"][arm]["policies"][policy]
        held[arm] = op["held"] if validation else {name: [val] for name, val in op["full"].items()}
        cutoffs[arm] = image_thresholds(cats, folds, held[arm])
    settings = old.gpu_settings()
    backends = {arm: backend for arm in arms} if engine_pair is None else {arm: engine_pair[arm][0] for arm in arms}
    rounds, predictions, routes = timing.measure_pair(backends, locked["root"],
                                                     locked["images"], stream, cutoffs)
    common.save_json(dest / "latency_samples.json", rounds)
    common.save_json(dest / "route_ids.json", routes)
    timing_report = old.timing_summary(rounds, arms)
    common.save_json(dest / "latency_summary.json", timing_report)
    pooled = timing_report["pooled"]
    speed = pooled["change_percent"]["total"]["p95"]
    report = {"stream": stream, "policy": policy, "p95_ms": pooled["arms_ms"][stream]["total"]["p95"],
              "p95_change_percent": speed, "gpu_before": settings, "gpu_after": old.gpu_settings(),
              "passed": False, "scope": "timing_only"}
    if ann is None:
        common.save_json(dest / "summary.json", report)
        return report
    stats = read_json(args.offline / "stats_inputs.json")["streams"] if validation else {}
    if validation and stream in timing.ROUTES:
        pinned = read_json(args.offline / "routing.json")[stream]
        if {str(k): v for k, v in routes[stream].items()} != pinned:
            raise ValueError(f"{stream}: online selected different JPEG route; see {dest / 'route_ids.json'}")
    ap = {}
    pairs = {}
    mismatches = {}
    events = {}
    for arm in arms:
        path = dest / f"{arm}_predictions.json"
        digest = old.ENGINE_SHA if engine_pair is None else engine_pair[arm][1]
        common.save_json(path, {**predictions[arm], "engine_sha256": digest, "preprocess": arm})
        ap[arm] = save_ap(args.eval_python, ann, path, dest / f"{arm}_metrics.json", len(images))
        events[arm] = points.events_for_stream(images, cats, gt, predictions[arm])
        classes, ids = points.evaluate_points(events[arm], images, folds, held[arm])
        common.save_json(dest / f"{arm}_image_details.json", ids)
        pairs[arm] = classes
        if validation:
            if common.sha256(stats[arm]["predictions"]) != stats[arm]["sha256"]:
                raise ValueError(f"{arm}: offline predictions changed")
            mismatches[arm] = exact_rows(read_json(stats[arm]["predictions"]), predictions[arm])
    if validation:
        anchor = points.ANCHOR
        reference_ap = offline_report["streams"]["default"]["ap50_95"]
    else:
        # Report both references. The original A0 default anchors the protected recall.
        default_full = offline_report["streams"]["default"]["policies"]["A0"]["full"]
        field_reference, _ = points.evaluate_points(events["default"], images, folds,
                                                    {name: [value] for name, value in default_full.items()})
        anchor = {name: (row["pooled"]["tp"], row["pooled"]["evaluable_gt"]) for name, row in field_reference.items()}
        reference_ap = ap["default"]
        report["original_default_classes"] = field_reference
    quality = points.quality(ap[stream], reference_ap, pairs[stream], anchor)
    same_run_ap_delta = 100 * (ap[stream] - ap["default"]) if None not in ap.values() else None
    same_run_ok = same_run_ap_delta is not None and same_run_ap_delta >= -.30 - 1e-10
    same_policy_delta = {name: 100 * (pairs[stream][name]["pooled"]["recall"] -
                                      pairs["default"][name]["pooled"]["recall"])
                         if pairs[stream][name]["pooled"]["evaluable_gt"] else None for name in pairs[stream]}
    report.update(scope="validation" if validation else "independent_workpieces", ap50_95=ap, classes=pairs,
                  first_mismatch=mismatches, quality=quality, same_run_ap_delta_pp=same_run_ap_delta,
                  same_policy_recall_delta_pp=same_policy_delta,
                  passed=same_run_ok and quality["passed"] and speed <= -20 + 1e-10)
    common.save_json(dest / "summary.json", report)
    return report


def online(args):
    args.offline = args.offline.resolve()
    receipt = args.offline / "summary.json"
    previous = read_json(receipt)
    if previous.get("complete") is not True or previous["engine_sha256"] != old.ENGINE_SHA:
        raise ValueError("Missing complete offline reference")
    for artifact, field in (("stats_inputs.json", "stats_inputs_sha256"), ("routing.json", "routing_sha256"),
                            ("input_manifest.json", "input_manifest_sha256")):
        if common.sha256(args.offline / artifact) != previous[field]:
            raise ValueError(f"Offline {artifact} changed")
    source = read_json(ARCHIVE / "checks/server_output_manifest.json")
    extra = [args.field_images] if args.field_images else []
    dest = fresh(args.output, args.run, source["root"], args.offline, *extra)
    inputs, data = validate_inputs(args)
    old_inputs = read_json(args.offline / "input_manifest.json")
    if inputs != old_inputs:
        raise ValueError("Offline and online inputs differ")
    qualified = {name: best_policy(previous["streams"][name]) for name in timing.STREAMS[1:]}
    candidate_runs = {}
    backend = None
    locked = inputs["datasets"]["validation"]
    if any(qualified.values()):
        import tensorrt
        if tensorrt.__version__ != inputs["tensorrt_build"]:
            raise ValueError("Wrong TensorRT runtime version")
        backend = old.TensorRTBackend(inputs["engine"]["engine"], args.device)
    for name, policy in qualified.items():
        if policy is None:
            candidate_runs[name] = {"passed": False, "status": "not_eligible_offline"}
        else:
            candidate_runs[name] = evaluate_pair(args, data, locked, dest / name, name, policy, previous, backend,
                                                 inputs["fold_ids"], True)
    if (old.lock_images(locked["root"], data[0])["list_sha256"] != locked["list_sha256"]
            or common.sha256(data[3]) != locked["annotations_sha256"]):
        raise ValueError("Validation data changed during measurement")
    winner = select_winner(candidate_runs)
    selection = {k: winner[k] for k in ("stream", "policy", "p95_ms", "p95_change_percent")} if winner else None
    report = {"complete": True, "offline_summary_sha256": common.sha256(receipt), "qualified": qualified,
              "runs": candidate_runs, "winner": selection, "independent_acceptance":
              "pending_no_independent_data" if winner else "not_eligible", "device": args.device}
    common.save_json(dest / "summary.json", report)
    if winner and (args.field_coco or args.field_images):
        f_lock, field = old.prepare_field(args, data[1])
        common.save_json(dest / "field/input_manifest.json", f_lock)
        result = evaluate_pair(args, field, f_lock, dest / "field", winner["stream"], winner["policy"],
                               previous, backend, [sorted(field[0])], False)
        if old.lock_images(f_lock["root"], field[0])["list_sha256"] != f_lock["list_sha256"]:
            raise ValueError("Field inputs changed during measurement")
        if common.sha256(args.field_coco) != f_lock["source_sha256"]:
            raise ValueError("Field annotation bytes changed")
        report["independent_acceptance"] = result["passed"] if field[3] else "timing_only"
        common.save_json(dest / "summary.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    stage = parser.add_subparsers(dest="phase", required=True)
    cpu = stage.add_parser("offline")
    gpu = stage.add_parser("online")
    for cmd in (cpu, gpu):
        cmd.add_argument("--output", type=Path, required=True)
        cmd.add_argument("--run", type=Path, default=common.ROOT / "outputs/rtdetr_vs_yolo26/KDG18_s42")
        cmd.add_argument("--eval-python", type=Path, default=sys.executable)
        cmd.add_argument("--workpieces", type=Path)
    gpu.add_argument("--offline", type=Path, required=True)
    gpu.add_argument("--device", default="cuda:0")
    gpu.add_argument("--field-coco", type=Path)
    gpu.add_argument("--field-images", type=Path)
    args = parser.parse_args()
    report = offline(args) if args.phase == "offline" else online(args)
    print(f"KDG161_{args.phase.upper()}", args.output / "summary.json", report.get("winner"))


if __name__ == "__main__":
    main()

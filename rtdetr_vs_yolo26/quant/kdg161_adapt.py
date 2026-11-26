"""Issue 161 D: consume completed A/B evidence, screen the fixed-update EMA, and compare deployment."""
import argparse
import csv
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import common
from pa18_metrics import CRITICAL
from quant import kdg158_deploy as old
from quant import kdg161_deploy as deploy
from quant import kdg161_deploy_timing as timing
from quant import kdg161_points as points
from quant import paired_int8_errors as paired
from quant import pipeline
from quant.paired_timing import measured_engine
from quant.ptq_trial import read_json, BASELINE_LIST_SHA

MODELS = ("KDG18", "KDG161-J0", "KDG161-J25", "KDG161-J50")
VIEWS = ("default", "pil_draft")


def bound(path, sha):
    if common.sha256(path) != sha:
        raise ValueError(f"File changed: {path}")
    return path


def decide(offline, online, archived_p95):
    if (offline["complete"] is not True or online["complete"] is not True
            or offline["engine_sha256"] != old.ENGINE_SHA or "winner" not in online):
        raise ValueError("Both offline and online A/B must be complete for D")
    draft = offline["streams"]["pil_draft"]
    original = offline["streams"]["default"]
    gap = 100 * (draft["ap50_95"] - original["ap50_95"])
    classes = draft["policies"]["A0"]["classes"]
    comparison = points.quality(draft["ap50_95"], original["ap50_95"], classes, points.ANCHOR)
    near = all(row["recall_delta_pp"] is not None and row["recall_delta_pp"] >= -3
               and row["fp_per_image"] <= 1.12 for row in comparison["critical"].values())
    eligible = online["winner"] is None and near and gap >= -.30 - 1e-10 and archived_p95 <= -20.
    return {"eligible": eligible, "ab_winner": online["winner"], "A0_pil_draft_ap_delta_pp": gap,
            "A0_pil_draft_classes": comparison["critical"], "archived_full_pil_draft_p95_change_percent": archived_p95}


def gate(args):
    off = args.offline / "summary.json"
    on = args.online / "summary.json"
    online = read_json(on)
    bound(off, online["offline_summary_sha256"])
    table = deploy.ARCHIVE / "tables/deployment.csv"
    with table.open(encoding="utf-8-sig", newline="") as f:
        rows = [row for row in csv.DictReader(f) if row["candidate"] == "pil_draft"]
    if len(rows) != 1 or (int(rows[0]["rounds"]), int(rows[0]["samples_per_arm"])) != (4, 1396):
        raise ValueError("Missing the #158 paired pil_draft timing")
    delta = float(rows[0]["p95_change_percent"])
    report = decide(read_json(off), online, delta)
    dest = deploy.fresh(args.output, args.offline, args.online)
    report.update(offline=str(off.resolve()), offline_sha256=common.sha256(off), online=str(on.resolve()),
                  online_sha256=common.sha256(on), timing_table_sha256=common.sha256(table))
    common.save_json(dest / "decision.json", report)
    return report


def validate_gate(path):
    stored = read_json(path)
    off = bound(Path(stored["offline"]), stored["offline_sha256"])
    on = bound(Path(stored["online"]), stored["online_sha256"])
    table = bound(deploy.ARCHIVE / "tables/deployment.csv", stored["timing_table_sha256"])
    with table.open(encoding="utf-8-sig", newline="") as f:
        row, = (r for r in csv.DictReader(f) if r["candidate"] == "pil_draft")
    actual = decide(read_json(off), read_json(on), float(row["p95_change_percent"]))
    if any(stored[k] != value for k, value in actual.items()) or actual["eligible"] is not True:
        raise ValueError("D training requires a positive decision backed by the A/B receipts")


def screen_rows(results):
    decisions = {}
    for exp in MODELS[2:]:
        quality_by_view = {}
        for view in VIEWS:
            candidate, initial = results[view][exp], results[view][MODELS[0]]
            refs = {c: (initial["classes"][c]["pooled"]["tp"], initial["classes"][c]["pooled"]["evaluable_gt"])
                    for c in CRITICAL}
            quality_by_view[view] = points.quality(candidate["ap50_95"], initial["ap50_95"],
                                                   candidate["classes"], refs)
        ref, arm = (results["pil_draft"][m] for m in ("KDG161-J0", exp))
        ap_gain = 100 * (arm["ap50_95"] - ref["ap50_95"])
        gain = 100 * (arm["classes"]["spatter"]["pooled"]["recall"] - ref["classes"]["spatter"]["pooled"]["recall"])
        default = quality_by_view["default"]
        protected = default["ap_delta_pp"] >= -.30 - 1e-10 and all(
            row["recall_delta_pp"] >= -1. for row in default["critical"].values())
        passed = ((ap_gain >= .30 - 1e-10 or gain >= 1. - 1e-10)
                  and quality_by_view["pil_draft"]["passed"] and protected)
        decisions[exp] = {"passed": passed, "ap_gain_vs_J0_pp": ap_gain, "spatter_gain_vs_J0_pp": gain,
                          "versus_initial": quality_by_view}
    passed = [m for m in MODELS[2:] if decisions[m]["passed"]]
    # Insertion order puts J25 first when both prespecified metrics tie.
    winner = max(passed, key=lambda m: (decisions[m]["spatter_gain_vs_J0_pp"], decisions[m]["ap_gain_vs_J0_pp"]),
                 default=None)
    return decisions, winner


def screen(args):
    validate_gate(args.gate)
    annotation = common.annotation_path("val")
    images, cats, gt, ann_sha = paired.read_gt(annotation)
    manifest = read_json(deploy.ARCHIVE / "native/B/input_manifest.json")
    if ann_sha != manifest["datasets"]["validation"]["annotations_sha256"]:
        raise ValueError("Validation annotations differ from #158")
    folds = manifest["fold_ids"]
    models = {m: args.views / m for m in MODELS}
    out = deploy.fresh(args.output, args.views, args.gate.parent)
    results, checkpoints = {}, {}
    for view in VIEWS:
        base = {}
        base_hits = {}
        result = {}
        stats = {"fold_ids": folds, "streams": {}}
        for exp, folder in models.items():
            path = folder / f"{view}_predictions.json"
            summary = read_json(folder / "summary.json")
            if (summary.get("complete") is not True or summary["experiment"] != exp or
                    summary["step"] != (None if exp == MODELS[0] else 3000)):
                raise ValueError("Unexpected EMA evaluation milestone")
            bound(path, summary["views"][view]["predictions_sha256"])
            bound(folder / f"{view}_metrics.json", summary["views"][view]["metrics_sha256"])
            pred = read_json(path)
            metric = read_json(folder / f"{view}_metrics.json")
            ck = common.run_dir(exp, 42) / ("best.pth" if exp == "KDG18" else "step_003000.pth")
            bound(ck, pred["checkpoint_sha256"])
            if (pred["experiment"] != exp or pred["seed"] != 42 or pred["preprocess"] != view or
                    metric["annotations_sha256"] != ann_sha or metric["images"] != len(images)
                    or Path(metric["predictions"]).resolve() != path.resolve()):
                raise ValueError(f"Wrong evaluation for {exp}/{view}")
            if exp == "KDG18" and pred["checkpoint_sha256"] != common.experiment("PA18-B0")["weights_sha256"]:
                raise ValueError("Unexpected original KDG18 checkpoint")
            checkpoints[exp] = pred["checkpoint_sha256"]
            ev = points.events_for_stream(images, cats, gt, pred)
            a2 = points.fit_cuts(ev, folds, .9)[0]
            if exp == MODELS[0]:
                base = points.fit_cuts(ev, folds, 1)[0]
            classes, details = points.evaluate_points(ev, images, folds, a2)
            original_classes, original_details = points.evaluate_points(ev, images, folds, base)
            if exp == MODELS[0]:
                base_hits = {"A2": details, "A0": original_details}
            changes = {p: points.transitions(base_hits[p], detail, images) for p, detail in
                       (("A2", details), ("A0", original_details))}
            common.save_json(out / view / exp / "gt_changes.json", changes)
            result[exp] = {"ap50_95": metric["ap50_95"], "classes": classes, "original_cutoff": original_classes}
            stats["streams"][exp] = {"predictions": str(path.resolve()), "sha256": common.sha256(path),
                                     "policies": {"A2": a2, "A0": base}}
        results[view] = result
        common.save_json(out / view / "stats_inputs.json", stats)
    decisions, winner = screen_rows(results)
    report = {"complete": True, "step": 3000, "checks": decisions, "results": results, "winner": winner,
              "checkpoints": checkpoints, "parent": str(args.gate.resolve()), "parent_sha256": common.sha256(args.gate)}
    common.save_json(out / "screen.json", report)
    return report


def final(args):
    report = read_json(args.screen)
    validate_gate(bound(Path(report["parent"]), report["parent_sha256"]))
    _, winner = screen_rows(report["results"])
    if not report["complete"] or report["step"] != 3000 or winner not in MODELS[2:] or winner != report["winner"]:
        raise ValueError("No verified fixed-update winner")
    run = common.run_dir(winner, 42)
    original = common.run_dir("KDG18", 42)
    locked_inputs, (images, cats, gt, ann) = deploy.validate_inputs(argparse.Namespace(run=original))
    cohort = locked_inputs["datasets"]["validation"]
    folds = locked_inputs["fold_ids"]
    engines = {precision: measured_engine(run, precision, cohort["annotations_sha256"], sorted(images))
               for precision in ("fp16", "int8")}
    build = read_json(run / "quant/int8_build.json")
    if (any(e["checkpoint_sha256"] != report["checkpoints"][winner] or e["experiment"] != winner
            for e in engines.values()) or build["calibrator"] != "IInt8EntropyCalibrator2"
            or build["calibration_images"] != 500 or build["calibration_list_sha256"] != BASELINE_LIST_SHA
            or common.sha256(Path(build["calibration_list"])) != BASELINE_LIST_SHA):
        raise ValueError("Candidate engine differs from the selected EMA or Entropy2 calibration")
    out = deploy.fresh(args.output, original, run, args.screen.parent)
    history = deploy.historical_streams()
    sources = {"default": history["default"], "original_pil": history["pil_draft"]}
    for precision in engines:
        path = run / "quant" / ("tensorrt_" + precision + pipeline.variant_tag("pil_draft") + "_predictions.json")
        source = read_json(path)
        if (source["engine_sha256"], source["precision"], source["backend"], source["preprocess"]) != (
                engines[precision]["sha256"], precision, "tensorrt", "pil_draft"):
            raise ValueError("Deployment decomposition needs the same pil_draft view per precision")
        sources[precision] = {"path": str(path), "data": source, "sha256": common.sha256(path)}
    result, cutoffs, field_policies = {}, {}, {}
    stats = {"fold_ids": folds, "streams": {}}
    for name, src in sources.items():
        ev = points.events_for_stream(images, cats, gt, src["data"])
        cuts, full = points.fit_cuts(ev, folds, .9)
        if name in ("default", "int8"):
            field_policies["default" if name == "default" else "pil_draft"] = {
                "policies": {"A2": {"full": full}}}
        if name == "default":
            field_policies[name]["policies"]["A0"] = {"full": points.fit_cuts(ev, folds, 1)[1]}
        classes, _ = points.evaluate_points(ev, images, folds, cuts)
        ap = deploy.save_ap(args.eval_python, ann, Path(src["path"]), out / (name + "_metrics.json"), len(images))
        result[name] = {"classes": classes, "ap50_95": ap, "engine_sha256": src["data"]["engine_sha256"]}
        cutoffs[name] = deploy.image_thresholds(cats, folds, cuts)
        stats["streams"][name] = {"predictions": src["path"], "sha256": src["sha256"], "policies": {"A2": cuts}}
    common.save_json(out / "stats_inputs.json", stats)
    import tensorrt
    if tensorrt.__version__ != locked_inputs["tensorrt_build"] or build["tensorrt"] != tensorrt.__version__:
        raise ValueError("Paired timing requires the original TensorRT version")
    engine_paths = {"default": locked_inputs["engine"]["engine"], "pil_draft": engines["int8"]["engine"]}
    backends = {k: old.TensorRTBackend(p, args.device) for k, p in engine_paths.items()}
    settings = old.gpu_settings()
    rounds, preds, _ = timing.measure_pair(backends, cohort["root"], cohort["images"], "pil_draft",
                                          {"default": cutoffs["default"], "pil_draft": cutoffs["int8"]})
    common.save_json(out / "latency_samples.json", rounds)
    for name, key in (("default", "default"), ("pil_draft", "int8")):
        difference = deploy.exact_rows(sources[key]["data"], preds[name])
        if difference is not None:
            common.save_json(out / "first_mismatch.json", {"arm": name, "difference": difference})
            raise ValueError("Online winner/default predictions changed; see first_mismatch.json")
    latency = old.timing_summary(rounds, ("default", "pil_draft"))
    quality = points.quality(result["int8"]["ap50_95"], result["default"]["ap50_95"],
                             result["int8"]["classes"], points.ANCHOR)
    change = latency["pooled"]["change_percent"]["total"]["p95"]
    receipt = {"complete": True, "experiment": winner, "quality": quality, "p95_change_percent": change,
               "passed": quality["passed"] and change <= -20., "decomposition": result,
               "timing": latency, "gpu_before": settings, "gpu_after": old.gpu_settings(),
               "engines": engines, "checkpoint_sha256": report["checkpoints"][winner]}
    receipt["independent_acceptance"] = "pending_no_independent_data" if receipt["passed"] else "not_eligible"
    common.save_json(out / "summary.json", receipt)
    if receipt["passed"] and (args.field_coco or args.field_images):
        lock, dataset = old.prepare_field(args, cats)
        common.save_json(out / "field/input_manifest.json", lock)
        engine_pair = {"default": (backends["default"], old.ENGINE_SHA),
                       "pil_draft": (backends["pil_draft"], engines["int8"]["sha256"])}
        field = deploy.evaluate_pair(args, dataset, lock, out / "field", "pil_draft", "A2",
                                     {"streams": field_policies}, None, [sorted(dataset[0])], False,
                                     engine_pair=engine_pair)
        if (old.lock_images(lock["root"], dataset[0])["list_sha256"] != lock["list_sha256"]
                or common.sha256(args.field_coco) != lock["source_sha256"]):
            raise ValueError("Field inputs changed during D validation")
        receipt["independent_acceptance"] = field["passed"] if dataset[3] else "timing_only"
        common.save_json(out / "summary.json", receipt)
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="phase", required=True)
    g = sub.add_parser("gate")
    g.add_argument("--offline", type=Path, required=True)
    g.add_argument("--online", type=Path, required=True)
    s = sub.add_parser("screen")
    s.add_argument("--gate", type=Path, required=True)
    s.add_argument("--views", type=Path, required=True, help="root with a directory per experiment")
    f = sub.add_parser("final")
    f.add_argument("--screen", type=Path, required=True)
    f.add_argument("--eval-python", type=Path, required=True)
    f.add_argument("--device", default="cuda:0")
    f.add_argument("--field-coco", type=Path)
    f.add_argument("--field-images", type=Path)
    f.add_argument("--workpieces", type=Path)
    for p in (g, s, f):
        p.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = {"gate": gate, "screen": screen, "final": final}[args.phase](args)
    print("KDG161_D", args.phase, {k: result[k] for k in ("eligible", "winner", "passed") if k in result})


if __name__ == "__main__":
    main()

"""Evaluate the #158 allocation and promotion rules using bound, full-precision results."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace
import subprocess

import common
import pa18_metrics as metrics


def loss_gate(receipt):
    if receipt["policy"] != "frozen_original_twofold":
        raise ValueError("D requires losses from the original model's frozen two-fold thresholds")
    counts = receipt["counts_by_class"]
    common_lost = union = 0
    for name in ("porosity", "spatter"):
        shared, either = (counts[name][key] for key in ("both_lost", "either_lost"))
        if type(shared) is not int or type(either) is not int or not 0 <= shared <= either:
            raise ValueError(f"Invalid held-out GT counts for {name}")
        losses = []
        for key in ("B0_lost_ids", "G2_lost_ids"):
            raw_ids = counts[name][key]
            if any(len(k) != 3 or not all(type(n) is int for n in k) for k in raw_ids):
                raise ValueError(f"Invalid held-out GT identity for {name}")
            ids = set(map(tuple, raw_ids))
            if len(ids) != len(raw_ids):
                raise ValueError("Duplicate held-out GT")
            losses.append(ids)
        if (len(losses[0] & losses[1]), len(losses[0] | losses[1])) != (shared, either):
            raise ValueError("Lost GT IDs disagree with the recorded counts")
        common_lost += shared
        union += either
    passed = (all(counts[n]["both_lost"] > 0 for n in ("porosity", "spatter")) and
              common_lost >= 5 and 2 * common_lost >= union)
    if receipt["pass"] is not passed:
        raise ValueError("A's decision disagrees with its held-out counts")
    return {"pass": passed, "shared": common_lost, "union": union, "counts_by_class": counts}


def difference(rows, exp, reference):
    current, baseline = rows[exp], rows[reference]
    recalls = {}
    for name in metrics.CRITICAL:
        left, right = (r["classes"][name]["primary"] for r in (current, baseline))
        if any(r["recall"] is None or r["fp_per_image"] > 1 for r in (left, right)):
            raise ValueError(f"Missing or over-budget primary operating point for {name}")
        recalls[name] = 100 * (left["recall"] - right["recall"])
    return {"ap_pp": 100 * (current["metrics"]["ap50_95"] - baseline["metrics"]["ap50_95"]),
            "recall_pp": recalls}


def retention(delta):
    return delta["ap_pp"] >= -.1 - 1e-12 and min(delta["recall_pp"].values()) >= -1. - 1e-12


def promotion(versus_low_b0, versus_original):
    return (versus_low_b0["ap_pp"] >= .3 - 1e-12 and versus_original["ap_pp"] > 0 and
            all(min(d["recall_pp"].values()) >= -1. - 1e-12 for d in (versus_low_b0, versus_original)))


def best_rows(ids, destination, sources):
    results = metrics.run(SimpleNamespace(reference=metrics.ORIGINAL, ids=ids, stage="best",
                                          output=destination))
    rows = results["arms"]
    if any(r["status"] != "complete" for r in rows.values()):
        raise ValueError(f"Incomplete best evaluations; inspect {destination}")
    for name in set(rows) & set(sources):
        row, source = rows[name], sources[name]
        if (row["checkpoint_sha256"], row["predictions"]["file_sha256"], row["metrics_sha256"]) != (
                source["checkpoint"]["sha256"], source["predictions"]["sha256"], source["metrics"]["sha256"]):
            raise ValueError(f"{name} comparison no longer matches A's bound formal evaluation")
    return rows


def train_and_evaluate(exp):
    script = ["bash", str(common.HERE / "run.sh")]
    run = common.run_dir(exp, 42)
    subprocess.run(script + ["train", exp, "--seed", "42", "--batch-size", "6"], check=True)
    for weights in ("best", "last"):
        subprocess.run(script + ["evaluate", exp, "--seed", "42", "--weights", weights], check=True)
    step = run / "step_006000.pth"
    report = json.loads((run / "run_report.json").read_text())
    if report["optimizer_updates"] >= 6000:
        if not step.is_file() or common.sha256(step) != report["pa18_step"]["sha256"]:
            raise ValueError("Successful update 6000 lacks its bound checkpoint")
        subprocess.run(script + ["evaluate", exp, "--seed", "42", "--weights", str(step),
                                 "--output", str(run / "eval/step006000_predictions.json")], check=True)
    elif not report.get("early_stopped") or step.exists():
        raise ValueError("Unexpected state for the 6000-update checkpoint")


def run(args):
    a, a_sha = metrics.paired.load(args.attribution)
    manifest, manifest_sha = metrics.paired.load(common.SPLIT_MANIFEST)
    ann_sha = common.sha256(common.annotation_path("val"))
    if (a["annotations_sha256"] != ann_sha or a["split_fingerprint"] != manifest["fingerprint"] or
            a["split_manifest_sha256"] != manifest_sha):
        raise ValueError("A receipt and current validation cohort differ")
    parent = loss_gate(a["gate_d"])
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    decision = {"stage": args.stage, "attribution_sha256": a_sha, "annotations_sha256": ann_sha,
                "split_manifest_sha256": manifest_sha, "shared_loss_gate": parent,
                "eligible": parent["pass"], "training_seed": 42}
    exp = {"b0": metrics.LOW_B0, "g2": metrics.LOW_G2}.get(args.stage)
    if parent["pass"] and args.stage != "b0":
        rows = best_rows([metrics.B0, metrics.LOW_B0], out / "b0_best_comparison.json", a["models"])
        # The historical AP and recalls come from the formal KDG18 prediction file, never the zero-step run.
        versus_original = difference(rows, metrics.LOW_B0, metrics.ORIGINAL)
        decision["b0_minus_original"] = versus_original
        decision["b0_minus_old_b0"] = difference(rows, metrics.LOW_B0, metrics.B0)
        decision["eligible"] = retention(versus_original)
        if args.stage == "candidate" and decision["eligible"]:
            rows.update(best_rows(["PA18-G2", metrics.LOW_G2], out / "g2_best_comparison.json", a["models"]))
            versus_b0 = difference(rows, metrics.LOW_G2, metrics.LOW_B0)
            versus_original = difference(rows, metrics.LOW_G2, metrics.ORIGINAL)
            decision.update(g2_minus_low_b0=versus_b0, g2_minus_original=versus_original,
                            g2_minus_old_g2=difference(rows, metrics.LOW_G2, "PA18-G2"))
            decision["eligible"] = decision["eligible"] and promotion(versus_b0, versus_original)
    decision["experiment"] = exp
    common.save_json(out / "decision.json", decision)
    print("KDG158_DECISION", args.stage, decision["eligible"], out / "decision.json", flush=True)
    if args.train_if_eligible and decision["eligible"]:
        train_and_evaluate(exp)
    return decision


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("b0", "g2", "candidate"))
    parser.add_argument("--attribution", type=Path, required=True, help="A's summary.json")
    parser.add_argument("--output", type=Path, required=True, help="New directory for this decision")
    parser.add_argument("--train-if-eligible", action="store_true", help="Train and evaluate only if eligible")
    args = parser.parse_args()
    if args.train_if_eligible and args.stage == "candidate":
        parser.error("candidate is a deployment decision and has no training run")
    run(args)

import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import common
import kdg158_decision as d
import pa18_metrics as m


def gate(shared=(3, 2), extra=(2, 3)):
    counts = {}
    for cat, name in enumerate(("porosity", "spatter"), start=1):
        n, k = shared[cat-1], extra[cat-1]
        ids = [(102, cat, i) for i in range(n + k)]
        counts[name] = {"both_lost": n, "either_lost": n + k, "B0_lost_ids": ids,
                        "G2_lost_ids": ids[:n]}
    return {"policy": "frozen_original_twofold", "pass": all(shared) and sum(shared) >= max(5, sum(extra)),
            "counts_by_class": counts}


def arm(ap, recall=.70):
    return {"status": "complete", "metrics": {"ap50_95": ap},
            "classes": {n: {"primary": {"recall": recall, "fp_per_image": 1}} for n in m.CRITICAL}}


class Decisions(unittest.TestCase):
    def test_shared_gt_boundary_and_inconsistent_records(self):
        self.assertTrue(d.loss_gate(gate())["pass"])
        for shared, extra in [((0, 0), (0, 0)), ((4, 0), (0, 0)),
                              ((2, 2), (0, 0)), ((3, 2), (4, 2))]:
            self.assertFalse(d.loss_gate(gate(shared, extra))["pass"])
        g = gate()
        g["counts_by_class"]["spatter"]["G2_lost_ids"] = []
        with self.assertRaises(ValueError):
            d.loss_gate(g)

    def test_original_uses_unrounded_formal_ap_and_every_class(self):
        rows = {m.ORIGINAL: arm(.5097100450655424), m.LOW_B0: arm(.5087100450655424, .69),
                m.LOW_G2: arm(.5117100450655424, .69)}
        self.assertTrue(d.retention(d.difference(rows, m.LOW_B0, m.ORIGINAL)))
        self.assertTrue(d.promotion(d.difference(rows, m.LOW_G2, m.LOW_B0), d.difference(rows, m.LOW_G2, m.ORIGINAL)))
        rows[m.ORIGINAL] = arm(.5097350705780082)
        self.assertFalse(d.retention(d.difference(rows, m.LOW_B0, m.ORIGINAL)))
        rows[m.LOW_G2]["classes"]["slag"]["primary"]["recall"] = .6899
        self.assertFalse(d.promotion(d.difference(rows, m.LOW_G2, m.LOW_B0), d.difference(rows, m.LOW_G2, m.ORIGINAL)))

    def test_candidate_skips_absent_g2_when_parent_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ann, split, source = [root / name for name in ("ann", "split", "A.json")]
            ann.write_text("{}")
            split.write_text('{"fingerprint": {"val": "abc"}}')
            source.write_text(json.dumps({"gate_d": gate(), "annotations_sha256": common.sha256(ann),
                                          "split_manifest_sha256": common.sha256(split),
                                          "split_fingerprint": {"val": "abc"}, "models": {}}))
            args = SimpleNamespace(attribution=source, output=root / "D", stage="candidate", train_if_eligible=False)
            rows = {m.B0: arm(.505), m.ORIGINAL: arm(.51), m.LOW_B0: arm(.503)}
            with patch.object(common, "SPLIT_MANIFEST", split), patch.object(common, "annotation_path", return_value=ann), \
                    patch.object(d, "best_rows", return_value=rows) as read:
                self.assertFalse(d.run(args)["eligible"])
                self.assertEqual(read.call_count, 1)
                self.assertNotIn(m.LOW_G2, read.call_args.args[0])

    def test_new_config_scales_the_two_optimizer_lrs_only(self):
        import rtdetr_lib
        import torch
        model = torch.nn.ModuleDict({"backbone": torch.nn.Linear(2, 2), "head": torch.nn.Linear(2, 1)})
        for old, new in [(m.B0, m.LOW_B0), ("PA18-G2", m.LOW_G2)]:
            old_exp, exp = common.experiment(old), common.experiment(new)
            base = rtdetr_lib.make_config(old_exp, 42, batch_size=6)
            changed = rtdetr_lib.make_config(exp, 42, batch_size=6)
            self.assertEqual((changed["lr"], changed["lr_backbone"]), (7.5e-6, 7.5e-7))
            self.assertEqual((base["lr"], base["lr_backbone"]), (3e-5, 3e-6))
            optimizer = rtdetr_lib.weld_train.make_optimizer(model, changed)
            real_lr = {id(p): group["lr"] for group in optimizer.param_groups for p in group["params"]}
            self.assertEqual({real_lr[id(p)] for p in model.backbone.parameters()}, {7.5e-7})
            self.assertEqual({real_lr[id(p)] for p in model.head.parameters()}, {7.5e-6})
            for k in ["seed", "pa18", "initialization", "epochs", "lr_drop", "early_stop_patience",
                      "size", "weight_decay", "batch_size", "effective_batch_size"]:
                self.assertEqual(base[k], changed[k])
            self.assertEqual(exp["distill"], old_exp["distill"])
            self.assertEqual(exp["weights_sha256"], old_exp["weights_sha256"])
            with self.assertRaises(ValueError):
                rtdetr_lib.make_config(dict(exp, pa18_lr_scale=float("nan")), 42)

    def test_step_6000_is_bound_before_evaluation(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            step = run / "step_006000.pth"
            step.write_bytes(b"first committed EMA step")
            report = {"optimizer_updates": 6001, "pa18_step": {"sha256": common.sha256(step)}}
            (run / "run_report.json").write_text(json.dumps(report))
            with patch.object(common, "run_dir", return_value=run), patch.object(d.subprocess, "run") as cli:
                d.train_and_evaluate(m.LOW_B0)
                self.assertEqual(cli.call_count, 4)
                self.assertIn(str(step), cli.call_args.args[0])
                step.write_bytes(b"another step")
                with self.assertRaises(ValueError):
                    d.train_and_evaluate(m.LOW_B0)

    def test_zero_update_or_wrong_optimizer_is_rejected_for_formal_best(self):
        exp = common.experiment(m.LOW_B0)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ck = root / "best.pth"
            ck.write_bytes(b"trained best")
            pred = root / "eval/best_predictions.json"
            cfg = {"comparison": {"experiment": exp["id"], "weights_sha256": exp["weights_sha256"]},
                   "seed": 42, "initialization": "pa18_ema", "pa18": exp["pa18"], "lr": 7.5e-6, "lr_backbone": 7.5e-7}
            report = {"training_completed": True, "status": "success", "best_epoch": 1,
                      "optimizer_groups": [{"lr": 7.5e-6}, {"lr": 7.5e-7}]}
            common.save_json(root / "experiment_config/configs/rtdetr.json", cfg)
            common.save_json(root / "run_report.json", report)
            common.save_json(pred, {"ids": [7], "results": [], "experiment": exp["id"], "seed": 42,
                                    "weights": "EMA", "checkpoint_epoch": 1, "split_fingerprint": "f",
                                    "checkpoint_sha256": common.sha256(ck)})
            common.save_json(pred.with_name("best_metrics.json"),
                             {"predictions": str(pred), "split_fingerprint": "f", "annotations_sha256": "a",
                              "images": 1, "ap50_95": .51, "ap50": .72, "ap75": .5, "per_class": {}, "size_ap_1280": {}})
            history = root / "metrics.jsonl"
            args = (m.LOW_B0, "best", {7: {}}, {}, "a", "f")
            with patch.object(common, "run_dir", return_value=root):
                history.write_text(json.dumps({"epoch": 1, "total_updates": 0}))
                with self.assertRaisesRegex(ValueError, "successful updates"):
                    m.load_arm(*args)
                history.write_text(json.dumps({"epoch": 1, "total_updates": 300}))
                self.assertEqual(m.load_arm(*args)[1]["metrics"]["ap50_95"], .51)
                report["optimizer_groups"][1]["lr"] = 3e-6
                common.save_json(root / "run_report.json", report)
                with self.assertRaisesRegex(ValueError, "optimizer groups"):
                    m.load_arm(*args)

    def test_old_twelve_arm_screen_reproduces_published_result(self):
        archive = common.REPO / "results/rtdetr_vs_yolo26_pa18_2026-11-25/native/best.json"
        record = json.loads(archive.read_text(encoding="utf-8"))
        expected = record["selection"]
        self.assertEqual(set(record["arms"]), set(m.IDS))
        self.assertEqual(m.compare(record["arms"], "best"), expected)


if __name__ == "__main__":
    unittest.main()

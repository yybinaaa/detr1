"""CPU regression for accumulated updates, skipped AMP steps and PA18 recovery."""
import copy
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

try:
    import torch
except ImportError:
    torch = None

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "benchmarks/weld_only"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
if torch is not None:
    import training_updates as training


class CPUScaler:
    """Emulate GradScaler's documented overflow response on the CPU fixture."""
    def __init__(self):
        self.scale = 128

    def get_scale(self):
        return self.scale

    def step(self, optimizer):
        self.overflow = any(not torch.isfinite(p.grad).all() for g in optimizer.param_groups
                            for p in g["params"] if p.grad is not None)
        if not self.overflow:
            optimizer.step()

    def update(self):
        if self.overflow:
            self.scale /= 2


@unittest.skipIf(torch is None, "requires CPU torch")
class SuccessfulUpdateTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.out = Path(temp.name)
        self.cfg = {"comparison": {"experiment": "PA18-B0"}, "seed": 42, "pa18": {"method": "baseline"},
                    "annotations_sha256": {"instances_val.json": "val"}, "effective_batch_size": 6,
                    "batch_size": 3, "ema_decay": 0.99, "ema_warmups": 100}
        self.model = torch.nn.Linear(1, 1, bias=False)
        with torch.no_grad():
            self.model.weight.fill_(1)
        self.ema = copy.deepcopy(self.model)
        self.opt = torch.optim.SGD(self.model.parameters(), lr=0.01)
        self.scaler = CPUScaler()

    def test_accumulation_overflow_and_snapshot_after_ema_update(self):
        updates = 0
        seen = []
        for microbatch in range(1, 7):
            x = torch.tensor([[float("inf") if microbatch == 3 else 1.]])
            (self.model(x).sum() / 2).backward()
            if microbatch % 2 == 0:
                old_ema = self.ema.weight.detach().clone()
                updates = training.amp_step_with_ema(self.opt, self.scaler, self.model, self.ema, updates, self.cfg)
                self.opt.zero_grad(set_to_none=True)
                if microbatch == 4:
                    self.assertTrue(torch.equal(self.ema.weight, old_ema))
                    self.assertEqual(self.scaler.get_scale(), 64)
                if updates == 2:
                    receipt = training.record_step(self.out, self.ema, self.cfg, 0, microbatch, updates, 2., torch.save)
            seen.append(updates)
        self.assertEqual(seen, [0, 1, 1, 1, 1, 2])
        saved = torch.load(self.out / receipt["filename"], map_location="cpu", weights_only=False)
        self.assertEqual(saved["optimizer_updates"], 2)
        self.assertEqual(saved["microbatch_in_epoch"], 6)
        self.assertTrue(torch.equal(saved["ema"]["weight"], self.ema.weight))
        self.assertNotEqual(saved["ema"]["weight"].item(), self.model.weight.item())

    def test_resumed_epoch_reuses_only_identical_milestone(self):
        args = self.out, self.ema, self.cfg, 3, 4, 2
        receipt = training.record_step(*args, 32., torch.save)
        self.assertEqual(receipt, training.record_step(*args, 54., lambda *a: self.fail("rewrote equal-budget EMA")))
        different_run = dict(self.cfg, seed=43)
        with self.assertRaisesRegex(ValueError, "different run"):
            training.record_step(self.out, self.ema, different_run, 3, 4, 2, 54., torch.save)
        with torch.no_grad():
            self.ema.weight.add_(1.)
        with self.assertRaisesRegex(ValueError, "differs"):
            training.record_step(*args, 54., torch.save)

    def test_resume_across_milestone_preserves_and_verifies_artifact(self):
        receipt = training.record_step(self.out, self.ema, self.cfg, 0, 5, 2, 1., torch.save)
        dest = self.out / "moved"
        dest.mkdir()
        after = {"updates": 3, "optimizer": {}, "pa18_step": receipt}
        before = {"updates": 1, "optimizer": {}, "pa18_step": None}
        source_checkpoint = self.out / "checkpoint.pth"
        with patch.object(training, "PA18_STEP", 2):
            self.assertIsNone(training.restore_step(before, source_checkpoint, dest))
            self.assertEqual(training.restore_step(after, source_checkpoint, dest), receipt)
            self.assertEqual(training.file_sha(dest / receipt["filename"]), receipt["sha256"])
            with self.assertRaisesRegex(ValueError, "predates"):
                training.restore_step(dict(before, pa18_step=receipt), source_checkpoint, dest)
            with self.assertRaisesRegex(ValueError, "lacks"):
                training.restore_step(dict(after, pa18_step=None), source_checkpoint, dest)
            (self.out / receipt["filename"]).write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "changed"):
                training.restore_step(after, source_checkpoint, dest)

    def test_hybrid_smoke_isolates_auxiliary_gradient_on_shared_decoder(self):
        model = torch.nn.Module()
        model.decoder = torch.nn.Module()
        model.decoder.dec_score_head = torch.nn.Linear(1, 1)
        model.pa18_aux = torch.nn.Module()
        model.pa18_aux.last_loss_keys = ("loss_vfl_hybrid_l0",)
        teacher = torch.nn.Linear(1, 1).requires_grad_(False).eval()
        out = model.decoder.dec_score_head(torch.ones(1, 1)).sum()
        losses = {"loss_vfl_hybrid_l0": out * 2, "loss_kd_cls": out, "loss_kd_box": out,
                  "loss_vfl_dn_0": out, "loss_vfl": out}
        aux = training.hybrid_aux_gradient(model, losses)
        self.assertIsNone(model.decoder.dec_score_head.weight.grad)
        sum(losses.values()).backward()
        report = training.smoke_gradients(model, teacher, losses, "hybrid", aux)
        self.assertTrue(report["passed"])
        self.assertEqual(report["gradients"]["pa18_aux"]["tensors_with_grad"], 0)
        self.assertGreater(report["gradients"]["shared_class_head_from_aux_only"]["l2_norm"], 0)
        self.assertEqual(report["loss_keys"]["pa18_aux"], ["loss_vfl_hybrid_l0"])
        self.assertFalse(training.smoke_gradients(model, teacher.train(), losses, "hybrid", aux)["passed"])

    def test_rebuilding_teacher_after_resume_keeps_the_next_rng_draw(self):
        import common
        import distill

        def distiller():
            result = distill.Distiller(common.experiment("PA18-B0")["distill"], isolate_teacher_init=True)
            result.detector = False
            def attach(student, device):
                if result.student is None:
                    torch.rand(17, device=device)
                    result.student = student
            result.attach = attach
            return result

        model = lambda images, targets: {"sample": torch.rand(4)}
        images = torch.ones(1)
        original = distiller()
        with patch.object(torch.random, "fork_rng", wraps=torch.random.fork_rng) as fork:
            original.forward(model, images, [])
            recovery_rng = torch.get_rng_state()
            expected = original.forward(model, images, [])["sample"]
            fork.assert_called_once()
            torch.set_rng_state(recovery_rng)
            actual = distiller().forward(model, images, [])["sample"]
            self.assertTrue(torch.equal(expected, actual))
            self.assertEqual(fork.call_count, 2)


if __name__ == "__main__":
    unittest.main()

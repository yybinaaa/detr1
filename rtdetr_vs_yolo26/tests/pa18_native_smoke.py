"""Exercise every PA18 arm with a real three-layer RT-DETR decoder, DN, criterion and KDG18 losses.

Run with the training Python: python rtdetr_vs_yolo26/tests/pa18_native_smoke.py
Synthetic features and frozen synthetic teacher weights keep the check independent of the server dataset.
On machines with newer torchvision, --model-only-imports skips the unused upstream dataset registry.
"""
import argparse
import copy
import sys
import types
from pathlib import Path
from unittest.mock import patch

import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "rtdetr_pytorch"))
sys.path.insert(0, str(ROOT / "rtdetr_vs_yolo26"))
import common
import distill
import pa18


def model_only_imports():
    # Native numerical modules and the actual registry still load from this checkout.  Skip
    # executing package __init__ files which import torchvision 0.15 datapoints and datasets.
    for key in ("src", "src.zoo", "src.zoo.rtdetr", "src.misc", "src.core"):
        mod = types.ModuleType(key)
        mod.__path__ = [str(ROOT / "rtdetr_pytorch" / key.replace(".", "/"))]
        sys.modules[key] = mod
    from src.core.yaml_utils import register
    sys.modules["src.core"].register = register


class TinyBackbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.project = nn.Conv2d(3, 32, 1)

    def forward(self, x):
        x = self.project(x)
        return [nn.functional.avg_pool2d(x, s) for s in (8, 16, 32)]


def detector():
    from src.zoo.rtdetr.rtdetr import RTDETR
    from src.zoo.rtdetr.rtdetr_decoder import RTDETRTransformer
    decoder = RTDETRTransformer(num_classes=6, hidden_dim=32, num_queries=300,
                                feat_channels=[32] * 3, num_decoder_layers=3, num_levels=3,
                                nhead=4, dim_feedforward=64, eval_spatial_size=[224, 224], num_denoising=100)
    # The untrained native heads predict zero box offsets. Give teacher/student distinct refinements
    # to exercise the box KD term just as the classification KD term is exercised.
    for head in [decoder.enc_bbox_head, *decoder.dec_bbox_head]:
        nn.init.normal_(head.layers[-1].weight, std=0.025)
    return RTDETR(TinyBackbone(), nn.Identity(), decoder)


def run():
    from src.zoo.rtdetr.matcher import HungarianMatcher
    from src.zoo.rtdetr.rtdetr_criterion import SetCriterion
    torch.set_num_threads(2)
    torch.manual_seed(19)
    base = detector()
    teacher = detector().eval().requires_grad_(False)
    images = torch.rand(2, 3, 224, 224)
    targets = [{"boxes": torch.tensor([[.52, .48, .14, .14], [.2, .3, .3, .3]]),
                "labels": torch.tensor([1, 4])},
               {"boxes": torch.empty(0, 4), "labels": torch.empty(0, dtype=torch.long)}]
    matcher = HungarianMatcher({"cost_class": 2, "cost_bbox": 5, "cost_giou": 2}, use_focal_loss=True)
    criterion = SetCriterion(matcher, {"loss_vfl": 1, "loss_bbox": 5, "loss_giou": 2},
                             ["vfl", "boxes"], num_classes=6)

    def base_forward(name, model, images, targets, args, training):
        return model(images, targets=targets), None

    def base_loss(name, criterion, outputs, targets, extra):
        return criterion(outputs, targets)

    primary0 = rng0 = reference_losses = None
    for suffix in ("B0", "M1", "M2", "M3", "G2", "G3", "H1", "H2", "H3", "C1", "C2", "C3",
                   "B0-LR025", "G2-LR025"):
        exp = common.experiment("PA18-" + suffix)
        spec = exp["pa18"]
        method = spec["method"]
        student = pa18.attach(copy.deepcopy(base).train(), spec)
        kd = distill.Distiller(common.experiment("KDG18")["distill"])
        forward, loss = pa18.wrap_training(spec, kd.wrap_forward(base_forward), kd.wrap_loss(base_loss))
        torch.manual_seed(42)
        with patch.object(distill, "build_teacher", return_value=(copy.deepcopy(teacher), {"fixture": "synthetic"})):
            out, extra = forward("rtdetr", student, images, targets, None, True)
        assert out["kd"]["s_logits"].shape[:3] == (3, 2, 600)
        assert out["dn_meta"]["dn_num_split"] == [200, 300]
        primary = out["pred_logits"].detach()
        if primary0 is None:
            primary0, rng0 = primary.clone(), torch.random.get_rng_state()
        assert torch.equal(primary, primary0) and torch.equal(torch.random.get_rng_state(), rng0)
        terms = loss("rtdetr", criterion, out, targets, extra)
        assert terms["loss_kd_cls"] > 0 and terms["loss_kd_box"] > 0
        if reference_losses is None:
            reference_losses = {k: v.detach().clone() for k, v in terms.items()}
        for k, v in reference_losses.items():
            expected = v / spec["groups"] if method == "group" and "_dn_" not in k and "_kd_" not in k else v
            torch.testing.assert_close(terms[k], expected, rtol=0, atol=0)
        if method == "co" and spec["custom_queries"]:
            assert any("custom" in k for k in terms), terms.keys()
        if method == "hybrid":
            aux_loss = sum(terms[k] for k in student.pa18_aux.last_loss_keys)
            shared_grad, = torch.autograd.grad(aux_loss, (student.decoder.dec_score_head[-1].weight,),
                                               retain_graph=True)
            assert shared_grad.isfinite().all() and shared_grad.norm() > 0
        total = sum(terms.values())
        assert torch.isfinite(total)
        total.backward()
        assert student.decoder.dec_score_head[-1].weight.grad.norm() > 0
        if method in ("ms", "group", "co"):
            grads = [p.grad for p in student.pa18_aux.parameters() if p.grad is not None]
            assert all(g.isfinite().all() for g in grads) and sum(g.abs().sum() for g in grads) > 0
        assert not any(p.grad is not None for p in kd.teacher.parameters())
        student.eval()
        stripped = copy.deepcopy(base).eval()
        common.load_run_ema(stripped, {"ema": student.state_dict(), "experiment": exp["id"],
                                       "seed": 42, "pa18": spec}, exp)
        with torch.no_grad():
            stripped_out = stripped(images)
            normal = student(images)
            for k in ("pred_logits", "pred_boxes"):
                assert torch.equal(normal[k], stripped_out[k])
        print("NATIVE_OK", suffix, len(terms), flush=True)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-only-imports", action="store_true",
                        help="skip unrelated dataset package registration on modern torchvision")
    if parser.parse_args().model_only_imports:
        model_only_imports()
    run()

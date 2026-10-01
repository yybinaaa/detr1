"""Build each official DETR-family model and adapt it to the six weld classes.

Every model is built from the source code of one model version
(``models/<model>/<version>/code``), so an optimized version only needs its
own code folder and config; this file stays shared.
"""

import argparse
import ast
import hashlib
import sys
from typing import Optional

import numpy as np
import torch

from project_paths import (
    BASE_VERSION,
    DATA_ROOT,
    OPS_ROOT,
    WEIGHTS_ROOT,
    code_dir,
    version_dir,
)
from weld_data import dataset_classes

# Name of the build function in each upstream ``models`` package.
BUILD_FUNCTIONS = {
    "detr": "build_model",
    "deformable_detr": "build_model",
    "dab_detr": "build_DABDETR",
    "dn_detr": "build_DABDETR",
    "dino": "build_dino",
}


def as_float(obj):
    """Recursively cast floating tensors to fp32 (losses/postprocess run outside autocast)."""
    if torch.is_tensor(obj):
        return obj.float() if obj.is_floating_point() else obj
    if isinstance(obj, dict):
        return {k: as_float(v) for k, v in obj.items()}
    if isinstance(obj, tuple):
        return tuple(as_float(v) for v in obj)
    if isinstance(obj, list):
        return [as_float(v) for v in obj]
    return obj


def rtdetr_native_config(version=BASE_VERSION):
    return version_dir("rtdetr", version) / "rtdetr_native.yml"


def repository_args(name, repo, num_classes):
    """Default arguments of an upstream repository, overridden for this experiment."""
    if name == "dino":
        from util.slconfig import SLConfig

        cfg = SLConfig.fromfile(str(repo / "config/DINO/DINO_4scale.py"))
        args = argparse.Namespace(**dict(cfg._cfg_dict))
    else:
        # Run only get_args_parser() from the upstream main.py, without executing main.py.
        tree = ast.parse((repo / "main.py").read_text())
        fun = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "get_args_parser")
        namespace = {"argparse": argparse, "np": np, "Optional": Optional}
        code = compile(ast.Module(body=[fun], type_ignores=[]), str(repo / "main.py"), "exec")
        exec(code, namespace)
        flags = []
        if name in ["dab_detr", "dn_detr"]:
            modelname = "dab_detr" if name == "dab_detr" else "dn_dab_detr"
            flags = ["--modelname", modelname, "--coco_path", str(DATA_ROOT)]
            if name == "dn_detr":
                flags += ["--use_dn"]
        args = namespace["get_args_parser"]().parse_args(flags)

    overrides = dict(
        num_classes=num_classes,
        dn_labelbook_size=num_classes,
        device="cuda",
        dataset_file="coco",
        lr=1e-4,
        lr_backbone=1e-5,
        distributed=False,
        rank=0,
        world_size=1,
        gpu=0,
        coco_path=str(DATA_ROOT),
        amp=True,
        backbone_dir=str(WEIGHTS_ROOT / "shared_backbone"),
    )
    for key, value in overrides.items():
        setattr(args, key, value)
    return args


def build_rtdetr(num_classes, version):
    sys.path.insert(0, str(code_dir("rtdetr", version)))
    from src.core import YAMLConfig

    config_path = rtdetr_native_config(version)
    cfg = YAMLConfig(str(config_path))
    assert cfg.yaml_cfg["num_classes"] == num_classes
    assert not cfg.yaml_cfg.get("remap_mscoco_category", False)
    model, criterion, post = cfg.model, cfg.criterion, cfg.postprocessor
    assert criterion.num_classes == num_classes and post.num_classes == num_classes
    assert model.decoder.num_classes == num_classes
    args = argparse.Namespace(num_classes=num_classes, native_config=str(config_path))
    return model, criterion, {"bbox": post}, args


def build(name, version=BASE_VERSION):
    """Return (model, criterion, postprocessors, args) for one model version."""
    num_classes = len(dataset_classes())
    if name == "rtdetr":
        return build_rtdetr(num_classes, version)

    repo = code_dir(name, version)
    ops = "dino" if name == "dino" else "deformable_detr"  # compiled MSDeformAttn operator
    sys.path.insert(0, str(OPS_ROOT / ops))
    sys.path.insert(0, str(repo))
    args = repository_args(name, repo, num_classes)

    import models

    model, criterion, postprocessors = getattr(models, BUILD_FUNCTIONS[name])(args)
    assert criterion.num_classes == num_classes
    if hasattr(model, "num_classes"):
        assert model.num_classes == num_classes
    if name == "dino":
        assert args.dn_labelbook_size == num_classes
        assert model.label_enc.num_embeddings == num_classes + 1
    if name == "dn_detr":
        assert model.label_enc.num_embeddings == num_classes + 1
    return model, criterion, postprocessors, args


def forward(name, model, images, targets, args, training):
    """Model forward; returns (outputs, extra) where extra is DN-DETR's mask dict."""
    if name == "dn_detr":
        if training:
            dn = (
                targets,
                args.scalar,
                args.label_noise_scale,
                args.box_noise_scale,
                args.num_patterns,
            )
        else:
            dn = args.num_patterns
        outputs, extra = model(images, dn_args=dn)
        return outputs, extra
    if name in ["dino", "rtdetr"]:
        return model(images, targets if training else None), None
    return model(images), None


def loss_for(name, criterion, outputs, targets, extra):
    with torch.cuda.amp.autocast(enabled=False):
        outputs = as_float(outputs)
        extra = as_float(extra)
        if name == "dn_detr":
            return criterion(outputs, targets, extra)
        return criterion(outputs, targets)


def training_loss(name, criterion, losses):
    # RT-DETR criterion returns already weighted primary, auxiliary, and DN losses.
    if name == "rtdetr":
        return sum(losses.values())
    weights = criterion.weight_dict
    return sum(losses[k] * weights[k] for k in losses if k in weights)


def class_parameter(name, key):
    """Whether a parameter depends on the number of classes (may be re-initialized)."""
    if name == "rtdetr":
        tokens = ["score_head", "denoising_class_embed"]
    else:
        tokens = ["class_embed", "label_enc", "labelbook"]
    return any(token in key for token in tokens)


def coco_weights_path(name):
    if name == "rtdetr":
        return WEIGHTS_ROOT / "rtdetr_r50vd_coco.pth"
    return WEIGHTS_ROOT / name / "coco_r50.pth"


def load_coco_weights(name, model):
    """Load the full COCO detector; only class-dependent tensors are re-initialized."""
    path = coco_weights_path(name)
    ck = torch.load(path, map_location="cpu")
    if name == "rtdetr" and "ema" in ck and isinstance(ck["ema"], dict) and "module" in ck["ema"]:
        state = ck["ema"]["module"]
    else:
        state = ck.get("model", ck)
    state = {k.removeprefix("module."): v for k, v in state.items()}

    current = model.state_dict()
    unexpected_source = [k for k in state if k not in current]
    assert not unexpected_source, unexpected_source
    matched = {k: v for k, v in state.items() if k in current and current[k].shape == v.shape}
    mismatched = [k for k in state if k in current and current[k].shape != state[k].shape]
    assert matched and all(class_parameter(name, k) for k in mismatched), mismatched

    missing, unexpected = model.load_state_dict(matched, strict=False)
    assert not unexpected and all(class_parameter(name, k) for k in missing), (missing, unexpected)

    report = {
        "type": "COCO full detector",
        "path": str(path),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "matched_keys": len(matched),
        "reinitialized_keys": list(missing),
    }
    if name == "dn_detr" and "label_enc.weight" in missing:
        # Keep the class-independent last row (matching query content embedding).
        with torch.no_grad():
            model.label_enc.weight[-1].copy_(state["label_enc.weight"][-1])
        report["preserved_matching_query_embedding"] = {
            "source_row": state["label_enc.weight"].shape[0] - 1,
            "target_row": model.label_enc.weight.shape[0] - 1,
        }
    return report

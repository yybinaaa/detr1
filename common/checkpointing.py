"""Checkpoint saving, RNG state capture and CPU-side resume checks."""

import hashlib
import os
import random
from pathlib import Path

import numpy as np
import torch

from project_paths import DATA_ROOT, SERVER_ROOT

# Files whose presence means an output directory already holds a training run.
TRAINING_STATE_FILES = ["metrics.jsonl", "checkpoint.pth", "training_pending.pth", "best.pth"]


def atomic_save(obj, path):
    temp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, temp)
    os.replace(temp, path)


def rng_state():
    return {
        "rng_python": random.getstate(),
        "rng_numpy": np.random.get_state(),
        "rng_torch": torch.get_rng_state(),
        "rng_cuda": torch.cuda.get_rng_state_all(),
    }


def restore_rng_state(ck):
    random.setstate(ck["rng_python"])
    np.random.set_state(ck["rng_numpy"])
    torch.set_rng_state(ck["rng_torch"])
    torch.cuda.set_rng_state_all(ck["rng_cuda"])


def make_checkpoint(epoch, model, ema, optimizer, scheduler, scaler, updates, best, cfg):
    return {
        "model": model.state_dict(),
        "ema": ema.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "scaler": scaler.state_dict(),
        "epoch": epoch,
        "updates": updates,
        "best_ap": best,
        "config": cfg,
        **rng_state(),
    }


def annotations_sha256():
    """Fingerprint of the dataset annotations, stored in every checkpoint config."""
    return {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in (DATA_ROOT / "annotations").glob("instances_*.json")
    }


def preflight_output(out, resume, model_name, classes):
    """Validate recovery on CPU before touching output metadata or CUDA state."""
    out = Path(out)
    if not resume:
        found = [name for name in TRAINING_STATE_FILES if (out / name).exists()]
        if found:
            raise RuntimeError(
                "Output already contains training state ("
                + ", ".join(found)
                + "); use --resume or a new --output."
            )
        return None

    resume_path = SERVER_ROOT / Path(resume)
    checkpoint = torch.load(resume_path, map_location="cpu")
    checkpoint_cfg = checkpoint.get("config", {})
    if checkpoint_cfg.get("model") != model_name:
        raise ValueError("Checkpoint model mismatch")
    if checkpoint_cfg.get("classes") != classes:
        raise ValueError("Checkpoint classes mismatch")
    if checkpoint_cfg.get("dataset_root") != str(DATA_ROOT):
        raise ValueError("Checkpoint dataset root mismatch")
    if checkpoint_cfg.get("annotations_sha256") != annotations_sha256():
        raise ValueError("Checkpoint dataset fingerprint mismatch")
    return checkpoint

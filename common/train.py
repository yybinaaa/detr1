#!/usr/bin/env python
"""Six-class weld-only COCO fine-tuning for the six DETR-family models.

Usage (normally through scripts/train.sh, which activates the server environment):

    python common/train.py --model detr                       # models/detr/v1_base
    python common/train.py --model detr --version v2_xxx      # models/detr/v2_xxx
    python common/train.py --model detr --resume outputs/weld_only/detr_r50_1280_120ep/checkpoint.pth

Each epoch: train with AMP and gradient accumulation, keep an EMA copy, save
``training_pending.pth``, then evaluate the EMA model with the shared COCO
evaluator and update ``checkpoint.pth`` / ``best.pth`` / ``metrics.jsonl``.
"""

import argparse
import copy
import datetime
import fcntl
import hashlib
import json
import math
import os
import random
import re
import shutil
import signal
import subprocess
import sys
import time
import traceback

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from checkpointing import (
    annotations_sha256,
    atomic_save,
    make_checkpoint,
    preflight_output,
    restore_rng_state,
)
from early_stopping import metric_early_stopping_state
from model_factory import build, forward, load_coco_weights, loss_for, rtdetr_native_config, training_loss
from project_paths import (
    BASE_VERSION,
    COMMON_DIR,
    DATA_ROOT,
    DETR_MODELS,
    SERVER_ROOT,
    code_dir,
    default_output,
    version_dir,
)
from validation import evaluate, finalize_epoch
from weld_data import WeldDataset, annotation_file, collate, dataset_classes, seed_worker

EXPERIMENT = "weld_only_six_classes"
EARLY_STOPPING_METRIC = "validation_COCO_mAP50_95"


def utc_now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True, choices=DETR_MODELS)
    p.add_argument("--version", default=BASE_VERSION, help="model version folder (default: v1_base)")
    p.add_argument("--epochs", type=int)
    p.add_argument("--early-stop-patience", type=int, help="0 disables early stopping")
    p.add_argument("--batch-size", type=int, help="physical batch size")
    p.add_argument("--output", help="output dir, relative to the server root")
    p.add_argument("--resume", help="checkpoint.pth or training_pending.pth to resume from")
    p.add_argument("--init", choices=["coco"])
    p.add_argument("--max-train-batches", type=int, default=0, help="smoke test: limit training batches")
    p.add_argument("--max-val-images", type=int, default=0, help="smoke test: limit validation images")
    p.add_argument("--eval-only", action="store_true")
    return p.parse_args()


# --------------------------------------------------------------------------- config


def load_config(cli):
    """Version config.json plus command-line overrides; returns (cfg, gradient accumulation)."""
    cfg = json.loads((version_dir(cli.model, cli.version) / "config.json").read_text())
    if cli.epochs is not None:
        cfg["epochs"] = cli.epochs
    cfg.setdefault("early_stop_patience", 20)
    if cli.early_stop_patience is not None:
        cfg["early_stop_patience"] = cli.early_stop_patience
    if cfg["early_stop_patience"] < 0:
        raise ValueError("Early stopping patience must be nonnegative")
    cli.early_stop_patience = int(cfg["early_stop_patience"])
    cfg["early_stopping_metric"] = EARLY_STOPPING_METRIC
    if cli.batch_size is not None:
        cfg["batch_size"] = cli.batch_size
    if cli.init is not None:
        cfg["initialization"] = cli.init
    assert cfg["effective_batch_size"] % cfg["batch_size"] == 0
    accum = cfg["effective_batch_size"] // cfg["batch_size"]
    return cfg, accum


def source_metadata(model, version):
    """Record which model code produced a run (stored in config.json and checkpoints)."""
    repo = code_dir(model, version)
    meta = {"model_version": version, "repository_source": str(repo)}
    if model != "rtdetr":
        meta["repository_commit"] = subprocess.check_output(
            ["git", "-C", str(repo), "rev-parse", "HEAD"], text=True
        ).strip()
        diff = subprocess.check_output(["git", "-C", str(repo), "diff", "--binary", "--", "."])
        meta["repository_patch_sha256"] = sha256_bytes(diff)
    else:
        meta["native_config_sha256"] = sha256_bytes(rtdetr_native_config(version).read_bytes())
        meta["model_source_sha256"] = {
            str(p.relative_to(repo)): sha256_bytes(p.read_bytes())
            for p in (repo / "src/zoo/rtdetr").glob("*.py")
        }
    return meta


def dataset_image_counts():
    return {
        split: len(json.loads(annotation_file(split).read_text())["images"]) for split in ["train", "val"]
    }


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = True


# --------------------------------------------------------------------------- model setup


def build_optimizer(model, cfg):
    """AdamW: backbone lr_backbone, others lr; no weight decay on matched bias/norm weights."""
    groups = {}
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        lr = cfg["lr_backbone"] if "backbone" in name else cfg["lr"]
        decay = cfg["weight_decay"]
        if any(re.search(pattern, name) for pattern in cfg["zero_decay_patterns"]):
            decay = 0.0
        groups.setdefault((lr, decay), []).append(param)
    param_groups = [
        {"params": params, "lr": lr, "weight_decay": decay} for (lr, decay), params in groups.items()
    ]
    return torch.optim.AdamW(
        param_groups,
        lr=cfg["lr"],
        betas=tuple(cfg["betas"]),
        weight_decay=cfg["weight_decay"],
    )


def describe_optimizer(optimizer):
    return [
        {
            "lr": g["lr"],
            "weight_decay": g["weight_decay"],
            "parameters": sum(p.numel() for p in g["params"]),
        }
        for g in optimizer.param_groups
    ]


def make_ema(model):
    ema = copy.deepcopy(model).eval()
    for param in ema.parameters():
        param.requires_grad_(False)
    return ema


def update_ema(ema, model, updates, cfg):
    decay = cfg["ema_decay"] * (1 - math.exp(-updates / cfg["ema_warmups"]))
    with torch.no_grad():
        state = model.state_dict()
        for key, value in ema.state_dict().items():
            if value.is_floating_point():
                value.mul_(decay).add_(state[key].detach(), alpha=1 - decay)
            else:
                value.copy_(state[key])


def resume_training_state(cli, ck, out, model, ema, optimizer, scheduler, scaler, report):
    """Load a checkpoint and rebuild the early-stopping state; returns the run state dict."""
    resume_path = SERVER_ROOT / cli.resume
    report["resumed_from"] = str(resume_path)
    report["pretrained"] = {
        "type": "resume",
        "original_initialization": ck["config"]["initialization"],
        "path": str(resume_path),
    }
    if not cli.eval_only and not (out / "best.pth").exists():
        source_best = resume_path.parent / "best.pth"
        if source_best.exists():
            shutil.copy2(source_best, out / "best.pth")
        elif ck["best_ap"] >= 0:
            raise ValueError("Resuming into a new output requires best.pth beside the checkpoint")

    model.load_state_dict(ck["model"], strict=True)
    ema.load_state_dict(ck["ema"], strict=True)
    optimizer.load_state_dict(ck["optimizer"])
    scheduler.load_state_dict(ck["scheduler"])
    scaler.load_state_dict(ck["scaler"])

    pending_epoch = ck if ck.get("evaluation_pending", False) else None
    completed_epochs = ck["epoch"] + (0 if pending_epoch is not None else 1)

    history_path = out / "metrics.jsonl"
    if not history_path.exists():
        history_path = resume_path.parent / "metrics.jsonl"
    history = []
    if history_path.exists():
        history = [json.loads(line) for line in history_path.read_text().splitlines() if line.strip()]
    latest_allowed = completed_epochs + (1 if pending_epoch is not None else 0)
    if history and history_path.parent == out and history[-1]["epoch"] > latest_allowed:
        raise ValueError("Resume checkpoint is older than existing validation history")
    history = [row for row in history if row["epoch"] <= completed_epochs]
    if completed_epochs and not history and not ck.get("early_stopping"):
        raise ValueError("Early stopping resume requires validation history or checkpoint counter")
    stopping = metric_early_stopping_state(history, cli.early_stop_patience, ck.get("early_stopping"))

    restore_rng_state(ck)
    return {
        "start_epoch": ck["epoch"] + 1,
        "updates": ck["updates"],
        "best": ck["best_ap"],
        "pending_epoch": pending_epoch,
        "completed_epochs": completed_epochs,
        "stopping": stopping,
    }


def build_loaders(cli, cfg, report):
    normalize = cli.model != "rtdetr"  # RT-DETR takes 0-1 input
    train = WeldDataset("train", cfg["size"], True, normalize=normalize)
    val = WeldDataset("val", cfg["size"], False, normalize=normalize)
    if cli.max_train_batches:
        # Smoke runs: the densest images plus a seeded random sample.
        count = min(len(train), cli.max_train_batches * cfg["batch_size"])
        dense = sorted(
            range(len(train)),
            key=lambda i: len(train.annotations.get(train.images[i]["id"], [])),
            reverse=True,
        )[: min(12, count)]
        remaining = [i for i in range(len(train)) if i not in dense]
        selected = dense + random.Random(cfg["seed"]).sample(remaining, count - len(dense))
        train = Subset(train, selected)
        report["smoke_selection"] = {"images": count, "densest_images_included": len(dense)}

    loader = DataLoader(
        train,
        batch_size=cfg["batch_size"],
        shuffle=True,
        num_workers=cfg["workers"],
        pin_memory=True,
        drop_last=True,
        persistent_workers=cfg["workers"] > 0,
        prefetch_factor=2,
        worker_init_fn=seed_worker,
        collate_fn=collate,
    )
    vloader = DataLoader(
        val,
        batch_size=cfg["val_batch_size"],
        shuffle=False,
        num_workers=cfg["val_workers"],
        pin_memory=True,
        persistent_workers=cfg["val_workers"] > 0,
        prefetch_factor=2,
        collate_fn=collate,
    )
    return loader, vloader


def start_resource_monitor(out):
    command = [
        sys.executable,
        str(COMMON_DIR / "resource_monitor.py"),
        "--pid",
        str(os.getpid()),
        "--output",
        str(out / "resources.json"),
    ]
    return subprocess.Popen(command, stdin=subprocess.DEVNULL)


def stop_resource_monitor(monitor):
    monitor.terminate()
    try:
        monitor.wait(timeout=15)
    except subprocess.TimeoutExpired:
        monitor.kill()
        monitor.wait()


# --------------------------------------------------------------------------- training


def train_one_epoch(cli, cfg, accum, epoch, model, criterion, optimizer, scaler, ema, loader, args, state):
    """One epoch with AMP + gradient accumulation; returns the epoch's training stats."""
    model.train()
    criterion.train()
    optimizer.zero_grad(set_to_none=True)
    nsteps = len(loader) - (len(loader) % accum)
    if cli.max_train_batches:
        nsteps = min(nsteps, cli.max_train_batches - (cli.max_train_batches % accum))
    assert nsteps > 0

    loss_sum = 0.0
    steps_updated = 0
    for step, (images, targets) in enumerate(loader):
        if step >= nsteps:
            break
        assert images.is_pinned() and images.shape[1:] == (3, cfg["size"], cfg["size"])
        images = images.cuda(non_blocking=True)
        targets = [{k: v.cuda(non_blocking=True) for k, v in t.items()} for t in targets]

        with torch.cuda.amp.autocast(enabled=True):
            outputs, extra = forward(cli.model, model, images, targets, args, True)
        losses = loss_for(cli.model, criterion, outputs, targets, extra)
        loss = training_loss(cli.model, criterion, losses)
        if not torch.isfinite(loss):
            raise RuntimeError("Non-finite training loss")
        loss_sum += float(loss.detach())
        scaler.scale(loss / accum).backward()

        if (step + 1) % accum == 0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["clip_max_norm"])
            old_scale = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            if scaler.get_scale() >= old_scale:  # step was not skipped by AMP
                state["updates"] += 1
                steps_updated += 1
                update_ema(ema, model, state["updates"], cfg)
            optimizer.zero_grad(set_to_none=True)

        if step % 10 == 0 or step + 1 == nsteps:
            print(
                "TRAIN", epoch + 1, step + 1, nsteps,
                "loss", float(loss.detach()),
                "peak_mib", torch.cuda.max_memory_allocated() / 2**20,
                flush=True,
            )  # fmt: skip

    return {
        "train_loss": loss_sum / nsteps,
        "train_images": nsteps * cfg["batch_size"],
        "train_batches": nsteps,
        "optimizer_updates": steps_updated,
        "total_updates": state["updates"],
    }


def run_training(
    cli,
    cfg,
    accum,
    out,
    model,
    criterion,
    post,
    args,
    optimizer,
    scheduler,
    scaler,
    ema,
    loader,
    vloader,
    state,
    report,
):
    """Epoch loop with early stopping, then strict reload of best.pth."""
    if state["pending_epoch"] is not None:
        pending = state["pending_epoch"]
        print("RESUME_PENDING_EVALUATION", pending["epoch"] + 1, flush=True)
        pending["early_stopping"] = state["stopping"]
        state["best"] = finalize_epoch(pending, cli, ema, post, vloader, args, out, state["best"])
        state["stopping"] = pending["early_stopping"]
        state["completed_epochs"] = pending["epoch"] + 1

    for epoch in range(state["start_epoch"], cfg["epochs"]):
        if state["stopping"]["should_stop"]:
            print("EARLY_STOP", json.dumps(state["stopping"]), flush=True)
            break
        stats = train_one_epoch(
            cli, cfg, accum, epoch, model, criterion, optimizer, scaler, ema, loader, args, state
        )
        scheduler.step()

        checkpoint = make_checkpoint(
            epoch, model, ema, optimizer, scheduler, scaler, state["updates"], state["best"], cfg
        )
        checkpoint.update(
            early_stopping=dict(state["stopping"]), evaluation_pending=True, training_stats=stats
        )
        atomic_save(checkpoint, out / "training_pending.pth")
        print("TRAINING_STATE_SAVED_BEFORE_EVALUATION", epoch + 1, flush=True)

        state["best"] = finalize_epoch(checkpoint, cli, ema, post, vloader, args, out, state["best"])
        state["stopping"] = checkpoint["early_stopping"]
        state["completed_epochs"] = epoch + 1

    torch.cuda.synchronize()
    assert state["updates"] > 0
    ck = torch.load(out / "best.pth", map_location="cpu")
    model.load_state_dict(ck["model"], strict=True)
    assert all(torch.isfinite(v).all() for v in ck["model"].values() if torch.is_floating_point(v))

    stopping = state["stopping"]
    completed = state["completed_epochs"]
    early_stopped = stopping["should_stop"] and completed < cfg["epochs"]
    report.update(
        last_epoch=completed,
        epochs_completed=completed,
        requested_epochs=cfg["epochs"],
        best_ap=state["best"],
        best_epoch=stopping["best_epoch"],
        checkpoint_strict_reload=True,
        optimizer_updates=state["updates"],
        training_completed=True,
        early_stopped=early_stopped,
        early_stopping=stopping,
        stop_reason="early_stopping" if early_stopped else "max_epochs",
    )


# --------------------------------------------------------------------------- main


def main():
    cli = parse_args()
    names = dataset_classes()
    cfg, accum = load_config(cli)

    out = SERVER_ROOT / cli.output if cli.output else default_output(cli.model, cli.version)
    resume_ck = preflight_output(out, cli.resume, cli.model, names)
    out.mkdir(parents=True, exist_ok=True)
    lock = (out / ".run.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)

    cfg.update(source_metadata(cli.model, cli.version))
    cfg["annotations_sha256"] = annotations_sha256()
    cfg["dataset_images"] = dataset_image_counts()
    cfg.update(
        model=cli.model,
        gradient_accumulation=accum,
        max_train_batches=cli.max_train_batches,
        max_val_images=cli.max_val_images,
        output=str(out),
        classes=names,
        num_classes=len(names),
        dataset_root=str(DATA_ROOT),
        experiment=EXPERIMENT,
        command=sys.argv,
    )
    (out / "config.json").write_text(json.dumps(cfg, indent=2))

    seed_everything(cfg["seed"])
    assert torch.cuda.is_available()
    report = {
        "status": "running",
        "model": cli.model,
        "config": cfg,
        "gpu": torch.cuda.get_device_name(0),
        "started_at": utc_now(),
    }
    (out / "run_report.json").write_text(json.dumps(report, indent=2))
    monitor = None
    start = time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    try:
        model, criterion, post, args = build(cli.model, cli.version)
        (out / "upstream_args.json").write_text(json.dumps(vars(args), indent=2, default=str))
        if cfg["initialization"] == "coco" and not cli.resume:
            report["pretrained"] = load_coco_weights(cli.model, model)
            report["coco_checkpoint_sha256"] = report["pretrained"]["sha256"]
        elif cli.resume:
            report["pretrained"] = {"type": "resume_pending_load"}
        else:
            raise ValueError("Weld-only formal experiments require --init coco")

        model = model.cuda()
        criterion = criterion.cuda()
        optimizer = build_optimizer(model, cfg)
        report["optimizer_groups"] = describe_optimizer(optimizer)
        scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, [cfg["lr_drop"]], gamma=cfg["lr_gamma"])
        scaler = torch.cuda.amp.GradScaler(enabled=True)
        ema = make_ema(model)

        state = {
            "start_epoch": 0,
            "updates": 0,
            "best": -1.0,
            "pending_epoch": None,
            "completed_epochs": 0,
            "stopping": metric_early_stopping_state([], cli.early_stop_patience),
        }
        if cli.resume:
            assert resume_ck is not None
            state = resume_training_state(
                cli, resume_ck, out, model, ema, optimizer, scheduler, scaler, report
            )

        loader, vloader = build_loaders(cli, cfg, report)
        monitor = start_resource_monitor(out)

        if cli.eval_only:
            if not cli.resume:
                raise ValueError("--eval-only requires --resume")
            metrics, nval = evaluate(cli.model, ema, post, vloader, args, out, cli.max_val_images)
            report.update(metrics=metrics, val_images=nval)
        else:
            run_training(
                cli, cfg, accum, out, model, criterion, post, args,
                optimizer, scheduler, scaler, ema, loader, vloader, state, report,
            )  # fmt: skip
        report["status"] = "success"
    except BaseException as e:
        report.update(status="failed", error=repr(e), traceback=traceback.format_exc())
        raise
    finally:
        if monitor:
            stop_resource_monitor(monitor)
        report.update(
            elapsed_seconds=time.monotonic() - start,
            peak_allocated_mib=torch.cuda.max_memory_allocated() / 2**20,
            peak_reserved_mib=torch.cuda.max_memory_reserved() / 2**20,
            finished_at=utc_now(),
        )
        if (out / "resources.json").exists():
            report["resources"] = json.loads((out / "resources.json").read_text())
        (out / "run_report.json").write_text(json.dumps(report, indent=2))
        summary = {k: v for k, v in report.items() if k not in ["resources", "traceback", "config"]}
        print("RUN_REPORT", json.dumps(summary), flush=True)


if __name__ == "__main__":

    def interrupted(signum, frame):
        raise KeyboardInterrupt(f"Signal {signum}")

    signal.signal(signal.SIGTERM, interrupted)
    main()

#!/usr/bin/env python
"""Common seven-class training adapter for five official DETR repositories."""

import argparse, ast, contextlib, copy, datetime, fcntl, importlib.util, hashlib, shutil
import json, math, os, random, re, subprocess, sys, time, traceback
from pathlib import Path
from typing import Optional

ROOT = Path(__file__).resolve().parents[1]
import numpy as np
import torch
from PIL import Image
import torchvision
from torchvision.transforms import functional as TF

torchvision.disable_beta_transforms_warning()
from torchvision.transforms import v2 as T
from torch.utils.data import Dataset, DataLoader, Subset

NAMES = ["overlap", "porosity", "slag", "spatter", "undercut", "weld", "luoshuan"]


def atomic_save(obj, path):
    temp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, temp)
    os.replace(temp, path)


def as_float(obj):
    if torch.is_tensor(obj):
        return obj.float() if obj.is_floating_point() else obj
    if isinstance(obj, dict):
        return {k: as_float(v) for k, v in obj.items()}
    if isinstance(obj, tuple):
        return tuple(as_float(v) for v in obj)
    if isinstance(obj, list):
        return [as_float(v) for v in obj]
    return obj


class WeldDataset(Dataset):
    def __init__(self, split, size, training):
        self.split = split
        self.size = size
        self.training = training
        self.root = ROOT / "data/weld/images" / split
        self.ann_file = ROOT / "data/weld/annotations" / ("instances_" + split + ".json")
        data = json.loads(self.ann_file.read_text())
        assert [c["id"] for c in data["categories"]] == list(range(7))
        self.images = data["images"]
        self.annotations = {}
        for a in data["annotations"]:
            self.annotations.setdefault(a["image_id"], []).append(a)
        self.photo = T.RandomPhotometricDistort(p=0.5)

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):
        info = self.images[index]
        w, h = info["width"], info["height"]
        with Image.open(self.root / info["file_name"]) as src:
            im = src.convert("RGB").resize((self.size, self.size), Image.Resampling.BILINEAR)
        anns = self.annotations.get(info["id"], [])
        boxes = torch.tensor([a["bbox"] for a in anns], dtype=torch.float32).reshape(-1, 4)
        if len(boxes):
            boxes[:, :2] += boxes[:, 2:] / 2
            boxes /= torch.tensor([w, h, w, h], dtype=torch.float32)
        if self.training:
            im = self.photo(im)
            if random.random() < 0.5:
                im = TF.hflip(im)
                boxes[:, 0] = 1 - boxes[:, 0]
        image = TF.normalize(TF.to_tensor(im), [0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        target = {
            "boxes": boxes,
            "labels": torch.tensor([a["category_id"] for a in anns], dtype=torch.int64),
            "image_id": torch.tensor(info["id"]),
            "orig_size": torch.tensor([h, w]),
            "size": torch.tensor([self.size, self.size]),
            "area": torch.tensor([a["area"] for a in anns], dtype=torch.float32),
            "iscrowd": torch.tensor([a.get("iscrowd", 0) for a in anns], dtype=torch.int64),
        }
        return image, target


def collate(batch):
    images, targets = zip(*batch)
    return torch.stack(images), list(targets)


def seed_worker(worker_id):
    seed = torch.initial_seed() % 2**32
    np.random.seed(seed)
    random.seed(seed)


def repository_args(name, repo):
    if name == "dino":
        from util.slconfig import SLConfig

        cfg = SLConfig.fromfile(str(repo / "config/DINO/DINO_4scale.py"))
        args = argparse.Namespace(**dict(cfg._cfg_dict))
    else:
        tree = ast.parse((repo / "main.py").read_text())
        fun = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "get_args_parser")
        ns = {"argparse": argparse, "np": np, "Optional": Optional}
        exec(compile(ast.Module(body=[fun], type_ignores=[]), str(repo / "main.py"), "exec"), ns)
        flags = []
        if name in ["dab_detr", "dn_detr"]:
            flags = [
                "--modelname",
                "dab_detr" if name == "dab_detr" else "dn_dab_detr",
                "--coco_path",
                str(ROOT / "data/weld"),
            ]
            if name == "dn_detr":
                flags += ["--use_dn"]
        args = ns["get_args_parser"]().parse_args(flags)
    for k, v in dict(
        num_classes=7,
        dn_labelbook_size=7,
        device="cuda",
        dataset_file="coco",
        lr=1e-4,
        lr_backbone=1e-5,
        distributed=False,
        rank=0,
        world_size=1,
        gpu=0,
        coco_path=str(ROOT / "data/weld"),
        amp=True,
        backbone_dir=str(ROOT / "weights/shared_backbone"),
    ).items():
        setattr(args, k, v)
    return args


def build(name):
    repo = ROOT / "repos" / name
    ops = "dino" if name == "dino" else "deformable_detr"
    sys.path.insert(0, str(ROOT / "benchmarks/ops" / ops))
    sys.path.insert(0, str(repo))
    args = repository_args(name, repo)
    import models

    fn = {
        "detr": "build_model",
        "deformable_detr": "build_model",
        "dab_detr": "build_DABDETR",
        "dn_detr": "build_DABDETR",
        "dino": "build_dino",
    }[name]
    model, criterion, postprocessors = getattr(models, fn)(args)
    return model, criterion, postprocessors, args


def forward(name, model, images, targets, args, training):
    if name == "dn_detr":
        dn = (
            (targets, args.scalar, args.label_noise_scale, args.box_noise_scale, args.num_patterns)
            if training
            else args.num_patterns
        )
        outputs, extra = model(images, dn_args=dn)
        return outputs, extra
    if name == "dino":
        return model(images, targets if training else None), None
    return model(images), None


def loss_for(name, criterion, outputs, targets, extra):
    with torch.cuda.amp.autocast(enabled=False):
        outputs = as_float(outputs)
        extra = as_float(extra)
        return criterion(outputs, targets, extra) if name == "dn_detr" else criterion(outputs, targets)


def evaluate(name, model, post, loader, args, out, max_images):
    model.eval()
    results = []
    ids = []
    with torch.inference_mode():
        for step, (images, targets) in enumerate(loader):
            if max_images and len(ids) >= max_images:
                break
            if max_images and len(ids) + len(targets) > max_images:
                keep = max_images - len(ids)
                images = images[:keep]
                targets = targets[:keep]
            images = images.cuda(non_blocking=True)
            with torch.cuda.amp.autocast(enabled=False):
                outputs, _ = forward(name, model, images, None, args, False)
            sizes = torch.stack([t["orig_size"] for t in targets]).cuda()
            detections = post["bbox"](as_float(outputs), sizes)
            for target, pred in zip(targets, detections):
                image_id = int(target["image_id"])
                ids.append(image_id)
                boxes = pred["boxes"].detach().float().cpu()
                boxes[:, 2:] -= boxes[:, :2]
                scores = pred["scores"].detach().float().cpu()
                labels = pred["labels"].detach().cpu()
                assert torch.isfinite(boxes).all() and torch.isfinite(scores).all()
                assert ((labels >= 0) & (labels < 7)).all()
                results.extend(
                    {
                        "image_id": image_id,
                        "category_id": int(label),
                        "bbox": box.tolist(),
                        "score": float(score),
                    }
                    for box, score, label in zip(boxes, scores, labels)
                )
            if step % 25 == 0:
                print("VALIDATION", len(ids), flush=True)
    assert ids and len(ids) == len(set(ids))
    prediction_path = out / "validation_predictions.json"
    prediction_path.write_text(json.dumps({"ids": ids, "results": results}))
    metric_path = out / "validation_metrics.json"
    from coco_eval_runner import run_metrics

    evaluation = run_metrics(prediction_path, metric_path, len(ids))
    metrics = evaluation["metrics"]
    return metrics, len(ids)


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--model", required=True, choices=["detr", "deformable_detr", "dab_detr", "dn_detr", "dino"]
    )
    p.add_argument("--epochs", type=int)
    p.add_argument("--batch-size", type=int)
    p.add_argument("--output")
    p.add_argument("--resume")
    p.add_argument("--init", choices=["imagenet", "coco"])
    p.add_argument("--max-train-batches", type=int, default=0)
    p.add_argument("--max-val-images", type=int, default=0)
    p.add_argument("--eval-only", action="store_true")
    cli = p.parse_args()
    cfg = json.loads((ROOT / "benchmarks/configs" / (cli.model + ".json")).read_text())
    if cli.epochs is not None:
        cfg["epochs"] = cli.epochs
    if cli.batch_size is not None:
        cfg["batch_size"] = cli.batch_size
    if cli.init is not None:
        cfg["initialization"] = cli.init
    assert cfg["effective_batch_size"] % cfg["batch_size"] == 0
    accum = cfg["effective_batch_size"] // cfg["batch_size"]
    out = ROOT / (cli.output or ("outputs/benchmarks/" + cli.model + "_r50_1280_120ep"))
    out.mkdir(parents=True, exist_ok=True)
    lock = (out / ".run.lock").open("w")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if not cli.resume and (out / "metrics.jsonl").exists():
        raise RuntimeError("Output already has training results; use a new --output or --resume.")
    repo = ROOT / "repos" / cli.model
    cfg["repository_commit"] = subprocess.check_output(
        ["git", "-C", str(repo), "rev-parse", "HEAD"], text=True
    ).strip()
    cfg["repository_patch_sha256"] = hashlib.sha256(
        subprocess.check_output(["git", "-C", str(repo), "diff", "--binary"])
    ).hexdigest()
    cfg["annotations_sha256"] = {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in (ROOT / "data/weld/annotations").glob("instances_*.json")
    }
    cfg.update(
        model=cli.model,
        gradient_accumulation=accum,
        max_train_batches=cli.max_train_batches,
        max_val_images=cli.max_val_images,
        output=str(out),
        classes=NAMES,
        command=sys.argv,
    )
    (out / "config.json").write_text(json.dumps(cfg, indent=2))
    random.seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    torch.manual_seed(cfg["seed"])
    torch.cuda.manual_seed_all(cfg["seed"])
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = True
    assert torch.cuda.is_available()
    report = {
        "status": "running",
        "model": cli.model,
        "config": cfg,
        "gpu": torch.cuda.get_device_name(0),
        "started_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    }
    (out / "run_report.json").write_text(json.dumps(report, indent=2))
    mon = None
    start = time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    try:
        model, criterion, post, args = build(cli.model)
        (out / "upstream_args.json").write_text(json.dumps(vars(args), indent=2, default=str))
        if cfg["initialization"] == "coco" and not cli.resume:
            path = ROOT / "weights" / cli.model / "coco_r50.pth"
            ck = torch.load(path, map_location="cpu")
            state = ck.get("model", ck)
            state = {k.removeprefix("module."): v for k, v in state.items()}
            report["coco_checkpoint_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
            current = model.state_dict()
            unexpected_source = [k for k in state if k not in current]
            assert not unexpected_source, unexpected_source
            matched = {k: v for k, v in state.items() if k in current and current[k].shape == v.shape}
            mismatched = [k for k in state if k in current and current[k].shape != state[k].shape]
            assert matched and all(
                any(t in k for t in ["class_embed", "label_enc", "labelbook"]) for k in mismatched
            ), mismatched
            missing, unexpected = model.load_state_dict(matched, strict=False)
            assert all(
                any(t in k for t in ["class_embed", "label_enc", "labelbook"]) for k in missing
            ), missing
            report["pretrained"] = {
                "path": str(path),
                "matched_keys": len(matched),
                "reinitialized_keys": missing,
            }
            # DN-DETR uses the final label-embedding row as class-independent matching-query content.
            if cli.model == "dn_detr" and "label_enc.weight" in missing:
                with torch.no_grad():
                    model.label_enc.weight[-1].copy_(state["label_enc.weight"][-1])
                report["pretrained"]["preserved_matching_query_embedding"] = {
                    "source_row": state["label_enc.weight"].shape[0] - 1,
                    "target_row": model.label_enc.weight.shape[0] - 1,
                }
        else:
            report["pretrained"] = {
                "type": "ImageNet ResNet-50 V1",
                "path": str(ROOT / "weights/shared_backbone/resnet50-0676ba61.pth"),
            }
        model = model.cuda()
        criterion = criterion.cuda()
        groups = {}
        for name, param in model.named_parameters():
            if not param.requires_grad:
                continue
            lr = cfg["lr_backbone"] if "backbone" in name else cfg["lr"]
            decay = cfg["weight_decay"]
            if any(re.search(pattern, name) for pattern in cfg["zero_decay_patterns"]):
                decay = 0.0
            groups.setdefault((lr, decay), []).append(param)
        optimizer = torch.optim.AdamW(
            [{"params": params, "lr": lr, "weight_decay": decay} for (lr, decay), params in groups.items()],
            lr=cfg["lr"],
            betas=tuple(cfg["betas"]),
            weight_decay=cfg["weight_decay"],
        )
        report["optimizer_groups"] = [
            {
                "lr": g["lr"],
                "weight_decay": g["weight_decay"],
                "parameters": sum(p.numel() for p in g["params"]),
            }
            for g in optimizer.param_groups
        ]
        scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, [cfg["lr_drop"]], gamma=cfg["lr_gamma"])
        scaler = torch.cuda.amp.GradScaler(enabled=True)
        ema = copy.deepcopy(model).eval()
        for param in ema.parameters():
            param.requires_grad_(False)
        updates = 0
        best = -1.0
        start_epoch = 0
        if cli.resume:
            resume_path = ROOT / cli.resume
            ck = torch.load(resume_path, map_location="cpu")
            assert ck["config"]["model"] == cli.model, "Checkpoint model mismatch"
            assert ck["config"]["classes"] == NAMES, "Checkpoint classes mismatch"
            report["resumed_from"] = str(resume_path)
            report["pretrained"] = {
                "type": "resume",
                "original_initialization": ck["config"]["initialization"],
                "path": str(resume_path),
            }
            if not cli.eval_only and not (out / "best.pth").exists():
                source_best = resume_path.parent / "best.pth"
                if not source_best.exists():
                    raise ValueError("Resuming into a new output requires best.pth beside the checkpoint")
                shutil.copy2(source_best, out / "best.pth")
            model.load_state_dict(ck["model"], strict=True)
            ema.load_state_dict(ck["ema"], strict=True)
            optimizer.load_state_dict(ck["optimizer"])
            scheduler.load_state_dict(ck["scheduler"])
            scaler.load_state_dict(ck["scaler"])
            start_epoch = ck["epoch"] + 1
            updates = ck["updates"]
            best = ck["best_ap"]
            random.setstate(ck["rng_python"])
            np.random.set_state(ck["rng_numpy"])
            torch.set_rng_state(ck["rng_torch"])
            torch.cuda.set_rng_state_all(ck["rng_cuda"])
        train = WeldDataset("train", cfg["size"], True)
        val = WeldDataset("val", cfg["size"], False)
        if cli.max_train_batches:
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
        mon = subprocess.Popen(
            [
                sys.executable,
                str(ROOT / "scripts/resource_monitor.py"),
                "--pid",
                str(os.getpid()),
                "--output",
                str(out / "resources.json"),
            ],
            stdin=subprocess.DEVNULL,
        )
        if cli.eval_only:
            if not cli.resume:
                raise ValueError("--eval-only requires --resume")
            metrics, nval = evaluate(cli.model, ema, post, vloader, args, out, cli.max_val_images)
            report.update(metrics=metrics, val_images=nval)
        else:
            for epoch in range(start_epoch, cfg["epochs"]):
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
                    loss = sum(
                        losses[k] * criterion.weight_dict[k] for k in losses if k in criterion.weight_dict
                    )
                    if not torch.isfinite(loss):
                        raise RuntimeError("Non-finite training loss")
                    loss_sum += float(loss.detach())
                    scaler.scale(loss / accum).backward()
                    if (step + 1) % accum == 0:
                        scaler.unscale_(optimizer)
                        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["clip_max_norm"])
                        oldscale = scaler.get_scale()
                        scaler.step(optimizer)
                        scaler.update()
                        if scaler.get_scale() >= oldscale:
                            updates += 1
                            steps_updated += 1
                            decay = cfg["ema_decay"] * (1 - math.exp(-updates / cfg["ema_warmups"]))
                            with torch.no_grad():
                                state = model.state_dict()
                                for key, value in ema.state_dict().items():
                                    if value.is_floating_point():
                                        value.mul_(decay).add_(state[key].detach(), alpha=1 - decay)
                                    else:
                                        value.copy_(state[key])
                        optimizer.zero_grad(set_to_none=True)
                    if step % 10 == 0 or step + 1 == nsteps:
                        print(
                            "TRAIN",
                            epoch + 1,
                            step + 1,
                            nsteps,
                            "loss",
                            float(loss.detach()),
                            "peak_mib",
                            torch.cuda.max_memory_allocated() / 2**20,
                            flush=True,
                        )
                scheduler.step()
                metrics, nval = evaluate(cli.model, ema, post, vloader, args, out, cli.max_val_images)
                improved = metrics[0] > best
                best = max(best, metrics[0])
                row = {
                    "epoch": epoch + 1,
                    "train_loss": loss_sum / nsteps,
                    "train_images": nsteps * cfg["batch_size"],
                    "train_batches": nsteps,
                    "optimizer_updates": steps_updated,
                    "total_updates": updates,
                    "val_images": nval,
                    "coco_metrics": metrics,
                    "best_ap": best,
                }
                checkpoint = {
                    "model": model.state_dict(),
                    "ema": ema.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(),
                    "scaler": scaler.state_dict(),
                    "epoch": epoch,
                    "updates": updates,
                    "best_ap": best,
                    "config": cfg,
                    "rng_python": random.getstate(),
                    "rng_numpy": np.random.get_state(),
                    "rng_torch": torch.get_rng_state(),
                    "rng_cuda": torch.cuda.get_rng_state_all(),
                }
                atomic_save(checkpoint, out / "checkpoint.pth")
                if improved:
                    atomic_save(checkpoint, out / "best.pth")
                if (epoch + 1) % 10 == 0:
                    atomic_save(checkpoint, out / ("checkpoint_%04d.pth" % (epoch + 1)))
                with (out / "metrics.jsonl").open("a") as f:
                    f.write(json.dumps(row) + "\n")
                print("EPOCH_COMPLETE", json.dumps(row), flush=True)
            torch.cuda.synchronize()
            assert updates > 0
            ck = torch.load(out / "best.pth", map_location="cpu")
            model.load_state_dict(ck["model"], strict=True)
            assert all(torch.isfinite(v).all() for v in ck["model"].values() if torch.is_floating_point(v))
            report.update(
                last_epoch=cfg["epochs"],
                best_ap=best,
                checkpoint_strict_reload=True,
                optimizer_updates=updates,
            )
        report["status"] = "success"
    except BaseException as e:
        report.update(status="failed", error=repr(e), traceback=traceback.format_exc())
        raise
    finally:
        if mon:
            mon.terminate()
            try:
                mon.wait(timeout=15)
            except subprocess.TimeoutExpired:
                mon.kill()
                mon.wait()
        report.update(
            elapsed_seconds=time.monotonic() - start,
            peak_allocated_mib=torch.cuda.max_memory_allocated() / 2**20,
            peak_reserved_mib=torch.cuda.max_memory_reserved() / 2**20,
            finished_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        )
        if (out / "resources.json").exists():
            report["resources"] = json.loads((out / "resources.json").read_text())
        (out / "run_report.json").write_text(json.dumps(report, indent=2))
        print(
            "RUN_REPORT",
            json.dumps({k: v for k, v in report.items() if k not in ["resources", "traceback", "config"]}),
            flush=True,
        )


if __name__ == "__main__":
    main()

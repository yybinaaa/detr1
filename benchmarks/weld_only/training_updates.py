"""Count AMP optimizer updates and preserve the PA18 equal-budget EMA."""
import hashlib
import math
import os
import shutil
from pathlib import Path

import torch


PA18_STEP = 6000
JPEG_STEPS = (0, 1500, 3000)


def amp_step_with_ema(optimizer, scaler, model, ema, updates, cfg):
    """Call once per accumulation window, after unscale and gradient clipping."""
    previous_scale = scaler.get_scale()
    scaler.step(optimizer)
    scaler.update()
    if scaler.get_scale() < previous_scale:
        return updates
    updates += 1
    decay = cfg["ema_decay"] * (1 - math.exp(-updates / cfg["ema_warmups"]))
    with torch.no_grad():
        state = model.state_dict()
        for key, value in ema.state_dict().items():
            if value.is_floating_point():
                value.mul_(decay).add_(state[key].detach(), alpha=1-decay)
            else:
                value.copy_(state[key])
    return updates


def gradient_stats(grads):
    norms = [torch.linalg.vector_norm(g.detach().float()) for g in grads if g is not None]
    value = float(torch.linalg.vector_norm(torch.stack(norms))) if norms else 0.
    return {"tensors_with_grad": len(norms), "finite": math.isfinite(value),
            "l2_norm": value if math.isfinite(value) else None}


def hybrid_aux_gradient(model, losses):
    """An unscaled gradient of the auxiliary term alone on the shared classification heads."""
    terms = [losses[k] for k in model.pa18_aux.last_loss_keys]
    if not terms:
        return gradient_stats([])
    grads = torch.autograd.grad(sum(terms), tuple(model.decoder.dec_score_head.parameters()),
                                allow_unused=True, retain_graph=True)
    return gradient_stats(grads)


def smoke_gradients(model, teacher, losses, method, hybrid_gradient):
    groups = {"main": [], "pa18_aux": []}
    for key, param in model.named_parameters():
        groups["pa18_aux" if key.startswith("pa18_aux.") else "main"].append(param.grad)
    gradients = {name: gradient_stats(values) for name, values in groups.items()}
    keys = set(getattr(getattr(model, "pa18_aux", None), "last_loss_keys", ()))
    terms = {name: [] for name in ("primary", "kd", "dn", "pa18_aux")}
    for key in sorted(losses):
        group = "primary"
        if key in keys:
            group = "pa18_aux"
        elif key.startswith("loss_kd_"):
            group = "kd"
        elif "_dn_" in key:
            group = "dn"
        terms[group].append(key)
    losses_finite = all(torch.isfinite(v.detach()).all().item() for v in losses.values())
    teacher_frozen = teacher is not None and not teacher.training and all(
        not p.requires_grad and p.grad is None for p in teacher.parameters())
    required = [gradients["main"]]
    if method == "hybrid":
        gradients["shared_class_head_from_aux_only"] = hybrid_gradient
        required.append(hybrid_gradient)
    elif method != "baseline":
        required.append(gradients["pa18_aux"])
    ok = (teacher_frozen and losses_finite and terms["dn"] and set(terms["kd"]) == {"loss_kd_cls", "loss_kd_box"}
          and bool(keys) == (method != "baseline") and
          all(g is not None and g["finite"] and g["l2_norm"] > 0 for g in required))
    return {"passed": bool(ok), "loss_keys": terms, "losses_finite": losses_finite,
            "teacher_frozen": teacher_frozen, "gradients": gradients}


def file_sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def record_step(out, ema, cfg, epoch, microbatch, updates, elapsed_seconds, atomic_save):
    """Publish once. An interrupted epoch may reach this update a second time."""
    name = f"step_{updates:06d}.pth"
    path = out / name
    identity = {"experiment": cfg["comparison"]["experiment"], "seed": cfg["seed"],
                "pa18": cfg["pa18"], "annotations_sha256": cfg["annotations_sha256"],
                "physical_batch": cfg["batch_size"], "effective_batch": cfg["effective_batch_size"],
                "epoch": epoch, "microbatch_in_epoch": microbatch, "optimizer_updates": updates}
    if path.exists():
        saved = torch.load(path, map_location="cpu", weights_only=False)
        if any(saved.get(k) != v for k, v in identity.items()):
            raise ValueError(f"Existing equal-budget EMA has a different run or step: {path}")
        existing, current = saved["ema"], ema.state_dict()
        if existing.keys() != current.keys() or any(
                not torch.equal(existing[k], v.detach().cpu()) for k, v in current.items()):
            raise ValueError(f"Replayed update differs from existing equal-budget EMA: {path}")
        elapsed_seconds = saved["elapsed_seconds_to_step"]
    else:
        atomic_save({**identity, "ema": ema.state_dict(), "elapsed_seconds_to_step": elapsed_seconds}, path)
    return {"filename": name, "sha256": file_sha(path), "optimizer_updates": updates,
            "elapsed_seconds_to_step": elapsed_seconds}


def restore_step(checkpoint, resume_path, out=None):
    """Verify the milestone bound by a full epoch checkpoint, also on a moved run."""
    updates = checkpoint.get("updates")
    if type(updates) is not int or updates < 0 or "optimizer" not in checkpoint:
        raise ValueError("PA18 resume requires a full training checkpoint and successful update count")
    receipt = checkpoint.get("pa18_step")
    if updates < PA18_STEP:
        if receipt is not None:
            raise ValueError("PA18 checkpoint predates its claimed equal-budget EMA")
        return None
    name = f"step_{PA18_STEP:06d}.pth"
    if not receipt or receipt.get("filename") != name or receipt.get("optimizer_updates") != PA18_STEP:
        raise ValueError("PA18 resume checkpoint lacks its equal-budget EMA receipt")
    source = Path(resume_path).parent / name
    if not source.is_file() or file_sha(source) != receipt["sha256"]:
        raise ValueError(f"Missing or changed equal-budget EMA: {source}")
    if out is None:
        return receipt
    target = out / name
    if source.resolve() != target.resolve():
        if target.exists():
            if file_sha(target) != receipt["sha256"]:
                raise ValueError(f"Conflicting equal-budget EMA: {target}")
        else:
            temporary = target.with_suffix(".pth.tmp")
            shutil.copyfile(source, temporary)
            os.replace(temporary, target)
    return receipt


def restore_jpeg_steps(checkpoint, resume_path, out=None):
    """Recover every already-reached fixed-budget EMA, also when resuming to another directory."""
    updates = checkpoint['updates']
    receipts = checkpoint['jpeg_steps']
    if not 0 <= updates <= JPEG_STEPS[-1] or set(receipts) != {str(s) for s in JPEG_STEPS if s <= updates}:
        raise ValueError('Incomplete JPEG training checkpoint milestone record')
    for key, receipt in receipts.items():
        filename = f'step_{int(key):06d}.pth'
        source = Path(resume_path).parent / filename
        if (receipt['filename'] != filename or receipt['optimizer_updates'] != int(key)
                or file_sha(source) != receipt['sha256']):
            raise ValueError(f'Invalid JPEG EMA receipt for update {key}')
        if out is not None and source.resolve() != (out / filename).resolve():
            dest = out / filename
            if dest.exists():
                if file_sha(dest) != receipt['sha256']:
                    raise ValueError(f'Conflicting JPEG EMA: {dest}')
            else:
                temp = dest.with_suffix('.pth.tmp')
                shutil.copyfile(source, temp)
                os.replace(temp, dest)
    return receipts

"""Connect training-only positive supervision to the native KDG18 forward and loss."""
from contextlib import contextmanager
from pathlib import Path

import torch

import common


def load_student(model, path, expected_sha):
    path = Path(path)
    digest = common.sha256(path)
    if digest != expected_sha:
        raise ValueError(f"PA18 student SHA256 mismatch: {path}")
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    state = checkpoint.get("ema")
    expected = [k for k in model.state_dict() if not k.startswith("pa18_aux.")]
    if not isinstance(state, dict) or set(state) != set(expected):
        raise ValueError("PA18 requires a flat EMA with every original detector key and no extras")
    if not all(torch.is_tensor(value) for value in state.values()):
        raise ValueError("PA18 EMA values must be tensors")
    missing, unexpected = model.load_state_dict(state, strict=False)
    if unexpected or any(not k.startswith("pa18_aux.") for k in missing):
        raise ValueError(f"Unexpected warm-start mismatch: {missing}, {unexpected}")
    return {"type": "KDG18_s42 best EMA", "path": str(path), "sha256": digest,
            "source_epoch": checkpoint["epoch"], "matched_keys": sorted(state),
            "reinitialized_keys": sorted(missing)}


def attach(model, spec):
    method = spec["method"]
    if method == "baseline":
        return model
    # Keep the main DN draws, common KD point sampling and dataloader shuffling aligned.
    with torch.random.fork_rng(devices=[]):
        if method == "co":
            from pa18_dense import DenseSupervision
            model.pa18_aux = DenseSupervision(model.decoder, spec)
        elif method in ("ms", "group", "hybrid"):
            from pa18_queries import QuerySupervision
            model.pa18_aux = QuerySupervision(model.decoder, spec)
        else:
            raise ValueError(f"Unknown PA18 method {method}")
    return model


@contextmanager
def capture_primary(model, method):
    """Hook only the native detection forward. KD subsequently reuses the same decoder layers."""
    dec = model.decoder
    cache, handles = {}, []

    def capture(name):
        def hook(module, args, value):
            cache[name] = value
        return hook

    def decoder_inputs(module, args):
        cache["memory"], cache["shapes"], cache["starts"] = args[2:5]

    def capture_layer(module, args, value):
        cache["layers"].append((value, args[1].squeeze(2)))

    def begin(module, args):
        handles.append(dec.decoder.register_forward_pre_hook(decoder_inputs))
        if method == "co":
            handles.append(model.encoder.register_forward_hook(capture("feats")))
        if method in ("group", "hybrid"):
            for attr, name in (("enc_output", "memory_out"), ("enc_score_head", "enc_logits"),
                               ("enc_bbox_head", "enc_box")):
                handles.append(getattr(dec, attr).register_forward_hook(capture(name)))
        if method == "ms":
            cache["layers"] = []
            handles.extend(layer.register_forward_hook(capture_layer) for layer in dec.decoder.layers)

    def finish(*unused):
        while handles:
            handles.pop().remove()

    pre = model.register_forward_pre_hook(begin)
    post = model.register_forward_hook(finish)
    try:
        yield cache
    finally:
        finish()
        pre.remove()
        post.remove()


def wrap_training(spec, forward, loss_for):
    method = spec["method"]
    if method == "baseline":
        return forward, loss_for
    counts = {}

    def train_forward(name, model, images, targets, args, training):
        if not training:
            return forward(name, model, images, targets, args, training)
        with capture_primary(model, method) as cache:
            outputs, extra = forward(name, model, images, targets, args, training)
        devices = [images.device] if images.is_cuda else []
        with torch.random.fork_rng(devices=devices):
            payload = model.pa18_aux(model.decoder, cache, outputs, targets)
        return outputs, (extra, model.pa18_aux, payload)

    def train_loss(name, criterion, outputs, targets, extra):
        original, aux, payload = extra
        losses = loss_for(name, criterion, outputs, targets, original)
        if method == "group":
            losses = {key: value if key.startswith("loss_kd_") or "_dn_" in key
                      else value / spec["groups"] for key, value in losses.items()}
        with torch.autocast(device_type=outputs["pred_logits"].device.type, enabled=False):
            auxiliary = aux.losses(criterion, payload, targets)
            if losses.keys() & auxiliary.keys():
                raise ValueError("PA18 auxiliary and primary/KD loss names overlap")
            aux.last_loss_keys = tuple(auxiliary)
            losses.update(auxiliary)
        # Accumulate on device and bind the counters to the epoch checkpoint before validation.
        for key, value in payload.get("stats", {}).items():
            if torch.is_tensor(value):
                value = value.detach()
            counts[key] = counts.get(key, 0) + value
        return losses

    def pop_counts():
        stats = {k: float(v) for k, v in counts.items()}
        counts.clear()
        return stats
    train_loss.pop_counts = pop_counts
    return train_forward, train_loss

"""Per-epoch COCO validation and epoch bookkeeping (metrics, checkpoints, early stopping)."""

import json

import torch

from checkpointing import atomic_save, rng_state
from early_stopping import metric_early_stopping_state
from model_factory import as_float, forward


def predict(name, model, post, loader, args, max_images):
    """Run the model on the validation loader; returns (image ids, COCO-format detections)."""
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
            if name == "rtdetr":
                sizes = sizes[:, [1, 0]]  # RT-DETR postprocessor wants (width, height)
            detections = post["bbox"](as_float(outputs), sizes)

            for target, pred in zip(targets, detections):
                image_id = int(target["image_id"])
                ids.append(image_id)
                boxes = pred["boxes"].detach().float().cpu()
                boxes[:, 2:] -= boxes[:, :2]  # xyxy -> xywh
                scores = pred["scores"].detach().float().cpu()
                labels = pred["labels"].detach().cpu()
                assert torch.isfinite(boxes).all() and torch.isfinite(scores).all()
                assert ((labels >= 0) & (labels < args.num_classes)).all()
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
    return ids, results


def evaluate(name, model, post, loader, args, out, max_images):
    """Validate and compute the 12 COCO metrics in a separate CPU process."""
    ids, results = predict(name, model, post, loader, args, max_images)
    prediction_path = out / "validation_predictions.json"
    prediction_path.write_text(json.dumps({"ids": ids, "results": results}))
    metric_path = out / "validation_metrics.json"
    from coco_eval_runner import run_metrics

    evaluation = run_metrics(prediction_path, metric_path, len(ids))
    metrics = evaluation["metrics"]
    return metrics, len(ids)


def read_metric_rows(path):
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def finalize_epoch(checkpoint, cli, ema, post, vloader, args, out, best):
    """Evaluate the EMA model of a trained epoch and save its checkpoints.

    Safe to replay: when resuming from training_pending.pth the same epoch is
    evaluated again and its metrics row is not duplicated.
    """
    metrics, nval = evaluate(cli.model, ema, post, vloader, args, out, cli.max_val_images)
    epoch = checkpoint["epoch"]
    improved = metrics[0] > best
    best = max(best, metrics[0])
    row = {
        "epoch": epoch + 1,
        **checkpoint["training_stats"],
        "val_images": nval,
        "coco_metrics": metrics,
        "best_ap": best,
    }

    path = out / "metrics.jsonl"
    rows = read_metric_rows(path)
    assert not any(
        r["epoch"] > epoch + 1 for r in rows
    ), "Metrics contain later epochs than resumed checkpoint"
    duplicate = bool(rows and rows[-1]["epoch"] == epoch + 1)
    if duplicate:
        assert rows[-1]["coco_metrics"] == metrics, "Pending recovery metrics differ from recorded epoch"
    else:
        rows.append(row)

    patience = int(getattr(cli, "early_stop_patience", checkpoint["config"].get("early_stop_patience", 20)))
    stopping = metric_early_stopping_state(rows, patience, checkpoint.get("early_stopping"))
    row["early_stopping"] = stopping
    checkpoint.update(
        best_ap=best,
        evaluation_pending=False,
        evaluation_metrics=metrics,
        early_stopping=stopping,
        **rng_state(),
    )

    atomic_save(checkpoint, out / "checkpoint.pth")
    if improved:
        atomic_save(checkpoint, out / "best.pth")
    if (epoch + 1) % 10 == 0:
        atomic_save(checkpoint, out / ("checkpoint_%04d.pth" % (epoch + 1)))
    if not duplicate:
        with path.open("a") as f:
            f.write(json.dumps(row) + "\n")
    (out / "training_pending.pth").unlink(missing_ok=True)
    print("EPOCH_COMPLETE", json.dumps(row), flush=True)
    return best

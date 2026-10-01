"""Strict validation AP early stopping with checkpoint/history recovery."""

import math


def metric_early_stopping_state(rows, patience=20, initial=None):
    patience = int(patience)
    if patience < 0:
        raise ValueError("Early stopping patience must be nonnegative")
    base = dict(initial or {})
    last_epoch = int(base.get("last_epoch") or 0)
    best_epoch = base.get("best_epoch")
    best_value = base.get("best_value")
    stalled = int(base.get("epochs_without_improvement") or 0)
    if best_value is not None:
        best_value = float(best_value)
        if not math.isfinite(best_value):
            raise ValueError("Nonfinite initial AP")
    previous = 0
    for row in rows:
        epoch = int(row["epoch"])
        value = float(row["coco_metrics"][0])
        if epoch <= previous:
            raise ValueError("Validation history must contain unique increasing epochs")
        previous = epoch
        if not math.isfinite(value) or not 0 <= value <= 1:
            raise ValueError("Invalid validation AP")
        if epoch <= last_epoch:
            continue
        if best_value is None or value > best_value:
            best_value = value
            best_epoch = epoch
            stalled = 0
        else:
            stalled += 1
        last_epoch = epoch
    return {
        "enabled": patience > 0,
        "metric": "validation_COCO_mAP50_95",
        "mode": "max",
        "patience": patience,
        "min_delta": 0.0,
        "improvement_rule": "strictly greater; ties do not reset patience",
        "last_epoch": last_epoch,
        "best_epoch": best_epoch,
        "best_value": best_value,
        "epochs_without_improvement": stalled,
        "should_stop": bool(patience > 0 and best_value is not None and stalled >= patience),
    }

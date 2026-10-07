"""Check checkpoint identity exactly and fresh-inference AP with bounded tolerance."""
import json
import math
from pathlib import Path

NAMES = ['overlap', 'porosity', 'slag', 'spatter', 'undercut', 'weld']
# Rates are proportions. 1e-4 is 0.01 percentage points, not 0.01 AP.
AP_REINFERENCE_ATOL = 1e-4


def checked_rate(value, context):
    if isinstance(value, bool) or not isinstance(value, (float, int)) or not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError(f'{context}: expected a finite rate in [0, 1], got {value!r}')
    return float(value)


def verify_ap_reinference(overall, reference, *, context):
    """Preserve both measurements; never rewrite the training/selection metric."""
    measurements = {}
    for key in ['mAP50_95', 'mAP50']:
        if key not in reference:
            continue
        original = checked_rate(reference[key], f'{context} reference {key}')
        recomputed = checked_rate(overall[key], f'{context} reevaluation {key}')
        delta = recomputed - original
        if abs(delta) > AP_REINFERENCE_ATOL:
            raise ValueError(f'{context}: {key} reinference mismatch: reference={original:.12g}, reevaluated={recomputed:.12g}, delta={delta:.12g}, allowed_abs_delta={AP_REINFERENCE_ATOL}')
        measurements[key] = {'reference': original, 'reevaluated': recomputed, 'delta': delta,
                             'delta_percentage_points': delta * 100}
    if not measurements:
        raise ValueError(f'{context}: no reference AP available')
    return {'status': 'exact' if all(v['delta'] == 0 for v in measurements.values()) else 'within_tolerance',
            'absolute_tolerance': AP_REINFERENCE_ATOL, 'tolerance_percentage_points': AP_REINFERENCE_ATOL * 100,
            'reference_role': 'Training/checkpoint selection or previously published evaluation; retained unchanged',
            'reevaluation_role': 'Fresh inference on the same verified best checkpoint and validation split',
            'measurements': measurements}


def reference_ap_from_training(report, output):
    reference = {'mAP50_95': report['best_ap']}
    history_path = Path(output) / 'metrics.jsonl'
    if history_path.exists() and report.get('best_epoch') is not None:
        rows = [json.loads(line) for line in history_path.read_text().splitlines() if line.strip()]
        matches = [row for row in rows if row['epoch'] == report['best_epoch']]
        if len(matches) != 1:
            raise ValueError(f'{output}: best epoch missing or duplicated in validation history')
        metrics = matches[0]['coco_metrics']
        # Both values were stored from the same evaluation: this check stays strict.
        if abs(checked_rate(metrics[0], 'history AP') - checked_rate(report['best_ap'], 'report best AP')) > 1e-12:
            raise ValueError(f'{output}: training report disagrees with saved best-epoch history')
        reference['mAP50'] = metrics[1]
    return reference


def verify_details_identity(details, *, model, seed, checkpoint_sha256, annotation_sha256):
    if details.get('status') != 'success' or details.get('model') != model or details.get('seed') != seed:
        raise ValueError(f'{model} seed {seed}: detailed evaluation identity/status mismatch')
    if details.get('checkpoint_sha256') != checkpoint_sha256:
        raise ValueError(f'{model} seed {seed}: accuracy checkpoint hash mismatch')
    if details.get('validation_annotation_sha256') != annotation_sha256 or details.get('validation_images') != 349:
        raise ValueError(f'{model} seed {seed}: validation split mismatch')
    categories = sorted(details.get('per_class', []), key=lambda c: c['category_id'])
    if [c['category_id'] for c in categories] != list(range(6)) or [c['class'] for c in categories] != NAMES:
        raise ValueError(f'{model} seed {seed}: category coverage mismatch')
    for key in ['mAP50_95', 'mAP50', 'AR100', 'AR50_100']:
        checked_rate(details['overall'][key], f'{model} seed {seed} overall {key}')
    for category in categories:
        for key in ['AP50_95', 'AP50', 'AR100', 'AR50_100']:
            checked_rate(category[key], f"{model} seed {seed} {category['class']} {key}")
    for overall_key, class_key in [('mAP50_95', 'AP50_95'), ('mAP50', 'AP50'), ('AR100', 'AR100'), ('AR50_100', 'AR50_100')]:
        if abs(sum(c[class_key] for c in categories) / len(categories) - details['overall'][overall_key]) > 1e-12:
            raise ValueError(f'{model} seed {seed}: overall/category consistency mismatch for {overall_key}')

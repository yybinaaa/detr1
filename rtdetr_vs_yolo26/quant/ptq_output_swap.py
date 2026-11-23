"""Diagnose score and box drift by exchanging matched final FP16/INT8 detections."""
import argparse
from collections import Counter
import math
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import common
from oracle_ap import iou_matrix, native_metrics
from quant import paired_int8_errors as paired
from unified_eval import run_eval


SWAPS = ('int8_score', 'int8_box', 'int8_both')


def geometric_pairs(anchor, donor, match_iou):
    """Map INT8 index to FP16 index within one image/class; ties use geometry then source order."""
    # Canonical coordinate ordering avoids using confidence to resolve distinct tied boxes.
    anchors = sorted(range(len(anchor)), key=lambda i: anchor[i]['bbox'])
    donors = sorted(range(len(donor)), key=lambda i: donor[i]['bbox'])
    ious = iou_matrix([anchor[i]['bbox'] for i in anchors], [donor[i]['bbox'] for i in donors])
    rows, cols = np.nonzero(ious >= match_iou)
    order = np.argsort(-ious[rows, cols], kind='stable')  # row/col order breaks exact IoU ties
    pairs, used = {}, set()
    for pos in order:
        i, j = anchors[rows[pos]], donors[cols[pos]]
        if i not in pairs and j not in used:
            pairs[i] = j
            used.add(j)
    return pairs


def apply_swap(anchor, donor, pairs, variant):
    if variant not in SWAPS:
        raise ValueError(f'Unknown swap {variant}')
    rows = []
    for i, d in enumerate(anchor):
        row = dict(d)
        if i in pairs:
            other = donor[pairs[i]]
            if variant in ('int8_score', 'int8_both'):
                row['score'] = other['score']
            if variant in ('int8_box', 'int8_both'):
                row['bbox'] = other['bbox']
        rows.append(row)
    return rows


def coverage(count):
    n = count['matched']
    return {'matched': n, **{k: count[k] for k in ('int8', 'fp16')},
            **{f'unmatched_{k}': count[k] - n for k in ('int8', 'fp16')},
            **{f'matched_fraction_{k}': n / count[k] if count[k] else None for k in ('int8', 'fp16')}}


def check_reference(native, metrics, cat_ids, ann_sha, n_images):
    if metrics['annotations_sha256'] != ann_sha or metrics['images'] != n_images:
        raise ValueError('Native reference covers different annotations/images')
    refs = {str(row['category_id']): row for row in metrics['per_class'].values()}
    if set(refs) != {str(c) for c in cat_ids}:
        raise ValueError('Native reference category set differs')
    refs['all'] = metrics
    for key, ref in refs.items():
        for stat in (('ap50_95', 'ap50', 'ap75') if key == 'all' else ('ap50_95', 'ap50')):
            a, b = native[key][stat], ref[stat]
            if a is None and b is None:
                continue
            if a is None or b is None or not math.isclose(a, b, rel_tol=0, abs_tol=1e-9):
                raise ValueError(f'Native baseline differs for {key}.{stat}: {a} vs {b}')


def differences(rows):
    aps = {arm: values['ap50_95'] for arm, values in rows.items()}
    if any(ap is None for ap in aps.values()):
        return None
    b = aps['int8']
    return {'score_minus_int8': 100 * (aps['int8_score'] - b),
            'box_minus_int8': 100 * (aps['int8_box'] - b),
            'both_minus_int8': 100 * (aps['int8_both'] - b),
            'swap_interaction': 100 * (aps['int8_both'] - aps['int8_score'] - aps['int8_box'] + b),
            'fp16_minus_both': 100 * (aps['fp16'] - aps['int8_both'])}


def run(run_path, annotations, match_iou, output):
    if output.exists():
        raise FileExistsError(output)
    if not 0 < match_iou <= 1:
        raise ValueError('Use 0 < match IoU <= 1')
    from pycocotools.coco import COCO

    images, cats, _, ann_sha = paired.read_gt(annotations)
    gt = COCO(str(annotations))
    qdir = run_path / 'quant'
    preds, provenance, receipts = {}, {}, {}
    for precision in paired.ENGINES:
        build, build_sha = paired.load(qdir / f'{precision}_build.json')
        stem = f'tensorrt_{precision}'
        preds[precision], meta = paired.read_predictions(
            qdir / f'{stem}_predictions.json', precision, images, cats, build['engine_sha256'])
        receipts[precision], metrics_sha = paired.load(qdir / f'{stem}_metrics.json')
        if build['precision'] != precision or meta['preprocess'] != 'default':
            raise ValueError(f'{precision}: unexpected build precision or preprocessing')
        provenance[precision] = {**meta, 'onnx_sha256': build['onnx_sha256'],
                                 'build_sha256': build_sha, 'metrics_sha256': metrics_sha}
    fp16, int8 = (provenance[p] for p in paired.ENGINES)
    if (not fp16['onnx_sha256'] or fp16['onnx_sha256'] != int8['onnx_sha256']
            or fp16['engine_sha256'] == int8['engine_sha256']):
        raise ValueError('Pair must use different engines built from the same ONNX')

    counts = {cid: Counter() for cid in cats}
    matches = {}
    for key in sorted(set(preds['int8']) | set(preds['fp16'])):
        anchor, donor = preds['int8'][key], preds['fp16'][key]
        matches[key] = geometric_pairs(anchor, donor, match_iou)
        counts[key[0]].update(matched=len(matches[key]), int8=len(anchor), fp16=len(donor))

    variants = {}
    for arm in (*paired.ENGINES, *SWAPS):
        rows = []
        for key, pairs in matches.items():
            if arm in paired.ENGINES:
                rows.extend(preds[arm][key])
            else:
                rows.extend(apply_swap(preds['int8'][key], preds['fp16'][key], pairs, arm))
        native = native_metrics(run_eval(gt, rows, img_ids=sorted(images)), sorted(cats))
        if arm in paired.ENGINES:
            check_reference(native, receipts[arm], cats, ann_sha, len(images))
        variants[arm] = {'overall': native['all'],
                         'per_class': {cats[c]['name']: native[str(c)] for c in cats}}

    deltas = {'overall': differences({a: v['overall'] for a, v in variants.items()}),
              'per_class': {c['name']: differences({a: v['per_class'][c['name']] for a, v in variants.items()})
                            for c in cats.values()}}
    summary = {'annotations_sha256': ann_sha, 'images': len(images), 'predictions': provenance,
               'association': {'min_iou': match_iou, 'method': 'greedy largest IoU per image and class; ties by anchor then donor box coordinates, then native retained order for identical geometry',
                               'score_floor': paired.SCORE_THRESHOLD, 'max_candidates_per_image': paired.MAX_DETECTIONS},
               'coverage': {'overall': coverage(sum(counts.values(), Counter())),
                            'per_class': {cats[c]['name']: coverage(n) for c, n in counts.items()}},
               'metric_units': 'AP in [0,1], COCO maxDets=100; paired AP50:95 contrasts in percentage points',
               'scope': 'INT8 anchor set fixed. Unmatched INT8 rows remain, unmatched FP16 rows enter only the native FP16 baseline. Associations describe final same-class detections and do not identify internal query correspondences.',
               'variants': variants, 'ap50_95_contrasts_pp': deltas}
    output.mkdir(parents=True, exist_ok=False)
    paired.write_json(output / 'summary.json', summary)
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run', type=Path, required=True, help='#151 server run containing both TensorRT predictions, metrics and build receipts')
    p.add_argument('--annotations', type=Path, default=common.annotation_path('val'))
    p.add_argument('--match-iou', type=float, default=.5, help='minimum geometric IoU between final FP16/INT8 detections')
    p.add_argument('--output', type=Path, required=True, help='new output directory')
    args = p.parse_args()
    run(args.run, args.annotations, args.match_iou, args.output)
    print('PTQ_OUTPUT_SWAP_DONE', args.output / 'summary.json', flush=True)


if __name__ == '__main__':
    main()

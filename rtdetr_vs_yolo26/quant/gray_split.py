"""Redistribute the first RT-DETR convolution over three identical grayscale planes.

The FP32 graph retains its input shape, topology and effective grayscale kernel.
Only the per-channel INT8 rounding changes. Never use this graph for color images.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import common
from quant import bias_correction, gray_search, precision_segments
from quant.fp32_verification import require_verified_fp32

ALLOCATION_TAGS = {'dc': 'gray-split', 'integer': 'gray-integer', 'equal': 'gray-equal'}
SEARCH_TAGS = {'cov': 'gray-cov-backbone', 'joint': 'gray-joint-backbone'}
BIAS_SUFFIX = {'stem': '-bc', 'backbone': '-backbone', 'first': '-first', 'poststem': '-poststem'}


def reference_scope(scope):
    return {'first': 'stem', 'poststem': 'backbone'}.get(scope, scope)


def variant_tag(allocation, scope=None):
    if allocation in SEARCH_TAGS:
        if scope != 'backbone':
            raise ValueError('Patch search requires backbone correction')
        return SEARCH_TAGS[allocation]
    if scope in ('first', 'poststem') and allocation != 'dc':
        raise ValueError('Correction scope ablations require DC allocation')
    return ALLOCATION_TAGS[allocation] + (BIAS_SUFFIX[scope] if scope else '')


TAGS = (tuple(variant_tag(mode, scope) for mode in ALLOCATION_TAGS for scope in (None, 'stem', 'backbone'))
        + (variant_tag('dc', 'first'), variant_tag('dc', 'poststem')) + tuple(SEARCH_TAGS.values()))


def require_grayscale(paths):
    """The default PIL resize applies the same transform to all three channels."""
    from PIL import Image
    count = 0
    for path in paths:
        with Image.open(path) as image:
            rgb = np.asarray(image.convert('RGB'))
        if not (np.array_equal(rgb[..., 0], rgb[..., 1]) and np.array_equal(rgb[..., 0], rgb[..., 2])):
            raise ValueError(f'Color input is incompatible with gray-split: {path}')
        count += 1
    if not count:
        raise ValueError('Empty grayscale check')
    return count


def redistribute(weights, allocation='dc'):
    """Preserve the grayscale kernel, varying only how each coefficient is divided over RGB."""
    if allocation not in ALLOCATION_TAGS:
        raise ValueError(f'Unknown allocation: {allocation}')
    if weights.ndim != 4 or weights.shape[1:] != (3, 3, 3) or weights.dtype != np.float32:
        raise ValueError('Expected FP32 [out, 3, 3, 3] stem weights')
    if not np.isfinite(weights).all():
        raise ValueError('Non-finite stem weights')
    kernel = weights.astype(np.float64).sum(axis=1).reshape(len(weights), 9)
    if allocation == 'equal':
        return np.repeat((kernel / 3).astype(np.float32), 3, axis=0).reshape(weights.shape)
    peak = np.abs(kernel).max(axis=1, keepdims=True)
    step = np.where(peak > 0, peak / 381, 1.)
    target = np.clip(kernel / step, -381., 381.)
    integers = np.rint(target)
    if allocation == 'dc':
        # Unlike independent integer rounding, preserve the rounded DC response per output.
        for row, rounded in zip(target, integers):
            n = int(np.rint(row.sum()) - rounded.sum())
            if n:
                order = np.argsort((rounded - row) * np.sign(n), kind='stable')
                rounded[order[:abs(n)]] += np.sign(n)
    result = (gray_search.encode(target, integers) * step[:, None, :]).astype(np.float32).reshape(weights.shape)
    effective = result.astype(np.float64).sum(axis=1).reshape(kernel.shape)
    if not np.allclose(effective, kernel, rtol=2e-6, atol=1e-7):
        raise ValueError('Effective grayscale kernel changed')
    return result


def rewrite(model, allocation='dc', search=None):
    from onnx import numpy_helper
    conv = bias_correction.scope_convs(model, 'stem')[0]
    if conv.input[0] not in {x.name for x in model.graph.input}:
        raise ValueError('First stem convolution must consume the image directly')
    weight = conv.input[1]
    if sum(weight in node.input for node in model.graph.node) != 1:
        raise ValueError('Shared first-convolution initializer')
    tensor = next(t for t in model.graph.initializer if t.name == weight)
    before = numpy_helper.to_array(tensor).copy()
    extra = {}
    if allocation in SEARCH_TAGS:
        gram, center, metadata = search
        after, shifts, losses = gray_search.optimize(before, gram, center)
        _, fold = bias_correction.fold_scale(model, conv)
        extra['search'] = dict(metadata, mse_before_bn=losses, folded_shift=(shifts * fold).tolist())
    else:
        after = redistribute(before, allocation)
    target = before.astype(np.float64).sum(1)
    difference = after.astype(np.float64).sum(1) - target
    if not np.allclose(target + difference, target, rtol=2e-6, atol=1e-7):
        raise ValueError('Effective grayscale kernel changed')

    def error(w):
        return precision_segments.fake_quant_weight(w).astype(np.float64).sum(1) - target

    tensor.CopyFrom(numpy_helper.from_array(after, weight))
    return {**extra, 'conv': conv.name, 'max_abs_kernel_delta': float(abs(difference).max()),
            'effective_l2_before': float(np.linalg.norm(error(before))),
            'effective_l2_after': float(np.linalg.norm(error(after))),
            'dc_error_l2_after': float(np.linalg.norm(error(after).sum(axis=(1, 2))))}


def main():
    import onnx
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--exp', required=True)
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--run', type=Path)
    parser.add_argument('--allocation', choices=(*ALLOCATION_TAGS, *SEARCH_TAGS), default='dc')
    parser.add_argument('--bias-scope', choices=BIAS_SUFFIX)
    parser.add_argument('--bias-reference', type=Path,
                        help='Reuse 200 training-image means from #193 and recompute all deltas.')
    args = parser.parse_args()
    if args.bias_scope and not args.bias_reference:
        parser.error('--bias-scope requires --bias-reference')
    scope = (args.bias_scope or 'stem') if args.bias_reference else None
    tag = variant_tag(args.allocation, scope)
    run = common.resolve(args.run) if args.run else common.run_dir(args.exp, args.seed)
    qdir = run / 'quant'
    export = json.loads((qdir / 'export.json').read_text())
    if (export['family'], export['experiment'], export['seed']) != ('rtdetr', args.exp, args.seed):
        parser.error('Wrong experiment, seed or model family')
    if common.explicit_qat(common.experiment(args.exp)):
        parser.error('Requires a plain PTQ export')
    gate = require_verified_fp32(run, export['onnx'])
    if common.sha256(export['onnx']) != export['onnx_sha256']:
        raise ValueError('Base ONNX hash mismatch')
    path = qdir / (tag + '.onnx')
    if path.exists() or path.with_suffix('.json').exists():
        raise FileExistsError(f'Use a fresh run directory for {tag}')
    train = json.loads(common.annotation_path('train').read_text())['images']
    count = require_grayscale(common.DATA_ROOT / 'images/train' / im['file_name'] for im in train)
    model = onnx.load(export['onnx'])
    correction = search = None
    if args.bias_reference:
        ref = json.loads(args.bias_reference.read_text())
        source = reference_scope(scope)
        if (ref['base_onnx_sha256'] != export['onnx_sha256'] or ref['dataset'] != common.DATASET
                or ref['experiment'] != args.exp or ref['scope'] != source or ref['mean_images'] != 200
                or ref['calibration_list_sha256'] != common.sha256(common.calibration_list())):
            raise ValueError('Bias reference must match the export, dataset and 200-image calibration protocol')
        convs = bias_correction.scope_convs(model, source)
        if {c.input[0] for c in convs} != set(ref['input_means']):
            raise ValueError('Bias reference does not cover the requested convolutions')
        stem = bias_correction.scope_convs(model, 'stem')
        if scope == 'first':
            convs = stem[:1]
        elif scope == 'poststem':
            names = {c.name for c in stem}
            convs = [c for c in convs if c.name not in names]
        if args.allocation in SEARCH_TAGS:
            search = gray_search.calibration_moments(run, export, stem[0], ref, args.allocation == 'joint')
    stats = rewrite(model, args.allocation, search)
    if args.bias_reference:
        fixes = bias_correction.corrections(model, convs, ref['input_means'])
        deltas = {conv.name: delta for conv, _, delta, _ in fixes}
        if args.allocation == 'joint':
            deltas[stats['conv']] = np.asarray(stats['search']['folded_shift'])
        if not all(np.isfinite(delta).all() for delta in deltas.values()):
            raise ValueError('Non-finite bias correction')
        bias_correction.apply_deltas(model, deltas)
        correction = {'reference_sha256': common.sha256(args.bias_reference), 'scope': scope,
                      'mean_images': ref['mean_images'], 'deltas': {k: v.tolist() for k, v in deltas.items()}}
    onnx.checker.check_model(model)
    onnx.save(model, str(path))
    common.save_json(path.with_suffix('.json'), {
        'experiment': args.exp, 'seed': args.seed, 'dataset': common.DATASET, 'tag': tag,
        'base_onnx_sha256': export['onnx_sha256'], 'onnx_variant_sha256': common.sha256(path),
        'verified_train_images': count, 'allocation': args.allocation, 'first_conv': stats, 'bias_correction': correction,
        'fp32_verification': gate})
    print('GRAY_SPLIT', tag, stats)


if __name__ == '__main__':
    main()

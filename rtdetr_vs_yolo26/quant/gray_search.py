"""Search one gray 3x3 kernel at a time using training-patch second moments."""
import itertools
from pathlib import Path

import numpy as np

from quant import precision_segments


def moments(patches, *, mean=None, scale=None):
    """For code q and floating kernel w, [q,-w] M [q,-w]^T is the residual MSE."""
    x = np.asarray(patches, dtype=np.float64)
    if x.ndim != 2 or x.shape[1] != 9 or not len(x) or not np.isfinite(x).all():
        raise ValueError('Expected finite grayscale 3x3 patches')
    if scale is None:
        if mean is None or not np.isfinite(mean):
            raise ValueError('Covariance search needs the original bias reference mean')
        # Use the same scalar mean as the control, including at padded boundaries.
        features = np.concatenate((x, x), axis=1)
        center = np.full(18, mean, dtype=float)
    else:
        if not np.isfinite(scale) or scale <= 0:
            raise ValueError('Invalid TensorRT input scale')
        xq = np.clip(np.rint(x / scale), -127, 127) * scale
        features = np.concatenate((xq, x), axis=1)
        center = features.mean(axis=0)
    features -= center
    return features.T @ features / len(x), center


def encode(target, integers):
    """Keep the FP32 sum even when some of the three channel codes saturate."""
    codes = np.floor_divide(integers[..., None, :] + np.arange(3)[:, None], 3)
    residual = (target - integers)[..., None, :]
    available = codes * np.sign(residual) < 127
    count = available.sum(axis=-2, keepdims=True)
    if (np.abs(codes) > 127).any() or (count == 0).any():
        raise ValueError('Integer allocation outside INT8 bounds')
    return codes + residual * available / count


_CHOICES = np.array(list(itertools.product((0, 1), repeat=9)), dtype=np.float64)


def optimize(weights, gram, center):
    """Search all realizable floor/ceil allocations at a fixed per-output scale."""
    if weights.dtype != np.float32 or weights.shape[1:] != (3, 3, 3) or not np.isfinite(weights).all():
        raise ValueError('Expected finite FP32 [out,3,3,3] weights')
    kernels = weights.astype(float).sum(1).reshape(-1, 9)
    result = np.zeros_like(weights)
    shifts = np.zeros(len(weights))
    losses = []
    for i, w in enumerate(kernels):
        step = np.abs(w).max() / 381
        if step == 0:
            losses.append(0.)
            continue
        target = np.clip(w / step, -381., 381.)
        codes = np.where(_CHOICES, np.ceil(target), np.floor(target))
        candidates = (encode(target, codes) * step).astype(np.float32)
        # Near saturation a fractional residual can move the sole free channel
        # across its rounding boundary. Score the actual re-quantized FP32 values.
        effective = precision_segments.fake_quant_weight(candidates.astype(float)).sum(1)
        feasible = (np.rint(effective / step) == codes).all(1)
        error = np.concatenate((effective, np.broadcast_to(-w, effective.shape)), axis=1)
        loss = np.sum((error @ gram) * error, axis=1)
        loss[~feasible] = np.inf
        best = np.argmin(loss)
        if not np.isfinite(loss[best]):
            raise ValueError('No realizable floor/ceil candidate')
        result[i] = candidates[best].reshape(3, 3, 3)
        shifts[i] = error[best] @ center
        losses.append(max(0., float(loss[best])))
    if not np.allclose(result.astype(float).sum(1).reshape(-1, 9), kernels, rtol=2e-6, atol=1e-7):
        raise ValueError('Changed effective grayscale weights')
    return result, shifts, losses


def sample_patches(paths):
    from quant import pipeline
    rng = np.random.default_rng(0)
    samples = []
    for path in paths:
        x, _, _ = pipeline.PREPROCESS['rtdetr'](path)
        if not (np.array_equal(x[0, 0], x[0, 1]) and np.array_equal(x[0, 1], x[0, 2])):
            raise ValueError('Color calibration input')
        windows = np.lib.stride_tricks.sliding_window_view(np.pad(x[0, 0], 1), (3, 3))[::2, ::2]
        indices = rng.choice(windows.shape[0] * windows.shape[1], size=1024, replace=False)
        samples.append(windows[np.unravel_index(indices, windows.shape[:2])].reshape(-1, 9))
    return np.concatenate(samples)


def calibration_moments(run, export, conv, ref, joint):
    import common
    from quant.build_engine import calibration_images
    attrs = {a.name: list(a.ints) if a.ints else a.i for a in conv.attribute}
    if (attrs.get('strides') != [2, 2] or attrs.get('pads') != [1] * 4
            or attrs.get('dilations', [1, 1]) != [1, 1] or attrs.get('group', 1) != 1):
        raise ValueError('Expected 3x3 stride-2 stem with zero padding of one')
    name = conv.input[0]
    means = ref['input_means'][name]
    if len(means) != 3 or not np.allclose(means, means[0]):
        raise ValueError('Invalid gray stem means')
    paths = calibration_images(common.calibration_list())
    if len(paths) != 500:
        raise ValueError('Expected 500 training calibration images')
    scale = None
    metadata = {'images': 200, 'patches_per_image': 1024, 'seed': 0,
                'calibration_list_sha256': ref['calibration_list_sha256']}
    if joint:
        import json
        base = json.loads((run / 'quant/int8_build.json').read_text())
        if (base['onnx_sha256'] != export['onnx_sha256'] or base['precision'] != 'int8'
                or base['calibration_list_sha256'] != ref['calibration_list_sha256']
                or base['calibration_images'] != 500 or base.get('calib_domain')):
            raise ValueError('Mismatched baseline for quantized input')
        cache = Path(base['calibration_cache'])
        scale = precision_segments.read_calibration_scales(cache.read_text())[name]
        metadata.update(input_scale=scale, input_name=name, cache_sha256=common.sha256(cache))
    gram, center = moments(sample_patches(paths[:200]), mean=means[0], scale=scale)
    return gram, center, metadata

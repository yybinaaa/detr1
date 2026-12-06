#!/usr/bin/env python
"""How sensitive is a run to small changes of its stem weights? FP32 ONNX variants with noisy stem weights (#192).

    python quant/stem_noise.py --exp NEU-R18A --seed 42 --snr-db 30 --draws 3

The INT8 loss of a layer is roughly its sensitivity times the rounding error of its weights (Campos et al. 2023,
docs/papers/122.pdf: Hessian trace x |Q(W) - W|^2). quant/stem_weight_stats.py measures the rounding error; this
measures the sensitivity without labels in the loop: every stem convolution's weights, with a following
BatchNormalization folded in as TensorRT does, get Gaussian noise of the same relative size in every output channel,
std = rms(channel) x 10^(-snr_db / 20), then are unfolded. The same --snr-db for every run means the same relative
perturbation, so the AP it costs compares how sensitive the models are. Everything outside the stem is unchanged.

Writes <run>/quant/stemnoise-<snr>-r<k>.onnx (not archived) and <run>/quant/stem_noise.json (seeds, measured SNR).
Accuracy: evaluate_backend.py --backend onnxruntime --onnx-variant stemnoise-<snr>-r<k> --split test, against
--input-fake-quant none --split test (the same export, no noise).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import common  # noqa: E402
from quant import precision_segments  # noqa: E402
from quant.fp32_verification import require_verified_fp32  # noqa: E402


def channel_noise(w, snr_db, rng):
    """Gaussian noise for w [out, ...]: in every output channel, std = rms of that channel x 10^(-snr/20)."""
    w = np.asarray(w, np.float64)
    rms = np.sqrt((w.reshape(w.shape[0], -1) ** 2).mean(axis=1))
    std = (rms * 10.0 ** (-snr_db / 20.0)).reshape((-1,) + (1,) * (w.ndim - 1))
    return rng.standard_normal(w.shape) * std


def noisy_stem(model, snr_db, seed):
    """A copy of the model with noisy stem weights; returns (model, measured SNR in dB per convolution)."""
    import copy
    from onnx import numpy_helper
    m = copy.deepcopy(model)
    g = m.graph
    inits = {t.name: t for t in g.initializer}
    consumers = {}
    for node in g.node:
        for name in node.input:
            consumers.setdefault(name, []).append(node)
    convs = [n for n in g.node if precision_segments.stage_of(n.name) == 'stem' and n.op_type == 'Conv']
    if len(convs) != 3:
        raise SystemExit(f'expected 3 stem Conv nodes, found {len(convs)}')
    rng = np.random.default_rng(seed)
    measured = {}
    for conv in convs:
        w = numpy_helper.to_array(inits[conv.input[1]]).astype(np.float64)
        bn = [c for c in consumers.get(conv.output[0], []) if c.op_type == 'BatchNormalization']
        k = np.ones((w.shape[0], 1, 1, 1))
        if bn:
            gamma, _, _, var = (numpy_helper.to_array(inits[n]).astype(np.float64) for n in bn[0].input[1:5])
            eps = next((a.f for a in bn[0].attribute if a.name == 'epsilon'), 1e-5)
            k = (gamma / np.sqrt(var + eps)).reshape(-1, 1, 1, 1)
        folded = w * k
        noise = channel_noise(folded, snr_db, rng)
        safe = np.where(k == 0, 1.0, k)
        new = np.where(k == 0, w, (folded + noise) / safe)
        measured[conv.name] = float(10.0 * np.log10(np.sum(folded ** 2) / np.sum(noise ** 2)))
        inits[conv.input[1]].CopyFrom(numpy_helper.from_array(new.astype(np.float32), conv.input[1]))
    return m, measured


def snr_tag(snr_db):
    return f'{snr_db:g}'.replace('.', 'p')


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--exp')
    p.add_argument('--seed', type=int)
    p.add_argument('--run')
    p.add_argument('--snr-db', type=float, nargs='+', default=[30.0])
    p.add_argument('--draws', type=int, default=3)
    a = p.parse_args()
    if a.draws < 1 or any(s <= 0 for s in a.snr_db):
        p.error('--draws must be positive and --snr-db above 0')
    import onnx

    run = common.resolve(a.run) if a.run else common.run_dir(a.exp, a.seed)
    qdir = run / 'quant'
    export = json.loads((qdir / 'export.json').read_text())
    if export['family'] != 'rtdetr' or common.explicit_qat(common.experiment(export['experiment'])):
        raise SystemExit('defined for calibrated RT-DETR (PResNet) exports')
    verification = require_verified_fp32(run, export['onnx'])
    base = onnx.load(export['onnx'])
    variants = []
    for snr in a.snr_db:
        for k in range(a.draws):
            draw_seed = 1000 * k + int(round(snr * 10))  # fixed per draw and level, the same for every run
            model, measured = noisy_stem(base, snr, draw_seed)
            onnx.checker.check_model(model)
            tag = f'stemnoise-{snr_tag(snr)}-r{k}'
            path = qdir / f'{tag}.onnx'
            onnx.save(model, str(path))
            variants.append({'tag': tag, 'snr_db': snr, 'draw': k, 'noise_seed': draw_seed, 'measured_snr_db': measured,
                             'onnx': str(path), 'sha256': common.sha256(path)})
    report = {'experiment': export['experiment'], 'dataset': common.DATASET, 'run': str(run),
              'onnx_sha256': export['onnx_sha256'], 'variants': variants, 'fp32_verification': verification,
              'environment': common.environment_record()}
    common.save_json(qdir / 'stem_noise.json', report)
    print('STEM_NOISE', json.dumps({'experiment': export['experiment'], 'variants': [v['tag'] for v in variants]}),
          flush=True)


if __name__ == '__main__':
    main()

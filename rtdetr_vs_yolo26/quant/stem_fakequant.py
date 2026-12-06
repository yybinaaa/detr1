#!/usr/bin/env python
"""Where does the stem's INT8 error come from? FP32 ONNX variants with only the stem fake-quantized (#187).

    python quant/stem_fakequant.py --exp NEU-KDG18 --seed 42

Writes, next to the run's verified FP32 export (<run>/quant/), one ONNX file per mode, everything outside the
stem left in FP32:

    stemfq-w    stem convolution weights rounded to INT8, per output channel, symmetric, as TensorRT does
                (a Conv followed by BatchNormalization is folded for the rounding, then unfolded)
    stemfq-a    stem activations rounded to INT8 with the plain INT8 engine's entropy scales: the input of every
                stem convolution (the image, the ReLU outputs) and the stem output (MaxPool) that feeds res2
    stemfq-wa   both

and, on the first --sqnr-images calibration images (no labels), the signal-to-quantization-noise ratio in dB,
10 log10(sum x^2 / sum (x - x_q)^2), of the stem output and of all model outputs together, for each mode against
FP32. Accuracy: evaluate_backend.py --backend onnxruntime --onnx-variant stemfq-<mode> [--split test].

    stemfq-wb   (#193) stemfq-w with the stem bias correction of quant/bias_correction.py (E[x] from the first
                --mean-images calibration images of the FP32 model)
    stemfq-wab  (#193) stemfq-wa with the same correction

--weight-bits B (#195, B < 8): the stem weights are rounded to B bits instead of 8 (same per-channel symmetric rule,
2^(B-1) - 1 levels per sign), and the bias correction of the wb/wab modes is computed for that rounding; files are
named stemfq-<mode>-b<B>. A simulation of the weight-rounding dose; activations stay at INT8.

Output: <run>/quant/stemfq-<mode>.onnx (not archived), <run>/quant/<--report> (default stem_fakequant.json).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import common  # noqa: E402
from quant import pipeline  # noqa: E402
from quant import onnx_fakequant  # noqa: E402
from quant import precision_segments  # noqa: E402
from quant.build_engine import calibration_cache_key, calibration_images  # noqa: E402
from quant.fp32_verification import require_verified_fp32  # noqa: E402

MODES = {'w': (True, False), 'a': (False, True), 'wa': (True, True),
         'wb': (True, False), 'wab': (True, True)}  # #193: w / wa plus the stem bias correction (bias_correction.py)
BIAS_CORRECTED = {'wb', 'wab'}


def stem_graph(model, input_name, quant_weights, quant_acts, act_scales, bias_deltas=None, bits=8):
    """A copy of the model with the stem fake-quantized. Returns (model, name of the stem output tensor in it)."""
    import copy
    from onnx import numpy_helper
    m = copy.deepcopy(model)
    g = m.graph
    inits = {t.name: t for t in g.initializer}
    consumers = {}
    for node in g.node:
        for i, name in enumerate(node.input):
            consumers.setdefault(name, []).append((node, i))
    stem_nodes = [n for n in g.node if precision_segments.stage_of(n.name) == 'stem']
    convs = [n for n in stem_nodes if n.op_type == 'Conv']
    pools = [n for n in stem_nodes if n.op_type == 'MaxPool']
    if len(convs) != 3 or len(pools) != 1:
        raise SystemExit(f'expected 3 stem Conv and 1 MaxPool nodes, found {len(convs)} and {len(pools)}')
    stem_output = pools[0].output[0]
    if quant_weights:
        for conv in convs:
            w = numpy_helper.to_array(inits[conv.input[1]]).astype(np.float32)
            bn = [c for c, _ in consumers.get(conv.output[0], []) if c.op_type == 'BatchNormalization']
            if bn:
                gamma, _, _, var = (numpy_helper.to_array(inits[n]) for n in bn[0].input[1:5])
                eps = next((a.f for a in bn[0].attribute if a.name == 'epsilon'), 1e-5)
                k = (gamma / np.sqrt(var + eps)).reshape(-1, 1, 1, 1)
                safe = np.where(k == 0, 1.0, k)
                wq = precision_segments.fake_quant_weight(w * k, bits=bits) / safe
            else:
                wq = precision_segments.fake_quant_weight(w, bits=bits)
            inits[conv.input[1]].CopyFrom(numpy_helper.from_array(wq.astype(np.float32), conv.input[1]))
    if bias_deltas:
        from quant import bias_correction
        bias_correction.apply_deltas(m, bias_deltas)
    if quant_acts:
        targets = [conv.input[0] for conv in convs] + [stem_output]
        missing = [name for name in targets if name not in act_scales]
        if missing:
            raise SystemExit(f'{missing} have no scale in the INT8 calibration cache')
        renamed = onnx_fakequant.insert_activation_fake_quant(m, {name: act_scales[name] for name in targets})
        stem_output = renamed[stem_output]
    if input_name not in {i.name for i in g.input}:
        raise SystemExit('the graph input was renamed')
    return m, stem_output


def with_output(model, name):
    import copy
    from onnx import helper, TensorProto
    m = copy.deepcopy(model)
    if name not in {o.name for o in m.graph.output}:
        m.graph.output.append(helper.make_tensor_value_info(name, TensorProto.FLOAT, None))
    return m


def sqnr_db(ref, test):
    noise = float(np.sum((ref - test) ** 2, dtype=np.float64))
    signal = float(np.sum(ref ** 2, dtype=np.float64))
    return float('inf') if noise == 0 else 10.0 * np.log10(signal / noise)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--exp')
    p.add_argument('--seed', type=int)
    p.add_argument('--run')
    p.add_argument('--modes', nargs='+', choices=sorted(MODES), default=['w', 'a', 'wa'])
    p.add_argument('--sqnr-images', type=int, default=200)
    p.add_argument('--calib-list', default=str(common.calibration_list()))
    p.add_argument('--device', default='cuda')
    p.add_argument('--report', default='stem_fakequant.json',
                   help='output file name in <run>/quant/ (#193: stem_fakequant_bc.json for --modes wb wab)')
    p.add_argument('--mean-images', type=int, default=200, help='calibration images for E[x] of the wb/wab modes')
    p.add_argument('--weight-bits', type=int, default=8, choices=range(2, 9),
                   help='#195: round the stem weights to this many bits (files stemfq-<mode>-b<B> when < 8)')
    a = p.parse_args()
    if not a.report.endswith('.json') or '/' in a.report:
        p.error('--report is a plain .json file name')
    if a.weight_bits != 8 and 'a' in a.modes:
        p.error('--weight-bits changes the weights; mode a (activations only) has none to change')

    import onnx
    import onnxruntime as ort

    fingerprint = common.verify_split()
    run = common.resolve(a.run) if a.run else common.run_dir(a.exp, a.seed)
    qdir = run / 'quant'
    export = json.loads((qdir / 'export.json').read_text())
    if export['family'] != 'rtdetr' or common.explicit_qat(common.experiment(export['experiment'])):
        raise SystemExit('defined for calibrated RT-DETR (PResNet) exports')
    verification = require_verified_fp32(run, export['onnx'])
    cache = qdir / f"int8_calibration_{calibration_cache_key(export, a.calib_list, fingerprint, 'entropy2')}.cache"
    if not cache.exists():
        raise SystemExit(f'{cache} is missing: build the plain INT8 engine first')
    act_scales = precision_segments.read_calibration_scales(cache.read_text())

    base = onnx.load(export['onnx'])
    inits = {t.name for t in base.graph.initializer}
    inputs = [i.name for i in base.graph.input if i.name not in inits]
    if len(inputs) != 1:
        raise SystemExit(f'expected one network input, found {inputs}')
    input_name = inputs[0]
    providers = (['CUDAExecutionProvider', 'CPUExecutionProvider'] if a.device.startswith('cuda')
                 else ['CPUExecutionProvider'])

    _, fp32_stem = stem_graph(base, input_name, False, False, act_scales)
    variants = {'fp32': (with_output(base, fp32_stem), fp32_stem)}
    files = {}
    deltas = None
    if BIAS_CORRECTED & set(a.modes):
        from quant import bias_correction
        deltas = bias_correction.stem_deltas(base, calibration_images(a.calib_list)[:a.mean_images], providers,
                                             a.weight_bits)
    suffix = f'-b{a.weight_bits}' if a.weight_bits != 8 else ''
    for mode in a.modes:
        qw, qa = MODES[mode]
        model, stem_name = stem_graph(base, input_name, qw, qa, act_scales,
                                      deltas if mode in BIAS_CORRECTED else None, a.weight_bits if qw else 8)
        onnx.checker.check_model(model)
        path = qdir / f'stemfq-{mode}{suffix}.onnx'
        onnx.save(model, str(path))
        files[mode] = {'onnx': str(path), 'sha256': common.sha256(path)}
        variants[mode] = (with_output(model, stem_name), stem_name)

    sessions = {k: ort.InferenceSession(m.SerializeToString(), providers=providers) for k, (m, _) in variants.items()}
    out_names = [o.name for o in base.graph.output]
    images = calibration_images(a.calib_list)[:a.sqnr_images]
    sums = {k: {'stem': [0.0, 0.0], 'outputs': [0.0, 0.0]} for k in a.modes}
    for n, path in enumerate(images, 1):
        x, _, _ = pipeline.PREPROCESS['rtdetr'](path)
        results = {}
        for k, (_, stem_name) in variants.items():
            vals = sessions[k].run(out_names + [stem_name], {input_name: x})
            results[k] = (np.concatenate([np.asarray(v, np.float64).ravel() for v in vals[:-1]]),
                          np.asarray(vals[-1], np.float64))
        ref_out, ref_stem = results['fp32']
        for k in a.modes:
            out, stem = results[k]
            sums[k]['stem'][0] += float(np.sum(ref_stem ** 2))
            sums[k]['stem'][1] += float(np.sum((ref_stem - stem) ** 2))
            sums[k]['outputs'][0] += float(np.sum(ref_out ** 2))
            sums[k]['outputs'][1] += float(np.sum((ref_out - out) ** 2))
        if n % 50 == 0:
            print('SQNR', n, len(images), flush=True)
    sqnr = {k: {part: (10.0 * np.log10(s / e) if e > 0 else float('inf')) for part, (s, e) in v.items()}
            for k, v in sums.items()}
    report = {'experiment': export['experiment'], 'dataset': common.DATASET, 'run': str(run),
              'onnx_sha256': export['onnx_sha256'], 'calibration_cache': str(cache),
              'calibration_cache_sha256': common.sha256(cache), 'calibration_list': a.calib_list,
              'sqnr_images': len(images), 'input_size': pipeline.SIZE, 'modes': a.modes, 'files': files,
              'sqnr_db': sqnr, 'providers': sessions['fp32'].get_providers(), 'split_fingerprint': fingerprint,
              'bias_deltas': {k: [float(x) for x in v] for k, v in deltas.items()} if deltas else None,
              'mean_images': a.mean_images if deltas else None, 'weight_bits': a.weight_bits,
              'fp32_verification': verification, 'environment': common.environment_record()}
    common.save_json(qdir / a.report, report)
    print('STEM_FAKEQUANT', json.dumps({'experiment': export['experiment'], 'sqnr_db': sqnr}), flush=True)


if __name__ == '__main__':
    main()

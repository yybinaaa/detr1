"""Where does the fake-quantized R18 student lose accuracy? Diagnostic of the #165 smoke (AP50:95 11.6 after four
updates from KDG18, both in PyTorch and in ONNX Runtime). No training.

    bash rtdetr_vs_yolo26/run.sh qat-probe --run outputs/rtdetr_vs_yolo26/KDG18_s42 \
        --output outputs/rtdetr_vs_yolo26/qat_probe/KDG18_s42

One finished FP32 run with a PTQ engine (#151): its best EMA, the 349 validation images, the unified evaluator,
one configuration after another (qat.py wraps every convolution; inputs per tensor, weights per channel):

  fp32_unfused            the start model as trained (RepVGG branches)              = the run's best (TF32 aside)
  fp32_fused              RepVGG fused, fake quantization off                       fusion
  int8_entropy            all convolutions, input ranges by calibrate() on the 500-image list
  int8_entropy_smoke12    the same, calibrated on the first 12 images (what the #165 smoke did)
  int8_tensorrt_scales    the same, input ranges taken from the PTQ engine's calibration cache
  weights_only            per-channel weights only
  inputs_only             inputs only (entropy ranges)
  int8_entropy_backbone / _encoder / _decoder   only that part quantized
  int8_entropy_no_tf32    int8_entropy with TF32 off (how much rounding flips move AP: the ORT check of #165)

probe.json (every configuration's AP50:95 / AP50 / AP75), ranges.csv (per convolution: observed max, entropy
amax on 500 and on 12 images, the engine's amax), <configuration>/validation_metrics.json.
"""
import argparse
import csv
import json
import time
from pathlib import Path

import torch

import common
import qat
import qat_train

PARTS = ('backbone', 'encoder', 'decoder')
CONFIGS = ('fp32_unfused', 'fp32_fused', 'int8_entropy', 'int8_entropy_smoke12', 'int8_tensorrt_scales',
           'weights_only', 'inputs_only', 'int8_entropy_backbone', 'int8_entropy_encoder', 'int8_entropy_decoder',
           'int8_entropy_no_tf32')


def set_quant(model, *, inputs=True, weights=True, parts=PARTS, amax=None):
    """Fake quantization of the convolutions under `parts` (top-level module names), the rest in FP32."""
    for name, m in zip(qat.quant_names(model), qat.quant_modules(model)):
        m.enabled = name.split('.')[0] in parts
        m.quant_input, m.quant_weight = bool(inputs), bool(weights)
        if amax is not None:
            m.input_amax.fill_(float(amax[name]))


def current_amax(model):
    return {name: float(m.input_amax) for name, m in zip(qat.quant_names(model), qat.quant_modules(model))}


def evaluate_config(out, name, evaluate):
    """One configuration into its own new folder out/<name>: evaluate(folder) -> (COCO stats, images) writes
    validation_predictions.json and validation_metrics.json there (rtdetr_lib.evaluate); the large predictions
    are removed afterwards, the metrics stay."""
    folder = Path(out) / name
    folder.mkdir(parents=True, exist_ok=False)  # rtdetr_lib.evaluate writes into it without creating it (#165)
    started = time.monotonic()
    metrics, n = evaluate(folder)
    (folder / 'validation_predictions.json').unlink(missing_ok=True)
    return {'ap50_95': metrics[0], 'ap50': metrics[1], 'ap75': metrics[2], 'images': n,
            'seconds': round(time.monotonic() - started, 1)}


def ptq_engine_files(run):
    """The calibration cache and ONNX graph of the run's TensorRT INT8 PTQ engine, when both exist."""
    build, export = run / 'quant/int8_build.json', run / 'quant/export.json'
    if not build.exists() or not export.exists():
        return None, None, 'no quant/int8_build.json or quant/export.json'
    record = json.loads(build.read_text())
    cache = Path(record.get('calibration_cache') or '')
    onnx = Path(json.loads(export.read_text()).get('onnx') or '')
    if not cache.is_file() or not onnx.is_file():
        return None, None, f'missing {cache if not cache.is_file() else onnx}'
    if common.sha256(onnx) != record.get('onnx_sha256'):
        return None, None, f'{onnx} is not the graph the INT8 engine was built from (onnx_sha256)'
    return cache, onnx, None


def main():
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('--run', required=True, help='finished FP32 run with a PTQ engine, e.g. KDG18_s42')
    p.add_argument('--weights', default='best', choices=('best', 'last'))
    p.add_argument('--output', required=True)
    p.add_argument('--smoke-calibration', type=int, default=12)
    p.add_argument('--max-val-images', type=int, default=0, help='0 = all 349 (anything else is a dry run)')
    p.add_argument('--configs', nargs='*', choices=CONFIGS, help='a subset (default: all)')
    a = p.parse_args()
    import rtdetr_lib
    weld = rtdetr_lib.weld_train
    run, out = common.resolve(a.run), common.resolve(a.output)
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f'{out} is not empty')
    out.mkdir(parents=True, exist_ok=True)
    wanted = set(a.configs or CONFIGS)

    model, post, args, cfg, exp = rtdetr_lib.build_from_run(run)
    if 'qat' in exp:
        raise SystemExit('qat-probe starts from a finished FP32 run, not a QAT run')
    ck_path = run / ('best.pth' if a.weights == 'best' else 'checkpoint.pth')
    checkpoint = torch.load(ck_path, map_location='cpu', weights_only=False)
    common.load_run_ema(model, checkpoint, exp)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = True  # as qat_train.py and predict_rtdetr.py (cuDNN TF32 default on)
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device('cuda')
    model.to(device).eval()
    size = int(cfg['size'])
    val = rtdetr_lib.ComparisonDataset('val', size, training=False, normalize=False, experiment=exp)
    vloader = torch.utils.data.DataLoader(val, batch_size=cfg['val_batch_size'], shuffle=False,
                                          num_workers=cfg['val_workers'], pin_memory=True, collate_fn=weld.collate)
    report = {'run': str(run), 'experiment': exp['id'], 'seed': cfg['seed'], 'checkpoint': str(ck_path),
              'checkpoint_sha256': common.sha256(ck_path), 'max_val_images': a.max_val_images, 'configs': {},
              'environment': common.environment_record(), 'started': time.time()}

    def save():
        common.save_json(out / 'probe.json', report)

    def evaluate(name):
        if name not in wanted:
            return
        report['configs'][name] = evaluate_config(out, name, lambda folder: rtdetr_lib.evaluate(
            'rtdetr', model, post, vloader, args, folder, a.max_val_images))
        save()
        print('QAT_PROBE', name, f'{report["configs"][name]["ap50_95"] * 100:.2f}', flush=True)

    evaluate('fp32_unfused')
    fused, wrapped = qat.attach(model)
    model.to(device)
    report.update(repvgg_fused=fused, quantized_convolutions=wrapped)
    set_quant(model)
    qat.set_enabled(model, False)
    evaluate('fp32_fused')

    names, list_path = qat_train.calibration_names()
    calib = qat_train.calibration_subset(rtdetr_lib.ComparisonDataset('train', size, False, normalize=False, experiment=exp), names)

    def calibrate(count):
        subset = torch.utils.data.Subset(calib, range(min(count, len(calib))))
        loader = torch.utils.data.DataLoader(subset, batch_size=cfg['val_batch_size'], shuffle=False,
                                             num_workers=cfg['val_workers'], collate_fn=weld.collate)
        summary = qat.calibrate(model, lambda: (x.to(device) for x, _ in loader))
        return summary, current_amax(model)

    small, amax_small = calibrate(a.smoke_calibration)
    full, amax = calibrate(len(calib))
    report['calibration'] = {'list': str(list_path), 'list_sha256': common.sha256(list_path),
                             'images': full['images'], 'smoke_images': small['images']}
    cache, onnx_path, why = ptq_engine_files(run)
    amax_trt, missing = ({}, qat.quant_names(model)) if cache is None else qat.tensorrt_amax(model, cache, onnx_path)
    report['tensorrt_scales'] = {'cache': str(cache) if cache else None, 'onnx': str(onnx_path) if onnx_path else None,
                                 'unavailable': why, 'matched': len(amax_trt), 'missing': missing}
    rows = []
    for name, row, row_small in zip(qat.quant_names(model), full['ranges'], small['ranges']):
        trt = amax_trt.get(name)
        rows.append({'module': name, 'max': row['max'], 'amax_entropy': row['amax'],
                     'clipped_share': row['clipped_share'], 'amax_entropy_smoke': row_small['amax'],
                     'amax_tensorrt': trt, 'entropy_over_tensorrt': row['amax'] / trt if trt else None})
    with open(out / 'ranges.csv', 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    save()

    set_quant(model, amax=amax)
    evaluate('int8_entropy')
    set_quant(model, amax=amax_small)
    evaluate('int8_entropy_smoke12')
    if amax_trt:
        set_quant(model, amax={**amax, **amax_trt})  # convolutions without an engine scale keep the entropy range
        evaluate('int8_tensorrt_scales')
    set_quant(model, inputs=False, amax=amax)
    evaluate('weights_only')
    set_quant(model, weights=False, amax=amax)
    evaluate('inputs_only')
    for part in PARTS:
        set_quant(model, parts=(part,), amax=amax)
        evaluate(f'int8_entropy_{part}')
    set_quant(model, amax=amax)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    evaluate('int8_entropy_no_tf32')
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
    report['status'] = 'complete'
    report['elapsed_seconds'] = round(time.time() - report['started'], 1)
    save()
    print('QAT_PROBE_DONE', json.dumps({k: v['ap50_95'] for k, v in report['configs'].items()}), flush=True)


if __name__ == '__main__':
    main()

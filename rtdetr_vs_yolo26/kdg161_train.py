"""#161 paired training input preflight and FP32 evaluation of the registered EMA milestones."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import tempfile

import common


ARMS = ('KDG161-J0', 'KDG161-J25', 'KDG161-J50')
VIEWS = ('default', 'pil_draft')
STEPS = (0, 1500, 3000)


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def source(exp, run, step):
    if exp == 'KDG18':
        if step is not None or run != common.run_dir('KDG18', 42).resolve():
            raise ValueError('The baseline uses the original KDG18 s42 best EMA')
        path = run / 'best.pth'
        expected = common.experiment(ARMS[0])['weights_sha256']
    else:
        if exp not in ARMS or step not in STEPS:
            raise ValueError('Select a registered arm and successful-update milestone')
        launch = read(run / 'comparison_run.json')
        report = read(run / 'run_report.json')
        if (launch['experiment']['id'] != exp or launch['seed'] != 42 or launch['smoke']
                or report['status'] != 'success' or report['stop_reason'] != 'fixed_updates'
                or report['optimizer_updates'] != 3000):
            raise ValueError('Expected the completed formal 3000-update run')
        receipt = report['jpeg_steps'][str(step)]
        name = f'step_{step:06d}.pth'
        if (receipt['filename'], receipt['optimizer_updates']) != (name, step):
            raise ValueError('EMA receipt identifies another checkpoint')
        path, expected = run / name, receipt['sha256']
    if common.sha256(path) != expected:
        raise ValueError(f'Checkpoint differs from its binding: {path}')
    return path, expected


def reserve_output(output, run):
    path = output.resolve()
    protected = (run, common.DATA_ROOT, common.REPO / 'results', common.run_dir('KDG18', 42),
                 common.run_dir('PA18-B0', 42), common.run_dir('A6', 42))
    if any(path.is_relative_to(p.resolve()) for p in protected):
        raise ValueError('Output lies inside a protected input')
    path.mkdir(parents=True, exist_ok=False)
    return path


def views(exp, step, run, output):
    run = (run or common.run_dir(exp, 42)).resolve()
    checkpoint, digest = source(exp, run, step)
    out = reserve_output(output, run)
    summary = {'experiment': exp, 'seed': 42, 'step': step, 'run': str(run), 'checkpoint': str(checkpoint),
               'checkpoint_sha256': digest, 'views': {}}
    for view in VIEWS:
        pred, metrics = out / f'{view}_predictions.json', out / f'{view}_metrics.json'
        subprocess.run([sys.executable, str(common.HERE / 'predict_rtdetr.py'), '--run', str(run),
                        '--exp', exp, '--seed', '42', '--weights', str(checkpoint), '--batch-size', '1',
                        '--preprocess', view, '--output', str(pred)], check=True)
        subprocess.run([sys.executable, str(common.HERE / 'unified_eval.py'), '--predictions', str(pred),
                        '--output', str(metrics)], check=True)
        predictions, scored = read(pred), read(metrics)
        if (len(set(predictions['ids'])) != 349 or scored['images'] != 349 or
                (predictions['experiment'], predictions['seed'], predictions['checkpoint_sha256'],
                 predictions['preprocess']) != (exp, 42, digest, view)):
            raise ValueError(f'Wrong view prediction identity: {pred}')
        summary['views'][view] = {'predictions': str(pred), 'predictions_sha256': common.sha256(pred),
                                  'metrics': str(metrics), 'metrics_sha256': common.sha256(metrics)}
    common.save_json(out / 'summary.json', {**summary, 'complete': True})


def bind_export(run, view_dir):
    """Publish the exact 3000-step reference consumed by fp32_verification.verify_fp32."""
    run, view_dir = run.resolve(), view_dir.resolve()
    summary = read(view_dir / 'summary.json')
    exp = summary['experiment']
    if (exp not in ARMS or summary['complete'] is not True or summary['step'] != 3000
            or summary['seed'] != 42 or Path(summary['run']).resolve() != run):
        raise ValueError('Expected complete two-view evaluation of this J-arm endpoint')
    checkpoint, digest = source(exp, run, 3000)
    bound = summary['views']['default']
    metrics, pred = view_dir / 'default_metrics.json', view_dir / 'default_predictions.json'
    if (common.sha256(metrics) != bound['metrics_sha256'] or common.sha256(pred) != bound['predictions_sha256']
            or Path(read(metrics)['predictions']).resolve() != pred or summary['checkpoint_sha256'] != digest):
        raise ValueError('Changed PyTorch endpoint reference')
    meta = read(pred)
    if ((meta['preprocess'], meta['experiment'], meta['seed'], meta['checkpoint_sha256'])
            != ('default', exp, 42, digest) or Path(meta['checkpoint']).resolve() != checkpoint):
        raise ValueError('Endpoint prediction identity mismatch')
    destination = run / 'eval/custom_metrics.json'
    destination.parent.mkdir(parents=True, exist_ok=True)
    data = metrics.read_bytes()
    # Publish without overwriting any other evaluation. Retry against identical content is safe.
    with tempfile.NamedTemporaryFile(dir=destination.parent, delete=False) as handle:
        handle.write(data)
        tmp = Path(handle.name)
    try:
        try:
            if os.name == 'nt':
                os.rename(tmp, destination)  # Windows rename refuses to replace an existing destination.
            else:
                os.link(tmp, destination)
        except FileExistsError:
            if destination.read_bytes() != data:
                raise ValueError(f'A different PyTorch reference already exists: {destination}')
    finally:
        tmp.unlink(missing_ok=True)
    print('KDG161_FP32_REFERENCE', destination, flush=True)


def tensor_sha(value):
    return hashlib.sha256(value.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def initial_forward(exp_id, out):
    """Native CPU input/augmentation, main detector, KD teacher and complete criterion before any update."""
    import numpy as np
    import torch
    import rtdetr_lib as lib
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    exp = common.experiment(exp_id)
    cfg_dir, cfg = lib.prepare_config_dir(exp, 42, out, batch_size=6)
    lib.configure(exp, cfg_dir)
    model, criterion, _, args = lib.weld_train.build('rtdetr')
    warm = lib.weld_train.load_coco_weights('rtdetr', model)
    data = lib.ComparisonDataset('train', cfg['size'], True, normalize=False)
    index = next(i for i, item in enumerate(data.images) if data.annotations.get(item['id']))
    # Ignore incidental RNG use during first-time imports and model construction.
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    image, target = data[index]
    view = target.pop('jpeg_view', None)
    if view is not None and bool(view.any()):
        raise ValueError('J0 unexpectedly used a draft view')
    model.train()
    criterion.train()
    with torch.no_grad():
        outputs, extra = lib.weld_train.forward('rtdetr', model, image.unsqueeze(0), [target], args, True)
        losses = lib.weld_train.loss_for('rtdetr', criterion, outputs, [target], extra)
        if not all(torch.isfinite(loss).all() for loss in losses.values()):
            raise ValueError('Nonfinite native zero-step loss')
    return {'student_sha256': warm['sha256'], 'teacher_sha256': exp['distill']['teacher_weights_sha256'],
            'image_id': int(target['image_id']), 'input_sha256': tensor_sha(image),
            'targets': {k: tensor_sha(v) for k, v in target.items()},
            'forward': {k: tensor_sha(outputs[k]) for k in ('pred_boxes', 'pred_logits')},
            'losses': {k: float(v) for k, v in losses.items()}}


def zero(output):
    import torch
    out = reserve_output(output, common.run_dir(ARMS[0], 42))
    common.verify_split()
    torch.set_num_threads(1)
    receipts = {exp: initial_forward(exp, out / exp) for exp in ('PA18-B0', ARMS[0])}
    passed = receipts['PA18-B0'] == receipts[ARMS[0]]
    common.save_json(out / 'zero.json', {'passed': passed, 'device': 'cpu', 'optimizer_updates': 0,
                                        'comparisons': receipts})
    if not passed:
        raise ValueError(f'J0 and B0 differ at zero updates: {out / "zero.json"}')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    modes = p.add_subparsers(dest='mode', required=True)
    modes.add_parser('zero').add_argument('--output', type=Path, required=True)
    v = modes.add_parser('views')
    v.add_argument('--exp', required=True, choices=('KDG18', *ARMS))
    v.add_argument('--step', type=int, choices=STEPS)
    v.add_argument('--run', type=Path)
    v.add_argument('--output', type=Path, required=True)
    bind = modes.add_parser('bind-export')
    bind.add_argument('--run', type=Path, required=True)
    bind.add_argument('--views', type=Path, required=True)
    args = p.parse_args()
    if args.mode == 'zero':
        zero(args.output)
    elif args.mode == 'views':
        views(args.exp, args.step, args.run, args.output)
    else:
        bind_export(args.run, args.views)


if __name__ == '__main__':
    main()

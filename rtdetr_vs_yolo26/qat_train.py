"""INT8 quantization-aware fine-tuning of an R18 run: entries with a `qat` block, started by train_rtdetr.py.

    bash rtdetr_vs_yolo26/run.sh train QAT18-KS --seed 42

1. The student starts from the entry's start weights of the same seed (`weights`: a best EMA, SHA256 pinned per
   seed in qat.start_sha256).
2. qat.attach: RepVGG blocks fused, every convolution fake-quantized (input per tensor, weight per channel, INT8).
3. Input ranges: those of the start run's own TensorRT INT8 PTQ engine (#151: IInt8EntropyCalibrator2 on the 500
   images of quant.calibration_list), read from its calibration cache through the ONNX graph it was built from
   (ptq_ranges), fixed afterwards. Step 0 is therefore the PTQ engine's quantization of the same weights.
4. Fixed budget: qat.updates successful AMP optimizer updates at constant learning rates (qat.lr, qat.lr_backbone),
   effective batch 6, gradient clipping as in training, batch-norm statistics frozen, EMA with the constant decay
   qat.ema_decay started from the start weights (no warm-up). The losses are the entry's: the detection loss, plus
   the query distillation of its `distill` block when it has one (QAT18-KS: the FP32 start model itself).
5. The EMA is evaluated with the unified evaluator at qat.eval_steps with fake quantization on, and at the first and
   last step with it off (drift of the weights themselves): qat_steps.json, qat_eval/. step_<n>.pth at every
   evaluated step after 0. No resume: a failed run is repeated in a new output.

#192: qat.scope 'stem' fake-quantizes only the three stem convolutions (no RepVGG fusion) and qat.scope 'none' none
(the same fine-tuning as a control); both have qat.deploy 'ptq': step_<n>.pth stores the EMA as a plain model
('ema'; the wrapped one as 'ema_qat'), which then goes through evaluate -> export -> ORT check -> calibrated INT8
engine like any run.

The reported number (qat.deploy 'qdq') is the TensorRT INT8 engine of step_<updates>.pth: run.sh evaluate --weights (PyTorch fake
quantization, the reference) -> export -> (no ONNX Runtime check for Q/DQ exports, #165) -> engine
--precision int8 (explicit, the Q/DQ scales; no calibrator) -> quant-eval tensorrt int8.
"""
import copy
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch

import common
import qat


def load_start(model, path, expected_sha):
    """Strict load of the start EMA. experiments.yaml paths are relative to the server root, while run.sh
    starts the trainer inside rtdetr_vs_yolo26/, so resolve before hashing."""
    path = common.resolve(path)
    digest = common.sha256(path)
    if digest != expected_sha:
        raise SystemExit(f'Start checkpoint {path} sha256 {digest} != pinned {expected_sha}')
    checkpoint = torch.load(path, map_location='cpu', weights_only=False)
    state = checkpoint.get('ema') if isinstance(checkpoint, dict) else None
    if not isinstance(state, dict):
        raise SystemExit(f'{path} has no flat EMA state')
    model.load_state_dict(state, strict=True)
    return {'path': str(path), 'sha256': digest, 'epoch': checkpoint.get('epoch'), 'best_ap': checkpoint.get('best_ap')}


def ema_step(optimizer, scaler, model, ema, decay):
    """One AMP optimizer step and a constant-decay EMA update; False when the scaler skipped the step."""
    previous = scaler.get_scale()
    scaler.step(optimizer)
    scaler.update()
    if scaler.get_scale() < previous:
        return False
    with torch.no_grad():
        state = model.state_dict()
        for key, value in ema.state_dict().items():
            if value.is_floating_point():
                value.mul_(decay).add_(state[key].detach(), alpha=1 - decay)
            else:
                value.copy_(state[key])
    return True


def run_updates(model, ema, criterion, loader, optimizer, scaler, *, forward, loss_for, training_loss, args,
                accum, target, decay, clip, device, on_update=None, amp=True):
    """Train until `target` successful optimizer updates. Returns (updates, skipped steps, epochs started).
    on_update(updates, epoch, loss, losses) follows every successful update (tensors, not yet synchronised)."""
    updates = skipped = micro = epoch = 0
    optimizer.zero_grad(set_to_none=True)
    while updates < target:
        for images, targets in loader:
            model.train()
            qat.freeze_bn(model)
            criterion.train()
            images = images.to(device, non_blocking=True)
            targets = [{k: v.to(device, non_blocking=True) for k, v in t.items()} for t in targets]
            with torch.autocast(device_type=device.type, enabled=amp):
                outputs, extra = forward('rtdetr', model, images, targets, args, True)
            losses = loss_for('rtdetr', criterion, outputs, targets, extra)
            loss = training_loss('rtdetr', criterion, losses)
            if not torch.isfinite(loss):
                raise RuntimeError('Non-finite QAT loss')
            scaler.scale(loss / accum).backward()
            micro += 1
            if micro % accum:
                continue
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
            if ema_step(optimizer, scaler, model, ema, decay):
                updates += 1
                if on_update is not None:
                    on_update(updates, epoch, loss.detach(), losses)
            else:
                skipped += 1
            optimizer.zero_grad(set_to_none=True)
            if updates >= target:
                break
        epoch += 1
    return updates, skipped, epoch


def ptq_ranges(model, exp, seed, list_path=None):
    """Input amax of every wrapped convolution from the start run's TensorRT INT8 PTQ engine (quant/int8_build.json,
    quant/export.json of <start>_s<seed>). The engine must have been built from an export of exactly the start
    weights (best EMA), with the registered entropy calibrator and calibration list; every convolution needs a
    range. Returns the calibration record."""
    run = common.run_dir(exp['qat']['start'], seed)
    build_path, export_path = run / 'quant/int8_build.json', run / 'quant/export.json'
    for path in (build_path, export_path):
        if not path.is_file():
            raise SystemExit(f'{path} is missing: QAT takes its input ranges from the start run\'s PTQ engine')
    build, export = json.loads(build_path.read_text()), json.loads(export_path.read_text())
    list_path = Path(list_path) if list_path else common.calibration_list()  # the dataset's list (weld: quant's)
    list_sha = common.sha256(list_path)
    checks = {
        'export of the start weights': export.get('checkpoint_sha256') == exp['weights_sha256'],
        'export of the best EMA': (export.get('weights_selection'), export.get('weights')) == ('best', 'EMA'),
        'engine built from that export': bool(build.get('onnx_sha256')) and
                                         build.get('onnx_sha256') == export.get('onnx_sha256'),
        'entropy calibrator': build.get('calibrator') == 'IInt8EntropyCalibrator2',
        'registered calibration list': build.get('calibration_list_sha256') == list_sha,
    }
    failed = [name for name, ok in checks.items() if not ok]
    if failed:
        raise SystemExit(f'PTQ engine of {run} does not fit this QAT start: {failed}')
    onnx, cache = Path(export['onnx']), Path(build['calibration_cache'])
    if not onnx.is_file() or common.sha256(onnx) != export['onnx_sha256']:
        raise SystemExit(f'{onnx} is missing or is not the exported graph (onnx_sha256)')
    if not cache.is_file():
        raise SystemExit(f'{cache} (the engine\'s calibration cache) is missing')
    found, missing = qat.tensorrt_amax(model, cache, onnx)
    if missing:
        raise SystemExit(f'{len(missing)} convolutions have no range in {cache}, e.g. {missing[:3]}')
    names = qat.quant_names(model)
    for name, m in zip(names, qat.quant_modules(model)):
        m.input_amax.fill_(found[name])
    qat.check_calibrated(model)
    return {'method': 'tensorrt_ptq', 'run': str(run), 'calibrator': build['calibrator'],
            'cache': str(cache), 'cache_sha256': common.sha256(cache), 'onnx': str(onnx),
            'onnx_sha256': export['onnx_sha256'], 'engine_sha256': build.get('engine_sha256'),
            'export_checkpoint_sha256': export['checkpoint_sha256'], 'list': str(list_path), 'list_sha256': list_sha,
            'images': build.get('calibration_images'), 'modules': len(names),
            'ranges': [{'module': n, 'amax': found[n]} for n in names]}


def calibration_subset(dataset, names):
    index = {im['file_name']: i for i, im in enumerate(dataset.images)}
    missing = [n for n in names if n not in index]
    if missing:
        raise SystemExit(f'{len(missing)} calibration images are not in the training split, e.g. {missing[:3]}')
    return torch.utils.data.Subset(dataset, [index[n] for n in names])


def calibration_names(limit=None):
    path = common.repo_path(common.matrix()['quant']['calibration_list'])
    names = [x.strip() for x in path.read_text().splitlines() if x.strip() and not x.startswith('#')]
    if len(names) != len(set(names)):
        raise SystemExit(f'Duplicate names in {path}')
    return (names[:limit] if limit else names), path


def launch(a, exp, smoke, fingerprint, out):
    """train_rtdetr.py hands QAT entries here, inside its launcher lock."""
    import rtdetr_lib
    exp = qat.resolve(exp, a.seed)
    spec = exp['qat']
    if a.resume:
        raise SystemExit('QAT runs do not resume; repeat the run in a new --output')
    if out.exists() and any(not p.name.startswith('.') for p in out.iterdir()):
        raise SystemExit(f'Output {out} is not empty; QAT runs start in a new directory')
    if a.epochs or a.lr_drop or (a.batch_size not in (None, 6)):
        raise SystemExit('QAT runs use the registered budget (qat.updates) and physical batch 6')
    weld = rtdetr_lib.weld_train
    if exp.get('distill'):
        import distill
        distill.check_spec(exp['distill'])
        distill.verify_teacher(exp['distill'])
    cfg = rtdetr_lib.make_config(exp, a.seed)
    target = int(a.max_train_batches) if smoke else spec['updates']
    eval_steps = [0, target] if smoke else list(spec['eval_steps'])
    cfg.update(lr=spec['lr'], lr_backbone=spec['lr_backbone'], ema_decay=spec['ema_decay'], initialization='qat_start',
               early_stop_patience=0, qat={**spec, 'start_sha256': spec['start_sha256'][a.seed],
                                           'updates': target, 'eval_steps': eval_steps})
    cfg['comparison']['weights_rule'] = f'step_{target:06d}.pth EMA after {target} successful QAT updates'
    cfg['comparison']['weights_sha256'] = exp['weights_sha256']
    out.mkdir(parents=True, exist_ok=True)
    cfg_dir, cfg = rtdetr_lib.prepare_config_dir(exp, a.seed, out, config=cfg)
    rtdetr_lib.configure(exp, cfg_dir)
    names = list(common.CLASSES)
    cfg.update(model='rtdetr', classes=names, num_classes=len(names), output=str(out), smoke=smoke,
               dataset_images={s: len(json.loads(common.annotation_path(s).read_text())['images'])
                               for s in ('train', 'val')})
    (out / 'config.json').write_text(json.dumps(cfg, indent=2, ensure_ascii=False))
    common.save_json(out / 'comparison_run.json', {
        'experiment': exp, 'seed': a.seed, 'epochs': cfg['epochs'], 'lr_drop': cfg['lr_drop'],
        'physical_batch': cfg['batch_size'], 'effective_batch': cfg['effective_batch_size'],
        'split_fingerprint': fingerprint, 'split_manifest_sha256': common.split_manifest_sha256(),
        'smoke': smoke, 'environment': common.environment_record(), 'command': sys.argv,
        'resumed_from': None, 'archived_unstarted_attempt': None})
    print('QAT_RUN', json.dumps({'exp': exp['id'], 'seed': a.seed, 'output': str(out), 'updates': target,
                                 'distill': (exp.get('distill') or {}).get('teacher')}), flush=True)

    random.seed(cfg['seed'])
    np.random.seed(cfg['seed'])
    torch.manual_seed(cfg['seed'])
    torch.cuda.manual_seed_all(cfg['seed'])
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = True
    device = torch.device('cuda')
    report = {'status': 'running', 'experiment': exp['id'], 'seed': a.seed, 'started': time.time()}
    started = time.monotonic()
    try:
        model, criterion, post, args = weld.build('rtdetr')
        report['start'] = load_start(model, exp['weights'], exp['weights_sha256'])
        scope, deploy = qat.scope_of(exp), spec.get('deploy', 'qdq')
        fused, wrapped = qat.attach(model, scope)
        report.update(repvgg_fused=fused, quantized_convolutions=wrapped, qat_scope=scope, qat_deploy=deploy)
        model.to(device)
        criterion.to(device)
        size = int(cfg['size'])
        calibration = ptq_ranges(model, exp, a.seed)  # smoke runs too: no calibration pass of their own
        common.save_json(out / 'calibration.json', calibration)
        print('QAT_CALIBRATED', calibration['method'], calibration['modules'], 'convolutions', flush=True)

        ema = copy.deepcopy(model).eval()
        for p in ema.parameters():
            p.requires_grad_(False)
        optimizer = weld.make_optimizer(model, cfg)
        scaler = torch.cuda.amp.GradScaler(enabled=True)
        train = rtdetr_lib.ComparisonDataset('train', size, True, normalize=False)
        val = rtdetr_lib.ComparisonDataset('val', size, False, normalize=False)
        loader = torch.utils.data.DataLoader(train, batch_size=cfg['batch_size'], shuffle=True,
                                             num_workers=cfg['workers'], pin_memory=True, drop_last=True,
                                             persistent_workers=cfg['workers'] > 0, worker_init_fn=weld.seed_worker,
                                             collate_fn=weld.collate)
        vloader = torch.utils.data.DataLoader(val, batch_size=cfg['val_batch_size'], shuffle=False,
                                              num_workers=cfg['val_workers'], pin_memory=True,
                                              collate_fn=weld.collate)
        steps = {}

        def evaluate(step, quantized):
            qat.set_enabled(ema, quantized)
            folder = out / 'qat_eval' / f'step{step:06d}_{"int8" if quantized else "fp32"}'
            folder.mkdir(parents=True, exist_ok=True)
            metrics, n = rtdetr_lib.evaluate('rtdetr', ema, post, vloader, args, folder, a.max_val_images)
            qat.set_enabled(ema, True)
            steps.setdefault(str(step), {})['ap50_95_' + ('int8' if quantized else 'fp32')] = metrics[0]
            steps[str(step)]['val_images'] = n
            common.save_json(out / 'qat_steps.json', steps)
            print('QAT_EVAL', step, 'int8' if quantized else 'fp32', f'{metrics[0] * 100:.2f}', flush=True)

        evaluate(0, True)
        evaluate(0, False)
        log = []

        def on_update(updates, epoch, loss, parts):
            if updates % 50 == 0 or updates == target:
                row = {'updates': updates, 'epoch': epoch, 'loss': float(loss),
                       **{k: float(v.detach()) for k, v in parts.items()
                          if k.startswith('loss_kd') or k in ('loss_vfl', 'loss_bbox', 'loss_giou')}}
                log.append(row)
                print('QAT_TRAIN', json.dumps(row), flush=True)
            if updates in eval_steps:
                checkpoint = {'model': model.state_dict(), 'ema': ema.state_dict(), 'epoch': epoch,
                              'updates': updates, 'config': cfg, 'experiment': exp['id'], 'seed': a.seed}
                if deploy == 'ptq':  # #192: export, ORT check and PTQ read 'ema' as a plain model
                    checkpoint.update(ema=qat.plain_state(ema, ema.state_dict()), ema_qat=ema.state_dict())
                path = out / f'step_{updates:06d}.pth'
                torch.save(checkpoint, path)
                steps.setdefault(str(updates), {}).update(checkpoint=str(path), checkpoint_sha256=common.sha256(path))
                evaluate(updates, True)
                if updates == target:
                    evaluate(updates, False)

        updates, skipped, epochs = run_updates(
            model, ema, criterion, loader, optimizer, scaler, forward=weld.forward, loss_for=weld.loss_for,
            training_loss=weld.training_loss, args=args, accum=cfg['effective_batch_size'] // cfg['batch_size'],
            target=target, decay=spec['ema_decay'], clip=cfg['clip_max_norm'], device=device, on_update=on_update)
        (out / 'qat_train_log.json').write_text(json.dumps(log, indent=2))
        report.update(status='success', optimizer_updates=updates, skipped_amp_steps=skipped, epochs_started=epochs,
                      endpoint=f'step_{target:06d}.pth', steps=steps)
    except BaseException as e:
        import traceback
        report.update(status='failed', error=repr(e), traceback=traceback.format_exc())
        raise
    finally:
        report.update(elapsed_seconds=time.monotonic() - started,
                      peak_allocated_mib=torch.cuda.max_memory_allocated() / 2 ** 20 if torch.cuda.is_available() else None)
        common.save_json(out / 'run_report.json', report)
        print('RUN_REPORT', json.dumps({k: v for k, v in report.items() if k not in ('traceback', 'steps')}), flush=True)

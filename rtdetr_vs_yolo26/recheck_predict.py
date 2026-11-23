#!/usr/bin/env python
"""GPU passes of the re-check probe (recheck_core.py): whole-image predictions, a training-free larger-input
pass, the historical V4E pipeline and CR re-checks of weak regions, for one finished run.

    bash rtdetr_vs_yolo26/run.sh recheck predict --exp KDG18 --seed 42 --weights best --output OUT
    bash rtdetr_vs_yolo26/run.sh recheck predict --exp A3 --seed 42 --weights best --output OUT --modes base,v4e

Modes (default: every mode the family supports):
  base   whole image at the training size; the CR base list, and must reproduce <run>/eval/<weights>_metrics.json
  s1600  RT-DETR only: whole image at --large-size without retraining (dynamic position embedding/anchors,
         as predict_rtdetr.py --size); recheck_eval.py also fuses it with base (TTA)
  cr     every preset under cr.presets of --config, re-checking the base list; all re-check boxes are kept so
         recheck_eval.py can derive each fusion / region count / scale subset without the GPU
  v4e    the historical pipeline (square 1024 tiles + whole image, re-slicing, weak-region re-check), stage
         lists with and without the 0.18 cut

Inference follows the run's own preprocessing: RT-DETR crops are stretched to the square training canvas with
PIL bilinear resizing (as the validation loader), YOLO26 crops go through Ultralytics' letterbox at the training
size (conf 0.001, max_det 300, default end-to-end head, as predict_yolo.py). Every detector call is batch 1 and
timed, so per-crop costs are comparable between variants.

Output OUT/<run dir name>_<weights>/ (the directory must not exist):
  manifest.json  run, checkpoint SHA-256, resolved config, split fingerprint, reference metrics, timing summary
  raw.npz        base / s1600 rows (image_id, x1, y1, x2, y2, score, class), V4E stages (top 300 per image,
                 plus the view id), per CR preset the member region of every base row, regions, views and
                 re-check boxes
  trace.json     per image: seconds and crops per pass, regions and views per preset, V4E trace
Boxes are original-image pixels; class is the index in common.CLASSES.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np

import common
import recheck_core

HERE = Path(__file__).resolve().parent
DEFAULT_CONFIG = HERE / 'configs/recheck.yaml'
MODES = ('base', 's1600', 'cr', 'v4e')
TOP = 300


class RtdetrDetector:
    """RT-DETR as a recheck_core detector: RGB crops in, (N, 6) arrays in crop pixels out."""

    def __init__(self, model, post, size, train_size, device, num_classes):
        self.model, self.post, self.size, self.device = model, post, size, device
        self.train_size, self.num_classes = train_size, num_classes

    def _forward(self, x):
        enc, dec = self.model.encoder, self.model.decoder
        if self.size == self.train_size:
            return self.model(x)
        # The cached position embedding / anchors fit the training size only; build them for this input.
        saved = enc.eval_spatial_size, dec.eval_spatial_size
        enc.eval_spatial_size = dec.eval_spatial_size = None
        try:
            return self.model(x)
        finally:
            enc.eval_spatial_size, dec.eval_spatial_size = saved

    def __call__(self, crops):
        import torch
        import torchvision.transforms.functional as TF
        from PIL import Image
        import rtdetr_lib
        ims = [TF.to_tensor(Image.fromarray(np.ascontiguousarray(c)).resize((self.size, self.size),
                                                                             Image.Resampling.BILINEAR))
               for c in crops]
        targets = [{'image_id': torch.tensor(i), 'orig_size': torch.tensor([c.shape[0], c.shape[1]])}
                   for i, c in enumerate(crops)]
        with torch.inference_mode():
            outputs = self._forward(torch.stack(ims).to(self.device))
            dets = rtdetr_lib.postprocess_batch(self.post, outputs, targets, self.size, self.num_classes)
        rows = [[] for _ in crops]
        for d in dets:
            x, y, w, h = d['bbox']
            rows[d['image_id']].append([x, y, x + w, y + h, d['score'], d['category_id']])
        return [np.asarray(r, dtype=float).reshape(-1, 6) for r in rows]


class YoloDetector:
    """Ultralytics YOLO26 as a recheck_core detector: BGR crops in, (N, 6) arrays in crop pixels out."""

    def __init__(self, weights, size, device):
        from ultralytics import YOLO
        self.model = YOLO(str(weights))
        names = [self.model.names[k] for k in sorted(self.model.names)]
        if names != common.CLASSES:
            raise SystemExit(f'Checkpoint classes {names} != {common.CLASSES}')
        self.kw = dict(imgsz=size, rect=False, half=False, conf=0.001, max_det=300, device=device,
                       verbose=False, save=False)

    def __call__(self, crops):
        out = []
        for crop in crops:
            r = next(iter(self.model.predict(source=np.ascontiguousarray(crop), batch=1, **self.kw)))
            if r.boxes is None or len(r.boxes) == 0:
                out.append(np.zeros((0, 6)))
                continue
            out.append(np.concatenate([r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy()[:, None],
                                       r.boxes.cls.cpu().numpy()[:, None]], axis=1))
        return out


def load_config(path):
    cfg = common.load_yaml(path)
    presets = {}
    for name, preset in cfg['cr']['presets'].items():
        resolved = recheck_core.merged(recheck_core.CR_DEFAULTS, {**cfg['cr'].get('shared', {}), **preset})
        presets[name] = recheck_core.check_cr(resolved)
    return {'v4e': recheck_core.merged(recheck_core.V4E_DEFAULTS, cfg.get('v4e')), 'cr': presets,
            'large_size': int(cfg.get('large_size', 1600)), 'raw': cfg}


def top_per_image(rows, limit=TOP):
    """rows (N, >= 6) of one image -> the `limit` highest-scoring rows (unified_eval keeps no more)."""
    return rows[np.argsort(-rows[:, 4], kind='stable')[:limit]]


def with_image(image_id, rows):
    rows = np.asarray(rows, dtype=float)
    return np.concatenate([np.full((len(rows), 1), float(image_id)), rows], axis=1)


def reference_metrics(run, weights):
    path = run / 'eval' / f'{weights}_metrics.json'
    if not path.exists():
        return None
    m = json.loads(path.read_text())
    return {'path': str(path), 'ap50_95': m.get('ap50_95'), 'ap50': m.get('ap50')}


def build_rtdetr(run, weights, device):
    import torch
    import rtdetr_lib
    model, post, args, cfg, exp = rtdetr_lib.build_from_run(run)
    ck_path = {'last': run / 'checkpoint.pth', 'best': run / 'best.pth'}.get(weights, Path(weights))
    ck = torch.load(ck_path, map_location='cpu')
    if ck.get('evaluation_pending'):
        raise SystemExit(f'{ck_path} was saved before its epoch was validated; resume the run first')
    model.load_state_dict(ck['ema'], strict=True)
    if exp['resize'] != 'stretch':
        raise SystemExit('the re-check probe is implemented for stretch RT-DETR runs')
    model = model.to(device).eval()
    return model, post['bbox'].to(device), args.num_classes, int(cfg['size']), cfg, exp, ck_path


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--exp')
    p.add_argument('--seed', type=int)
    p.add_argument('--run', help='run directory instead of --exp/--seed')
    p.add_argument('--weights', default='best', help='best | last')
    p.add_argument('--output', required=True, help='probe directory; OUT/<run>_<weights>/ must not exist')
    p.add_argument('--modes', default=None, help=f'comma-separated subset of {",".join(MODES)}')
    p.add_argument('--config', default=str(DEFAULT_CONFIG))
    p.add_argument('--device', default=None)
    p.add_argument('--limit', type=int, help='first N validation images (smoke run; not for reporting)')
    a = p.parse_args()
    if a.weights not in ('best', 'last'):
        raise SystemExit('--weights must be best or last')
    if not a.run and (a.exp is None or a.seed is None):
        raise SystemExit('give --exp and --seed, or --run')
    fingerprint = common.verify_split(allow_unfrozen=bool(a.limit))
    run = common.resolve(a.run) if a.run else common.run_dir(a.exp, a.seed)
    run_cfg = json.loads((run / 'config.json').read_text()) if (run / 'config.json').exists() else {}
    exp_id = a.exp or run_cfg.get('comparison', {}).get('experiment')
    exp = common.experiment(exp_id)
    family = exp['family']
    modes = tuple(a.modes.split(',')) if a.modes else (MODES if family == 'rtdetr' else ('base', 'cr', 'v4e'))
    unknown = set(modes) - set(MODES)
    if unknown:
        raise SystemExit(f'unknown --modes {sorted(unknown)}')
    if 'cr' in modes and 'base' not in modes:
        raise SystemExit('--modes cr needs base (the re-check starts from the whole-image list)')
    if family != 'rtdetr' and 's1600' in modes:
        raise SystemExit('s1600 is implemented for RT-DETR runs only')
    cfg = load_config(a.config)
    out = common.resolve(a.output) / f'{run.name}_{a.weights}'
    if out.exists():
        raise SystemExit(f'{out} exists; use a new --output or remove the old probe yourself')

    if family == 'rtdetr':
        from PIL import Image
        import torch
        device = a.device or ('cuda' if torch.cuda.is_available() else 'cpu')
        model, post, num_classes, train_size, cfg_run, exp_run, ck_path = build_rtdetr(run, a.weights, device)
        if a.seed is not None and a.seed != cfg_run['seed']:
            raise SystemExit('Requested seed differs from the run metadata')
        detector = RtdetrDetector(model, post, train_size, train_size, device, num_classes)
        large = RtdetrDetector(model, post, cfg['large_size'], train_size, device, num_classes) \
            if 's1600' in modes else None
        if large is not None and cfg['large_size'] % 32:
            raise SystemExit('large_size must be a multiple of 32')
        device_name = torch.cuda.get_device_name() if str(device).startswith('cuda') else 'cpu'

        def load(path):
            with Image.open(path) as src:
                return np.asarray(src.convert('RGB'))
    else:
        device = a.device or '0'
        ck_path = run / 'weights' / f'{a.weights}.pt'
        if not ck_path.exists():
            raise SystemExit(f'Missing {ck_path}')
        train_size = common.INPUT_SIZE
        detector, large = YoloDetector(ck_path, train_size, device), None
        device_name = f'ultralytics device {device}'

        import cv2  # YOLO reads images with OpenCV (BGR), as Ultralytics does for predict_yolo.py

        def load(path):
            image = cv2.imread(str(path))
            if image is None:
                raise SystemExit(f'cannot read {path}')
            return image

    gt = json.loads(common.annotation_path('val').read_text())
    images = sorted(gt['images'], key=lambda x: x['id'])[:a.limit]
    started = time.time()
    arrays = {'base': [], 's1600': []}
    arrays.update({f'v4e__{s}': [] for s in recheck_core.V4E_STAGES})
    for name in cfg['cr']:
        arrays.update({f'cr__{name}__{k}': [] for k in ('member', 'regions', 'views', 'recheck')})
    traces = []
    for n, info in enumerate(images, 1):
        path = common.DATA_ROOT / 'images/val' / info['file_name']
        image = load(path)
        if image.shape[:2] != (info['height'], info['width']):
            raise SystemExit(f'{path} decodes to {image.shape[:2]}, COCO says {(info["height"], info["width"])}')
        trace = {'image_id': info['id'], 'file_name': info['file_name']}
        base = None
        if 'base' in modes:
            t0 = time.perf_counter()
            base = top_per_image(detector([image])[0])
            trace['base'] = {'seconds': round(time.perf_counter() - t0, 4), 'crops': 1, 'boxes': int(len(base))}
            arrays['base'].append(with_image(info['id'], base))
        if large is not None:
            t0 = time.perf_counter()
            big = top_per_image(large([image])[0])
            trace['s1600'] = {'seconds': round(time.perf_counter() - t0, 4), 'crops': 1, 'boxes': int(len(big))}
            arrays['s1600'].append(with_image(info['id'], big))
        if 'cr' in modes:
            trace['cr'] = {}
            for name, preset in cfg['cr'].items():
                res, tr = recheck_core.run_cr(detector, image, base, preset)
                trace['cr'][name] = tr
                arrays[f'cr__{name}__member'].append(res['member_region'])
                arrays[f'cr__{name}__regions'].append(with_image(info['id'], res['regions']))
                arrays[f'cr__{name}__views'].append(with_image(info['id'], res['views']))
                arrays[f'cr__{name}__recheck'].append(with_image(info['id'], res['recheck']))
        if 'v4e' in modes:
            t0 = time.perf_counter()
            stages, tr = recheck_core.run_v4e(detector, image, cfg['v4e'])
            tr.pop('views')  # the per-view list is long; counts and timing stay
            trace['v4e'] = {**tr, 'seconds': round(time.perf_counter() - t0, 4)}
            for stage, rows in stages.items():
                arrays[f'v4e__{stage}'].append(with_image(info['id'], top_per_image(rows)))
        traces.append(trace)
        if n % 20 == 0 or n == len(images):
            print('RECHECK', n, len(images), f'{(time.time() - started) / n:.2f}s/img', flush=True)

    out.mkdir(parents=True)
    packed = {'image_ids': np.asarray([info['id'] for info in images], dtype=np.int64)}
    for key, parts in arrays.items():
        if not parts:
            continue
        if key.endswith('__member'):
            packed[key] = np.concatenate(parts).astype(np.int64)
        else:
            width = 8 if key.startswith('v4e__') or key.endswith('__recheck') or key.endswith('__views') else \
                (6 if key.endswith('__regions') else 7)
            packed[key] = np.concatenate([np.asarray(x, dtype=float).reshape(-1, width) for x in parts])
    np.savez_compressed(out / 'raw.npz', **packed)
    (out / 'trace.json').write_text(json.dumps(traces))

    def mean(values):
        return round(float(np.mean(values)), 4) if values else None
    timing = {'base_seconds': mean([t['base']['seconds'] for t in traces if 'base' in t]),
              's1600_seconds': mean([t['s1600']['seconds'] for t in traces if 's1600' in t]),
              'v4e_seconds': mean([t['v4e']['seconds'] for t in traces if 'v4e' in t])}
    if 'cr' in modes:
        timing['cr'] = {}
        for name in cfg['cr']:
            crops = sum(t['cr'][name]['timing']['crops'].get('cr', 0) for t in traces)
            secs = sum(t['cr'][name]['timing']['seconds'].get('cr', 0.0) for t in traces)
            timing['cr'][name] = {'crops': crops, 'seconds_per_crop': round(secs / crops, 4) if crops else None,
                                  'regions_per_image': mean([t['cr'][name]['regions'] for t in traces])}
    if 'v4e' in modes:
        timing['v4e_views_per_image'] = mean([sum(c for c in t['v4e']['timing']['crops'].values()) for t in traces])
    manifest = {
        'run': str(run), 'run_name': run.name, 'experiment': exp['id'], 'family': family,
        'seed': run_cfg.get('seed', a.seed), 'weights': a.weights, 'checkpoint': str(ck_path),
        'checkpoint_sha256': common.sha256(ck_path), 'train_size': train_size,
        'large_size': cfg['large_size'] if large is not None else None, 'modes': list(modes),
        'config': {'path': str(a.config), 'sha256': common.sha256(a.config), 'v4e': cfg['v4e'], 'cr': cfg['cr']},
        'reference': reference_metrics(run, a.weights), 'images': len(images), 'limit': a.limit,
        'split_fingerprint': fingerprint, 'split_manifest_sha256': common.split_manifest_sha256(),
        'device': device_name, 'batch': 1, 'timing': timing, 'elapsed_seconds': round(time.time() - started, 1),
        'columns': {'base': 'image_id x1 y1 x2 y2 score class', 'v4e': 'image_id x1 y1 x2 y2 score class view',
                    'cr_member': 'region index of every base row (-1: none), base row order',
                    'cr_regions': 'image_id priority cx cy class max_score',
                    'cr_views': 'image_id view region scale x0 y0 w h',
                    'cr_recheck': 'image_id x1 y1 x2 y2 score class view'},
    }
    common.save_json(out / 'manifest.json', manifest)
    print('RECHECK_DONE', out, json.dumps(timing), flush=True)


if __name__ == '__main__':
    main()

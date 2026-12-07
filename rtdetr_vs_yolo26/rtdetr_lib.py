"""RT-DETR pieces for the comparison: resize/augmentation variants, COCO export and model setup.

The training loop itself is the existing benchmarks/weld_only/train.py. This module only swaps in
the parts the design document changes:
  * A6  official augmentation: RandomZoomOut + RandomIoUCrop(p=0.8) before the A1 pipeline;
  * B2  letterbox: keep aspect ratio, pad to 1280x1280, and undo the padding in post-processing;
  * per-run model config, COCO weights and the unified evaluator;
  * distillation entries: a frozen teacher's losses added to the training step (distill.py).
"""
import hashlib
import json
import math
import random
import shutil
import sys
from pathlib import Path

import torch
import yaml
from torch.utils.data import DataLoader as TorchDataLoader
from PIL import Image
from torchvision.transforms import functional as TF

import common
import resume_guard

sys.path.insert(0, str(common.REPO / 'benchmarks/weld_only'))
import train as weld_train  # noqa: E402  (existing six-class trainer)
_base_preflight_output = weld_train.preflight_output

weld_train.ROOT = common.ROOT
weld_train.DATA_ROOT = common.DATA_ROOT
weld_train.EXPECTED_NAMES = list(common.CLASSES)  # the active dataset's classes (common.DATASETS)
_base_build = weld_train.build


def build_with_extra_losses(name):
    """train.build, after registering criteria and decoders that live in this folder (C1's MALSetCriterion,
    N1/N2's NWDSetCriterion and NWDHungarianMatcher, SQ1-SQ5's StaticQueryTransformer) with the rtdetr_pytorch
    config system; native configs that keep SetCriterion and RTDETRTransformer are unaffected."""
    if name == 'rtdetr':
        sys.path.insert(0, str(weld_train.ROOT / 'rtdetr_pytorch'))
        import mal_criterion  # noqa: F401  (registers MALSetCriterion once)
        import nwd_criterion  # noqa: F401  (registers NWDSetCriterion, NWDHungarianMatcher once)
        import static_query  # noqa: F401  (registers StaticQueryTransformer once)
    return _base_build(name)


weld_train.build = build_with_extra_losses
_base_forward = weld_train.forward
_base_loss_for = weld_train.loss_for
SCORE_THRESHOLD = 0.001
MAX_DETECTIONS = 300
PAD_VALUE = 114


def letterbox_geometry(w, h, size):
    """Same arithmetic as Ultralytics LetterBox(center=True): scale long side, centre the padding."""
    r = min(size / w, size / h)
    nw, nh = int(round(w * r)), int(round(h * r))
    padx = int(round((size - nw) / 2 - 0.1))
    pady = int(round((size - nh) / 2 - 0.1))
    return nw, nh, padx, pady


def stretch_meta(w, h, size):
    """[sx, sy, padx, pady] mapping original pixels to the network canvas."""
    return [size / w, size / h, 0.0, 0.0]


def canvas_to_original(boxes_xyxy, meta, w, h):
    """Undo resize (+ padding). boxes_xyxy are canvas pixels; returns clipped original pixels."""
    sx, sy, padx, pady = [float(v) for v in meta]
    out = boxes_xyxy.clone().float()
    out[:, 0::2] = (out[:, 0::2] - padx) / sx
    out[:, 1::2] = (out[:, 1::2] - pady) / sy
    out[:, 0::2] = out[:, 0::2].clamp(0, w)
    out[:, 1::2] = out[:, 1::2].clamp(0, h)
    return out


def detections_to_coco(image_id, boxes_xyxy, scores, labels, num_classes):
    """Original-pixel xyxy detections -> COCO results (score >= 0.001, top 300)."""
    boxes_xyxy = boxes_xyxy.detach().float().cpu()
    scores = scores.detach().float().cpu()
    labels = labels.detach().cpu()
    keep = scores >= SCORE_THRESHOLD
    boxes_xyxy, scores, labels = boxes_xyxy[keep], scores[keep], labels[keep]
    order = scores.argsort(descending=True)[:MAX_DETECTIONS]
    boxes_xyxy, scores, labels = boxes_xyxy[order], scores[order], labels[order]
    assert torch.isfinite(boxes_xyxy).all() and torch.isfinite(scores).all()
    assert ((labels >= 0) & (labels < num_classes)).all()
    wh = boxes_xyxy[:, 2:] - boxes_xyxy[:, :2]
    return [{'image_id': int(image_id), 'category_id': int(label),
             'bbox': [float(b[0]), float(b[1]), float(d[0]), float(d[1])], 'score': float(score)}
            for b, d, score, label in zip(boxes_xyxy, wh, scores, labels)]


def postprocess_batch(post, outputs, targets, size, num_classes):
    """RTDETRPostProcessor on the canvas, then map every image back to original coordinates."""
    canvas = torch.tensor([[size, size]], device=outputs['pred_boxes'].device).repeat(len(targets), 1)
    detections = post(weld_train.as_float(outputs), canvas)
    results = []
    for target, pred in zip(targets, detections):
        h, w = [int(v) for v in target['orig_size']]
        meta = target['letterbox'].tolist() if 'letterbox' in target else stretch_meta(w, h, size)
        boxes = canvas_to_original(pred['boxes'], meta, w, h)
        results.extend(detections_to_coco(int(target['image_id']), boxes, pred['scores'], pred['labels'], num_classes))
    return results


class ComparisonDataset(weld_train.WeldDataset):
    """WeldDataset with the resize/augment variant of the current experiment.

    resize=stretch + augment=native returns exactly WeldDataset's samples (A1, A2).
    """
    resize_mode = 'stretch'
    augment_mode = 'native'
    jpeg_draft_probability = None
    epoch = 0

    def __init__(self, split, size, training, normalize=True):
        super().__init__(split, size, training, normalize)
        self._official = official_ops() if training and self.augment_mode == 'official' else None

    def __getitem__(self, index):
        official = self.training and self.augment_mode == 'official'
        assert not (official and self.resize_mode == 'letterbox'), 'official augmentation is defined for stretch only'
        if self.resize_mode == 'stretch' and not official:
            return super().__getitem__(index)
        info = self.images[index]
        w, h = info['width'], info['height']
        draft = False
        with Image.open(self.root / info['file_name']) as src:
            if src.size != (w, h):
                raise ValueError(f"{info['file_name']}: image {src.size} != annotation {(w, h)}")
            if official and self.jpeg_draft_probability is not None:
                from kdg161_views import select_draft
                draft = src.format == 'JPEG' and select_draft(42, self.epoch, info['id'], self.jpeg_draft_probability)
                if draft:
                    src.draft('RGB', (self.size, self.size))
            im = src.convert('RGB')
        anns = self.annotations.get(info['id'], [])
        boxes = torch.tensor([a['bbox'] for a in anns], dtype=torch.float32).reshape(-1, 4)
        boxes[:, 2:] += boxes[:, :2]  # xyxy, original pixels
        dw, dh = im.size
        if (dw, dh) != (w, h):
            boxes *= torch.tensor([dw / w, dh / h] * 2)
        labels = torch.tensor([a['category_id'] for a in anns], dtype=torch.int64)
        if official:
            # Keep the aspect ratio while shrinking so IoUCrop's aspect constraints see the real
            # geometry, but avoid zooming out 5712x4284 originals by up to 4x at full resolution.
            r = self.size / max(w, h)
            if r < 1:
                im = im.resize((int(round(w * r)), int(round(h * r))), Image.Resampling.BILINEAR)
                boxes *= torch.tensor([im.size[0] / dw, im.size[1] / dh] * 2)
            im, boxes, labels = self._official(im, boxes, labels)
        cw, ch = im.size
        if self.resize_mode == 'letterbox':
            nw, nh, padx, pady = letterbox_geometry(cw, ch, self.size)
            canvas = Image.new('RGB', (self.size, self.size), (PAD_VALUE,) * 3)
            canvas.paste(im.resize((nw, nh), Image.Resampling.BILINEAR), (padx, pady))
            im = canvas
            meta = [nw / cw, nh / ch, float(padx), float(pady)]
        else:
            im = im.resize((self.size, self.size), Image.Resampling.BILINEAR)
            meta = stretch_meta(cw, ch, self.size)
        sx, sy, padx, pady = meta
        boxes = boxes * torch.tensor([sx, sy, sx, sy]) + torch.tensor([padx, pady, padx, pady])
        boxes = boxes / self.size
        boxes = torch.cat([(boxes[:, :2] + boxes[:, 2:]) / 2, boxes[:, 2:] - boxes[:, :2]], 1)  # cxcywh
        if self.training:
            im = self.photo(im)
            if random.random() < 0.5:
                im = TF.hflip(im)
                boxes[:, 0] = 1 - boxes[:, 0]
        image = TF.to_tensor(im)
        if self.normalize:
            image = TF.normalize(image, [0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        target = {'boxes': boxes, 'labels': labels,
                  'image_id': torch.tensor(info['id']), 'orig_size': torch.tensor([h, w]),
                  'size': torch.tensor([self.size, self.size]),
                  'area': boxes[:, 2] * boxes[:, 3] * self.size ** 2,  # canvas pixels; unused by the loss
                  'iscrowd': torch.zeros(len(boxes), dtype=torch.int64) if official else
                             torch.tensor([a.get('iscrowd', 0) for a in anns], dtype=torch.int64)}
        if self.resize_mode == 'letterbox':
            target['letterbox'] = torch.tensor(meta, dtype=torch.float32)  # undone in postprocess_batch
        if official and self.jpeg_draft_probability is not None:
            target['jpeg_view'] = torch.tensor([int(draft), int((dw, dh) != (w, h))])
        return image, target


def official_ops():
    """RandomZoomOut(fill=0) -> RandomIoUCrop(p=0.8) -> SanitizeBoundingBox(min_size=1), as in
    rtdetr_pytorch/configs/rtdetr/include/dataloader.yml (torchvision 0.15 transforms.v2)."""
    sys.path.insert(0, str(common.ROOT / 'rtdetr_pytorch'))
    import torchvision.transforms.v2 as T
    from torchvision import datapoints
    from src.data.transforms import RandomIoUCrop
    zoom = T.RandomZoomOut(fill=0)
    crop = RandomIoUCrop(p=0.8)
    sanitize = T.SanitizeBoundingBox(min_size=1)

    def apply(im, boxes, labels):
        if not len(boxes):
            return im, boxes, labels  # IoU crop needs at least one box to sample against
        target = {'boxes': datapoints.BoundingBox(boxes, format=datapoints.BoundingBoxFormat.XYXY,
                                                  spatial_size=(im.size[1], im.size[0])),
                  'labels': labels}
        im, target = zoom(im, target)
        im, target = crop(im, target)
        im, target = sanitize(im, target)
        return im, torch.as_tensor(target['boxes']).float().reshape(-1, 4), target['labels']
    return apply


def evaluate(name, model, post, loader, args, out, max_images):
    """Replacement for train.evaluate: same loop, predictions mapped back through the run's resize
    and scored by the unified evaluator (doc 3.4)."""
    model.eval()
    results, ids = [], []
    size = loader.dataset.size if hasattr(loader.dataset, 'size') else loader.dataset.dataset.size
    with torch.inference_mode():
        for step, (images, targets) in enumerate(loader):
            if max_images and len(ids) >= max_images:
                break
            if max_images and len(ids) + len(targets) > max_images:
                keep = max_images - len(ids)
                images, targets = images[:keep], targets[:keep]
            device = next(model.parameters()).device
            images = images.to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, enabled=False):
                outputs, _ = weld_train.forward(name, model, images, None, args, False)
            results.extend(postprocess_batch(post['bbox'], outputs, targets, size, args.num_classes))
            ids.extend(int(t['image_id']) for t in targets)
            if step % 25 == 0:
                print('VALIDATION', len(ids), flush=True)
    assert ids and len(ids) == len(set(ids))
    prediction_path = Path(out) / 'validation_predictions.json'
    prediction_path.write_text(json.dumps({'ids': ids, 'results': results}))
    metric_path = Path(out) / 'validation_metrics.json'
    from coco_eval_runner import run_metrics
    command = [sys.executable, str(common.HERE / 'unified_eval.py'), '--predictions', str(prediction_path),
               '--output', str(metric_path), '--fast']
    evaluation = run_metrics(prediction_path, metric_path, len(ids), command=command)
    return evaluation['metrics'], len(ids)


STATIC_PREFIX = 'decoder.static_query.'


def static_init_source(exp):
    """static_init teacher (KDG18-SQ1TI): the student's static queries start from the distillation teacher's
    (its pinned seed-42 best checkpoint) instead of their own initialisation. Returns the distill spec whose
    teacher checkpoint is copied, or None."""
    mode = exp.get('static_init')
    if mode is None:
        return None
    if mode != 'teacher':
        raise ValueError(f"static_init must be 'teacher', got {mode!r}")
    spec = exp.get('distill') or {}
    if 'teacher_weights' not in spec:
        raise ValueError('static_init teacher copies the distillation teacher: the entry needs distill.teacher_weights')
    if STATIC_PREFIX not in native_fresh_prefixes(exp):
        raise ValueError('static_init teacher needs a StaticQueryTransformer student (native_config)')
    return spec


def copy_static_queries(model, spec):
    """Overwrite the model's static-query tensors (decoder.static_query.*) with the teacher checkpoint's EMA
    ones, after verifying its pinned SHA256; both must hold the same tensor names and shapes. Returns the
    record train.py keeps next to the COCO load."""
    import distill
    path, digest = distill.verify_teacher(spec)
    checkpoint = torch.load(path, map_location='cpu', weights_only=False)
    state = checkpoint['ema'] if isinstance(checkpoint, dict) and 'ema' in checkpoint else checkpoint
    if isinstance(state, dict) and 'module' in state:
        state = state['module']
    state = {k.removeprefix('module.'): v for k, v in state.items()}
    source = {k: v for k, v in state.items() if k.startswith(STATIC_PREFIX)}
    current = {k: v for k, v in model.state_dict().items() if k.startswith(STATIC_PREFIX)}
    if not current or sorted(source) != sorted(current):
        raise ValueError(f'static_init: teacher static tensors {sorted(source)} != student {sorted(current)}')
    shapes = {k: (list(source[k].shape), list(current[k].shape)) for k in current
              if source[k].shape != current[k].shape}
    if shapes:
        raise ValueError(f'static_init: teacher/student shapes differ {shapes}')
    with torch.no_grad():
        for key, tensor in current.items():  # state_dict tensors share the parameters' storage
            tensor.copy_(source[key].to(tensor.dtype))
    record = {'source': spec['teacher'], 'path': str(path), 'sha256': digest,
              'epoch': checkpoint.get('epoch') if isinstance(checkpoint, dict) else None,
              'keys': sorted(current), 'numel': sum(v.numel() for v in current.values())}
    print('STATIC_INIT', json.dumps(record), flush=True)
    return record


def load_coco_weights_from(path, init_remap=None, fresh_prefixes=(), static_init=None):
    """train.load_coco_weights with the experiment's checkpoint path. Only class-specific tensors
    (score heads, denoising class embedding) may be left unloaded (doc table 3 note on A2).
    init_remap 'stride4' (F4) first maps the three-level checkpoint onto the four-level model
    (stride4_init.py); the new stride-4 modules are then the only other tensors left unloaded.
    fresh_prefixes names further modules that start from their own initialisation (the training-only DSI
    projector of the vfm distillation entries, the static queries and fusion layers of SQ1-SQ5).
    static_init (a distill spec, static_init_source) then copies the static queries from that teacher.
    train.py calls this only on a fresh start, before the EMA copy, so a resumed run keeps its own."""
    path = Path(path)
    fresh = lambda key: False
    if init_remap == 'stride4':
        import stride4_init
        fresh = stride4_init.is_fresh
    elif init_remap is not None:
        raise ValueError(f'unknown init_remap {init_remap}')
    if fresh_prefixes:
        remapped = fresh
        fresh = lambda key: remapped(key) or key.startswith(tuple(fresh_prefixes))  # noqa: E731

    def load(name, model):
        ck = torch.load(path, map_location='cpu')
        ema = ck.get('ema') if isinstance(ck, dict) else None
        state = ema['module'] if isinstance(ema, dict) and 'module' in ema else ck.get('model', ck)
        state = {k.removeprefix('module.'): v for k, v in state.items()}
        if init_remap == 'stride4':
            state = stride4_init.remap(state)
        current = model.state_dict()
        unexpected_source = [k for k in state if k not in current]
        assert not unexpected_source, unexpected_source
        matched = {k: v for k, v in state.items() if current[k].shape == v.shape}
        mismatched = [k for k in state if current[k].shape != state[k].shape]
        assert matched and all(weld_train.class_parameter(name, k) for k in mismatched), mismatched
        missing, unexpected = model.load_state_dict(matched, strict=False)
        assert not unexpected and all(weld_train.class_parameter(name, k) or fresh(k) for k in missing), \
            (missing, unexpected)
        report = {'type': 'COCO full detector', 'path': str(path), 'init_remap': init_remap,
                  'sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
                  'matched_keys': len(matched), 'source_keys': len(state), 'model_keys': len(current),
                  'reinitialized_keys': list(missing)}
        print('COCO_WEIGHT_LOAD', json.dumps({k: report[k] for k in ['matched_keys', 'source_keys', 'model_keys',
                                                                      'reinitialized_keys']}), flush=True)
        if static_init is not None:
            report['static_init'] = copy_static_queries(model, static_init)
        return report
    return load


def make_config(exp, seed, epochs=None, lr_drop=None, batch_size=None):
    """Build a candidate configuration without writing any recovery metadata."""
    cfg = json.loads(common.repo_path(exp['train_config']).read_text())
    # Selection runs and the first improvements train the full schedule; improvements added from
    # 2026-10-28 on set early_stop_patience: 20 in experiments.yaml and are compared by best.
    patience = int(exp.get('early_stop_patience', 0))
    if patience < 0:
        raise ValueError('early_stop_patience must be nonnegative')
    rule = ('last-epoch EMA (checkpoint.pth["ema"]) is the reported number' if not patience else
            f'best-validation EMA (best.pth["ema"]) is the reported number; training stops after {patience} '
            'epochs without a new best, so last is the stopping epoch')
    cfg.update(seed=int(seed), epochs=int(exp['epochs'] if epochs is None else epochs),
               lr_drop=int(exp['lr_drop'] if lr_drop is None else lr_drop),
               early_stop_patience=patience, dataset_root=str(common.DATA_ROOT),
               native_config=str(common.repo_path(exp['native_config'])),
               comparison={'experiment': exp['id'], 'title': exp['title'], 'resize': exp['resize'],
                           'augment': exp['augment'], 'weights': str(common.resolve(exp['weights'])),
                           'weights_rule': rule})
    if 'pa18' in exp:
        if int(seed) != 42:
            raise ValueError('PA18 experiments are registered only for seed 42')
        scale = exp.get('pa18_lr_scale', 1.0)
        if type(scale) not in (int, float) or not math.isfinite(scale) or scale <= 0:
            raise ValueError('pa18_lr_scale must be positive and finite')
        cfg.update(pa18=exp['pa18'], initialization='pa18_ema', lr=3e-5 * scale, lr_backbone=3e-6 * scale)
        cfg['comparison']['weights_sha256'] = exp['weights_sha256']
    if 'prune' in exp:
        import prune
        prune.check_spec(exp['prune'])
        if int(seed) != 42:
            raise ValueError('PR18 pruning entries start from the seed-42 student and are registered for seed 42')
        # The start weights are the pinned best EMA of exp['weights'] (prune.start, through the COCO-weight hook).
        cfg.update(prune=exp['prune'])
        cfg['comparison']['weights_sha256'] = exp['weights_sha256']
    if 'jpeg_draft_probability' in exp:
        cfg['jpeg_draft_probability'] = exp['jpeg_draft_probability']
        cfg['comparison']['weights_rule'] = 'step_003000.pth EMA after 3000 successful optimizer updates'
        if batch_size not in (None, 6):
            raise ValueError('KDG161 paired short runs require physical batch 6')
        cfg['batch_size'] = 6
    if batch_size is not None:
        # Keep the effective batch at 6 through gradient accumulation (doc section 8).
        if batch_size <= 0 or cfg['effective_batch_size'] % batch_size:
            raise ValueError('Physical batch must be a positive divisor of effective batch 6')
        cfg['batch_size'] = int(batch_size)
    if not 0 < cfg['lr_drop'] < cfg['epochs']:
        raise ValueError('lr-drop must be strictly between 0 and epochs')
    if exp.get('dataset', 'weld') != 'weld' and int(cfg['size']) != common.INPUT_SIZE:
        # public-dataset entries train at the dataset's input size (PUBLIC.md); weld entries keep their own (S1600)
        raise ValueError(f"{exp['id']}: train_config size {cfg['size']} != {common.DATASET} input size {common.INPUT_SIZE}")
    # The model caches position embeddings/anchors for eval_spatial_size; it must match the input
    native = yaml.safe_load(common.repo_path(exp['native_config']).read_text())
    for block in ('HybridEncoder', 'RTDETRTransformer', 'StaticQueryTransformer'):
        got = (native.get(block) or {}).get('eval_spatial_size')
        if got is not None and list(got) != [cfg['size'], cfg['size']]:
            raise ValueError(f"{exp['native_config']}: {block}.eval_spatial_size {got} != input size {cfg['size']}")
    return cfg


def prepare_config_dir(exp, seed, out, epochs=None, lr_drop=None, batch_size=None, *, config=None):
    """Write a configuration only after the entry point has completed recovery validation."""
    cfg = config if config is not None else make_config(exp, seed, epochs, lr_drop, batch_size)
    cfg_dir = Path(out) / 'experiment_config'
    (cfg_dir / 'configs').mkdir(parents=True, exist_ok=True)
    (cfg_dir / 'configs/rtdetr.json').write_text(json.dumps(cfg, indent=2, ensure_ascii=False))
    shutil.copyfile(common.repo_path(exp['native_config']), cfg_dir / 'configs/rtdetr_native.yml')
    return cfg_dir, cfg


def native_fresh_prefixes(exp):
    """Model modules the experiment's native config adds to the COCO detector, which start from their own
    initialisation: the static queries and fusion layers of SQ1-SQ5 (static_query.py)."""
    native = yaml.safe_load(common.repo_path(exp['native_config']).read_text())
    if (native.get('RTDETR') or {}).get('decoder') == 'StaticQueryTransformer':
        return ('decoder.static_query.',)
    return ()


def freeze_stem(model):
    """#197: keep model.backbone.conv1 (PResNet stem: three convolutions with BatchNorm and ReLU) fixed while the rest
    trains. Its parameters get no gradient, and its BatchNorm layers stay in eval mode (running statistics neither
    used from the batch nor updated), so the stem computes exactly what the loaded weights define. The state dict is
    unchanged, so checkpoints load strictly into an ordinary model."""
    import types
    import torch.nn as nn
    stem = model.backbone.conv1
    count = 0
    for param in stem.parameters():
        param.requires_grad_(False)
        count += param.numel()
    norms = [m for m in stem.modules() if isinstance(m, nn.modules.batchnorm._BatchNorm)]
    for bn in norms:
        bn.train = types.MethodType(lambda self, mode=True: nn.Module.train(self, False), bn)
        bn.eval()
    if not count:
        raise ValueError('model.backbone.conv1 has no parameters to freeze')
    return {'parameters': count, 'batchnorms': len(norms)}


def copy_frozen_stem(model, ema):
    """#197: set every stem tensor of the EMA (parameters and BatchNorm buffers) to the training model's own values,
    exactly; returns how many tensors were copied."""
    state = model.state_dict()
    copied = 0
    with torch.no_grad():
        for key, value in ema.state_dict().items():
            if 'backbone.conv1.' in key and key in state:
                value.copy_(state[key])
                copied += 1
    if not copied:
        raise ValueError('no backbone.conv1. tensor shared by the model and its EMA')
    return copied


def configure(exp, cfg_dir, resume_config=None, deployment=False):
    """Point train.py at the run's config, dataset variant, weights and evaluator."""
    ComparisonDataset.resize_mode = exp['resize']
    ComparisonDataset.augment_mode = exp['augment']
    ComparisonDataset.jpeg_draft_probability = exp.get('jpeg_draft_probability')
    weld_train.HERE = Path(cfg_dir)
    weld_train.WeldDataset = ComparisonDataset
    weld_train.evaluate = evaluate
    weld_train.build = build_with_extra_losses
    # SQ1-RFS2: class-aware repeat sampling of the training images (class_repeat.py); every other experiment
    # keeps torch's DataLoader with shuffle=True
    weld_train.DataLoader = TorchDataLoader
    if exp.get('class_repeat'):
        import class_repeat
        weld_train.DataLoader = class_repeat.loader_factory(exp['class_repeat'], TorchDataLoader,
                                                            record=Path(cfg_dir).parent / 'class_repeat.json')
    vfm = (exp.get('distill') or {}).get('vfm')
    fresh = ()
    if vfm:
        import distill
        fresh = (f'encoder.{distill.PROJECTOR}.',)
    fresh += native_fresh_prefixes(exp)
    weld_train.load_coco_weights = load_coco_weights_from(common.resolve(exp['weights']), exp.get('init_remap'),
                                                          fresh_prefixes=fresh, static_init=static_init_source(exp))
    # Distillation entries (DF18, DQ18, KDG18, VD18, ...) add teacher losses to the training step; evaluation
    # and every other experiment use the trainer's own forward and loss.
    weld_train.forward, weld_train.loss_for = _base_forward, _base_loss_for
    if exp.get('distill'):
        import distill
        distiller = distill.Distiller(exp['distill'], state_path=Path(cfg_dir).parent / 'distill_gam.json',
                                      isolate_teacher_init='pa18' in exp)
        weld_train.forward = distiller.wrap_forward(_base_forward)
        weld_train.loss_for = distiller.wrap_loss(_base_loss_for)
        if vfm:
            # The DSI projector is part of the model in training and evaluation alike, so the optimizer,
            # the EMA and every checkpoint carry it and strict reloads keep working.
            def build(name):
                model, criterion, post, args = build_with_extra_losses(name)
                return distill.attach_projector(model, vfm), criterion, post, args
            weld_train.build = build

            def evaluate_after_gam(*args, **kwargs):
                distiller.epoch_end()  # GAM adapts the DSI weight once per finished training epoch
                return evaluate(*args, **kwargs)
            weld_train.evaluate = evaluate_after_gam
    if 'pa18' in exp:
        import pa18
        def load_student(name, model):
            return pa18.load_student(model, common.resolve(exp['weights']), exp['weights_sha256'])
        weld_train.load_coco_weights = load_student
        if not deployment:
            def build_pa18(name):
                model, criterion, post, args = build_with_extra_losses(name)
                return pa18.attach(model, exp['pa18']), criterion, post, args
            weld_train.build = build_pa18
            weld_train.forward, weld_train.loss_for = pa18.wrap_training(
                exp['pa18'], weld_train.forward, weld_train.loss_for)
            weld_train.forward.pa18_teacher = lambda: distiller.teacher
    if 'prune' in exp:
        # PR18-* (prune.py): a fresh training start loads the start EMA and prunes it inside the trainer's
        # COCO-weight hook (before the optimizer and the EMA exist) and writes experiment_config/prune_plan.json;
        # every later build of the run (resume, evaluation, export, benchmark) applies that plan to the new model.
        import prune
        plan_path = Path(cfg_dir) / 'prune_plan.json'
        unpruned_build = weld_train.build

        def build_pruned(name):
            model, criterion, post, args = unpruned_build(name)
            if plan_path.exists():
                prune.apply(model, prune.load_plan(plan_path))
            elif deployment:
                raise FileNotFoundError(f'{plan_path} is missing: the pruned shapes of this run are unknown')
            return model, criterion, post, args
        weld_train.build = build_pruned
        if not deployment:
            weld_train.load_coco_weights = lambda name, model: prune.start(model, exp, plan_path)
    if exp.get('freeze_stem') and not deployment:
        # #197: the backbone stem keeps the weights it was loaded with (the COCO initialization) for the whole
        # training run; the saved model is an ordinary RT-DETR, so evaluation, export and quantization are unchanged.
        stem_build = weld_train.build

        def build_frozen_stem(name):
            model, criterion, post, args = stem_build(name)
            print('FREEZE_STEM', json.dumps(freeze_stem(model)), flush=True)
            return model, criterion, post, args
        weld_train.build = build_frozen_stem
        # The trainer's EMA update (training_updates.amp_step_with_ema) blends every float tensor, which drifts a
        # fixed tensor by float rounding over thousands of steps; the frozen stem is copied over exactly instead.
        ema_step = weld_train.amp_step_with_ema

        def step_with_frozen_stem(optimizer, scaler, model, ema, updates, cfg):
            updates = ema_step(optimizer, scaler, model, ema, updates, cfg)
            copy_frozen_stem(model, ema)
            return updates
        weld_train.amp_step_with_ema = step_with_frozen_stem
    if common.explicit_qat(exp) and deployment:
        # QAT runs (qat_train.py) store the fused, fake-quantized model: rebuild that form before loading them.
        import qat
        plain_build = weld_train.build

        def build_qat(name):
            model, criterion, post, args = plain_build(name)
            qat.attach(model)
            return model, criterion, post, args
        weld_train.build = build_qat
    # Loading a scheduler checkpoint normally overwrites the newly requested milestone.
    # Only the entry point's validated, explicit future schedule extension may replace it.
    def preflight_output(out, resume, model_name, classes):
        checkpoint = _base_preflight_output(out, resume, model_name, classes)
        if checkpoint is not None and resume_config is not None:
            checkpoint = resume_guard.extended_scheduler_state(checkpoint, resume_config)
        return checkpoint
    weld_train.preflight_output = preflight_output


def build_from_run(run):
    """Model, post-processor and settings for an existing run directory."""
    run = Path(run)
    cfg = json.loads((run / 'config.json').read_text())
    exp = common.experiment(cfg['comparison']['experiment'])
    if 'qat' in exp:
        import qat
        exp = qat.resolve(exp, cfg['seed'])
    configure(exp, run / 'experiment_config', deployment=True)
    model, criterion, post, args = weld_train.build('rtdetr')
    return model, post, args, cfg, exp

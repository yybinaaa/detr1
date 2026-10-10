#!/usr/bin/env python
"""Candidate boxes of a finished RT-DETR run for the TabPFN rescoring stage (DETR environment).

    python rescore/extract_candidates.py --exp A6 --seed 42 --weights best --split val
    python rescore/extract_candidates.py --exp A6 --seed 42 --weights best --split train

Runs the run's EMA weights on one split the way predict_rtdetr.py does (eval transform, no
augmentation, training input size) and keeps every detection the unified evaluator would see
(score >= 0.001, top 300 per image) together with the decoder query it came from:

  * image id, class, original-pixel box and score. Per batch these are asserted to be the same
    detections rtdetr_lib.postprocess_batch returns, so a rescored file differs from the normal
    prediction file only in its scores;
  * the query's hidden state after the last decoder layer (the input of the eval-layer score
    head, 256-d) and the sigmoid scores of all six classes for that query;
  * every image's size, including images without candidates.

Output: <run>/rescore/<weights>_<split>_candidates.npz and a .json with provenance. For the val
split the detections are also compared with <run>/eval/<weights>_predictions.json when that file
exists (recorded in the .json, not fatal).

The detector is not changed. Train-split candidates are detections on images the detector was
trained on, so their scores are more confident than on new images (README, "TabPFN rescoring").
"""
import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import common  # noqa: E402
from rescore import candidates  # noqa: E402


class QueryFeatures:
    """Captures the input of the eval-layer score head: the last decoder hidden state (B, Q, D).

    In eval mode RTDETRTransformer's decoder calls dec_score_head[eval_idx] exactly once per
    forward pass, on the queries whose boxes and logits become pred_boxes / pred_logits.
    """

    def __init__(self, model):
        self.transformer = model.decoder
        self.layer = int(self.transformer.decoder.eval_idx)
        self.head = self.transformer.dec_score_head[self.layer]
        self.value = None
        self.handle = self.head.register_forward_pre_hook(self._hook)

    def _hook(self, module, inputs):
        self.value = inputs[0].detach()

    def take(self, logits):
        value, self.value = self.value, None
        if value is None or value.shape[:2] != logits.shape[:2]:
            raise RuntimeError('decoder hidden state was not captured for this batch')
        # The captured tensor must be exactly what produced the logits.
        with torch.no_grad():
            again = self.head(value)
        if not torch.allclose(again.float(), logits.float(), rtol=0, atol=1e-4):
            raise RuntimeError('captured hidden state does not reproduce pred_logits')
        return value


def batch_candidates(post, outputs, hidden, targets, size, num_classes):
    """Detections of one batch exactly as rtdetr_lib.postprocess_batch builds them, with the query
    index, all-class scores and hidden state of each. -> (list of row dicts, COCO results)."""
    import rtdetr_lib
    as_float = rtdetr_lib.weld_train.as_float
    outputs = as_float(outputs)
    canvas = torch.tensor([[size, size]], device=outputs['pred_boxes'].device).repeat(len(targets), 1)
    detections = post(outputs, canvas)
    all_scores = F.sigmoid(outputs['pred_logits'])                 # (B, Q, C), the same sigmoid
    top_scores, top_index = torch.topk(all_scores.flatten(1), post.num_top_queries, dim=-1)
    rows = []
    for b, (target, pred) in enumerate(zip(targets, detections)):
        # RTDETRPostProcessor: labels = index % C, query = index // C over the same top-k.
        if not (torch.equal(top_scores[b], pred['scores']) and torch.equal(top_index[b] % num_classes, pred['labels'])):
            raise RuntimeError('top-k of the post-processor could not be reproduced')
        query = top_index[b] // num_classes
        h, w = [int(v) for v in target['orig_size']]
        meta = target['letterbox'].tolist() if 'letterbox' in target else rtdetr_lib.stretch_meta(w, h, size)
        boxes = rtdetr_lib.canvas_to_original(pred['boxes'], meta, w, h).detach().float().cpu()
        scores = pred['scores'].detach().float().cpu()
        labels = pred['labels'].detach().cpu()
        query = query.detach().cpu()
        # rtdetr_lib.detections_to_coco: score >= 0.001, sorted by score, top 300.
        keep = scores >= rtdetr_lib.SCORE_THRESHOLD
        boxes, scores, labels, query = boxes[keep], scores[keep], labels[keep], query[keep]
        order = scores.argsort(descending=True)[:rtdetr_lib.MAX_DETECTIONS]
        boxes, scores, labels, query = boxes[order], scores[order], labels[order], query[order]
        wh = boxes[:, 2:] - boxes[:, :2]
        image_id = int(target['image_id'])
        q = query.to(hidden.device)
        rows.append({
            'image_id': np.full(len(scores), image_id, dtype=np.int64),
            'category_id': labels.numpy().astype(np.int16),
            'bbox': torch.cat([boxes[:, :2], wh], 1).numpy().astype(np.float32),
            'score': scores.numpy().astype(np.float32),
            'query': query.numpy().astype(np.int16),
            'class_scores': all_scores[b, q].detach().float().cpu().numpy().astype(np.float32),
            'feature': hidden[b, q].detach().float().cpu().numpy().astype(np.float16),
        })
    # The detections the evaluator would get from the normal prediction path; the stored rows must
    # be the same boxes, classes and scores (order may differ only among equal scores).
    reference = rtdetr_lib.postprocess_batch(post, outputs, targets, size, num_classes)
    mine = Counter(_key({'image_id': int(r['image_id'][i]), 'category_id': int(r['category_id'][i]),
                         'bbox': [float(v) for v in r['bbox'][i]], 'score': float(r['score'][i])})
                   for r in rows for i in range(len(r['score'])))
    if mine != Counter(map(_key, reference)):
        raise RuntimeError('stored candidate rows differ from rtdetr_lib.postprocess_batch')
    return rows, reference


def _key(r):
    return (r['image_id'], r['category_id'], tuple(r['bbox']), r['score'])


def compare_with_predictions(results, path):
    """Same detections as an existing prediction file? Reported, not enforced (GPU kernels may differ)."""
    if not path.exists():
        return {'file': str(path), 'exists': False}
    data = json.loads(path.read_text())
    reference = data['results'] if isinstance(data, dict) else data
    by_image = {}
    for r in reference:
        by_image.setdefault(r['image_id'], []).append(r)
    mine = {}
    for r in results:
        mine.setdefault(r['image_id'], []).append(r)
    count_mismatch, score_diff, box_diff = [], 0.0, 0.0
    for image_id in sorted(set(by_image) | set(mine)):
        a = sorted(mine.get(image_id, []), key=lambda r: -r['score'])
        b = sorted(by_image.get(image_id, []), key=lambda r: -r['score'])
        if len(a) != len(b):
            count_mismatch.append(image_id)
            continue
        for x, y in zip(a, b):
            score_diff = max(score_diff, abs(x['score'] - y['score']))
            if x['category_id'] == y['category_id']:
                box_diff = max(box_diff, max(abs(u - v) for u, v in zip(x['bbox'], y['bbox'])))
    return {'file': str(path), 'exists': True, 'sha256': common.sha256(path),
            'images_with_different_count': count_mismatch[:20], 'n_images_with_different_count': len(count_mismatch),
            'max_abs_score_diff': score_diff, 'max_abs_box_diff_same_class_pixels': box_diff,
            'identical': not count_mismatch and score_diff == 0.0 and box_diff == 0.0}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--exp')
    p.add_argument('--seed', type=int)
    p.add_argument('--run', help='run directory instead of --exp/--seed')
    p.add_argument('--weights', default='best', help='best (default) | last | path to a checkpoint with an "ema" state')
    p.add_argument('--split', required=True, choices=['train', 'val'])
    p.add_argument('--output', help='default: <run>/rescore/<weights>_<split>_candidates.npz')
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--batch-size', type=int, default=4)
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--max-images', type=int, help='first N images only (smoke tests; marked incomplete)')
    p.add_argument('--allow-incomplete', action='store_true', help='use a run that has not finished')
    a = p.parse_args()
    started = time.time()
    fingerprint = common.verify_split(allow_unfrozen=bool(a.max_images))
    run = common.resolve(a.run) if a.run else common.run_dir(a.exp, a.seed)
    import rtdetr_lib
    model, post, args, cfg, exp = rtdetr_lib.build_from_run(run)
    if exp['family'] != 'rtdetr':
        raise SystemExit('Candidate extraction is implemented for RT-DETR runs only')
    if a.exp is not None and a.exp != exp['id']:
        raise SystemExit('Requested experiment differs from the run metadata')
    if a.seed is not None and a.seed != cfg['seed']:
        raise SystemExit('Requested seed differs from the run metadata')
    ck_path = {'last': run / 'checkpoint.pth', 'best': run / 'best.pth'}.get(a.weights, Path(a.weights))
    ck = torch.load(ck_path, map_location='cpu')
    epoch = int(ck['epoch']) + 1
    if a.weights == 'last' and epoch != int(cfg['epochs']) and not a.allow_incomplete:
        raise SystemExit(f'{ck_path} is epoch {epoch}, run planned {cfg["epochs"]} epochs')
    if ck.get('evaluation_pending') and not a.allow_incomplete:
        raise SystemExit(f'{ck_path} was saved before its epoch was validated; resume the run first')
    model.load_state_dict(ck['ema'], strict=True)
    size = int(cfg['size'])
    model = model.to(a.device).eval()
    post = post['bbox'].to(a.device)
    capture = QueryFeatures(model)
    dataset = rtdetr_lib.ComparisonDataset(a.split, size, training=False, normalize=False)
    images = dataset.images
    if a.max_images:
        dataset = Subset(dataset, range(min(a.max_images, len(dataset))))
        images = images[:len(dataset)]
    loader = DataLoader(dataset, batch_size=a.batch_size, shuffle=False, num_workers=a.workers,
                        collate_fn=rtdetr_lib.weld_train.collate)
    rows, results, ids = [], [], []
    with torch.inference_mode():
        for step, (batch, targets) in enumerate(loader):
            outputs = model(batch.to(a.device))
            hidden = capture.take(outputs['pred_logits'])
            batch_rows, batch_results = batch_candidates(post, outputs, hidden, targets, size, args.num_classes)
            rows.extend(batch_rows)
            results.extend(batch_results)
            ids.extend(int(t['image_id']) for t in targets)
            if step % 25 == 0:
                print('CANDIDATES', a.split, len(ids), len(dataset), flush=True)
    capture.handle.remove()
    if ids != [int(im['id']) for im in images]:
        raise RuntimeError('image order differs from the annotation file')
    arrays = {k: np.concatenate([r[k] for r in rows]) if rows else np.zeros((0,), dtype)
              for k, dtype in candidates.CANDIDATE_ARRAYS.items()}
    arrays['images'] = np.array(ids, dtype=np.int64)
    arrays['widths'] = np.array([im['width'] for im in images], dtype=np.int32)
    arrays['heights'] = np.array([im['height'] for im in images], dtype=np.int32)
    tag = candidates.weights_tag(a.weights)
    out = common.resolve(a.output) if a.output else candidates.candidates_path(run, a.weights, a.split)
    check = None
    if a.split == 'val':
        check = compare_with_predictions(results, run / 'eval' / f'{tag}_predictions.json')
        if check.get('exists') and not check['identical']:
            print('WARNING candidates differ from the stored predictions:', json.dumps(check), flush=True)
    meta = candidates.save(out, arrays, {
        'experiment': exp['id'], 'seed': cfg['seed'], 'run': str(run), 'split': a.split, 'weights': tag,
        'checkpoint': str(ck_path), 'checkpoint_epoch': epoch, 'checkpoint_sha256': common.sha256(ck_path),
        'input_size': size, 'resize': exp['resize'], 'device': a.device, 'precision': 'fp32',
        'images': len(ids), 'complete': not a.max_images, 'num_classes': int(args.num_classes),
        'classes': common.CLASSES, 'hidden_dim': int(arrays['feature'].shape[1]) if len(arrays['feature']) else None,
        'decoder_eval_layer': capture.layer, 'score_threshold': rtdetr_lib.SCORE_THRESHOLD,
        'max_detections': rtdetr_lib.MAX_DETECTIONS, 'feature': 'last decoder layer hidden state of the query (float16)',
        'stored_predictions_check': check, 'split_fingerprint': fingerprint,
        'split_manifest_sha256': common.split_manifest_sha256(), 'environment': common.environment_record(),
        'elapsed_seconds': time.time() - started})
    print('CANDIDATES_DONE', out, meta['candidates'], 'images', len(ids), flush=True)


if __name__ == '__main__':
    main()

#!/usr/bin/env python
"""Second-stage rescoring of RT-DETR candidates with TabPFN (TabPFN environment).

    python rescore/rescore.py --exp A6 --seed 42 --context val-cv --classifier tabpfn
    python rescore/rescore.py --exp A6 --seed 42 --context train --classifier tabpfn
    python rescore/rescore.py --exp A6 --seed 42 --context val-cv --classifier logreg     # control
    python rescore/rescore.py --exp A6 --seed 42 --classifier identity                    # must reproduce the run

Every validation candidate (rescore/extract_candidates.py) with detector score >= --min-score gets a
new score: the probability that it is a true positive (same class, IoU >= --match-iou, greedy
matching as in COCO), predicted from per-candidate features (rescore/features.py) plus a PCA of
the decoder query's hidden state. Boxes, classes and the candidate set stay exactly the detector's;
only the order of the scores changes, so AP changes and the evaluator, image set and detection
limits are those of A6.

Context (the labelled examples TabPFN conditions on):
  val-cv  validation images split into --folds folds by image (fixed seed); each fold is scored
          with the other folds' candidates as context. Every image is scored by a model that never
          saw its labels. This uses validation labels the detector never used (README).
  train   candidates of the training images. Strict hold-out, but the detector was trained on these
          images, so their scores are more confident than on new images.
Contexts larger than --max-context rows are subsampled uniformly (fixed seed).

New scores: min_score + (1 - min_score) * p, with the detector score as a 1e-6 tie-breaker, so all
rescored candidates rank above the not-rescored ones (score < min_score), which keep their scores.
--classifier identity writes the detector scores unchanged; its metrics must equal
<run>/eval/<weights>_metrics.json (end-to-end check of extraction and file format).

Output: <run>/rescore/<weights>_<variant>/rescored_predictions.json (unified-eval format) and
report.json (settings, row counts, ranking AUC of old and new scores per class, versions).
run.sh rescore then writes metrics.json with unified_eval.py.
"""
import argparse
import importlib.metadata as md
import json
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import common  # noqa: E402
from rescore import candidates, features  # noqa: E402

TIE_BREAK = 1e-6
CLASSIFIERS = ['tabpfn', 'logreg', 'identity']
TABPFN_VERSIONS = ['v2', 'v2.5', 'v2.6', 'v3', 'v3.5', 'v3.5-fast']


def variant_name(context, classifier, version, tag=None):
    if classifier == 'identity':
        name = 'identity'
    else:
        name = f"{context.replace('-', '')}_{classifier}" + (f'-{version}' if classifier == 'tabpfn' else '')
    return f'{name}_{tag}' if tag else name


def output_dir(run, weights, variant):
    return candidates.rescore_dir(run) / f'{candidates.weights_tag(weights)}_{variant}'


def assign_folds(image_ids, folds, seed):
    """{image_id: fold}, a seeded permutation of the sorted ids dealt round-robin."""
    ids = np.array(sorted(int(i) for i in image_ids), dtype=np.int64)
    perm = np.random.default_rng(seed).permutation(len(ids))
    return {int(ids[p]): k % folds for k, p in enumerate(perm)}


def subsample(rows, cap, rng):
    """Uniform subsample without replacement (keeps the positive rate in expectation)."""
    if cap is None or len(rows) <= cap:
        return rows
    return np.sort(rng.choice(rows, size=cap, replace=False))


def new_scores(score, prob, min_score):
    return min_score + (1.0 - min_score) * (prob * (1.0 - TIE_BREAK) + score * TIE_BREAK)


class QueryPCA:
    """PCA of the query hidden states, fitted on the context rows only."""

    def __init__(self, components, seed):
        self.components, self.seed = components, seed
        self.model = None

    def fit(self, feature):
        if self.components:
            from sklearn.decomposition import PCA
            k = min(self.components, feature.shape[0], feature.shape[1])
            self.model = PCA(n_components=k, random_state=self.seed).fit(feature.astype(np.float32))
        return self

    def transform(self, feature):
        if not self.components:
            return np.zeros((len(feature), 0), dtype=np.float32)
        return self.model.transform(feature.astype(np.float32)).astype(np.float32)

    def names(self):
        return [f'query_pca_{k}' for k in range(self.model.n_components_)] if self.components else []


def make_classifier(a, seed):
    if a.classifier == 'logreg':
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        return make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=5000))
    from tabpfn import TabPFNClassifier
    from tabpfn.constants import ModelVersion
    kwargs = {'device': a.device, 'random_state': seed, 'ignore_pretraining_limits': a.ignore_limits}
    if a.n_estimators:
        kwargs['n_estimators'] = a.n_estimators
    if a.model_path:
        return TabPFNClassifier(model_path=a.model_path, **kwargs)
    return TabPFNClassifier.create_default_for_version(ModelVersion(a.tabpfn_version), **kwargs)


def fit_predict(a, seed, x_ctx, y_ctx, x_new):
    """P(true positive) for x_new. A context without positives (or negatives) needs no model."""
    if y_ctx.min() == y_ctx.max():
        return np.full(len(x_new), float(y_ctx[0]), dtype=np.float64), {'constant_context': True}
    model = make_classifier(a, seed)
    started = time.time()
    model.fit(x_ctx, y_ctx)
    prob = []
    for start in range(0, len(x_new), a.predict_chunk):
        out = model.predict_proba(x_new[start:start + a.predict_chunk])
        prob.append(out[:, list(model.classes_).index(1)])
    info = {'fit_predict_seconds': time.time() - started}
    if a.classifier == 'tabpfn':
        path = getattr(model, 'model_path', None)
        path = path[0] if isinstance(path, (list, tuple)) and path else path
        info['model_path'] = str(path) if path is not None else None
        if path is not None and Path(str(path)).is_file():
            info['model_sha256'] = candidates.sha256(path)
        info['n_estimators'] = getattr(model, 'n_estimators_', None) or getattr(model, 'n_estimators', None)
        if not isinstance(info['n_estimators'], (int, str, type(None))):
            info['n_estimators'] = str(info['n_estimators'])
    return np.concatenate(prob) if prob else np.zeros(0), info


def auc(label, score):
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(label, score)) if 0 < label.sum() < len(label) else None


def ranking_report(target, label, rows, old, new, classes):
    """ROC AUC of TP vs not-TP among the rescored rows, before and after, overall and per class."""
    out = {'all': {'rows': int(len(rows)), 'positives': int(label[rows].sum()),
                   'auc_detector': auc(label[rows], old[rows]), 'auc_rescored': auc(label[rows], new[rows])}}
    for k, name in enumerate(classes):
        r = rows[target['category_id'][rows] == k]
        out[name] = {'rows': int(len(r)), 'positives': int(label[r].sum()),
                     'auc_detector': auc(label[r], old[r]) if len(r) else None,
                     'auc_rescored': auc(label[r], new[r]) if len(r) else None}
    return out


def versions():
    record = {'python': platform.python_version()}
    for name in ['numpy', 'scikit-learn', 'torch', 'tabpfn']:
        try:
            record[name] = md.version(name)
        except md.PackageNotFoundError:
            record[name] = None
    try:
        import torch
        record['cuda_available'] = torch.cuda.is_available()
        if torch.cuda.is_available():
            record['gpu'] = torch.cuda.get_device_name(0)
    except ImportError:
        pass
    record['tabpfn_model_cache_dir'] = os.environ.get('TABPFN_MODEL_CACHE_DIR')
    return record


def class_counts(arrays, label, rows, classes):
    return {name: {'rows': int((arrays['category_id'][rows] == k).sum()),
                   'positives': int(label[rows][arrays['category_id'][rows] == k].sum())}
            for k, name in enumerate(classes)}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--exp')
    p.add_argument('--seed', type=int)
    p.add_argument('--run', help='run directory instead of --exp/--seed')
    p.add_argument('--weights', default='best', help='weights of the extracted candidates: best (default) | last')
    p.add_argument('--context', choices=['val-cv', 'train'], default='val-cv')
    p.add_argument('--classifier', choices=CLASSIFIERS, default='tabpfn')
    p.add_argument('--tabpfn-version', choices=TABPFN_VERSIONS, default='v2',
                   help='v2 (default): Prior Labs License, no login; v2.5 and newer need TABPFN_TOKEN')
    p.add_argument('--model-path', help='local TabPFN checkpoint instead of the version default')
    p.add_argument('--n-estimators', type=int, help='TabPFN ensemble size (default: the checkpoint default)')
    p.add_argument('--ignore-limits', action='store_true', help='TabPFN ignore_pretraining_limits')
    p.add_argument('--device', default='auto', help='TabPFN device (auto | cuda | cpu)')
    p.add_argument('--min-score', type=float, default=0.01, help='rescore candidates with detector score >= this')
    p.add_argument('--match-iou', type=float, default=features.MATCH_IOU)
    p.add_argument('--max-context', type=int, default=10000, help='subsample larger contexts (TabPFN-2 limit 10000)')
    p.add_argument('--pca', type=int, default=32, help='query hidden-state PCA components (0 = leave out)')
    p.add_argument('--folds', type=int, default=5)
    p.add_argument('--rescore-seed', type=int, default=0, help='folds, subsampling, PCA and TabPFN seed')
    p.add_argument('--predict-chunk', type=int, default=10000)
    p.add_argument('--tag', help='suffix of the output directory name')
    p.add_argument('--output', help='output directory (default: <run>/rescore/<weights>_<variant>)')
    p.add_argument('--allow-incomplete', action='store_true', help='accept smoke-test candidate files')
    a = p.parse_args()
    started = time.time()
    if not 0.001 <= a.min_score < 1:
        raise SystemExit('--min-score must be in [0.001, 1)')
    run = common.resolve(a.run) if a.run else common.run_dir(a.exp, a.seed)
    target, target_meta = candidates.load(candidates.candidates_path(run, a.weights, 'val'))
    metas = {'val': target_meta}
    if not target_meta.get('complete') and not a.allow_incomplete:
        raise SystemExit('val candidates come from a smoke run (complete=false); pass --allow-incomplete')
    if a.exp is not None and a.exp != target_meta['experiment']:
        raise SystemExit('Requested experiment differs from the candidate file')
    if a.seed is not None and a.seed != target_meta['seed']:
        raise SystemExit('Requested seed differs from the candidate file')
    fingerprint = common.verify_split(allow_unfrozen=a.allow_incomplete)
    if fingerprint is not None and target_meta.get('split_fingerprint') not in (None, fingerprint):
        raise SystemExit('val candidates were extracted from a different dataset state')
    classes = target_meta['classes']
    gt_val = features.ground_truth(json.loads(common.annotation_path('val').read_text()))
    label, matched_iou = features.match_labels(target, gt_val, a.match_iou)
    old = target['score'].astype(np.float64)
    rows = np.flatnonzero(old >= a.min_score)
    variant = variant_name(a.context, a.classifier, a.tabpfn_version, a.tag)
    out_dir = common.resolve(a.output) if a.output else output_dir(run, a.weights, variant)
    out_dir.mkdir(parents=True, exist_ok=True)
    report = {'experiment': target_meta['experiment'], 'seed': target_meta['seed'], 'run': str(run),
              'weights': target_meta['weights'], 'checkpoint_sha256': target_meta['checkpoint_sha256'],
              'variant': variant, 'context': a.context if a.classifier != 'identity' else None,
              'classifier': a.classifier, 'tabpfn_version': a.tabpfn_version if a.classifier == 'tabpfn' else None,
              'settings': {k: getattr(a, k) for k in ['min_score', 'match_iou', 'max_context', 'pca', 'folds',
                                                      'rescore_seed', 'n_estimators', 'model_path', 'device',
                                                      'ignore_limits']},
              'label': f'greedy same-class match, IoU >= {a.match_iou}, descending detector score',
              'score_mapping': f'min_score + (1 - min_score) * p, detector score * {TIE_BREAK} tie-break; '
                               'candidates below min_score keep the detector score',
              'val_images': int(len(target['images'])), 'val_candidates': int(len(old)),
              'val_rescored_rows': int(len(rows)), 'val_rows_by_class': class_counts(target, label, rows, classes),
              'candidate_files': {}, 'environment': versions(), 'split_fingerprint': fingerprint}

    if a.classifier == 'identity':
        new = old.copy()
        report['score_mapping'] = 'identity: detector scores unchanged'
    elif not len(rows):
        raise SystemExit(f'no validation candidate has score >= {a.min_score}')
    else:
        x_target, names = features.build_features(target, classes)
        prob = np.full(len(old), np.nan)
        fits = []
        if a.context == 'train':
            context, context_meta = candidates.load(candidates.candidates_path(run, a.weights, 'train'))
            metas['train'] = context_meta
            if context_meta['checkpoint_sha256'] != target_meta['checkpoint_sha256']:
                raise SystemExit('train and val candidates come from different checkpoints')
            if not context_meta.get('complete') and not a.allow_incomplete:
                raise SystemExit('train candidates come from a smoke run (complete=false); pass --allow-incomplete')
            gt_train = features.ground_truth(json.loads(common.annotation_path('train').read_text()))
            c_label, _ = features.match_labels(context, gt_train, a.match_iou)
            x_context, _ = features.build_features(context, classes)
            pool = np.flatnonzero(context['score'] >= a.min_score)
            rng = np.random.default_rng(a.rescore_seed)
            chosen = subsample(pool, a.max_context, rng)
            pca = QueryPCA(a.pca, a.rescore_seed).fit(context['feature'][chosen])
            xc = np.hstack([x_context[chosen], pca.transform(context['feature'][chosen])])
            xt = np.hstack([x_target[rows], pca.transform(target['feature'][rows])])
            prob[rows], info = fit_predict(a, a.rescore_seed, xc, c_label[chosen], xt)
            fits.append({'fold': None, 'context_pool_rows': int(len(pool)), 'context_rows': int(len(chosen)),
                         'context_positives': int(c_label[chosen].sum()),
                         'context_by_class': class_counts(context, c_label, chosen, classes),
                         'target_rows': int(len(rows)), **info})
            report['feature_names'] = names + pca.names()
        else:
            fold_of = assign_folds(target['images'], a.folds, a.rescore_seed)
            fold = np.array([fold_of[int(i)] for i in target['image_id']], dtype=np.int64)
            for k in range(a.folds):
                score_rows = rows[fold[rows] == k]
                if not len(score_rows):
                    continue
                pool = rows[fold[rows] != k]
                rng = np.random.default_rng(a.rescore_seed + k)
                chosen = subsample(pool, a.max_context, rng)
                pca = QueryPCA(a.pca, a.rescore_seed).fit(target['feature'][chosen])
                xc = np.hstack([x_target[chosen], pca.transform(target['feature'][chosen])])
                xt = np.hstack([x_target[score_rows], pca.transform(target['feature'][score_rows])])
                prob[score_rows], info = fit_predict(a, a.rescore_seed + k, xc, label[chosen], xt)
                fits.append({'fold': k, 'images': int(sum(1 for v in fold_of.values() if v == k)),
                             'context_rows': int(len(chosen)), 'context_pool_rows': int(len(pool)),
                             'context_positives': int(label[chosen].sum()), 'target_rows': int(len(score_rows)),
                             **info})
                print('FOLD', k, json.dumps(fits[-1], default=str), flush=True)
            report['feature_names'] = names + pca.names()
            report['fold_assignment'] = {'rule': 'seeded permutation of sorted val image ids, dealt round-robin',
                                         'images_per_fold': [sum(1 for v in fold_of.values() if v == k)
                                                             for k in range(a.folds)]}
        if np.isnan(prob[rows]).any():
            raise RuntimeError('some rescored rows got no probability')
        new = old.copy()
        new[rows] = new_scores(old[rows], prob[rows], a.min_score)
        report['fits'] = fits
        report['ranking'] = ranking_report(target, label, rows, old, new, classes)
    for split, meta in metas.items():
        report['candidate_files'][split] = {k: meta.get(k) for k in ['npz_sha256', 'candidates', 'images', 'complete',
                                                                      'checkpoint_epoch', 'stored_predictions_check']}
    results = [{'image_id': int(target['image_id'][i]), 'category_id': int(target['category_id'][i]),
                'bbox': [float(v) for v in target['bbox'][i]], 'score': float(new[i])} for i in range(len(new))]
    pred_path = out_dir / 'rescored_predictions.json'
    common.save_json(pred_path, {'ids': [int(i) for i in target['images']], 'results': results,
                                 'experiment': target_meta['experiment'], 'seed': target_meta['seed'],
                                 'weights': target_meta['weights'], 'checkpoint': target_meta['checkpoint'],
                                 'checkpoint_sha256': target_meta['checkpoint_sha256'], 'rescore_variant': variant})
    report['predictions'] = str(pred_path)
    report['predictions_sha256'] = candidates.sha256(pred_path)
    report['val_label_positives'] = int(label.sum())
    report['val_label_matched_iou_mean'] = float(matched_iou[label == 1].mean()) if label.any() else None
    report['elapsed_seconds'] = time.time() - started
    common.save_json(out_dir / 'report.json', report)
    print('RESCORED', pred_path, 'rows', len(rows), 'of', len(old), flush=True)


if __name__ == '__main__':
    main()

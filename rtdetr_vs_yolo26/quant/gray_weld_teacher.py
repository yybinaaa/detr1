"""P21-6. Does a distilled student's change in localization track its actual teacher?"""
from collections import Counter, defaultdict
import hashlib
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import common
from quant import gray_weld_residual as base
from quant.gray_report import check, read
from quant.gray_transfer import freeze

ROOT = common.ROOT
ap, paired = base.weld.ap, base.paired
SEEDS = (42, 43, 44)
TAGS = ('A6', 'R18A', 'KDG18')
KEYS = [(t, s) for t in TAGS for s in SEEDS]
SOURCE = 'training_time_best_epoch_EMA_evaluation'
PARENT = '5b39097d289fdd4a5a82e852a7305b51171771f33590134be58f42bc432ac495'
# Ordered tag, seed, checkpoint and prediction digests from archived training records.
HISTORY = 'd999d26629590fc05f896eea967bc550bdc69b9cd868229e6a44575c7bae79ce'
FIELDS = ('R_A42', 'R_A43', 'R_A44', 'K_A42', 'K_A43', 'K_A44',
          'G42', 'G43', 'G44', 'H', 'R_GT', 'K_GT', 'Q')


def directory(tag, seed):
    return ROOT / 'native' / f'{tag}_s{seed}'


def check_run(tag, seed, provenance, run, teacher, image_sha):
    exp = run['experiment']
    split = run['split_fingerprint']
    check(provenance['model'] == 'rtdetr' and provenance['seed'] == run['seed'] == seed
          and provenance['prediction_source'] == SOURCE and not run['smoke']
          and exp['id'] == tag and exp['resize'] == 'stretch'
          and split['images/val'] == image_sha
          and provenance['validation_annotation_sha256'] == split['instances_val.json'] == base.weld.ANN_HASH,
          'Wrong training run or validation split')
    if tag == 'KDG18':
        dist = exp['distill']
        check(exp['base'] == 'R18A' and dist['teacher'] == 'A6'
              and dist['teacher_weights'] == 'outputs/rtdetr_vs_yolo26/A6_s42/best.pth'
              and dist['teacher_weights_sha256'] == teacher, 'Wrong distillation teacher')
    else:
        check(not exp.get('distill'), 'Unexpected reference distillation')


def registration():
    source = ROOT / 'previous' / 'WELDRES_p215.json'
    check(common.sha256(source) == PARENT, 'Wrong upstream archive')
    ref = read(source)
    check(common.DATASET == 'weld' and common.INPUT_SIZE == 1280 and tuple(common.CLASSES) == base.weld.CLASSES
          and ap.SEEDS == SEEDS and (ap.DRAWS, ap.RNG_SEED, ap.AUDIT) == (2000, 560, (0, 999, 1999))
          and paired.SCORE_THRESHOLD == .001 and paired.MAX_DETECTIONS == 300, 'Changed protocol')
    images, cats, gt, sha = paired.read_gt(common.annotation_path('val'))
    ids = sorted(images)
    check(sha == ref['annotation_sha256'] == base.weld.ANN_HASH and cats[1]['name'] == 'porosity'
          and len(ids) == 349 and ap.digest(ids) == ref['ids_sha256'], 'Changed validation set')
    info, digest = [], hashlib.sha256()
    for im in sorted(images.values(), key=lambda x: x['file_name']):
        name = im['file_name']
        value = common.sha256(common.DATA_ROOT / 'images/val' / name)
        info.append(dict(id=im['id'], file_name=name, sha256=value))
        digest.update(name.encode() + b'\0' + value.encode() + b'\0')
    img_sha = digest.hexdigest()
    groups = ap.stats.groups_for(info)
    draws = ap.indices(len(groups))
    check(img_sha == ref['jobs'][0]['images'] and ap.digest(groups) == ref['groups_sha256']
          and len(groups) == 333 and hashlib.sha256(draws.astype('<i4').tobytes()).hexdigest()
          == ref['draws_sha256'], 'Changed groups or sampling')
    pores = {g['id']: g for i in ids for g in gt[1, i] if not (g.get('iscrowd') or g.get('ignore'))}
    small = {k: g for k, g in pores.items() if base.is_small(g, images[g['image_id']])}
    check(len(pores) == 1636 and len(small) == 1393 and ap.digest(sorted(small)) == ref['small_ids_sha256'],
          'Changed target cohort')
    jobs = []
    for tag, seed in KEYS:
        path = directory(tag, seed)
        meta = read(path / 'best_validation_provenance.json')
        run = read(path / 'comparison_run.json')
        check_run(tag, seed, meta, run, jobs[0]['checkpoint'] if jobs else None, img_sha)
        sha = common.sha256(path / 'best_validation_predictions.json')
        check(sha == meta['predictions_sha256'], 'Changed training prediction')
        jobs.append(dict(tag=tag, seed=seed, checkpoint=meta['checkpoint_sha256'], predictions=sha))
    check(ap.digest(jobs) == HISTORY, 'Archived training identity mismatch')
    inherit = ('dataset', 'split', 'images', 'gt', 'annotation_sha256', 'ids_sha256', 'seed', 'draws',
               'draws_sha256', 'grouping', 'group_count', 'groups_sha256', 'audit_indices', 'pores',
               'small', 'score', 'iou', 'size_lt', 'long_side', 'small_ids_sha256', 'seeds', 'scale')
    reg = {k: ref[k] for k in inherit}
    reg.update(phase='p216', parent_sha256=PARENT, images_sha256=img_sha, source=SOURCE,
               jobs=jobs, history_sha256=HISTORY, teacher='A6_s42', primary='H', metrics=list(FIELDS))
    return reg, ids, gt, small, groups, draws


def match_rows(data, ids, gt):
    rows = data['results']
    check(set(data) == {'ids', 'results'} and sorted(data['ids']) == ids
          and Counter(d['image_id'] for d in rows) == dict.fromkeys(ids, 300), 'Wrong prediction coverage')
    pred = defaultdict(list)
    for d in rows:
        paired.check_box(d['bbox'])
        check(0 <= d['score'] <= 1 and d['category_id'] in range(6), 'Invalid prediction')
        if d['category_id'] == 1 and d['score'] >= .001:
            pred[d['image_id']].append(d)
    hits = {}
    for i in ids:
        truth, dets = gt[1, i], pred[i]
        _, matches = paired.classify(truth, dets, .5)
        actual = {k: (d['bbox'], d['score']) for k, d in matches.items() if d['score'] >= .5}
        check(actual == base.direct_match(truth, dets), 'Independent matching disagrees')
        hits.update({k: box for k, (box, _) in actual.items()})
    return hits


def measures(gt, boxes):
    """Per target and student seed. Keep the actual A6 teacher fixed across seeds."""
    a, r, k = [base.errors(gt, b).reshape(len(gt), 3, 4) for b in boxes]
    def squared(x):
        return np.square(x).sum(axis=-1)
    dr = squared(r[:, :, None] - a[:, None])
    dk = squared(k[:, :, None] - a[:, None])
    gain = dr - dk
    h = gain[:, :, 0] - gain[:, :, 1:].mean(axis=-1)
    direction = a[:, 0] - a[:, 1:].mean(axis=1)
    np.testing.assert_allclose(h, 2*((k-r)*direction[:, None]).sum(-1), rtol=0, atol=1.e-8)
    qr, qk = squared(r), squared(k)
    return np.concatenate((dr, dk, gain, h[:, :, None], np.stack((qr, qk, qk-qr), axis=2)), axis=2)


def edge_audit(gt, boxes, order):
    """Independent calculation from four side coordinates on explicitly repeated targets."""
    g = gt[order]
    def sides(x):
        return np.column_stack((x[:, :2], x[:, :2] + x[:, 2:]))
    scale = np.tile(g[:, 2:], (1, 2))
    def distance(left, right):
        return np.square((sides(left)-sides(right))/scale).sum(1).mean() * 5000
    rows = []
    for j in range(3):
        r, k = boxes[1, order, j], boxes[2, order, j]
        dr = [distance(r, boxes[0, order, i]) for i in range(3)]
        dk = [distance(k, boxes[0, order, i]) for i in range(3)]
        gains = [u-v for u, v in zip(dr, dk)]
        qr, qk = distance(r, g), distance(k, g)
        rows.append([*dr, *dk, *gains, gains[0]-(gains[1]+gains[2])/2, qr, qk, qk-qr])
    return np.asarray(rows)


def summarize(small, hits, groups, draws, audits):
    check(set(hits) == set(KEYS), 'Missing predictions')
    keys = sorted(set(small).intersection(*hits.values()))
    check(keys, 'No shared targets')
    gt = np.asarray([small[k]['bbox'] for k in keys], dtype=float)
    boxes = np.asarray([[[hits[tag, s][k] for s in SEEDS] for k in keys] for tag in TAGS], dtype=float)
    data = measures(gt, boxes)
    check(data.shape == (len(keys), 3, len(FIELDS)) and np.isfinite(data).all(), 'Bad distances')
    by_image = defaultdict(list)
    for j, key in enumerate(keys):
        by_image[small[key]['image_id']].append(j)
    rows = [[j for i in group for j in by_image.get(i, [])] for group in groups]
    check(sorted(j for row in rows for j in row) == list(range(len(keys))), 'Group mismatch')
    n = np.array(list(map(len, rows)))
    sizes = n[draws].sum(axis=1)
    check((sizes > 0).all(), 'Empty resampled denominator')
    weights = np.stack([np.bincount(d, minlength=len(rows)) for d in draws])
    sums = np.stack([data[row].sum(axis=0) for row in rows])
    samples = (weights @ sums.reshape(len(rows), -1)).reshape(len(draws), 3, -1) / sizes[:, None, None]
    by_seed = data.mean(0)
    for t in (None, *audits):
        draw = range(len(rows)) if t is None else draws[t]
        order = [j for i in draw for j in rows[i]]
        check(len(order) == (len(keys) if t is None else sizes[t]), 'Incomplete copies')
        np.testing.assert_allclose(edge_audit(gt, boxes, order), by_seed if t is None else samples[t],
                                   atol=1.e-8, rtol=0)
    mean = samples.mean(axis=1)
    counts = {tag: dict(all_hits=[len(hits[tag, s]) for s in SEEDS],
                        small_hits=[len(small.keys() & hits[tag, s].keys()) for s in SEEDS])
              for tag in TAGS}
    return dict(hits=counts, shared=len(keys), images=len(by_image), groups=int((n > 0).sum()),
                ids_sha256=ap.digest(keys), by_seed=by_seed.tolist(), point=by_seed.mean(0).tolist(),
                percentile_95=np.quantile(mean, [.025, .975], axis=0, method='linear').tolist(),
                samples_sha256=hashlib.sha256(samples.astype('<f8').tobytes()).hexdigest())


def process(phase, action, seal):
    base.space()
    reg, ids, gt, small, groups, draws = registration()
    path = ROOT / 'p216_inputs.json'
    freeze(path, reg, 'run' if seal else 'report')
    if action == 'check':
        print('CHECKED p216 9 native EMA sources')
        return
    hits = {}
    for tag, seed in KEYS:
        data = read(directory(tag, seed) / 'best_validation_predictions.json')
        hits[tag, seed] = match_rows(data, ids, gt)
        print('VERIFIED p216', tag, seed, flush=True)
    result = summarize(small, hits, groups, draws, ap.AUDIT)
    for seed in SEEDS:
        print('VERIFIED p216', seed, 'paired', flush=True)
    check(registration()[0] == reg, 'Input changed during calculation')
    freeze(path, reg, 'report')
    base.space()
    freeze(ROOT / 'WELDTEACH_p216.json', dict(reg, inputs_sha256=common.sha256(path), result=result), action)
    print('AUDITED p216 native EMA, grouped draws, independent matches and four sides', flush=True)


if __name__ == '__main__':
    base.weld.box.cli(__file__, __doc__, {'p216': 'weld'}, 'WELDTEACH', lambda _: 'weld', process)

"""P20-0..2. Class-free candidate coverage of shared gaps, with a translation bound."""
from collections import defaultdict
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import common
from quant import gray_guard_joint_coverage as joint
from quant.gray_report import check

guard, ap, br, triad, box = joint.guard, joint.ap, joint.br, joint.triad, joint.box
PLANS = {'p200': 'p196', 'p201': 'p197', 'p202': 'p198'}
METRICS = ['shared', 'no_geometry', 'other_only', 'here_only', 'both_views',
           'fp16', 'int8', 'mixed', 'no_shape', 'shape_available',
           'geometry_margin', 'shape_margin']


def register(phase):
    parent = PLANS[phase]
    info, tasks, inputs, domain, old, prior, previous = joint.register(parent)
    ref, sha = triad.upstream('guard_joint_coverage', parent, 'JOINT')
    guard.FREEZE(common.ROOT / 'guard_joint_coverage' / f'{parent}_inputs.json', info, 'report')
    runs = {(r['role'], r['seed']): r for r in ref['runs']}
    check(all(ref[k] == val for k, val in info.items()) and set(prior[1]) == set(runs)
          and len(runs) == len(ref['runs']) == 6 and info['joint_metrics'] == joint.METRICS
          and info['box_sets'] == box.SETS and info['ious'] == [.5, .75], 'Wrong joint controls')
    reg = dict(info, phase=phase, parent=parent, parent_sha256=sha, unlabeled_metrics=METRICS,
               primary='B shifted reserve M, all images: twice class-free gap minus shared')
    return reg, tasks, inputs, domain, old, (prior, runs), (previous, ref['joint'])


def translation_bound(a, b):
    w, h = a[2:]
    width, height = b[2:]
    area = min(w, width) * min(h, height)
    return area / (w*h + width*height - area) if area > 0 else 0.


def scan(target, lists):
    """Use unchanged positions for class-free coverage and unchanged sizes for the bound."""
    mask = np.zeros((2, 3), dtype=bool)
    shape = False
    for key, rows in lists.items():
        for d in rows:
            if d['category_id'] == target['category_id']:
                check(not joint.alt.overlaps(d, target), 'Same-class coverage in shared gap')
                if translation_bound(d['bbox'], target['bbox']) >= .75:
                    shape = True
            elif joint.alt.errors.iou(d['bbox'], target['bbox']) >= .75:
                mask[key] = True
    return mask, shape


def audit(target, lists, mask, shape):
    """Independent list scan. Place boxes at a common center to verify the size bound."""
    def centered(row):
        w, h = row['bbox'][2:]
        return [-w/2, -h/2, w, h]

    ref = np.zeros((2, 3), dtype=bool)
    feasible = False
    for key, rows in lists.items():
        ref[key] = any(joint.alt.errors.iou(target['bbox'], d['bbox']) >= .75 for d in rows)
        if any(joint.alt.errors.iou(centered(target), centered(d)) >= .75
               for d in rows if target['category_id'] == d['category_id']):
            feasible = True
    check(np.array_equal(ref, mask) and shape == feasible, 'Independent geometry audit failed')


def features(mask, shape, v):
    here, other = mask[v].any(), mask[1-v].any()
    gap = not (here or other)
    return np.array([1, gap, other and not here, here and not other, here and other,
                     *mask.any(axis=0), gap and not shape, gap and shape, 1 if gap else -1,
                     (1 if not shape else -1) if gap else 0], dtype=np.int32)


def evaluate(pair, inputs, domain, old, prior, smoke=False, *, inspect_geometry=None, inspect_records=None):
    a, s, _ = pair[0][0]
    weights = inputs[5][br.AUDIT] if smoke else inputs[5]
    indices = list(range(len(weights)) if smoke else br.AUDIT)
    stats = np.empty((len(weights), 2, 3, 2, 2, len(METRICS)), dtype=np.int64)
    images, seen, cache, audited = defaultdict(lambda: defaultdict(list)), set(), {}, set()

    def collect(v, t, records, gaps, reference):
        check((v, t) not in seen, 'Duplicate view or precision')
        if not seen:
            if inspect_records is not None:
                inspect_records(records)
            for key, (groups, *_) in records.items():
                for (_, iid), rows in groups.items():
                    images[iid][key].extend(rows)
        seen.add((v, t))
        _, grid, _, both = records[v, t]
        missing = {}
        x = np.zeros((*weights.shape, 2, len(METRICS)), dtype=np.int32)
        for i, entries in enumerate(gaps):
            iid = inputs[2][i]
            cuts = grid[:, inputs[9][i]]
            for score, indicators, target in entries:
                if not indicators[1]:
                    continue
                passed = cuts <= score
                if not passed.any():
                    continue
                key = iid, target['category_id'], target['id']
                if key not in cache:
                    cache[key] = scan(target, images[iid])
                mask, shape = cache[key]
                if key not in audited and passed[indices].any():
                    audit(target, images[iid], mask, shape)
                    audited.add(key)
                x[:, i] += passed[..., None] * features(mask, shape, v)
                if inspect_geometry is not None and not mask.any():
                    check(key not in missing, 'Duplicate missing annotation')
                    missing[key] = passed
        check(np.array_equal(x[..., 0], reference), 'Unweighted shared gaps changed')
        stats[:, v, t] = box.pool(x, weights, both)
        if inspect_geometry is not None:
            inspect_geometry(v, t, images, missing, x[..., 1], both)

    *history, previous, row = joint.evaluate(pair, inputs, domain, old, prior[0], smoke, inspect_shared=collect)
    ref = prior[1][a, s]
    check(len(seen) == 6 and all(row[k] == ref[k] for k in row if not smoke or not k.endswith('_sha256')),
          'Joint coverage controls changed')
    check(np.array_equal(stats[..., 0], previous[..., 1])
          and np.array_equal(stats[..., 0], stats[..., 1:5].sum(-1))
          and np.array_equal(stats[..., 1], stats[..., 8:10].sum(-1))
          and np.array_equal(stats[..., 10], 2*stats[..., 1]-stats[..., 0])
          and np.array_equal(stats[..., 11], stats[..., 8]-stats[..., 9]), 'Gap partition changed')
    row.update(unlabeled=stats[0].tolist(), unlabeled_sha256=br.bf.digest(stats))
    return (*history, previous, stats, row)


def process(phase, action, seal):
    reg, tasks, inputs, domain, old, prior, previous = register(phase)
    path = common.ROOT / f'{phase}_inputs.json'
    if seal or action == 'run':
        guard.space()
    guard.FREEZE(path, reg, 'run' if seal else 'report')
    if action == 'check':
        print('CHECKED', phase, 'class-free coverage and translation bound')
        return
    data, baseline, details, pairs, boxes, alternatives, replacements, shared, free, runs = {}, {}, {}, {}, {}, {}, {}, {}, {}, []
    for pair in zip(tasks[::2], tasks[1::2]):
        a, s, _ = pair[0][0]
        sample, base, rates, values, switches, candidates, matched, gaps, stats, row = evaluate(
            pair, inputs, domain, old, prior)
        check((row['role'], row['seed']) == (a, s), 'Model or seed changed')
        data.update(sample)
        baseline.update(base)
        details.update(rates)
        pairs[a, s], boxes[a, s], alternatives[a, s] = values, switches, candidates
        replacements[a, s], shared[a, s], free[a, s] = matched, gaps, stats
        runs.append(row)
        for view in ap.VIEWS:
            print('VERIFIED', phase, a, s, view, flush=True)
    check(len(data) == len(details) == 18 and len(runs) == 6 and register(phase)[0] == reg, 'Changed inputs')
    guard.FREEZE(path, reg, 'report')
    positives, n = inputs[6], len(inputs[2])
    ((((controls, ref), expected), verified), preserved), confirmed = previous
    check(box.single.summarize(data, baseline, positives, n, controls[0][0]) == controls[0][1]
          and box.burden.summarize(details, positives, n) == controls[1]
          and box.overlap.summarize(pairs, positives, n) == ref
          and box.summarize(boxes, n) == expected and box.summarize(alternatives, n) == verified
          and box.summarize(replacements, n) == preserved
          and box.summarize(shared, n) == confirmed, 'Previous confidence intervals changed')
    summary = dict(reg, inputs_sha256=common.sha256(path), runs=runs, unlabeled=box.summarize(free, n))
    if action == 'run':
        guard.space()
    guard.FREEZE(common.ROOT / f'UNLABELED_{phase}.json', summary, action)
    print('AUDITED', phase, '36 predictions, 18 engines, 2000 refits, 144 joint controls, 144 class-free panels',
          flush=True)


if __name__ == '__main__':
    box.cli(__file__, __doc__, PLANS, 'UNLABELED',
            lambda p: box.dataset_for(joint.alt.PLANS[joint.rep.PLANS[joint.PLANS[PLANS[p]]]]), process)

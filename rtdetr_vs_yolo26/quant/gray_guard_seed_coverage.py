"""P20-3..5. Match class-free gaps to the same annotations across three training seeds."""
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import common
from quant import gray_guard_unlabeled as base
from quant.gray_report import check

guard, ap, br, triad, box = base.guard, base.ap, base.br, base.triad, base.box
PLANS = {'p203': 'p200', 'p204': 'p201', 'p205': 'p202'}
METRICS = ['no_geometry', 'none_any', 'one_any', 'two_any', 'none_same', 'one_same', 'two_same',
           'repeat_zero', 'repeat_one', 'repeat_two', 'shared_margin', 'shared_repeated']


def register(phase):
    parent = PLANS[phase]
    info, tasks, inputs, domain, old, prior, previous = base.register(parent)
    ref, sha = triad.upstream('guard_unlabeled', parent, 'UNLABELED')
    guard.FREEZE(common.ROOT / 'guard_unlabeled' / f'{parent}_inputs.json', info, 'report')
    runs = {(r['role'], r['seed']): r for r in ref['runs']}
    check(all(ref[k] == val for k, val in info.items()) and set(prior[1]) == set(runs)
          and len(runs) == len(ref['runs']) == 6 and info['unlabeled_metrics'] == base.METRICS
          and list(ap.SEEDS) == [42, 43, 44] and info['ious'] == [.5, .75], 'Wrong geometry controls')
    reg = dict(info, phase=phase, parent=parent, parent_sha256=sha, seed_coverage_metrics=METRICS,
               primary='B shifted reserve M, all images: twice all-seed absence minus no geometry')
    return reg, tasks, inputs, domain, old, (prior, runs), (previous, ref['unlabeled'])


def coverage(inputs, images):
    """All valid labels, including those with no working-point detection in this seed."""
    ids, cats, gt = inputs[2:5]
    result = {}
    for iid in ids:
        rows = [d for group in images.get(iid, {}).values() for d in group]
        check(all(d['image_id'] == iid for d in rows), 'Wrong candidate image')
        b = np.asarray([d['bbox'] for d in rows], dtype=np.float64).reshape(-1, 4)
        labels = np.asarray([d['category_id'] for d in rows])
        for cid in cats:
            for gid, g in base.joint.alt.eligible(gt[cid, iid]).items():
                key = iid, cid, gid
                check(key not in result and g['category_id'] == cid and g['image_id'] == iid,
                      'Wrong target identity')
                a = np.asarray(g['bbox'], dtype=np.float64)
                extent = np.minimum(a[:2]+a[2:], b[:, :2]+b[:, 2:]) - np.maximum(a[:2], b[:, :2])
                overlap = np.maximum(0., extent).prod(axis=1)
                union = a[2]*a[3] + b[:, 2]*b[:, 3] - overlap
                ok = np.divide(overlap, union, out=np.zeros_like(overlap), where=union > 0) >= .75
                hit = bool(ok.any()), bool((ok & (labels == cid)).any())
                direct = {d['category_id'] for d in rows if base.joint.alt.errors.iou(d['bbox'], g['bbox']) >= .75}
                check(hit == (bool(direct), cid in direct), 'Candidate coverage changed')
                result[key] = hit
    return result


def evaluate(pair, inputs, domain, old, prior, smoke=False, *, inspect_records=None):
    a, seed, _ = pair[0][0]
    index = {iid: i for i, iid in enumerate(inputs[2])}
    profile, events, groups = {}, {}, {}

    def collect(v, t, images, missing, reference, both):
        if not events:
            profile.update(coverage(inputs, images))
        check((v, t) not in events, 'Repeated view or precision')
        counts = np.zeros_like(reference)
        for key, passed in missing.items():
            check(key in profile and profile[key] == (False, False), 'Covered geometry gap')
            counts[:, index[key[0]]] += passed
        check(np.array_equal(counts, reference), 'Unweighted geometry events changed')
        events[v, t] = missing
        groups[v, t] = both

    *history, row = base.evaluate(pair, inputs, domain, old, prior[0], smoke,
                                  inspect_geometry=collect, inspect_records=inspect_records)
    ref = prior[1][a, seed]
    check(len(events) == 6 and all(row[k] == ref[k] for k in row if not smoke or not k.endswith('_sha256')),
          'Geometry control changed')
    return (*history, (profile, events, groups), row)


def audit_panel(profiles, events, index, weights, both, values, audit):
    """Rebuild each selected set and count copies explicitly for the four audit samples."""
    available = [{k for k, (any_hit, _) in d.items() if any_hit} for d in profiles[1:]]
    same = [{k for k, (_, matched) in d.items() if matched} for d in profiles[1:]]
    for j in audit:
        for b in range(2):
            anchors, first, second = [{k for k, m in d.items() if m[j, b]} for d in events]
            row = np.zeros((2, len(METRICS)), dtype=np.int64)
            for key in anchors:
                i = index[key[0]]
                for _ in range(int(weights[j, i])):
                    for group in range(1 + int(both[j, i, b])):
                        r = row[group]
                        r[0] += 1
                        r[1 + sum(key in t for t in available)] += 1
                        r[4 + sum(key in t for t in same)] += 1
                        r[7 + int(key in first) + int(key in second)] += 1
                        if not any(key in t for t in available) and (key in first or key in second):
                            r[11] += 1
            row[:, 10] = row[:, 1] - row[:, 2] - row[:, 3]
            check(np.array_equal(row, values[j, b]), 'Repeated-image seed audit changed')


def measure(seed, snapshots, ids, weights, audit):
    check(set(snapshots) == set(ap.SEEDS) and seed in snapshots, 'Incomplete training seeds')
    order = [seed] + [s for s in ap.SEEDS if s != seed]
    profiles = [snapshots[s][0] for s in order]
    check(all(p.keys() == profiles[0].keys() for p in profiles), 'Different target IDs across seeds')
    index = {iid: i for i, iid in enumerate(ids)}
    result = np.empty((len(weights), 2, 3, 2, 2, len(METRICS)), dtype=np.int64)
    for v in range(2):
        for t in range(3):
            events = [snapshots[s][1][v, t] for s in order]
            both = snapshots[seed][2][v, t]
            x = np.zeros((*weights.shape, 2, len(METRICS)), dtype=np.int32)
            for key, mask in events[0].items():
                check(not profiles[0][key][0], 'Covered anchor')
                covered, matched = map(sum, zip(*(p[key] for p in profiles[1:])))
                repeat = np.zeros_like(mask, dtype=np.int8)
                for other, profile in zip(events[1:], profiles[1:]):
                    if key in other:
                        check(not profile[key][0], 'Repeated gap with coverage')
                        repeat += other[key]
                y = x[:, index[key[0]]]
                y[..., 0] += mask
                y[..., 1+covered] += mask
                y[..., 4+matched] += mask
                for n in range(3):
                    y[..., 7+n] += mask & (repeat == n)
                y[..., 10] += mask if covered == 0 else -mask.astype(np.int32)
                if covered == 0:
                    y[..., 11] += mask & (repeat > 0)
            result[:, v, t] = box.pool(x, weights, both)
            del x
            audit_panel(profiles, events, index, weights, both, result[:, v, t], audit)
    check(all(np.array_equal(result[..., 0], result[..., k:k+3].sum(-1)) for k in (1, 4, 7))
          and np.array_equal(result[..., 10], 2*result[..., 1]-result[..., 0]), 'Wrong seed totals')
    return result


def replay(phase, registration, inspect_records=None):
    """Recompute the controls without writing or relaunching a predecessor phase."""
    _, tasks, inputs, domain, old, prior, previous = registration
    data, baseline, details, pairs, boxes, alternatives, replacements, shared, free, runs = {}, {}, {}, {}, {}, {}, {}, {}, {}, []
    snapshots, panels = {}, {}
    for pair in zip(tasks[::2], tasks[1::2]):
        a, s, _ = pair[0][0]
        options = {}
        if inspect_records is not None:
            options['inspect_records'] = lambda records, key=(a, s): inspect_records(key, records)
        sample, reference, rates, values, switches, candidates, matched, gaps, stats, snapshot, row = evaluate(
            pair, inputs, domain, old, prior, **options)
        check((row['role'], row['seed']) == (a, s), 'Model or seed changed')
        data.update(sample)
        baseline.update(reference)
        details.update(rates)
        pairs[a, s], boxes[a, s], alternatives[a, s] = values, switches, candidates
        replacements[a, s], shared[a, s], free[a, s] = matched, gaps, stats
        snapshots[a, s] = snapshot
        runs.append(row)
        for view in ap.VIEWS:
            print('VERIFIED', phase, a, s, view, flush=True)
    check(len(data) == len(details) == 18 and len(runs) == len(snapshots) == 6, 'Changed inputs')
    for row in runs:
        a, s = row['role'], row['seed']
        panel = measure(s, {k: snapshots[a, k] for k in ap.SEEDS}, inputs[2], inputs[5], br.AUDIT)
        check(np.array_equal(panel[..., 0], free[a, s][..., 1]), 'Pooled geometry count changed')
        panels[a, s] = panel
        row.update(seed_coverage=panel[0].tolist(), seed_coverage_sha256=br.bf.digest(panel))
    positives, n = inputs[6], len(inputs[2])
    (((((controls, ref), expected), verified), preserved), confirmed), geometry = previous
    check(box.single.summarize(data, baseline, positives, n, controls[0][0]) == controls[0][1]
          and box.burden.summarize(details, positives, n) == controls[1]
          and box.overlap.summarize(pairs, positives, n) == ref
          and box.summarize(boxes, n) == expected and box.summarize(alternatives, n) == verified
          and box.summarize(replacements, n) == preserved
          and box.summarize(shared, n) == confirmed and box.summarize(free, n) == geometry,
          'Previous confidence intervals changed')
    return runs, snapshots, panels


def process(phase, action, seal):
    registration = register(phase)
    reg = registration[0]
    path = common.ROOT / f'{phase}_inputs.json'
    if seal or action == 'run':
        guard.space()
    guard.FREEZE(path, reg, 'run' if seal else 'report')
    if action == 'check':
        print('CHECKED', phase, 'cross-seed coverage of geometry gaps')
        return
    runs, _, panels = replay(phase, registration)
    check(register(phase)[0] == reg, 'Changed inputs')
    guard.FREEZE(path, reg, 'report')
    n = len(registration[2][2])
    summary = dict(reg, inputs_sha256=common.sha256(path), runs=runs, seed_coverage=box.summarize(panels, n))
    if action == 'run':
        guard.space()
    guard.FREEZE(common.ROOT / f'SEEDCOV_{phase}.json', summary, action)
    print('AUDITED', phase, '36 predictions, 18 engines, 2000 refits, 144 geometry controls, 144 seed coverage panels',
          flush=True)


def dataset(phase):
    parent = base.PLANS[PLANS[phase]]
    previous = base.joint.rep.PLANS[base.joint.PLANS[parent]]
    return box.dataset_for(base.joint.alt.PLANS[previous])


if __name__ == '__main__':
    box.cli(__file__, __doc__, PLANS, 'SEEDCOV', dataset, process)

"""P19-0..2. Check whether the original loose target still has a strict candidate."""
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import common
from quant import gray_guard_box_iou as box
from quant.gray_report import check

guard, ap, br, triad, errors = box.guard, box.ap, box.br, box.triad, box.errors
PLANS = {'p190': 'p186', 'p191': 'p187', 'p192': 'p188'}
METRICS = ['below_all', 'other_occupied', 'original_occupied', 'still_hit', 'uncovered',
           'below_cutoff', 'assigned_elsewhere', 'uncovered_minus_available']


def register(phase):
    parent = PLANS[phase]
    info, tasks, inputs, domain, old, prior, previous = box.register(parent)
    ref, sha = triad.upstream('guard_box_iou', parent, 'BOXIOU')
    guard.FREEZE(common.ROOT / 'guard_box_iou' / f'{parent}_inputs.json', info, 'report')
    runs = {(r['role'], r['seed']): r for r in ref['runs']}
    check(all(ref[k] == v for k, v in info.items()) and set(prior[1]) == set(runs)
          and len(runs) == len(ref['runs']) == 6 and info['box_metrics'] == box.METRICS
          and info['box_sets'] == box.SETS and info['ious'] == [.5, .75], 'Wrong transition control')
    reg = dict(info, phase=phase, parent=parent, parent_sha256=sha, alternative_metrics=METRICS,
               primary='B shifted reserve M, all images: lost loose TP to strict FP, uncovered minus available')
    return reg, tasks, inputs, domain, old, (prior, runs), (previous, ref['boxes'])


def eligible(gts):
    return {g['id']: g for g in gts if not (g.get('ignore') or g.get('iscrowd'))}


def overlaps(d, g):
    return d['category_id'] == g['category_id'] and errors.iou(d['bbox'], g['bbox']) >= .75


def trace(gts, rows, cuts):
    """Separate what happened to each box from what happened to its original target."""
    out = np.zeros((*cuts.shape, len(METRICS)), dtype=np.int32)
    valid = eligible(gts)
    if not valid or not rows:
        return out
    loose, strict = (box.classify_indexed(gts, rows, u) for u in (.5, .75))
    matched = {gid: k for k, (state, gid) in enumerate(strict) if state == 0}
    rank = [(-d['score'], k) for k, d in enumerate(rows)]
    for k, (left, gid) in enumerate(loose):
        if left != 0 or strict[k][0] != 1:
            continue
        passed = cuts <= rows[k]['score']
        targets = {i for i, g in valid.items() if overlaps(rows[k], g)}
        check(all(i in matched and rank[matched[i]] < rank[k] for i in targets),
              'Strict false positive has a free target')
        out[..., 2 if gid in targets else 1 if targets else 0] += passed
        candidates = [j for j, d in enumerate(rows) if overlaps(d, valid[gid])]
        if not candidates:
            check(gid not in matched, 'Matched without a candidate')
            out[..., 4] += passed
            continue
        best = max(rows[j]['score'] for j in candidates)
        hit = passed & (cuts <= rows[matched[gid]]['score']) if gid in matched else np.zeros_like(passed)
        out[..., 3] += hit
        out[..., 5] += passed & (cuts > best)
        out[..., 6] += passed & ~hit & (cuts <= best)
    out[..., 7] = out[..., 4] - out[..., 5] - out[..., 6]
    return out


def direct(gts, rows, cutoff):
    """Rematch the selected prefix, then verify each missing target against all saved rows."""
    selected = [r for r in rows if r['score'] >= cutoff]
    valid = eligible(gts)
    ans = np.zeros(len(METRICS), dtype=np.int64)
    if not valid or not selected:
        return ans
    a, b = (box.classify_indexed(gts, selected, u) for u in (.5, .75))
    hit = {gid for c, gid in b if c == 0}
    for k, (state, gid) in enumerate(a):
        if state or b[k][0] != 1:
            continue
        d, orig = selected[k], valid[gid]
        if overlaps(d, orig):
            ans[2] += 1
        elif any(overlaps(d, g) for g in valid.values()):
            ans[1] += 1
        else:
            ans[0] += 1
        if gid in hit:
            ans[3] += 1
        else:
            passing = [j for j, r in enumerate(selected) if overlaps(r, orig)]
            if passing:
                check(all(b[j][0] == 0 and b[j][1] != gid for j in passing),
                      'Unmatched passing alternative')
                ans[6] += 1
            elif any(overlaps(r, orig) for r in rows):
                ans[5] += 1
            else:
                ans[4] += 1
    ans[7] = ans[4] - sum(ans[5:7])
    return ans


def measure(rows, inputs, cuts, weights, counts, audit):
    ids, cats, gt = inputs[2:5]
    groups = triad.identity.detections(rows)
    result = np.zeros((*weights.shape, 2, len(METRICS)), dtype=np.int32)
    for k, iid in enumerate(ids):
        grid = cuts[:, inputs[9][k]]
        x = result[:, k]
        for cid in cats:
            targets, dets = gt[cid, iid], groups[cid, iid]
            if not targets or not dets:
                continue
            y = trace(targets, dets, grid)
            for j in audit:
                for b, cutoff in enumerate(grid[j]):
                    check(np.array_equal(y[j, b], direct(targets, dets, cutoff)), 'Rematch changed alternatives')
            x += y
        ref = counts[:, k]
        check(np.array_equal(x[..., :3].sum(-1), ref[..., 1])
              and np.array_equal(x[..., 3:7].sum(-1), ref[..., 1])
              and np.array_equal(x[..., 3], ref[..., 10])
              and (x[..., 2] <= x[..., 3]).all(), 'Lost box or target')
    return result


def evaluate(pair, inputs, domain, old, prior, smoke=False, *, inspect_precision=None):
    a, s, _ = pair[0][0]
    weights = inputs[5][br.AUDIT] if smoke else inputs[5]
    audit = range(len(weights)) if smoke else br.AUDIT
    stats = np.empty((len(weights), 2, 3, 2, 2, len(METRICS)), dtype=np.int64)
    seen = set()

    def collect(v, task, grids, items, both):
        for t, rows in box.gr.predictions(task, inputs, domain):
            check((v, t) not in seen, 'Duplicate view or precision')
            seen.add((v, t))
            x = measure(rows, inputs, grids[a, s, t], weights, items[t], audit)
            stats[:, v, triad.TAGS.index(t)] = box.pool(x, weights, both)
            if inspect_precision is not None:
                inspect_precision(v, t, rows, grids[a, s, t], x, both)

    data, base, details, pairs, boxes, row = box.evaluate(pair, inputs, domain, old, prior[0], smoke,
                                                          inspect_view=collect)
    ref = prior[1][a, s]
    check(len(seen) == 6 and all(row[k] == ref[k] for k in row if not smoke or not k.endswith('_sha256')),
          'Box transition controls changed')
    check(np.array_equal(stats[..., :3].sum(-1), boxes[..., 1])
          and np.array_equal(stats[..., 3:7].sum(-1), boxes[..., 1])
          and np.array_equal(stats[..., 3], boxes[..., 10]), 'Pooled totals disagree')
    row.update(alternatives=stats[0].tolist(), alternatives_sha256=br.bf.digest(stats))
    return data, base, details, pairs, boxes, stats, row


def process(phase, action, seal):
    reg, tasks, inputs, domain, old, prior, previous = register(phase)
    path = common.ROOT / f'{phase}_inputs.json'
    if seal or action == 'run':
        guard.space()
    guard.FREEZE(path, reg, 'run' if seal else 'report')
    if action == 'check':
        print('CHECKED', phase, 'retained candidates for lost targets')
        return
    data, baseline, details, pairs, boxes, alternatives, runs = {}, {}, {}, {}, {}, {}, []
    for pair in zip(tasks[::2], tasks[1::2]):
        a, s, _ = pair[0][0]
        sample, base, rates, values, switches, stats, row = evaluate(pair, inputs, domain, old, prior)
        check((row['role'], row['seed']) == (a, s), 'Model or seed changed')
        data.update(sample)
        baseline.update(base)
        details.update(rates)
        pairs[a, s], boxes[a, s], alternatives[a, s] = values, switches, stats
        runs.append(row)
        for view in ap.VIEWS:
            print('VERIFIED', phase, a, s, view, flush=True)
    check(len(data) == len(details) == 18 and len(runs) == 6 and register(phase)[0] == reg, 'Changed inputs')
    guard.FREEZE(path, reg, 'report')
    positives, n = inputs[6], len(inputs[2])
    (controls, ref), expected = previous
    check(box.single.summarize(data, baseline, positives, n, controls[0][0]) == controls[0][1]
          and box.burden.summarize(details, positives, n) == controls[1]
          and box.overlap.summarize(pairs, positives, n) == ref
          and box.summarize(boxes, n) == expected, 'Previous confidence intervals changed')
    summary = dict(reg, inputs_sha256=common.sha256(path), runs=runs, alternatives=box.summarize(alternatives, n))
    if action == 'run':
        guard.space()
    guard.FREEZE(common.ROOT / f'ALTERNATE_{phase}.json', summary, action)
    print('AUDITED', phase, '36 predictions, 18 engines, 2000 refits, 144 box controls, 144 alternative panels', flush=True)


if __name__ == '__main__':
    box.cli(__file__, __doc__, PLANS, 'ALTERNATE', lambda p: box.dataset_for(PLANS[p]), process)

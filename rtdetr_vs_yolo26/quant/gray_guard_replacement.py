"""P19-3..5. One-to-one replacement bounds with both sets of original matches preserved."""
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import common
from quant import gray_band_ceiling as ceiling
from quant import gray_guard_alternatives as alt
from quant.gray_report import check

guard, ap, br, triad, box = alt.guard, alt.ap, alt.br, alt.triad, alt.box
PLANS = {'p193': 'p190', 'p194': 'p191', 'p195': 'p192'}
METRICS = ['low', 'full_matching', 'full_preserved', 'limited_covered', 'limited_matching',
           'limited_preserved', 'kept', 'reserve', 'excluded_by_tie', 'limited_margin',
           'full_margin', 'lost_to_limit']


def register(phase):
    parent = PLANS[phase]
    info, tasks, inputs, domain, old, prior, previous = alt.register(parent)
    ref, sha = triad.upstream('guard_alternatives', parent, 'ALTERNATE')
    guard.FREEZE(common.ROOT / 'guard_alternatives' / f'{parent}_inputs.json', info, 'report')
    runs = {(r['role'], r['seed']): r for r in ref['runs']}
    check(all(ref[k] == v for k, v in info.items()) and set(prior[1]) == set(runs)
          and len(runs) == len(ref['runs']) == 6 and info['alternative_metrics'] == alt.METRICS
          and info['box_sets'] == box.SETS and info['ious'] == [.5, .75], 'Wrong alternative control')
    reg = dict(info, phase=phase, parent=parent, parent_sha256=sha, replacement_metrics=METRICS,
               reserve_budget='next k per image, no partial ties',
               primary='B shifted reserve M, all images: twice limited preserved minus low')
    return reg, tasks, inputs, domain, old, (prior, runs), (previous, ref['alternatives'])


def limited_end(scores, k):
    """Append at most k rows to a closed score prefix, keeping whole score groups."""
    n = len(scores)
    check(0 <= k <= n and (k in (0, n) or scores[k-1] > scores[k]), 'Partial tie at original cutoff')
    stop = min(2*k, n)
    while k < stop < n and scores[stop-1] == scores[stop]:
        stop -= 1
    return stop


def matching(edges, audit):
    owners = ceiling.assignment([np.flatnonzero(row).tolist() for row in edges])
    check(len(set(owners.values())) == len(owners) and all(edges[i, j] for j, i in owners.items()),
          'Invalid matching')
    if audit:
        check(len(owners) == ceiling.verified_size(edges), 'Assignment mismatch')
    return owners


def preserves(gts, kept, loose, strict, swaps):
    """Move below-cutoff coordinates into their assigned slots, keeping scores and tie order."""
    after = kept.copy()
    expected = strict.copy()
    for k, candidate in swaps.items():
        after[k] = dict(kept[k], bbox=candidate['bbox'])
        expected[k] = loose[k]
    return (box.classify_indexed(gts, after, .5) == loose and
            box.classify_indexed(gts, after, .75) == expected)


def class_counts(gts, rows, k, limit, audit):
    """A usable edge must work alone. Also rematch each complete assignment."""
    valid = alt.eligible(gts)
    counts = np.zeros(6, dtype=np.int64)
    if not valid or not k or k == len(rows):
        return counts
    kept, pool = rows[:k], rows[k:]
    loose, strict = (box.classify_indexed(gts, kept, u) for u in (.5, .75))
    found = {gid for state, gid in strict if state == 0}
    slots, links = [], []
    for i, (state, gid) in enumerate(loose):
        if state != 0 or strict[i][0] != 1 or gid in found:
            continue
        target = valid[gid]
        if any(alt.overlaps(d, target) for d in kept):
            continue
        edges = [alt.overlaps(d, target) for d in pool]
        if any(edges):
            slots.append(i)
            links.append(edges)
    if not slots:
        return counts
    eligible = np.array(links, dtype=bool)
    usable = eligible.copy()
    for i, j in zip(*np.nonzero(eligible)):
        usable[i, j] = preserves(gts, kept, loose, strict, {slots[i]: pool[j]})
    for start, size in ((0, len(pool)), (3, limit-k)):
        graph = eligible[:, :size]
        free = matching(graph, audit)
        safe = matching(usable[:, :size], audit)
        swaps = {slots[i]: pool[j] for j, i in safe.items()}
        check(preserves(gts, kept, loose, strict, swaps), 'Joint replacement changed preserved matches')
        counts[start:start+3] = [graph.any(axis=1).sum(), len(free), len(safe)]
    check(counts[0] == len(slots) and (counts[3:] <= counts[:3]).all()
          and all(a >= b >= c for a, b, c in counts.reshape(2, 3)), 'Invalid replacement bounds')
    return counts


def image_counts(groups, gt, cats, iid, cuts, audit):
    scores = sorted((d['score'] for c in cats for d in groups[c, iid]), reverse=True)
    sizes = np.searchsorted(-np.asarray(scores), -cuts, side='right')
    verify = set(sizes[list(audit)].ravel())
    x = np.empty((*cuts.shape, len(METRICS)), dtype=np.int32)
    for k in np.unique(sizes):
        end = limited_end(scores, k)
        counts = np.zeros(len(METRICS), dtype=np.int64)
        counts[6:9] = [k, end-k, min(2*k, len(scores))-end]
        if k and k < len(scores):
            for c in cats:
                rows = groups[c, iid]
                if not rows or not gt[c, iid]:
                    continue
                head = sum(d['score'] >= scores[k-1] for d in rows)
                stop = sum(d['score'] >= scores[end-1] for d in rows)
                counts[:6] += class_counts(gt[c, iid], rows, head, stop, k in verify)
        counts[9:] = [2*counts[5]-counts[0], 2*counts[2]-counts[0], counts[2]-counts[5]]
        x[sizes == k] = counts
    for j in audit:
        for b, cutoff in enumerate(cuts[j]):
            left = [s for s in scores if s >= cutoff]
            right = [s for s in scores if s < cutoff]
            reserve = len(right) if len(right) <= len(left) else sum(s > right[len(left)] for s in right)
            check(tuple(x[j, b, 6:8]) == (len(left), reserve), 'Prefix budget changed')
    return x


def measure(rows, inputs, cuts, weights, control, audit):
    ids, cats, gt = inputs[2:5]
    groups = triad.identity.detections(rows)
    x = np.empty((*weights.shape, 2, len(METRICS)), dtype=np.int32)
    for i, iid in enumerate(ids):
        x[:, i] = image_counts(groups, gt, cats, iid, cuts[:, inputs[9][i]], audit)
        check(np.array_equal(x[:, i, :, 0], control[:, i, :, 5]), 'Low-score subset changed')
    return x


def evaluate(pair, inputs, domain, old, prior, smoke=False, *, inspect_precision=None):
    a, s, _ = pair[0][0]
    weights = inputs[5][br.AUDIT] if smoke else inputs[5]
    audit = range(len(weights)) if smoke else br.AUDIT
    stats = np.empty((len(weights), 2, 3, 2, 2, len(METRICS)), dtype=np.int64)
    seen = set()

    def collect(v, t, rows, grid, control, both):
        check((v, t) not in seen, 'Duplicate view or precision')
        seen.add((v, t))
        x = measure(rows, inputs, grid, weights, control, audit)
        stats[:, v, triad.TAGS.index(t)] = box.pool(x, weights, both)
        if inspect_precision is not None:
            inspect_precision(v, t, rows, grid, control, both)

    *history, alternatives, row = alt.evaluate(pair, inputs, domain, old, prior[0], smoke,
                                               inspect_precision=collect)
    ref = prior[1][a, s]
    check(len(seen) == 6 and all(row[k] == ref[k] for k in row if not smoke or not k.endswith('_sha256')),
          'Alternative controls changed')
    check(np.array_equal(stats[..., 0], alternatives[..., 5]), 'Pooled totals disagree')
    row.update(replacement=stats[0].tolist(), replacement_sha256=br.bf.digest(stats))
    return (*history, alternatives, stats, row)


def process(phase, action, seal):
    reg, tasks, inputs, domain, old, prior, previous = register(phase)
    path = common.ROOT / f'{phase}_inputs.json'
    if seal or action == 'run':
        guard.space()
    guard.FREEZE(path, reg, 'run' if seal else 'report')
    if action == 'check':
        print('CHECKED', phase, 'one-to-one replacement with original matches preserved')
        return
    data, baseline, details, pairs, boxes, alternatives, replacements, runs = {}, {}, {}, {}, {}, {}, {}, []
    for pair in zip(tasks[::2], tasks[1::2]):
        a, s, _ = pair[0][0]
        sample, base, rates, values, switches, candidates, stats, row = evaluate(pair, inputs, domain, old, prior)
        check((row['role'], row['seed']) == (a, s), 'Model or seed changed')
        data.update(sample)
        baseline.update(base)
        details.update(rates)
        pairs[a, s], boxes[a, s], alternatives[a, s] = values, switches, candidates
        replacements[a, s] = stats
        runs.append(row)
        for view in ap.VIEWS:
            print('VERIFIED', phase, a, s, view, flush=True)
    check(len(data) == len(details) == 18 and len(runs) == 6 and register(phase)[0] == reg, 'Changed inputs')
    guard.FREEZE(path, reg, 'report')
    positives, n = inputs[6], len(inputs[2])
    ((controls, ref), expected), verified = previous
    check(box.single.summarize(data, baseline, positives, n, controls[0][0]) == controls[0][1]
          and box.burden.summarize(details, positives, n) == controls[1]
          and box.overlap.summarize(pairs, positives, n) == ref
          and box.summarize(boxes, n) == expected
          and box.summarize(alternatives, n) == verified, 'Previous confidence intervals changed')
    summary = dict(reg, inputs_sha256=common.sha256(path), runs=runs, replacement=box.summarize(replacements, n))
    if action == 'run':
        guard.space()
    guard.FREEZE(common.ROOT / f'REPLACE_{phase}.json', summary, action)
    print('AUDITED', phase, '36 predictions, 18 engines, 2000 refits, 144 alternative controls, 144 replacement panels', flush=True)


if __name__ == '__main__':
    box.cli(__file__, __doc__, PLANS, 'REPLACE', lambda p: box.dataset_for(alt.PLANS[PLANS[p]]), process)

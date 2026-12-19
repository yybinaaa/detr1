"""P19-6..8. Candidate coverage of the same missing annotation across views and precisions."""
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import common
from quant import gray_guard_replacement as rep
from quant.gray_report import check

guard, ap, br, triad, box, alt = rep.guard, rep.ap, rep.br, rep.triad, rep.box, rep.alt
PLANS = {'p196': 'p193', 'p197': 'p194', 'p198': 'p195'}
METRICS = ['uncovered', 'shared', 'other_only', 'here_only', 'both_views',
           'here_fp16', 'here_int8', 'here_mixed', 'other_fp16', 'other_int8', 'other_mixed',
           'here_empty_other_anchor', 'here_fp16_alone', 'here_int8_alone', 'here_mixed_alone',
           'shared_margin']


def register(phase):
    parent = PLANS[phase]
    info, tasks, inputs, domain, old, prior, previous = rep.register(parent)
    ref, sha = triad.upstream('guard_replacement', parent, 'REPLACE')
    guard.FREEZE(common.ROOT / 'guard_replacement' / f'{parent}_inputs.json', info, 'report')
    runs = {(r['role'], r['seed']): r for r in ref['runs']}
    check(all(ref[k] == val for k, val in info.items()) and set(prior[1]) == set(runs)
          and len(runs) == len(ref['runs']) == 6 and info['replacement_metrics'] == rep.METRICS
          and info['alternative_metrics'] == alt.METRICS and info['box_sets'] == box.SETS
          and list(triad.TAGS) == ['fp16', 'int8', 'mixed'] and info['ious'] == [.5, .75],
          'Wrong replacement control')
    reg = dict(info, phase=phase, parent=parent, parent_sha256=sha, joint_metrics=METRICS,
               primary='B shifted reserve M, all images: twice shared six-way gap minus uncovered')
    return reg, tasks, inputs, domain, old, (prior, runs), (previous, ref['replacement'])


def features(here, other, anchor):
    """Flags refer to coverage by any candidate, irrespective of its working-point assignment."""
    check(not here[anchor], 'Covered target in uncovered subset')
    h, o = any(here), any(other)
    shared = not (h or o)
    return np.array([1, shared, o and not h, h and not o, h and o, *here, *other,
                     not h and other[anchor], *(x and sum(here) == 1 for x in here),
                     1 if shared else -1], dtype=np.int32)


def coverage(g, groups):
    return tuple(tuple(any(alt.overlaps(d, g) for d in groups[v, t]) for t in range(3))
                 for v in range(2))


def events(gts, rows):
    if not rows:
        return {}
    loose, strict = (box.classify_indexed(gts, rows, u) for u in (.5, .75))
    return {gid: rows[k]['score'] for k, (state, gid) in enumerate(loose)
            if state == 0 and strict[k][0] == 1}


def audit_prefix(gts, groups, v, t, cutoff):
    """Select before matching and rescan all six lists by ID, without the coverage cache."""
    rows = [r for r in groups[v, t] if r['score'] >= cutoff]
    ids = events(gts, rows)
    answer = {}
    for g in gts:
        if g['id'] not in ids or g.get('ignore') or g.get('iscrowd'):
            continue
        masks = []
        for view in (v, 1-v):
            masks.append([any(d['category_id'] == g['category_id'] and
                              alt.errors.iou(g['bbox'], d['bbox']) >= .75
                              for d in groups[view, j]) for j in range(3)])
        if not masks[0][t]:
            answer[g['id']] = tuple(features(*masks, t))
    return answer


def measure(inputs, records, weights, audit, *, inspect_shared=None):
    ids, cats, gt = inputs[2:5]
    check(set(records) == {(v, t) for v in range(2) for t in range(3)}, 'Need six candidate lists')
    # Cache only the switches with zero strict coverage in their own list.
    gaps = {key: [[] for _ in ids] for key in records}
    for i, iid in enumerate(ids):
        for cid in cats:
            targets = gt[cid, iid]
            if not targets:
                continue
            valid = alt.eligible(targets)
            check(len(valid) == sum(not (g.get('ignore') or g.get('iscrowd')) for g in targets),
                  'Duplicate valid target ID')
            groups = {key: obs[0][cid, iid] for key, obs in records.items()}
            masks = {}
            for (v, t), rows in groups.items():
                switches = events(targets, rows)
                selected = {}
                for gid, score in switches.items():
                    if gid not in masks:
                        masks[gid] = coverage(valid[gid], groups)
                    here, other = masks[gid][v], masks[gid][1-v]
                    if not here[t]:
                        flags = features(here, other, t)
                        gaps[v, t][i].append((score, flags, valid[gid]))
                        selected[gid] = (score, tuple(flags))
                if switches:
                    grid = records[v, t][1][:, inputs[9][i]]
                    for cutoff in np.unique(grid[list(audit)]):
                        expected = {gid: flags for gid, (score, flags) in selected.items() if score >= cutoff}
                        check(audit_prefix(targets, groups, v, t, cutoff) == expected, 'Target replay changed')
    stats = np.empty((len(weights), 2, 3, 2, 2, len(METRICS)), dtype=np.int64)
    for (v, t), (_, grid, reference, both) in records.items():
        x = np.zeros((*weights.shape, 2, len(METRICS)), dtype=np.int32)
        for i, entries in enumerate(gaps[v, t]):
            for score, flags, _ in entries:
                x[:, i] += (grid[:, inputs[9][i]] <= score)[..., None] * flags
        check(np.array_equal(x[..., 0], reference), 'Uncovered count changed before pooling')
        stats[:, v, t] = box.pool(x, weights, both)
        if inspect_shared is not None:
            inspect_shared(v, t, records, gaps[v, t], x[..., 1])
        del x
    check(np.array_equal(stats[..., 0], stats[..., 1:5].sum(-1))
          and np.array_equal(stats[..., 15], 2*stats[..., 1]-stats[..., 0]), 'Gap partition changed')
    return stats


def evaluate(pair, inputs, domain, old, prior, smoke=False, *, inspect_shared=None):
    a, s, _ = pair[0][0]
    records = {}

    def collect(v, t, rows, grid, control, both):
        key = (v, triad.TAGS.index(t))
        check(key not in records, 'Duplicate view or precision')
        records[key] = (triad.identity.detections(rows), grid, control[..., 4].copy(), both)

    *history, alternatives, replacements, row = rep.evaluate(
        pair, inputs, domain, old, prior[0], smoke, inspect_precision=collect)
    ref = prior[1][a, s]
    check(all(row[k] == ref[k] for k in row if not smoke or not k.endswith('_sha256')),
          'Replacement controls changed')
    weights = inputs[5][br.AUDIT] if smoke else inputs[5]
    stats = measure(inputs, records, weights, range(len(weights)) if smoke else br.AUDIT,
                    inspect_shared=inspect_shared)
    check(np.array_equal(stats[..., 0], alternatives[..., 4]), 'Pooled uncovered totals disagree')
    row.update(joint=stats[0].tolist(), joint_sha256=br.bf.digest(stats))
    return (*history, alternatives, replacements, stats, row)


def process(phase, action, seal):
    reg, tasks, inputs, domain, old, prior, previous = register(phase)
    path = common.ROOT / f'{phase}_inputs.json'
    if seal or action == 'run':
        guard.space()
    guard.FREEZE(path, reg, 'run' if seal else 'report')
    if action == 'check':
        print('CHECKED', phase, 'same-annotation coverage across views and precisions')
        return
    data, baseline, details, pairs, boxes, alternatives, replacements, joint, runs = {}, {}, {}, {}, {}, {}, {}, {}, []
    for pair in zip(tasks[::2], tasks[1::2]):
        a, s, _ = pair[0][0]
        sample, base, rates, values, switches, candidates, matched, stats, row = evaluate(
            pair, inputs, domain, old, prior)
        check((row['role'], row['seed']) == (a, s), 'Model or seed changed')
        data.update(sample)
        baseline.update(base)
        details.update(rates)
        pairs[a, s], boxes[a, s], alternatives[a, s] = values, switches, candidates
        replacements[a, s], joint[a, s] = matched, stats
        runs.append(row)
        for view in ap.VIEWS:
            print('VERIFIED', phase, a, s, view, flush=True)
    check(len(data) == len(details) == 18 and len(runs) == 6 and register(phase)[0] == reg, 'Changed inputs')
    guard.FREEZE(path, reg, 'report')
    positives, n = inputs[6], len(inputs[2])
    (((controls, ref), expected), verified), preserved = previous
    check(box.single.summarize(data, baseline, positives, n, controls[0][0]) == controls[0][1]
          and box.burden.summarize(details, positives, n) == controls[1]
          and box.overlap.summarize(pairs, positives, n) == ref
          and box.summarize(boxes, n) == expected and box.summarize(alternatives, n) == verified
          and box.summarize(replacements, n) == preserved, 'Previous confidence intervals changed')
    summary = dict(reg, inputs_sha256=common.sha256(path), runs=runs, joint=box.summarize(joint, n))
    if action == 'run':
        guard.space()
    guard.FREEZE(common.ROOT / f'JOINT_{phase}.json', summary, action)
    print('AUDITED', phase, '36 predictions, 18 engines, 2000 refits, 144 replacement controls, 144 joint panels',
          flush=True)


if __name__ == '__main__':
    box.cli(__file__, __doc__, PLANS, 'JOINT',
            lambda p: box.dataset_for(alt.PLANS[rep.PLANS[PLANS[p]]]), process)

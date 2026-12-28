"""P20-6..8. Check the other model at each cross-seed gap, with matched operating points."""
from itertools import product
from pathlib import Path
import shutil
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import common
from quant import gray_guard_seed_coverage as seed
from quant.gray_report import check

ap, br, triad, box, guard = seed.ap, seed.br, seed.triad, seed.box, seed.guard
PLANS = {'p206': 'p203', 'p207': 'p204', 'p208': 'p205'}
METRICS = ['no_seed', 'no_model', 'other_class_only', 'same_class', 'paired_hit',
           'other_seed_only_hit', 'same_without_hit', 'shared_margin', 'reciprocal_gap']
CELLS = tuple(product(range(2), range(3)))
MODELS = {'B': 'F', 'F': 'B'}


def register(phase):
    parent = PLANS[phase]
    registration = seed.register(parent)
    info = registration[0]
    ref, sha = triad.upstream('guard_seed_coverage', parent, 'SEEDCOV')
    guard.FREEZE(common.ROOT / 'guard_seed_coverage' / f'{parent}_inputs.json', info, 'report')
    check(all(ref[k] == val for k, val in info.items()) and info['seed_coverage_metrics'] == seed.METRICS
          and info['box_sets'] == box.SETS and info['audit_indices'] == list(ap.AUDIT)
          and list(br.AUDIT) == [0, 1, 1000, 2000]
          and triad.identity.errors.SCORE_THRESHOLD == .001 and triad.identity.errors.MAX_DETECTIONS == 300,
          'Wrong cross-seed or list controls')
    reg = dict(info, phase=phase, parent=parent, parent_sha256=sha, model_coverage_metrics=METRICS,
               primary='B shifted reserve M, all images: twice both-model absence minus no seed',
               other_hits='same view, precision and policy, separately fitted', minimum_score=.001,
               max_detections=300)
    return reg, registration, ref


def strict_hits(records, inputs, audit):
    """One score per matched ID. Replay selected prefixes independently on the audit draws."""
    ids, cats, gt = inputs[2:5]
    labels = np.asarray(inputs[9])
    check(set(records) == set(CELLS), 'Incomplete model predictions')
    index = {iid: i for i, iid in enumerate(ids)}
    hits = {}
    for cell, (groups, grid, _, _) in records.items():
        _, scores = triad.identity.matches(ids, cats, gt, groups, .75)
        selected = {key: grid[:, labels[index[key[0]]]] <= score for key, score in scores.items()}
        for j in audit:
            for b in range(2):
                _, direct = triad.identity.matches(ids, cats, gt, groups, .75, grid[j, labels, b])
                check(set(direct) == {k for k, mask in selected.items() if mask[j, b]},
                      'Actual working-point assignments changed')
        hits[cell] = selected
    return hits


def prepare(snapshots, hits):
    """Join on the full annotation key, never on list offsets or class totals."""
    required = set(product(MODELS, ap.SEEDS))
    check(set(snapshots) == set(hits) == required, 'Missing model or seed')
    keys = snapshots['B', ap.SEEDS[0]][0].keys()
    for key, (profile, events, groups) in snapshots.items():
        check(profile.keys() == keys and set(events) == set(groups) == set(hits[key]) == set(CELLS),
              'Changed annotation IDs or views')
        check(all(not same or any_box for any_box, same in profile.values()), 'Invalid candidate profile')
        for cell in CELLS:
            check(all(profile[k][1] for k in hits[key][cell]), 'Strict hit without a candidate')
            check(all(not profile[k][0] for k in events[cell]), 'Event with geometry coverage')
    return {a: {key: (any(snapshots[a, s][0][key][0] for s in ap.SEEDS),
                      any(snapshots[a, s][0][key][1] for s in ap.SEEDS))
                for key in keys} for a in MODELS}


def audit_cell(a, s, cell, snapshots, hits, index, weights, values, audit):
    """Independent annotation sets and explicit copies, including the reference-only subgroup."""
    other = MODELS[a]
    absent, same = {}, set()
    for role in MODELS:
        profiles = [snapshots[role, k][0] for k in ap.SEEDS]
        absent[role] = set.intersection(*({key for key, flags in p.items() if not flags[0]} for p in profiles))
        if role == other:
            same = set.union(*({key for key, flags in p.items() if flags[1]} for p in profiles))
    _, events, groups = snapshots[a, s]
    for j in audit:
        for b in range(2):
            def active(masks):
                return {key for key, mask in masks.items() if mask[j, b]}

            anchors = active(events[cell]) & absent[a]
            shared = anchors & absent[other]
            matched = anchors & same
            paired = anchors & active(hits[other, s][cell])
            found = anchors & set.union(*(active(hits[other, t][cell]) for t in ap.SEEDS))
            reciprocal = shared & set.union(*(active(snapshots[other, t][1][cell]) for t in ap.SEEDS))
            sets = [anchors, shared, anchors - shared - matched, matched, paired, found - paired,
                    matched - found, set(), reciprocal]
            rows = np.zeros((2, len(METRICS)), dtype=np.int64)
            for key in anchors:
                i = index[key[0]]
                for _ in range(int(weights[j, i])):
                    for group in range(1 + int(groups[cell][j, i, b])):
                        rows[group] += [key in items for items in sets]
            rows[:, 7] = 2 * rows[:, 1] - rows[:, 0]
            check(np.array_equal(rows, values[j, b]), 'Cross-model annotation audit changed')


def measure(a, s, snapshots, hits, coverage, ids, weights, audit):
    other = MODELS[a]
    index = {iid: i for i, iid in enumerate(ids)}
    _, events, groups = snapshots[a, s]
    result = np.zeros((len(weights), 2, 3, 2, 2, len(METRICS)), dtype=np.int64)
    for cell in CELLS:
        v, t = cell
        values = result[:, v, t]
        for key, mask in events[cell].items():
            if coverage[a][key][0]:
                continue
            i = index[key[0]]
            present, correct = coverage[other][key]
            paired = hits[other, s][cell].get(key, False)
            found = np.zeros_like(mask, dtype=bool)
            repeat = np.zeros_like(found)
            for k in ap.SEEDS:
                found |= hits[other, k][cell].get(key, False)
                if not present:
                    repeat |= snapshots[other, k][1][cell].get(key, False)
            x = np.zeros((*mask.shape, len(METRICS)), dtype=np.int64)
            x[..., 0] = mask
            x[..., 1] = mask & (not present)
            x[..., 2] = mask & (present and not correct)
            x[..., 3] = mask & correct
            x[..., 4] = mask & paired
            x[..., 5] = mask & found & np.logical_not(paired)
            x[..., 6] = mask & correct & ~found
            x[..., 7] = 2*x[..., 1] - x[..., 0]
            x[..., 8] = mask & repeat
            x *= weights[:, i, None, None]
            values[:, :, 0] += x
            values[:, :, 1] += x * groups[cell][:, i, :, None]
        audit_cell(a, s, cell, snapshots, hits, index, weights, values, audit)
    check(np.array_equal(result[..., 0], result[..., 1:4].sum(-1))
          and np.array_equal(result[..., 3], result[..., 4:7].sum(-1))
          and (result[..., 8] <= result[..., 1]).all(), 'Invalid model partition')
    return result


def unique_targets(snapshots, coverage):
    """Deduplicate across reference seeds for the unresampled all-image panels only."""
    out = []
    for v, t in CELLS:
        for b in range(2):
            sets = {a: {k for s in ap.SEEDS for k, mask in snapshots[a, s][1][v, t].items()
                        if mask[0, b] and not coverage[a][k][0]} for a in MODELS}
            row = dict(view=ap.VIEWS[v], precision=triad.TAGS[t], policy=b,
                       intersection=len(sets['B'] & sets['F']))
            for a, other in MODELS.items():
                row[a] = dict(no_seed=len(sets[a]), no_model=sum(not coverage[other][k][0] for k in sets[a]))
                check(row['intersection'] <= row[a]['no_model'], 'Invalid shared IDs')
            out.append(row)
    return out


def space():
    guard.space()
    check(shutil.disk_usage(common.ROOT).free >= (16973824 + 16384) * 1024,
          'Insufficient space including output allowance')


def replay(phase, registration, ref, inspect_records=None):
    """Rebuild all controls and expose each model's records before releasing them."""
    inputs = registration[2]
    ids, weights = inputs[2], inputs[5]
    hits, panels = {}, {}

    def collect(key, records):
        check(key not in hits, 'Repeated model and seed')
        hits[key] = strict_hits(records, inputs, br.AUDIT)
        if inspect_records is not None:
            inspect_records(key, records)

    runs, snapshots, controls = seed.replay(phase, registration, collect)
    check(runs == ref['runs'] and box.summarize(controls, len(ids)) == ref['seed_coverage'],
          'Previous seed counts or intervals changed')
    coverage = prepare(snapshots, hits)
    for row in runs:
        a, s = row['role'], row['seed']
        panel = measure(a, s, snapshots, hits, coverage, ids, weights, br.AUDIT)
        check(np.array_equal(panel[..., 0], controls[a, s][..., 1]), 'Cross-seed denominator changed')
        panels[a, s] = panel
        row.update(model_coverage=panel[0].tolist(), model_coverage_sha256=br.bf.digest(panel))
    return runs, snapshots, coverage, panels


def process(phase, action, seal):
    reg, registration, ref = register(phase)
    path = common.ROOT / f'{phase}_inputs.json'
    if seal or action == 'run':
        space()
    guard.FREEZE(path, reg, 'run' if seal else 'report')
    if action == 'check':
        print('CHECKED', phase, 'cross-model coverage and matched hits')
        return
    runs, snapshots, coverage, panels = replay(phase, registration, ref)
    check(register(phase)[0] == reg, 'Changed model inputs')
    guard.FREEZE(path, reg, 'report')
    summary = dict(reg, inputs_sha256=common.sha256(path), runs=runs,
                   model_coverage=box.summarize(panels, len(registration[2][2])),
                   unique_targets=unique_targets(snapshots, coverage))
    if action == 'run':
        space()
    guard.FREEZE(common.ROOT / f'MODELCOV_{phase}.json', summary, action)
    print('AUDITED', phase, '36 predictions, 18 engines, 2000 refits, 144 seed controls, 144 model panels',
          flush=True)


if __name__ == '__main__':
    box.cli(__file__, __doc__, PLANS, 'MODELCOV', lambda phase: seed.dataset(PLANS[phase]), process)

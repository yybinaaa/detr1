"""P21-0..2. Single-box translation and fixed-center size bounds at shared localization gaps."""
from itertools import product
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import common
from quant import gray_guard_model_coverage as model
from quant.gray_report import check

base, box, guard, br = model.seed.base, model.box, model.guard, model.br
PLANS = {'p210': 'p206', 'p211': 'p207', 'p212': 'p208'}
METRICS = ['no_model', 'translation', 'resize', 'translation_only', 'resize_only',
           'either', 'neither', 'translation_margin']


def register(phase):
    parent = PLANS[phase]
    info, registration, previous = model.register(parent)
    ref, sha = model.triad.upstream('guard_model_coverage', parent, 'MODELCOV')
    guard.FREEZE(common.ROOT / 'guard_model_coverage' / f'{parent}_inputs.json', info, 'report')
    check(all(ref[k] == v for k, v in info.items()) and info['model_coverage_metrics'] == model.METRICS
          and len(ref['unique_targets']) == 12 and info['ious'] == [.5, .75], 'Wrong shared-gap controls')
    reg = dict(info, phase=phase, parent=parent, parent_sha256=sha, alignment_metrics=METRICS,
               primary='B shifted reserve M, all images: twice translation minus shared absence',
               alignment_box='original loose TP becoming strict FP, no clipping or reassignment')
    return reg, registration, previous, ref


def sizes(length, offset):
    # Before containment the intersection length is affine in the variable side.
    # Beyond containment increasing that side only increases the union.
    return [x for x in (length - 2*offset, length + 2*offset) if x > 0]


def bounds(d, g):
    """Best IoU after either translating this detection or resizing it about its own center."""
    x, y, w, h = d
    u, v, a, b = g
    check(min(w, h, a, b) > 0 and np.isfinite([d, g]).all(), 'Invalid matched box')
    dx, dy = abs(x-u+(w-a)/2), abs(y-v+(h-b)/2)
    translation = base.translation_bound(d, g)
    resize = 0.
    for width, height in product(sizes(a, dx), sizes(b, dy)):
        area = min(a, width) * min(b, height)
        resize = max(resize, area / (width*height + a*b - area))
    return translation, resize


def direct(d, g):
    """Independent coordinate construction, including all positive edge coincidences."""
    x, y, w, h = d
    u, v, a, b = g
    cx, cy = x+w/2, y+h/2
    centered = [(a-w)/2, (b-h)/2, w, h]
    translation = box.errors.iou(centered, [0., 0., a, b])
    radii = product([abs(cx-u), abs(cx-u-a)], [abs(cy-v), abs(cy-v-b)])
    resize = max(box.errors.iou([cx-r, cy-t, 2*r, 2*t], g) for r, t in radii if r > 0 and t > 0)
    return translation, resize


def transitions(gts, rows):
    loose, strict = (box.classify_indexed(gts, rows, t) for t in (.5, .75))
    return {gid: j for j, (state, gid) in enumerate(loose) if state == 0 and strict[j][0] == 1}


def trace(gts, rows, cuts, audit):
    """Keep the original row index even when two scores coincide."""
    if not rows or not gts:
        return {}
    targets = base.joint.alt.eligible(gts)
    indices = transitions(gts, rows)
    out = {}
    for gid, j in indices.items():
        d, g = rows[j]['bbox'], targets[gid]['bbox']
        t, s = bounds(d, g)
        td, sd = direct(d, g)
        check(np.allclose([t, s], [td, sd], rtol=0., atol=1.e-10)
              and (t >= .75, s >= .75) == (td >= .75, sd >= .75), 'Box bound audit changed')
        check(min(t, s) + 1.e-10 >= box.errors.iou(d, g), 'Bound below observed IoU')
        out[gid] = (rows[j]['score'], t >= .75, s >= .75)
    for cut in np.unique(cuts[list(audit)]):
        selected = [j for j, row in enumerate(rows) if row['score'] >= cut]
        if not selected:
            continue
        found = transitions(gts, [rows[j] for j in selected])
        check({k: selected[j] for k, j in found.items()} ==
              {k: j for k, j in indices.items() if rows[j]['score'] >= cut},
              'Selected prefix changed original detection')
    return out


def collect(records, inputs, audit):
    ids, gt, folds = inputs[2], inputs[4], inputs[9]
    index = {iid: i for i, iid in enumerate(ids)}
    panels = {}
    for cell, (groups, grid, _, _) in records.items():
        entries = {}
        for (cid, iid), rows in groups.items():
            cuts = grid[:, folds[index[iid]]]
            for gid, entry in trace(gt[cid, iid], rows, cuts, audit).items():
                entries[iid, cid, gid] = entry
        panels[cell] = entries, grid
    return panels


def measure(snapshot, coverage, panels, inputs, audit):
    ids, weights, folds = inputs[2], inputs[5], inputs[9]
    index = {iid: i for i, iid in enumerate(ids)}
    _, events, groups = snapshot
    check(set(events) == set(groups) == set(panels) == set(model.CELLS), 'Incomplete alignment records')
    result = np.zeros((len(weights), 2, 3, 2, 2, len(METRICS)), dtype=np.int64)
    for cell, (entries, grid) in panels.items():
        v, t = cell
        both = groups[cell]
        values = result[:, v, t]
        expected = np.zeros_like(values[list(audit)])
        for key, mask in events[cell].items():
            if any(coverage[a][key][0] for a in model.MODELS):
                continue
            i = index[key[0]]
            check(key in entries, 'Original detection missing')
            score, translate, resize = entries[key]
            check(np.array_equal(mask, grid[:, folds[i]] <= score), 'Shared-gap score mask changed')
            flags = np.array([1, translate, resize, translate and not resize, resize and not translate,
                              translate and resize, not (translate or resize), 1 if translate else -1],
                             dtype=np.int64)
            x = mask[..., None] * weights[:, i, None, None] * flags
            values[:, :, 0] += x
            values[:, :, 1] += x * both[:, i, :, None]
            for j, draw in enumerate(audit):
                for b in range(2):
                    if score < grid[draw, folds[i], b]:
                        continue
                    mode = {(True, False): 3, (False, True): 4, (True, True): 5, (False, False): 6}
                    for _ in range(int(weights[draw, i])):
                        for k in range(1 + int(both[draw, i, b])):
                            expected[j, b, k, mode[translate, resize]] += 1
        expected[..., 0] = expected[..., 3:7].sum(-1)
        expected[..., 1] = expected[..., 3] + expected[..., 5]
        expected[..., 2] = expected[..., 4] + expected[..., 5]
        expected[..., 7] = 2*expected[..., 1] - expected[..., 0]
        check(np.array_equal(expected, values[list(audit)]), 'Repeated-image alignment audit failed')
    d, t, s, only_t, only_s, either, neither, margin = np.moveaxis(result, -1, 0)
    check(np.array_equal(d, only_t+only_s+either+neither) and np.array_equal(t, only_t+either)
          and np.array_equal(s, only_s+either) and np.array_equal(margin, 2*t-d), 'Wrong alignment totals')
    return result


def process(phase, action, seal):
    reg, registration, previous, ref = register(phase)
    path = common.ROOT / f'{phase}_inputs.json'
    if seal or action == 'run':
        model.space()
    guard.FREEZE(path, reg, 'run' if seal else 'report')
    if action == 'check':
        print('CHECKED', phase, 'original detection alignment bounds')
        return
    inputs = registration[2]
    n = len(inputs[2])
    traces, panels = {}, {}

    def inspect(key, records):
        traces[key] = collect(records, inputs, br.AUDIT)

    runs, snapshots, coverage, controls = model.replay(phase, registration, previous, inspect)
    check(runs == ref['runs'] and box.summarize(controls, n) == ref['model_coverage']
          and model.unique_targets(snapshots, coverage) == ref['unique_targets'], 'Cross-model control changed')
    for row in runs:
        key = row['role'], row['seed']
        panel = measure(snapshots[key], coverage, traces[key], inputs, br.AUDIT)
        check(np.array_equal(panel[..., 0], controls[key][..., 1]), 'Shared-gap denominator changed')
        panels[key] = panel
        row.update(alignment=panel[0].tolist(), alignment_sha256=br.bf.digest(panel))
    check(register(phase)[0] == reg, 'Changed alignment inputs')
    guard.FREEZE(path, reg, 'report')
    summary = dict(reg, inputs_sha256=common.sha256(path), runs=runs, alignment=box.summarize(panels, n))
    if action == 'run':
        model.space()
    guard.FREEZE(common.ROOT / f'ALIGN_{phase}.json', summary, action)
    print('AUDITED', phase, '36 predictions, 18 engines, 2000 refits, 144 model controls, 144 alignment panels',
          flush=True)


if __name__ == '__main__':
    box.cli(__file__, __doc__, PLANS, 'ALIGN', lambda p: model.seed.dataset(model.PLANS[PLANS[p]]), process)

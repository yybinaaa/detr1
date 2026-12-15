"""P11-3..5. Compare mixed and ordinary engines at fixed false-positive caps and fixed cutoffs."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import common
from quant import gray_band_froc as bf, gray_guard_ap as gap
from quant.gray_report import check, read

guard, ap, froc = gap.guard, gap.ap, bf.froc
PLANS = {'p113': ('p106', 'p93', 'p70'), 'p114': ('p107', 'p94', 'p71'), 'p115': ('p108', 'p95', 'p72')}


def reference(folder, name, phase, base, count):
    root = common.ROOT / folder
    path = root / f'{name}_{phase}.json'
    frozen = root / f'{phase}_inputs.json'
    old, reg = read(path), read(frozen)
    check(old['phase'] == phase and old['inputs_sha256'] == common.sha256(frozen)
          and all(old[k] == v for k, v in reg.items()), 'Reference registration mismatch')
    for k in ('dataset', 'target', 'split', 'images', 'seed', 'draws', 'draws_sha256', 'seeds',
              'source_reports', 'gt'):
        check(old[k] == base[k], 'Reference mismatch: ' + k)
    runs = {(r['role'], r['seed'], r['precision']): r for r in old['runs']}
    check(len(runs) == len(old['runs']) == count and old['budgets'] == list(froc.BUDGETS),
          'Incomplete historical panel')
    return old, runs, common.sha256(path)


def register(phase):
    parent, band_phase, simple_phase = PLANS[phase]
    inputs = guard.register(parent)
    base, jobs, ids, _, _, weights, positives = inputs[:7]
    root = common.ROOT / 'guard'
    frozen = root / f'{parent}_inputs.json'
    guard.FREEZE(frozen, base, 'report')
    ordinary, refs, h = reference('froc', 'FROC', simple_phase, base, 30)
    band, both, b = reference('band_froc', 'BFROC', band_phase, base, 12)
    caps = np.floor(np.array(froc.BUDGETS) * len(ids)).astype(np.int64)
    check(band['reference'] == simple_phase and band['reference_sha256'] == h
          and band['ious'] == base['ious'] == list(bf.IOUS) and ordinary['iou'] == bf.IOUS[0]
          and band['caps'] == ordinary['caps'] == caps.tolist()
          and common.sha256(common.annotation_path('val')) == band['annotations_sha256']
          and band['ids_sha256'] == ap.digest(ids), 'Wrong FROC references')
    check(weights.shape == (ap.DRAWS + 1, len(ids)) and np.all(weights.sum(1) == len(ids))
          and np.all(weights[0] == 1) and np.all(positives > 0) and positives[0] == base['gt'],
          'Wrong bootstrap denominators')
    for key, task in jobs.items():
        job, hist = task[0], refs[key[:3]]
        check(hist['engine_sha256'] == both[key[:3]]['engine_sha256'] == job[3]
              and hist['predictions_sha256'][ap.VIEWS.index(key[-1])] == job[2],
              'Control prediction not in historical panel')
    domain = gap.upstream_domain(inputs[-1], root.resolve(strict=True))
    reg = {k: v for k, v in base.items() if k not in ('phase', 'primary', 'fields', 'sources', 'protocol')}
    reg.update(phase=phase, parent=parent, parent_inputs_sha256=common.sha256(frozen),
               reference=simple_phase, reference_sha256=h, band_reference=band_phase, band_sha256=b,
               budgets=list(froc.BUDGETS), caps=caps.tolist(), audit_indices=list(ap.AUDIT),
               fixed='native fp16 five-fold cutoffs, no refit', fields=['tp', 'fp'],
               primary='B shifted mixed minus plain INT8 at IoU .75 and 1 FP/image')
    return reg, inputs, domain, caps, refs, both


def measure(rows, truth, labels, cuts, weights, positives, caps, expected):
    """Last column is the locked FP16 operating point. It is never subject to a cap."""
    point, hits = guard.band.score(rows, truth, labels, cuts)
    check(abs(point - expected['ap_pp']) <= 1e-9
          and np.array_equal(hits.sum(0), np.asarray(expected['counts'])[:, 2:]), 'Fixed point changed')
    fixed = (weights @ hits.reshape(len(labels), -1)).reshape(len(weights), len(bf.IOUS), 2)
    counts = np.empty((len(weights), len(bf.IOUS), len(caps) + 1, 2), dtype=np.int64)
    counts[:, :, -1] = fixed
    for i, overlap in enumerate(bf.IOUS):
        events = bf.events(rows, *truth, overlap)
        counts[:, i, :-1] = froc.evaluate(events, weights, positives, caps)
    return counts


def verify_fixed(data, receipt, denominators):
    for t in ap.TAGS:
        delta = (data['mixed'][:, :, -1] - data[t][:, :, -1]) / denominators[:, None, :]
        item = receipt[t]
        check(np.allclose(delta[0], np.asarray(item['mixed_minus_point'])[:, 2:], rtol=0, atol=1e-10)
              and np.allclose(np.quantile(delta[1:], [.025, .975], axis=0),
                              np.asarray(item['percentile_95'])[:, :, 2:], rtol=0, atol=1e-10),
              'Fixed-threshold contrast changed')


def evaluate(task, inputs, domain, caps):
    key, controls, run, export, built, receipt = task
    base, _, ids, cats, gt, weights, positives, _, cuts, labels, _ = inputs
    a, s, view = key
    other = domain if view == 'shifted' else None
    check([t[0][0] for t in controls] == [(a, s, t, view) for t in ap.TAGS], 'Unpaired control')
    data = {}
    for t, entry in zip(ap.TAGS, controls):
        _, path, sha, engine, point = entry[0]
        item = receipt[t]
        check(common.sha256(path) == sha == item['predictions_sha256']
              and item['engine_sha256'] == engine and item['ap_pp'] == point, 'Control changed')
        pred = read(path)
        ap.verify_prediction(pred, ids, t, engine, other['domain'] if other else None)
        data[t] = measure(pred['results'], (ids, cats, gt), labels, cuts[a, s], weights, positives, caps, item)
    rows, mixed = guard.inference(run, export, built, other, ids, base['protocol'], 'report')
    item = receipt['mixed']
    check(item == dict(mixed, counts=item['counts']), 'Changed mixed predictions')
    data['mixed'] = measure(rows, (ids, cats, gt), labels, cuts[a, s], weights, positives, caps, item)
    verify_fixed(data, receipt, np.column_stack((positives / 100., weights.sum(1))))
    return data


def verify_history(x, old, band):
    check(bf.digest(x[:, :, 0, :-1]) == old['counts_sha256']
          and np.array_equal(x[0, :, :, :-1], np.asarray(band['counts'])[:, 0]),
          'Historical FROC counts changed')


def summarize(data, positives, n):
    expected = {(a, s, t) for a in gap.ROLES for s in ap.SEEDS for t in gap.TAGS}
    check(set(data) == expected, 'Incomplete mixed FROC panel')
    denom = np.column_stack((positives / 100., np.full(len(positives), n)))
    result = {a: {} for a in (*gap.ROLES, 'B-F')}
    for pair, (t1, t2) in gap.PAIRS.items():
        delta = {}
        for role in gap.ROLES:
            raw = sum(data[role, s, t1] - data[role, s, t2] for s in ap.SEEDS)
            delta[role] = raw / (len(ap.SEEDS) * denom[:, None, None, None, :])
        delta['B-F'] = delta['B'] - delta['F']
        for role, x in delta.items():
            result[role][pair] = {v: [[froc.refit.interval(x[:, j, u, k])
                                       for k in range(len(froc.BUDGETS) + 1)]
                                      for u in range(len(bf.IOUS))] for j, v in enumerate(ap.VIEWS)}
    return result


def process(phase, action, seal):
    reg, inputs, domain, caps, refs, both = register(phase)
    base, jobs, ids, _, _, _, positives = inputs[:7]
    frozen = common.ROOT / f'{phase}_inputs.json'
    if seal or action == 'run':
        guard.space()
    guard.FREEZE(frozen, reg, 'run' if seal else 'report')
    if action == 'check':
        print('CHECKED', phase, '24 controls, historical counts, mixed panel bound after handoff')
        return
    binding, tasks = gap.panel(reg, base, jobs)
    parent = common.ROOT / f'{phase}_parent.json'
    receipt = dict(phase=reg['parent'], sha256=binding)
    guard.FREEZE(parent, receipt, action)
    data, runs = {}, []
    for left, right in zip(tasks[::2], tasks[1::2]):
        a, s, v = left[0]
        check(v == 'native' and right[0] == (a, s, 'shifted')
              and left[4]['engine_sha256'] == right[4]['engine_sha256'], 'Unpaired engine or views')
        streams = [evaluate(t, inputs, domain, caps) for t in (left, right)]
        for t in gap.TAGS:
            key = a, s, t
            x = np.stack([stream[t] for stream in streams], axis=1)
            if t != 'mixed':
                verify_history(x, refs[key], both[key])
            engine = left[4]['engine_sha256'] if t == 'mixed' else refs[key]['engine_sha256']
            data[key] = x
            runs.append(dict(role=a, seed=s, precision=t, engine_sha256=engine,
                             counts_sha256=bf.digest(x), counts=x[0].tolist()))
            for view in ap.VIEWS:
                print('VERIFIED', phase, a, s, t, view, flush=True)
    again, updated, new_domain = register(phase)[:3]
    check(again == reg and new_domain == domain and updated[:2] == (base, jobs)
          and gap.panel(again, *updated[:2])[0] == binding, 'Changed upstream panel')
    guard.FREEZE(frozen, reg, 'report')
    guard.FREEZE(parent, receipt, 'report')
    summary = dict(reg, inputs_sha256=common.sha256(frozen), parent_sha256=binding, runs=runs,
                   results=summarize(data, positives, len(ids)))
    if action == 'run':
        guard.space()
    guard.FREEZE(common.ROOT / f'GFROC_{phase}.json', summary, action)
    print('AUDITED', phase, '36 streams, 4 caps and locked cutoffs, 180 paired intervals', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('plan', 'check', 'run', 'report'))
    parser.add_argument('--phase', choices=PLANS, required=True)
    parser.add_argument('--exp')
    parser.add_argument('--seal', action='store_true')
    args = parser.parse_args()
    if (args.seal and args.action != 'check') or args.exp != ('GFROC' if args.action == 'run' else None):
        parser.error('Use check --seal for registration and the queue for run')
    dataset = ap.shift.plan(guard.PLANS[PLANS[args.phase][0]][1])[0]
    if args.action == 'plan':
        print('GFROC', dataset)
        return
    if args.action != 'run' and (common.DATASET != dataset or 'DETR_SPLIT_MANIFEST' in os.environ):
        env = dict(os.environ, DETR_DATASET=dataset, CUDA_VISIBLE_DEVICES='')
        env.pop('DETR_SPLIT_MANIFEST', None)
        subprocess.run([sys.executable, '-Bu', __file__, *sys.argv[1:]], env=env, check=True)
        return
    check(common.DATASET == dataset and 'DETR_SPLIT_MANIFEST' not in os.environ, 'Unexpected dataset')
    try:
        process(args.phase, args.action, args.seal)
    except Exception:
        print('FAILED', args.phase, 'GFROC', flush=True)
        raise


if __name__ == '__main__':
    main()

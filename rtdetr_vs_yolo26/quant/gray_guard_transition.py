"""P17-0..2. Which previously detected targets are lost after a contrast change?"""
import argparse
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import common
from quant import gray_guard_triad as triad
from quant.gray_report import check, read

gr, guard, ap, br = triad.gr, triad.guard, triad.ap, triad.br
PLANS = {'p170': 'p166', 'p171': 'p167', 'p172': 'p168'}
METRICS = ['eligible', 'I_only_loss', 'M_only_loss', 'net_saved',
           'reverse_eligible', 'reverse_I_only_loss', 'reverse_M_only_loss', 'reverse_net_saved',
           'other_shifted', 'other_native', 'net_change']


def register(phase):
    parent = PLANS[phase]
    info, tasks, inputs, domain, old, prior, index, _ = triad.register(parent)
    ref, sha = triad.upstream('guard_triad', parent, 'TRIAD')
    guard.FREEZE(common.ROOT / 'guard_triad' / f'{parent}_inputs.json', info, 'report')
    runs = {(r['role'], r['seed']): r for r in ref['runs']}
    check(all(ref[k] == v for k, v in info.items()) and set(runs) == set(prior)
          and len(runs) == len(ref['runs']) == 6, 'Mismatched triad inputs')
    reg = {k: info[k] for k in ('dataset', 'target', 'split', 'images', 'gt', 'refit', 'refit_sha256',
                                 'point_sha256', 'folds_sha256', 'draws', 'draws_sha256', 'seed', 'models',
                                 'source_reports', 'seeds', 'ious', 'audit_indices', 'target_sha256',
                                 'identity', 'identity_sha256', 'precisions', 'cells', 'fold_seed',
                                 'fp_budget_per_image')}
    reg.update(phase=phase, parent=parent, parent_sha256=sha, metrics=METRICS,
               axes=['iou', 'native_PIM', 'shifted_PIM'],
               primary='B IoU .75 (111->101 minus 111->110) per 100 GT')
    return reg, tasks, inputs, domain, old, (prior, runs), index, ref['results']


def joint(p, i, m, copies):
    """One 8 by 8 count matrix per draw, keyed by the same ordered annotation IDs."""
    check(p.shape == i.shape == m.shape == (len(copies), 2, copies.shape[1])
          and all(np.isin(x, [0, 1]).all() for x in (p, i, m))
          and copies.dtype.kind in 'iu' and (copies >= 0).all(), 'Invalid transition data')
    code = 4 * p + 2 * i + m
    keys = np.arange(len(copies))[:, None] * 64 + code[:, 0] * 8 + code[:, 1]
    counts = np.bincount(keys.ravel(), weights=copies.ravel(), minlength=len(copies) * 64)
    return counts.reshape(-1, 8, 8).astype(np.int64)


def literal(p, i, m, copies):
    cells = np.zeros((8, 8), dtype=np.int64)
    for j, freq in enumerate(copies):
        native, shifted = [int(''.join(str(int(x[v, j])) for x in (p, i, m)), 2) for v in (0, 1)]
        cells[native, shifted] += freq
    return cells


def analyze(hits, weights, owners, stats, audit):
    tables = np.empty((len(weights), 2, 8, 8), dtype=np.int64)
    for u in range(2):
        for start in range(0, len(weights), 128):
            sl = slice(start, start + 128)
            args = [hits[tag][sl, :, u] for tag in triad.TAGS]
            tables[sl, u] = joint(*args, weights[sl][:, owners])
        for j in audit:
            args = [hits[tag][j, :, u] for tag in triad.TAGS]
            check(np.array_equal(tables[j, u], literal(*args, weights[j, owners])),
                  'Literal transition mismatch')
    check(np.array_equal(tables.sum(-1), stats[:, 0, :, :8])
          and np.array_equal(tables.sum(-2), stats[:, 1, :, :8]), 'Triad margins changed')
    return tables


def effects(tables):
    """Report the selected stratum and account for all other M minus I hits."""
    def direction(x):
        block = x[..., 7, 4:]
        return block.sum(-1), block[..., 1], block[..., 2], block[..., 1] - block[..., 2]
    forward = direction(tables)
    reverse = direction(tables.swapaxes(-1, -2))
    delta = triad.BITS[:, 2] - triad.BITS[:, 1]
    shifted = tables.sum(-2) @ delta
    native = tables.sum(-1) @ delta
    return np.stack((*forward, *reverse, shifted - forward[-1], native - reverse[-1],
                     shifted - native), axis=-1)


def evaluate(pair, inputs, domain, old, prior, index, smoke=False):
    (panel, stats), row, hits = triad.evaluate_with_hits(pair, inputs, domain, old, prior[0], index, smoke)
    ref = prior[1][row['role'], row['seed']]
    fields = ('role', 'seed', 'counts', 'triad', 'engines', 'ap_pp')
    check(all(row[k] == ref[k] for k in fields) and (smoke or row == ref), 'Triad replay changed')
    weights = inputs[5][br.AUDIT] if smoke else inputs[5]
    audit = range(len(weights)) if smoke else br.AUDIT
    tables = analyze(hits, weights, index[1], stats, audit)
    out = {k: row[k] for k in ('role', 'seed', 'counts', 'engines', 'ap_pp', 'counts_sha256')}
    out.update(transition=tables[0].tolist(), transition_sha256=br.bf.digest(tables))
    return (panel, stats, tables), out


def summarize(data, positives, n):
    denom = np.column_stack((positives / 100., np.full(len(positives), n))) * len(ap.SEEDS)
    rates, changes = {}, {}
    for a in ('B', 'F'):
        raw = sum(effects(data[a, s][2]) for s in ap.SEEDS)
        panel = sum(data[a, s][0] for s in ap.SEEDS)
        diff = panel[..., 2, :] - panel[..., 1, :]
        change = diff[:, 1] - diff[:, 0]
        check(np.array_equal(raw[..., -1], change[..., 0]), 'Unexplained TP changes')
        rates[a] = raw / denom[:, None, 0, None]
        changes[a] = change / denom[:, None, :]
    rates['B-F'] = rates['B'] - rates['F']
    changes['B-F'] = changes['B'] - changes['F']
    results = {}
    for a, values in rates.items():
        results[a] = {name: [triad.interval(values[:, u, k]) for u in range(2)]
                      for k, name in enumerate(METRICS)}
        results[a]['mixed_int8_change'] = [br.refit.interval(changes[a][:, u]) for u in range(2)]
    return results


def process(phase, action, seal):
    reg, tasks, inputs, domain, old, prior, index, previous = register(phase)
    path = common.ROOT / f'{phase}_inputs.json'
    if seal or action == 'run':
        guard.space()
    guard.FREEZE(path, reg, 'run' if seal else 'report')
    if action == 'check':
        print('CHECKED', phase, 'native to shifted, aligned PIM transitions')
        return
    data, runs = {}, []
    for pair in zip(tasks[::2], tasks[1::2]):
        a, s, _ = pair[0][0]
        data[a, s], row = evaluate(pair, inputs, domain, old, prior, index)
        runs.append(row)
        for view in ap.VIEWS:
            print('VERIFIED', phase, a, s, view, flush=True)
    check(len(data) == len(runs) == 6 and register(phase)[0] == reg, 'Changed inputs')
    guard.FREEZE(path, reg, 'report')
    controls = triad.summarize({k: v[:2] for k, v in data.items()}, inputs[6], len(inputs[2]))
    check(controls == previous, 'Triad intervals changed')
    results = summarize(data, inputs[6], len(inputs[2]))
    summary = dict(reg, inputs_sha256=common.sha256(path), runs=runs, results=results)
    if action == 'run':
        guard.space()
    guard.FREEZE(common.ROOT / f'TRANSITION_{phase}.json', summary, action)
    print('AUDITED', phase, '36 predictions, 18 engines, 2000 refits, 204 controls, 66 rates, 6 paired changes', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('plan', 'check', 'run', 'report'))
    parser.add_argument('--phase', choices=PLANS, required=True)
    parser.add_argument('--exp')
    parser.add_argument('--seal', action='store_true')
    args = parser.parse_args()
    if (args.seal and args.action != 'check') or args.exp != ('TRANSITION' if args.action == 'run' else None):
        parser.error('Use check --seal for registration and the queue for run')
    refit_phase = triad.PLANS[PLANS[args.phase]][2]
    guard_phase = gr.gf.PLANS[gr.PLANS[refit_phase][0]][0]
    dataset = ap.shift.plan(guard.PLANS[guard_phase][1])[0]
    if args.action == 'plan':
        print('TRANSITION', dataset)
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
        print('FAILED', args.phase, 'TRANSITION', flush=True)
        raise


if __name__ == '__main__':
    main()

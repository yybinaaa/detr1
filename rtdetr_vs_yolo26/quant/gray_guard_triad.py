"""P16-6..8. Do mixed precision and FP16 hit the same annotated targets?"""
import argparse
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import common
from quant import gray_guard_identity as identity
from quant.gray_report import check, read

gr, guard, ap, br = identity.gr, identity.guard, identity.ap, identity.br
PLANS = {'p166': ('p163', 'p133', 'p116'), 'p167': ('p164', 'p134', 'p117'),
         'p168': ('p165', 'p135', 'p118')}
TAGS = ['fp16', 'int8', 'mixed']
CELLS = [format(k, '03b') for k in range(8)]
BITS = np.asarray([[int(bit) for bit in key] for key in CELLS], dtype=np.int64)
METRICS = CELLS + ['I_diff_P', 'M_diff_P', 'reduction', 'expected_reduction', 'excess', 'informative']
PAIRS = {'int8_fp16': (1, 0), 'mixed_fp16': (2, 0), 'mixed_int8': (2, 1)}


def upstream(folder, phase, tag):
    root = common.ROOT / folder
    path = root / f'{tag}_{phase}.json'
    frozen = root / f'{phase}_inputs.json'
    report = read(path)
    check(report['phase'] == phase and report['inputs_sha256'] == common.sha256(frozen)
          and all(report[k] == v for k, v in read(frozen).items()), 'Bad upstream binding')
    return report, common.sha256(path)


def register(phase):
    parent, source, fits = PLANS[phase]
    info, tasks, inputs, domain, old, _, index = identity.register(source)
    ref, ref_sha = upstream('guard_identity', source, 'IDENTITY')
    history, fit_sha = upstream('guard_refit', fits, 'GREF')
    scope, scope_sha = upstream('guard_scope', parent, 'SCOPE')
    check(all(ref[k] == v for k, v in info.items()) and info['refit'] == fits
          and info['refit_sha256'] == fit_sha and history['fit_per_precision'] and history['fit_per_iou']
          and history['fit_view'] == 'native' and history['policies'][1] == 'refitted'
          and history['fold_seed'] == br.op.FOLD_SEED and history['fp_budget_per_image'] == br.op.FP_PER_IMAGE
          and set(history['results']['B']) == set(PAIRS), 'Wrong refit protocol')
    runs, prior = [{(r['role'], r['seed']): r for r in report['runs']} for report in (ref, scope)]
    check(set(runs) == set(prior) and len(runs) == len(ref['runs']) == len(scope['runs']) == 6
          and len(old) == len(history['runs']) == 18 and scope['modes'] == ['I', 'G', 'Gp', 'Wb'],
          'Incomplete panels')
    for (a, s), row in runs.items():
        parent_row = prior[a, s]
        check(row['engines'] == parent_row['engines']
              and np.array_equal(np.asarray(row['counts'])[:, :, 0], np.asarray(parent_row['counts'])[:, :, 0]),
              'Changed I endpoints')
    reg = {k: info[k] for k in ('dataset', 'target', 'split', 'images', 'gt', 'refit', 'refit_sha256',
                                 'point_sha256', 'folds_sha256', 'draws', 'draws_sha256', 'seed', 'models',
                                 'source_reports', 'seeds', 'ious', 'audit_indices', 'target_sha256')}
    check(all(scope[k] == v for k, v in reg.items()) and ap.digest(index[0]) == reg['target_sha256'],
          'Different evaluation sample')
    reg.update(phase=phase, parent=parent, parent_sha256=scope_sha, identity=source, identity_sha256=ref_sha,
               precisions=TAGS, cells=CELLS, metrics=METRICS, comparisons={k: list(v) for k, v in PAIRS.items()},
               fold_seed=br.op.FOLD_SEED, fp_budget_per_image=br.op.FP_PER_IMAGE,
               null_groups=['image_id', 'category_id', 'int8_hit'],
               primary='B shifted IoU .75 I vs P disagreements minus M vs P per 100 GT')
    return reg, tasks, inputs, domain, old, runs, index, history['results']


def conditional(p, i, m, copies, sizes):
    """Expected M/P differences with fixed M totals per image, class and I status."""
    starts = np.cumsum(sizes) - sizes
    check(len(sizes) > 0 and np.all(sizes > 0) and sizes.sum() == p.shape[1], 'Bad blocks')
    def grouped(x):
        return np.add.reduceat(x, starts, axis=1, dtype=np.int64)
    freq = copies[:, starts]
    check(np.array_equal(np.repeat(freq, sizes, axis=1), copies), 'Broken whole-image resampling')
    expected = np.zeros(len(p), dtype=float)
    informative = np.zeros(len(p), dtype=np.int64)
    for status in (0, 1):
        mask = i == status
        n, a, b = grouped(mask), grouped(p * mask), grouped(m * mask)
        # A target with P=1 sees M=1 with probability b/n, and vice versa for P=0.
        mixed = (a > 0) & (a < n) & (b > 0) & (b < n)
        informative += (freq * n * mixed).sum(1)
        expected += (freq * (a + b - 2. * a * b / np.maximum(n, 1))).sum(1)
    return expected, informative


def literal(p, i, m, copies, sizes):
    """Count the eight outcomes and cycle M within each original image copy."""
    cells = np.zeros(8, dtype=np.int64)
    expected, informative, start = 0., 0, 0
    for size in sizes:
        sl = slice(start, start + size)
        n = int(copies[start])
        check(np.all(copies[sl] == n), 'Different copies in one block')
        start += size
        if not n:
            continue
        buckets = [[], []]
        for x, y, z in zip(p[sl], i[sl], m[sl]):
            cells[int(f'{int(x)}{int(y)}{int(z)}', 2)] += n
            buckets[int(y)].append((x, z))
        for block in buckets:
            length = len(block)
            if not length:
                continue
            if all(len(set(col)) > 1 for col in zip(*block)):
                informative += n * length
            diff = sum(block[j][0] != block[(j+k) % length][1]
                       for j in range(length) for k in range(length))
            expected += n * diff / length
    return cells, expected, informative


def table(p, i, m, copies, sizes):
    check(p.shape == i.shape == m.shape == copies.shape and p.ndim == 2
          and all(np.isin(x, [0, 1]).all() for x in (p, i, m))
          and copies.dtype.kind in 'iu' and (copies >= 0).all(), 'Invalid binary observations')
    code = 4 * p + 2 * i + m
    observed = np.stack([(copies * (code == bit)).sum(1, dtype=np.int64) for bit in range(8)], axis=1)
    expected, support = conditional(p, i, m, copies, sizes)
    ip = observed[:, [2, 3, 4, 5]].sum(1)
    mp = observed[:, [1, 3, 4, 6]].sum(1)
    reduction = ip - mp
    check(np.array_equal(observed.sum(1), copies.sum(1))
          and np.array_equal(ip, (copies * (i != p)).sum(1))
          and np.array_equal(mp, (copies * (m != p)).sum(1))
          and np.array_equal(reduction, observed[:, 2] + observed[:, 5] - observed[:, 1] - observed[:, 6])
          and (np.abs(expected - mp) <= support + 1e-8).all(), 'Inconsistent disagreement decomposition')
    return np.column_stack((observed, ip, mp, reduction, ip - expected, expected - mp, support))


def analyze(hits, weights, index, totals, audit):
    _, owners, sizes = index
    check(np.all(np.diff(owners) >= 0)
          and np.array_equal(owners, np.repeat(owners[np.cumsum(sizes)-sizes], sizes)), 'Mixed owners')
    stats = np.empty((len(weights), 2, 2, len(METRICS)))
    for v in range(2):
        for u in range(2):
            values = stats[:, v, u]
            for start in range(0, len(weights), 128):
                sl = slice(start, start + 128)
                args = [hits[t][sl, v, u] for t in TAGS]
                values[sl] = table(*args, weights[sl][:, owners], sizes)
            for j in audit:
                cells, exp, n = literal(*(hits[t][j, v, u] for t in TAGS), weights[j, owners], sizes)
                check(np.array_equal(values[j, :8], cells) and values[j, -1] == n
                      and abs(values[j, 9] + values[j, 12] - exp) < 1e-8, 'Independent table mismatch')
    check(np.array_equal(stats[..., :8] @ BITS, totals[..., 0])
          and np.array_equal(stats[..., 1] + stats[..., 5] - stats[..., 2] - stats[..., 6],
                             totals[..., 2, 0] - totals[..., 1, 0]), 'TP margins changed')
    return stats


def evaluate_with_hits(pair, inputs, domain, old, prior, index, smoke=False):
    """Expose aligned hit arrays for cross-view audits without changing the report."""
    a, s, view = pair[0][0]
    check(view == 'native' and pair[1][0] == (a, s, 'shifted'), 'Unpaired views')
    _, _, ids, cats, gt, weights, positives, _, cuts, labels, _ = inputs
    labels = np.asarray(labels)
    if smoke:
        weights, positives = weights[br.AUDIT], positives[br.AUDIT]
    audit = list(range(len(weights))) if smoke else br.AUDIT
    assigned, counts, engines, scores = {}, {}, {}, {}
    for left, right in zip(*(gr.predictions(t, inputs, domain) for t in pair)):
        tag = left[0]
        check(tag == right[0] and tag in TAGS and tag not in counts, 'Unpaired precision')
        hist = old[a, s, tag]
        rows = [left[1], right[1]]
        streams, locked, scores[tag] = {}, [], []
        for v, predictions in enumerate(rows):
            point, hits = guard.band.score(predictions, (ids, cats, gt), labels, cuts[a, s])
            record = pair[v][-1][tag]
            engine = pair[v][4]['engine_sha256'] if tag == 'mixed' else record['engine_sha256']
            check(abs(point - record['ap_pp']) <= 1e-9 and engine == hist['engine_sha256']
                  and np.array_equal(hits.sum(0), np.asarray(record['counts'])[:, 2:]), 'AP or engine changed')
            scores[tag].append(record['ap_pp'])
            locked.append((weights @ hits.reshape(len(ids), -1)).reshape(len(weights), 2, 2))
            for u, overlap in enumerate(br.IOUS):
                streams[v, u] = br.bf.events(predictions, ids, cats, gt, overlap)
        totals, folds = gr.fit(streams, labels, weights)
        direct, thresholds = gr.replay(streams, labels, weights[audit])
        check(folds == thresholds == hist['folds'] and np.array_equal(direct, totals[audit]),
              'Literal refits disagree')
        reference = np.stack((np.stack(locked, axis=1), totals), axis=3)
        check(np.array_equal(reference[0], hist['counts'])
              and (smoke or br.bf.digest(reference) == hist['counts_sha256']), 'Historical refits changed')
        assigned[tag] = identity.assigned(rows, inputs, index, weights, totals, folds)
        engines[tag], counts[tag] = hist['engine_sha256'], totals
    check(set(counts) == set(TAGS), 'Missing precision')
    panel = np.stack([counts[t] for t in TAGS], axis=3)
    ref = prior[a, s]
    check(np.array_equal(panel[0, :, :, 1:], ref['counts'])
          and all(engines[t] == ref['engines'][t] for t in TAGS[1:]), 'Identity controls changed')
    stats = analyze(assigned, weights, index, panel, audit)
    check(np.array_equal(stats[..., :8].sum(-1), np.broadcast_to(positives[:, None, None], stats.shape[:3])),
          'Total annotation count changed')
    return (panel, stats), dict(role=a, seed=s, engines=engines,
                                ap_pp=[[scores[t][v] for t in TAGS] for v in range(2)],
                                counts=panel[0].tolist(), counts_sha256=br.bf.digest(panel),
                                triad=stats[0].tolist(), cells_sha256=br.bf.digest(stats[..., :8]),
                                triad_sha256=ap.digest(stats.tolist())), assigned


def evaluate(pair, inputs, domain, old, prior, index, smoke=False):
    data, row, _ = evaluate_with_hits(pair, inputs, domain, old, prior, index, smoke)
    return data, row


def interval(x):
    check(x.shape == (ap.DRAWS + 1,) and np.isfinite(x).all(), 'Invalid rates')
    return dict(point=float(x[0]), percentile_95=np.quantile(x[1:], [.025, .975]).tolist())


def summarize(data, positives, n):
    """Rates use the resampled annotation count, never the unweighted number of rows."""
    denom = np.column_stack((positives / 100., np.full(len(positives), n)))
    results = {a: {} for a in ('B', 'F', 'B-F')}
    rates = {}
    for a in ('B', 'F'):
        raw = sum(data[a, s][1] for s in ap.SEEDS)
        rates[a] = raw / (len(ap.SEEDS) * denom[:, 0, None, None, None])
    rates['B-F'] = rates['B'] - rates['F']
    for a, values in rates.items():
        for k, name in enumerate(METRICS):
            results[a][name] = {v: [interval(values[:, j, u, k]) for u in range(2)]
                                for j, v in enumerate(ap.VIEWS)}
    for name, (p, q) in PAIRS.items():
        changes = {}
        for a in ('B', 'F'):
            raw = sum(data[a, s][0][..., p, :] - data[a, s][0][..., q, :] for s in ap.SEEDS)
            changes[a] = raw / (len(ap.SEEDS) * denom[:, None, None, :])
        changes['B-F'] = changes['B'] - changes['F']
        for a, values in changes.items():
            results[a][name] = {v: [br.refit.interval(values[:, j, u]) for u in range(2)]
                                for j, v in enumerate(ap.VIEWS)}
    return results


def process(phase, action, seal):
    reg, tasks, inputs, domain, old, prior, index, previous = register(phase)
    path = common.ROOT / f'{phase}_inputs.json'
    if seal or action == 'run':
        guard.space()
    guard.FREEZE(path, reg, 'run' if seal else 'report')
    if action == 'check':
        print('CHECKED', phase, 'FP16, INT8 and mixed precision, separate native refits')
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
    results = summarize(data, inputs[6], len(inputs[2]))
    for a in results:
        for name in PAIRS:
            for view in ap.VIEWS:
                for u in range(2):
                    check(results[a][name][view][u] == previous[a][name][view][u][1],
                          'Refitted intervals changed')
    summary = dict(reg, inputs_sha256=common.sha256(path), runs=runs, results=results)
    if action == 'run':
        guard.space()
    guard.FREEZE(common.ROOT / f'TRIAD_{phase}.json', summary, action)
    print('AUDITED', phase, '36 predictions, 18 engines, 2000 refits, 36 controls, 168 rates', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('plan', 'check', 'run', 'report'))
    parser.add_argument('--phase', choices=PLANS, required=True)
    parser.add_argument('--exp')
    parser.add_argument('--seal', action='store_true')
    args = parser.parse_args()
    if (args.seal and args.action != 'check') or args.exp != ('TRIAD' if args.action == 'run' else None):
        parser.error('Use check --seal for registration and the queue for run')
    refit_phase = PLANS[args.phase][2]
    guard_phase = gr.gf.PLANS[gr.PLANS[refit_phase][0]][0]
    dataset = ap.shift.plan(guard.PLANS[guard_phase][1])[0]
    if args.action == 'plan':
        print('TRIAD', dataset)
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
        print('FAILED', args.phase, 'TRIAD', flush=True)
        raise


if __name__ == '__main__':
    main()

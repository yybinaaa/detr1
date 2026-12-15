"""P8-3..5. Paired FP16 to INT8 target transitions under contrast transfer."""
import argparse
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import common
from quant import gray_froc as froc
from quant.gray_report import check, read

ap, op, refit, cut = froc.ap, froc.op, froc.refit, froc.cut
PLANS = {'p83': 'p70', 'p84': 'p71', 'p85': 'p72'}
AUDIT = [0, *(i + 1 for i in ap.AUDIT)]
IOUS = (op.IOU, .75)
RULES = ('fp16_cutoff', 'own_cutoff')
EVIDENCE = ('competition', 'score', 'other_class', 'iou_50', 'iou_10', 'no_nearby')
# Disjoint GT states, then two independent false detection counts.
COLUMNS = (['both', 'neither'] + [f'{k}_{e}' for k in ('lost', 'gained') for e in EVIDENCE]
           + ['fp16_fp', 'int8_fp'])


def eligible(row):
    return not (row.get('ignore') or row.get('iscrowd'))


def register(phase):
    info, pairs, truth, weights, gt = froc.register(PLANS[phase])
    root = common.ROOT / 'refit'
    base = info['parent']
    old = read(root / f'{base}_inputs.json')
    previous = read(root / f'REFIT_{base}.json')
    point = cut.PLANS[old['parent']]
    path = common.ROOT / 'point' / f'POINT_{point}.json'
    parent = read(path)
    reference = {(r['role'], r['seed'], r['precision']): r for r in parent['runs']}
    images, cats, ann = truth
    ids = sorted(images)
    labels = cut.assignments(ids)[0]
    folds = [np.asarray(ids)[labels == i].tolist() for i in range(op.N_FOLDS)]
    check(ap.digest(folds) == old['folds_sha256'] == parent['folds_sha256']
          and reference.keys() == pairs.keys(), 'Changed operating points')
    totals = [sum(eligible(x) for c in cats for x in ann[c, i]) for i in ids]
    positives = weights @ np.array(totals, dtype=np.int64)
    check(positives[0] == gt and np.all(positives > 0), 'Invalid validation denominator')
    reg = {k: v for k, v in info.items() if k not in ('budgets', 'primary', 'evaluation', 'iou')}
    reg.update(phase=phase, point=point, point_sha256=common.sha256(path), gt=gt, classes=parent['classes'],
               folds_sha256=old['folds_sha256'], fold_seed=op.FOLD_SEED, fit_iou=op.IOU,
               fp_per_image=op.FP_PER_IMAGE, evaluation_ious=list(IOUS), rules=list(RULES),
               columns=COLUMNS, primary='B shifted IoU .75 fp16_cutoff INT8 minus FP16')
    return reg, pairs, truth, weights, positives, labels, old, previous['cache_sha256'], reference


def load_view(job, truth, target):
    (_, _, tag, view), path, digest, engine, _ = job
    images, cats, gt = truth
    ap.verify_prediction(ap.read(path), sorted(images), tag, engine, None if view == 'native' else target)
    by_key, meta = op.errors.read_predictions(path, tag, images, cats, engine)
    check(meta['file_sha256'] == digest == common.sha256(path), 'Changed prediction bytes')
    result = {}
    for overlap in IOUS:
        rows = {}
        for iid in images:
            events, scores = [], {}
            for cid in cats:
                observed, hits = op.errors.classify(gt[cid, iid], by_key[cid, iid], overlap)
                events.extend((s, kind, cid) for s, kind in observed if kind != 'ignored')
                scores.update({gid: hit['score'] for gid, hit in hits.items()})
            check(len(scores) == sum(k == 'tp' for _, k, _ in events), 'Duplicate target')
            rows[iid] = events, scores
        result[overlap] = rows
    return result, by_key


def evidence(g, candidates, cutoff, overlap):
    """Inspect the missing side only. A surviving geometric candidate may serve another GT."""
    iid, cid = g['image_id'], g['category_id']
    best = 0.
    for det in candidates[cid, iid]:
        value = op.errors.iou(g['bbox'], det['bbox'])
        if value >= overlap and op.errors.active(det['score'], cutoff):
            return 'competition'
        best = max(best, value)
    if best >= overlap:
        return 'score'
    if any(op.errors.active(det['score'], cutoff) and op.errors.iou(g['bbox'], det['bbox']) >= overlap
           for (other, image), rows in candidates.items() if image == iid and other != cid for det in rows):
        return 'other_class'
    if best >= .50:
        return 'iou_50'
    return 'iou_10' if best >= .10 else 'no_nearby'


def transitions(truth, labels, views, thresholds, overlap):
    """Count by target ID. Preserve per-class FP even on images without positives."""
    images, cats, gt = truth
    table = np.zeros((len(cats), len(COLUMNS)), dtype=np.int64)
    for iid, fold in zip(sorted(images), labels):
        cuts = [t[fold] for t in thresholds]
        pair = [rows[overlap][iid] for rows, _ in views]
        for line, cid in zip(table, sorted(cats)):
            for j, (events, _) in enumerate(pair):
                line[-2 + j] += sum(c == cid and k == 'fp' and op.errors.active(s, cuts[j])
                                    for s, k, c in events)
            for g in filter(eligible, gt[cid, iid]):
                hits = [g['id'] in scores and op.errors.active(scores[g['id']], t)
                        for (_, scores), t in zip(pair, cuts)]
                if hits[0] == hits[1]:
                    line[0 if hits[0] else 1] += 1
                else:
                    missing = hits.index(False)
                    side = 'lost' if missing else 'gained'
                    cause = evidence(g, views[missing][1], cuts[missing], overlap)
                    line[COLUMNS.index(f'{side}_{cause}')] += 1
    return table


def marginals(table):
    lost, gained = np.split(table[..., 2:-2], 2, axis=-1)
    return np.stack([np.stack((table[..., 0] + x.sum(-1), table[..., -2 + j]), axis=-1)
                     for j, x in enumerate((lost, gained))], axis=-2)


def compute(ranked, labels, weights):
    """One native fit per precision and fold at IoU .50. Reuse at both evaluation IoUs."""
    result = np.zeros((len(weights), 3, 2, 2, 2), dtype=np.int64)
    for fold in range(op.N_FOLDS):
        for row, w in zip(result, weights):
            held = w * (labels == fold)
            half, quant = [refit.refit(stream[op.IOU, 'native'], w - held) for stream in ranked]
            for dest, streams, threshold in zip(row, (ranked[0], ranked[1], ranked[1]), (half, half, quant)):
                for u, overlap in enumerate(IOUS):
                    for v, view in enumerate(ap.VIEWS):
                        dest[u, v] += refit.measure(streams[overlap, view], held, threshold)
    return result


def replay(views, labels, weights, thresholds):
    """Rebuild complete score ties, with whole-image copies and no rank cache."""
    ids = sorted(views[0]['native'][0][op.IOU])
    counts = np.zeros((len(weights), 3, 2, 2, 2), dtype=np.int64)
    for j, freq in enumerate(weights):
        for fold in range(op.N_FOLDS):
            train = [(i, int(n)) for i, n, f in zip(ids, freq, labels) if f != fold and n]
            held = [(i, int(n)) for i, n, f in zip(ids, freq, labels) if f == fold and n]
            budget = op.FP_PER_IMAGE * sum(n for _, n in train)
            rules = []
            for tag in views:
                rows = tag['native'][0][op.IOU]
                events = [(s, k) for i, n in train for s, k, _ in rows[i][0] for _ in range(n)]
                rules.append(op.errors.budget_threshold(events, budget))
            if not j:
                check(rules == [t[fold] for t in thresholds], 'Changed P6 threshold')
            for dest, tag, rule in zip(counts[j], (views[0], views[1], views[1]), (rules[0], *rules)):
                for u, overlap in enumerate(IOUS):
                    for v, view in enumerate(ap.VIEWS):
                        rows = tag[view][0][overlap]
                        for i, n in held:
                            for s, kind, _ in rows[i][0]:
                                if op.errors.active(s, rule):
                                    dest[u, v, int(kind == 'fp')] += n
    return counts


def cached(path, ranked, views, labels, weights, positives, thresholds, binding, action):
    check(not path.is_symlink() and not path.parent.is_symlink(), 'Linked transition cache')
    if not path.exists() and action == 'run':
        check(shutil.disk_usage(path.parent).free >= 16 * 2**30 + 2**20, 'Low disk space')
        counts = compute(ranked, labels, weights)
        with path.open('xb') as f:
            np.savez_compressed(f, counts=counts, binding=binding,
                                sha256=hashlib.sha256(counts.astype('<i8').tobytes()).hexdigest())
    with np.load(path, allow_pickle=False) as saved:
        counts = saved['counts']
        check(saved['binding'].item() == binding and counts.shape == (len(weights), 3, 2, 2, 2)
              and counts.dtype == np.int64 and np.all(counts >= 0) and np.all(counts[..., 0] <= positives[:, None, None, None])
              and saved['sha256'].item() == hashlib.sha256(counts.astype('<i8').tobytes()).hexdigest(),
              'Invalid transition cache')
    direct = replay(views, labels, weights[AUDIT], thresholds)
    check(np.array_equal(counts[AUDIT], direct), 'Direct transition replay failed')
    return counts


def audit_tables(views, references, truth, labels, thresholds, counts):
    result = []
    for k, rule in enumerate(RULES):
        chosen = [thresholds[0], thresholds[k]]
        for u, overlap in enumerate(IOUS):
            for v, view in enumerate(ap.VIEWS):
                table = transitions(truth, labels, [tag[view] for tag in views], chosen, overlap)
                margins = marginals(table)
                check(np.array_equal(margins.sum(0), counts[0, [0, k + 1], u, v]), 'Unpaired hit counts')
                for i, cid in enumerate(sorted(truth[1])):
                    for j, source in enumerate(references):
                        previous = source[view]['by_class'][str(cid)]
                        check(table[i, :-2].sum() == previous['gt'], 'Lost target in table')
                        if u == 0 and (j == 0 or rule == 'own_cutoff'):
                            check(margins[i, j].tolist() == [previous['tp'], previous['fp']],
                                  'Different class counts from P6')
                result.append(table)
    return np.stack(result).reshape(2, 2, 2, len(truth[1]), -1)


def run_pair(phase, role, seed, inputs, action):
    reg, pairs, truth, weights, positives, labels, old, hashes, reference = inputs
    views, ranked, thresholds, locked, refs = [], [], [], [], []
    keys = [(role, seed, tag) for tag in ap.TAGS]
    for key in keys:
        a, b = pairs[key]
        streams = {job[0][-1]: load_view(job, truth, reg['target']) for job in (a, b)}
        scores = {(u, v): cut.Ranked(streams[v][0][u]) for u in IOUS for v in ap.VIEWS}
        source = common.ROOT / 'refit/runs' / f"{reg['parent']}_{role}_{seed}_{key[-1]}.npz"
        check(common.sha256(source) == hashes[source.name], 'Changed parent counts')
        binding = ap.digest([old, key, a[2], b[2], a[3]])
        saved = refit.cached(source, [scores[op.IOU, v] for v in ap.VIEWS], labels, weights, binding, 'report')
        locked.append(saved[:, cut.POLICIES.index('locked')])
        thresholds.append([fold['cutoff'] for fold in reference[key]['folds']])
        views.append(streams)
        ranked.append(scores)
        refs.append(reference[key])
    path = common.ROOT / 'runs' / f'{phase}_{role}_{seed}.npz'
    binding = ap.digest([reg, keys, [source['predictions_sha256'] for source in refs]])
    counts = cached(path, ranked, views, labels, weights, positives, thresholds, binding, action)
    check(np.array_equal(counts[:, [0, 2], 0], np.stack(locked, axis=1)), 'Parent draw mismatch')
    tables = audit_tables(views, refs, truth, labels, thresholds, counts)
    for key in keys:
        print('VERIFIED', phase, *key, flush=True)
    return counts, tables, common.sha256(path)


def summarize(data, denom):
    # Axes after summing seeds are draw, cutoff choice, IoU, view, (TP, FP).
    deltas = {}
    results = {}
    for role in ap.ROLES:
        total = sum(data[role, seed] for seed in ap.SEEDS)
        delta = (total[:, 1:] - total[:, :1]) / (len(ap.SEEDS) * denom[:, None, None, None, :])
        deltas[role] = delta
        results[role] = {}
        for k, rule in enumerate(RULES):
            results[role][rule] = {}
            for u, overlap in enumerate(IOUS):
                values = delta[:, k, u]
                item = {v: refit.interval(values[:, i]) for i, v in enumerate(ap.VIEWS)}
                item['shift_effect'] = refit.interval(values[:, 1] - values[:, 0])
                if role == 'B':
                    item['against_F'] = refit.interval(values[:, 1] - deltas['F'][:, k, u, 1])
                results[role][rule][str(overlap)] = item
    return results


def process(phase, action, seal):
    inputs = register(phase)
    reg, pairs, _, weights, positives = inputs[:5]
    frozen = common.ROOT / f'{phase}_inputs.json'
    froc.FREEZE(frozen, reg, 'run' if seal else 'report')
    if action == 'check':
        print('CHECKED', phase, len(pairs), 'engines, 2 evaluation IoUs, 2 threshold rules')
        return
    data, tables, hashes = {}, {}, {}
    for role in ap.ROLES:
        group = []
        for seed in ap.SEEDS:
            counts, table, sha = run_pair(phase, role, seed, inputs, action)
            data[role, seed] = counts
            group.append(table)
            hashes[f'{phase}_{role}_{seed}.npz'] = sha
        tables[role] = np.stack(group).tolist()
    check(len(data) == 15 and register(phase)[0] == reg, 'Incomplete or changed inputs')
    froc.FREEZE(frozen, reg, 'report')
    denom = np.stack((positives / 100., weights.sum(1)), axis=1)
    summary = dict(reg, inputs_sha256=common.sha256(frozen), cache_sha256=hashes,
                   tables=tables, results=summarize(data, denom))
    if action == 'run':
        check(shutil.disk_usage(common.ROOT).free >= 16 * 2**30 + 4 * 2**20, 'Low disk space')
    froc.FREEZE(common.ROOT / f'HIT_{phase}.json', summary, action)
    print('AUDITED', phase, '15 precision pairs, 2 IoUs, 2000 paired refits', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('plan', 'check', 'run', 'report'))
    parser.add_argument('--phase', choices=PLANS, required=True)
    parser.add_argument('--exp')
    parser.add_argument('--seal', action='store_true')
    args = parser.parse_args()
    if (args.seal and args.action != 'check') or args.exp != ('HIT' if args.action == 'run' else None):
        parser.error('Use check --seal for registration and the queue for run')
    parent = PLANS[args.phase]
    point = cut.PLANS[refit.PLANS[froc.PLANS[parent]]]
    dataset = ap.shift.plan(ap.PLANS[op.PLANS[point]])[0]
    if args.action == 'plan':
        print('HIT', dataset)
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
        print('FAILED', args.phase, 'HIT', flush=True)
        raise


if __name__ == '__main__':
    main()

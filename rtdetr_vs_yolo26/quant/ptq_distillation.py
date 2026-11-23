"""Compare the precision sensitivity of the distilled student and its R18A control in #151."""
import argparse
import csv
import hashlib
import io
import json
import math
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import common


ARCHIVE = (common.REPO / 'results/rtdetr_vs_yolo26_deploy_2026-11-22'
           / 'resume-v2/table1_quant.csv')
SEEDS = (42, 43, 44)
MODELS = ('R18A', 'KDG18')
BACKENDS = ('TRT FP16', 'TRT INT8')
METRICS = {'ap50_95': 'AP50:95%', 'ap50': 'AP50%',
           **{name: f'{name}%' for name in common.CLASSES}}


def compare(table):
    data = table.read_bytes()
    rows = {}
    runs = {f'{model}_s{seed}' for model in MODELS for seed in SEEDS}
    for row in csv.DictReader(io.StringIO(data.decode('utf-8-sig'))):
        key = row['run'], row['backend']
        if key[0] not in runs or key[1] not in BACKENDS:
            continue
        if key in rows or any(row[k] != v for k, v in
                              [('RC', '0'), ('FP32 gate', 'passed'), ('status', 'passed')]):
            raise ValueError(f'Duplicate or unverified archive row {key}')
        values = {metric: float(row[column]) for metric, column in METRICS.items()}
        if not all(math.isfinite(v) and 0 <= v <= 100 for v in values.values()):
            raise ValueError(f'Invalid AP percentage in {key}')
        rows[key] = values
    missing = [(run, backend) for run in sorted(runs) for backend in BACKENDS
               if (run, backend) not in rows]
    if missing:
        raise ValueError(f'Missing factor cells: {missing}')

    metrics = {}
    for metric in METRICS:
        by_seed = {}
        for seed in SEEDS:
            base16, base8 = [rows[f'R18A_s{seed}', b][metric] for b in BACKENDS]
            kd16, kd8 = [rows[f'KDG18_s{seed}', b][metric] for b in BACKENDS]
            by_seed[str(seed)] = {'r18a_int8_minus_fp16_pp': base8 - base16,
                                  'kdg18_int8_minus_fp16_pp': kd8 - kd16,
                                  'kdg18_minus_r18a_fp16_pp': kd16 - base16,
                                  'kdg18_minus_r18a_int8_pp': kd8 - base8,
                                  'interaction_pp': (kd8 - kd16) - (base8 - base16)}
        mean = {k: statistics.mean(row[k] for row in by_seed.values())
                for k in by_seed[str(SEEDS[0])]}
        metrics[metric] = {'by_seed': by_seed, 'mean': mean}
    return {'table_sha256': hashlib.sha256(data).hexdigest(), 'verified_rows': len(rows),
            'seeds': list(SEEDS), 'metrics': metrics,
            'interpretation': 'Within each training seed, interaction = (KDG18 INT8 - FP16) - '
                              '(R18A INT8 - FP16), in AP percentage points. The three contrasts '
                              'reuse the same validation images.'}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--table', type=Path, default=ARCHIVE)
    p.add_argument('--output', type=Path, help='New JSON file; default: print to stdout')
    a = p.parse_args()
    body = json.dumps(compare(a.table), ensure_ascii=False, allow_nan=False, indent=2) + '\n'
    if a.output is None:
        print(body, end='')
    else:
        with a.output.open('x', encoding='utf-8') as f:
            f.write(body)


if __name__ == '__main__':
    main()

#!/usr/bin/env python
"""Create an auditable three-seed comparison, including category AP and recall."""
import csv
import datetime
import hashlib
import json
import statistics
from pathlib import Path
from metric_consistency import verify_ap_reinference, reference_ap_from_training, verify_details_identity

ROOT = Path('/home/seu/Desktop/detr')
REPORTS = ROOT / 'reports/weld_only_multiseed'
MODELS = ['rtdetr', 'dino']
SEEDS = [42, 43, 44]
NAMES = ['overlap', 'porosity', 'slag', 'spatter', 'undercut', 'weld']
METRICS = ['mAP50_95', 'mAP50', 'AR100', 'AR50_100']


def load(path):
    return json.loads(path.read_text()) if path.is_file() else None


def run_output(model, seed):
    if seed == 42:
        return ROOT / 'outputs/weld_only' / f'{model}_r50_1280_120ep'
    return ROOT / 'outputs/weld_only_multiseed' / f'{model}_r50_1280_120ep_seed{seed}'


def metric_record(values, category=None):
    if category is None:
        return {key: values[key] for key in METRICS}
    return {'mAP50_95': values['AP50_95'], 'mAP50': values['AP50'],
            'AR100': values['AR100'], 'AR50_100': values['AR50_100']}


def main():
    REPORTS.mkdir(parents=True, exist_ok=True)
    runs = []
    table_rows = []
    for model in MODELS:
        for seed in SEEDS:
            output = run_output(model, seed)
            report = load(output / 'run_report.json')
            details = load(REPORTS / 'accuracy' / f'{model}_seed{seed}.json')
            performance_path = (ROOT / 'reports/weld_only/performance' / f'{model}.json') if seed == 42 else (REPORTS / 'performance' / f'seed_{seed}' / f'{model}.json')
            performance = load(performance_path)
            record = {'model': model, 'seed': seed, 'output': str(output), 'training_report': report,
                      'accuracy': details, 'performance': performance,
                      'status': 'pending', 'performance_status': 'pending'}
            if report:
                record['status'] = report['status']
            if details:
                expected_hash = hashlib.sha256((output / 'best.pth').read_bytes()).hexdigest()
                verify_details_identity(details, model=model, seed=seed, checkpoint_sha256=expected_hash,
                                        annotation_sha256=hashlib.sha256((ROOT / 'data/weld_only/annotations/instances_val.json').read_bytes()).hexdigest())
                if report and report.get('best_ap') is not None:
                    record['accuracy_consistency'] = verify_ap_reinference(details['overall'], reference_ap_from_training(report, output), context=f'{model} seed {seed}')
                record['status'] = 'complete' if report and report.get('training_completed') else 'training_not_confirmed'
                for scope, category, values in [('overall', 'all', details['overall'])] + [('class', c['class'], c) for c in details['per_class']]:
                    row = {'row_type': 'individual_seed', 'model': model, 'seed': seed,
                           'scope': scope, 'class': category, 'n_seeds': 1,
                           **metric_record(values, None if scope == 'overall' else category)}
                    if scope == 'overall':
                        for key, measurement in record.get('accuracy_consistency', {}).get('measurements', {}).items():
                            row['reference_' + key] = measurement['reference']
                            row['delta_' + key] = measurement['delta']
                    table_rows.append(row)
            if performance and performance.get('status') == 'success' and details:
                precision_reports = performance.get('precisions', [])
                if len(precision_reports) != 2 or any(p.get('status') != 'success' or p.get('model_metadata', {}).get('checkpoint_sha256') != details['checkpoint_sha256'] for p in precision_reports):
                    raise ValueError(f'Performance checkpoint hash mismatch: {model} seed {seed}')
                record['performance_status'] = 'success'
            runs.append(record)
    aggregates = []
    for model in MODELS:
        complete = [r for r in runs if r['model'] == model and r['status'] == 'complete']
        if len(complete) != 3:
            continue
        for category in ['all'] + NAMES:
            observations = []
            for run in complete:
                values = run['accuracy']['overall'] if category == 'all' else next(c for c in run['accuracy']['per_class'] if c['class'] == category)
                observations.append(metric_record(values, None if category == 'all' else category))
            aggregate = {'model': model, 'scope': 'overall' if category == 'all' else 'class',
                         'class': category, 'seeds': SEEDS, 'n_seeds': 3,
                         'metrics': {key: {'mean': statistics.mean(o[key] for o in observations),
                                           'sample_std': statistics.stdev(o[key] for o in observations)} for key in METRICS}}
            aggregates.append(aggregate)
            row = {'row_type': 'three_seed_mean_std', 'model': model, 'seed': '42;43;44',
                   'scope': aggregate['scope'], 'class': category, 'n_seeds': 3}
            for key in METRICS:
                row[key] = aggregate['metrics'][key]['mean']
                row[key + '_sample_std'] = aggregate['metrics'][key]['sample_std']
            table_rows.append(row)
    complete = len(runs) == 6 and all(r['status'] == 'complete' and r['performance_status'] == 'success' for r in runs)
    result = {
        'status': 'complete' if complete else 'in_progress',
        'generated_at': datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'models': MODELS, 'seeds': SEEDS, 'runs': runs, 'aggregates': aggregates,
        'dataset': {'root': str(ROOT / 'data/weld_only'), 'train_images': 1865, 'validation_images': 349,
                    'classes': NAMES, 'test_set': None,
                    'annotations_sha256': {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (ROOT / 'data/weld_only/annotations').glob('instances_*.json')}},
        'notes': [
            'All new runs start independently from the same full COCO detector checkpoint as seed 42; seed-42 fine-tuned weights are not used for initialization.',
            '1280 square input; maximum 120 epochs; effective batch 6; original AdamW, learning-rate schedule, augmentation, and EMA settings.',
            'New runs use patience 20 on strict improvement of validation COCO mAP50_95. Original RT-DETR seed 42 received this policy at epoch 65, after its best epoch 15; new seeds apply it from the start.',
            'AR100 is COCO maximum recall across IoU 0.50:0.05:0.95, maxDets=100. AR50_100 is maximum recall at IoU 0.50. Neither is recall at a chosen confidence threshold.',
            'All individual AP/AR and mean/std fields are proportions. Report tables display percent and standard deviations in percentage points; standard deviation uses ddof=1.',
            'Validation data are also used for checkpoint selection; these are not independent test-set estimates.',
            'Native FP32/AMP inference performance retains the original protocol: batch 1, size 1280, 20 warmups, 100 timed images, no deployment fusion.',
            'Fresh-inference AP may differ slightly from training-time AP. Checkpoint, validation data, and class identity are verified exactly; each AP difference must be <= 0.0001 (0.01 percentage points). Both raw measurements and their deltas are retained.',
            'New training runs preserve SHA256-bound best-epoch predictions and metric summaries. Category statistics reuse these snapshots when available; older runs use fresh best-checkpoint inference.',
        ],
    }
    def atomic_text(path, text):
        temporary = path.with_suffix(path.suffix + '.tmp')
        temporary.write_text(text, encoding='utf-8')
        temporary.replace(path)
    atomic_text(REPORTS / 'final_comparison.json', json.dumps(result, indent=2, ensure_ascii=False))
    fieldnames = ['row_type', 'model', 'seed', 'scope', 'class', 'n_seeds'] + METRICS + [key + '_sample_std' for key in METRICS] + ['reference_mAP50_95', 'delta_mAP50_95', 'reference_mAP50', 'delta_mAP50']
    temporary = REPORTS / 'final_comparison.csv.tmp'
    with temporary.open('w', encoding='utf-8-sig', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(table_rows)
    temporary.replace(REPORTS / 'final_comparison.csv')
    lines = ['# RT-DETR 与 DINO：三个 seed 对比', '',
             f"状态：{'全部完成' if complete else '进行中，缺失项目尚待完成'}。更新：{result['generated_at']}。", '',
             '## 总体指标', '',
             '| 模型 | seed | 实际/最佳轮次 | mAP50–95 (%) | mAP50 (%) | AR@100 (%) | AR50@100 (%) |',
             '|---|---:|---:|---:|---:|---:|---:|']
    for run in runs:
        report = run['training_report'] or {}
        values = run['accuracy']['overall'] if run['accuracy'] else None
        cells = [f'{values[key] * 100:.3f}' if values else '待测' for key in METRICS]
        lines.append(f"| {run['model']} | {run['seed']} | {report.get('last_epoch', '—')}/{report.get('best_epoch', '—')} | " + ' | '.join(cells) + ' |')
    lines += ['', '## 三个 seed 的均值 ± 样本标准差', '',
              '| 模型 | 类别 | AP50–95 (%) | AP50 (%) | AR@100 (%) | AR50@100 (%) |',
              '|---|---|---:|---:|---:|---:|']
    for aggregate in aggregates:
        cells = [f"{aggregate['metrics'][key]['mean'] * 100:.3f} ± {aggregate['metrics'][key]['sample_std'] * 100:.3f}" for key in METRICS]
        lines.append(f"| {aggregate['model']} | {aggregate['class']} | " + ' | '.join(cells) + ' |')
    if not aggregates:
        lines += ['', '每个模型的三个 seed 均完成后计算均值和标准差。']
    lines += ['', '## 各类别、各 seed 指标', '',
              '| 模型 | seed | 类别 | 验证实例数 | AP50–95 (%) | AP50 (%) | AR@100 (%) | AR50@100 (%) |',
              '|---|---:|---|---:|---:|---:|---:|---:|']
    for run in runs:
        if not run['accuracy']:
            continue
        for category in run['accuracy']['per_class']:
            values = metric_record(category, category['class'])
            cells = [f'{values[key] * 100:.3f}' for key in METRICS]
            lines.append(f"| {run['model']} | {run['seed']} | {category['class']} | {category['instances']} | " + ' | '.join(cells) + ' |')
    lines += ['', '## 配置与指标口径', '',
              '- 数据：焊缝六类，1865 张训练、349 张验证；相同标注文件哈希。',
              '- 新实验只更换 seed 为 43、44，沿用完整 COCO 预训练、1280 输入和有效 batch 6。',
              '- 最多 120 轮；验证 mAP50–95 连续 20 轮无严格提升则停止，最佳 EMA 权重用于统一评估。',
              '- 原 RT-DETR seed 42 在第 65 轮才应用早停规则；新增实验从开始就应用。应在解释 seed 方差时保留这一差异。',
              '- AR@100：IoU 0.50–0.95 的 COCO 平均最大召回率；AR50@100：IoU 0.50 的最大召回率。两者均为 maxDets=100，不等同于固定置信度阈值下的召回率。',
              '- 总体指标为有效类别的等权均值；各类别称为 AP，而总体称为 mAP。',
              '- 标准差采用样本标准差（ddof=1）。JSON/CSV 数值以 0–1 比例保存，本表显示百分比。',
              '- JSON 保留训练配置、预训练来源、最佳权重哈希、各类别指标和 FP32/AMP 性能原始明细。',
              '- 这里是用于选择最佳权重的验证集结果，不是独立测试集结果。', '']
    lines += ['- 最佳权重重新推理与训练中评估分别保留，AP 差异上限为 0.01 个百分点；权重、数据和类别仍严格核对。JSON 的 accuracy_consistency 与 CSV 的 reference_/delta_ 列记录原始值及差异。', '']
    atomic_text(REPORTS / 'final_comparison.md', '\n'.join(lines))
    print(json.dumps({'status': result['status'], 'complete_accuracy_runs': sum(r['status'] == 'complete' for r in runs), 'report': str(REPORTS / 'final_comparison.md')}), flush=True)


if __name__ == '__main__':
    main()

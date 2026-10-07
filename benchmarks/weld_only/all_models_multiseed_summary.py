#!/usr/bin/env python
"""Combine seven original models with four repeats and overall/category recall."""
import csv
import datetime
import hashlib
import json
from pathlib import Path
from metric_consistency import verify_ap_reinference, verify_details_identity

ROOT = Path('/home/seu/Desktop/detr')
REPORTS = ROOT / 'reports/weld_only_multiseed'
METRICS = ['mAP50_95', 'mAP50', 'AR100', 'AR50_100']


def main():
    original = json.loads((ROOT / 'reports/weld_only/final_comparison.json').read_text())
    repeats = json.loads((REPORTS / 'final_comparison.json').read_text())
    if repeats['status'] != 'complete':
        raise ValueError('Three-seed repeat report must be complete')
    models = []
    for source in original['models']:
        source = dict(source)
        name = 'yolo' if source['model'] == 'yolo26n' else source['model']
        details = json.loads((REPORTS / 'accuracy' / f'{name}_seed42.json').read_text())
        if details['checkpoint_sha256'] != source['best_checkpoint_sha256']:
            raise ValueError(f'Original checkpoint changed: {name}')
        verify_details_identity(details, model=name, seed=42, checkpoint_sha256=source['best_checkpoint_sha256'],
                                annotation_sha256=hashlib.sha256((ROOT / 'data/weld_only/annotations/instances_val.json').read_bytes()).hexdigest())
        source['accuracy_consistency'] = verify_ap_reinference(details['overall'],
            {'mAP50_95': source['unified_map50_95'], 'mAP50': source['unified_map50_same_weight']}, context=f'{name} seed 42')
        source.update(seed=42, accuracy=details, overall=details['overall'], per_class=details['per_class'])
        models.append(source)
    for run in repeats['runs']:
        if run['seed'] == 42:
            continue
        report = run['training_report']
        summary = {
            'last_completed_epoch': report['last_epoch'], 'training_elapsed_seconds': report['elapsed_seconds'],
            'training_peak_allocated_mib': report['peak_allocated_mib'], 'training_peak_reserved_mib': report['peak_reserved_mib'],
        }
        for precision in run['performance']['precisions']:
            mode = precision['precision']
            summary['parameters_million'] = precision['model_metadata']['parameters_million']
            summary[mode + '_nvidia_smi_observed_max_mib'] = precision['nvidia_smi_process_memory_observed_max_mib']
            for scope in precision['measurements']:
                label = 'forward' if scope['scope'] == 'model_forward' else 'pipeline'
                for key in ['mean_ms', 'p95_ms', 'fps']:
                    summary[f'{mode}_{label}_{key}'] = scope['wall_latency'][key]
                for key in ['peak_allocated_mib', 'peak_reserved_mib']:
                    summary[f'{mode}_{label}_{key}'] = scope[key]
        models.append({
            'model': run['model'], 'name': 'RT-DETR R50-vd' if run['model'] == 'rtdetr' else 'DINO R50 4-scale',
            'seed': run['seed'], 'summary': summary,
            'training': report, 'config': report['config'], 'pretrained': report['pretrained'],
            'best_checkpoint': run['accuracy']['checkpoint'], 'best_checkpoint_sha256': run['accuracy']['checkpoint_sha256'],
            'accuracy': run['accuracy'], 'overall': run['accuracy']['overall'], 'per_class': run['accuracy']['per_class'],
            'accuracy_consistency': run['accuracy_consistency'],
            'performance': run['performance'],
        })
    if len(models) != 11 or len({(m['model'], m['seed']) for m in models}) != 11:
        raise ValueError('Expected seven original models plus four independent repeat runs')
    expected_annotation = hashlib.sha256((ROOT / 'data/weld_only/annotations/instances_val.json').read_bytes()).hexdigest()
    for model in models:
        if model['accuracy']['validation_annotation_sha256'] != expected_annotation or len(model['per_class']) != 6:
            raise ValueError('Dataset or category coverage mismatch')
    result = {
        'title': '焊缝六类七模型最终对比（含 RT-DETR/DINO 三 seed）',
        'status': 'complete', 'generated_at': datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'data': original['data'], 'protocol': original['protocol'],
        'limitations': original['limitations'] + repeats['notes'],
        'models': models, 'three_seed_aggregates': repeats['aggregates'],
        'recall_protocol': models[0]['accuracy']['protocol'],
    }
    perf_fields = ['parameters_million', 'training_peak_allocated_mib', 'training_peak_reserved_mib', 'training_elapsed_seconds']
    for mode in ['fp32', 'autocast_fp16']:
        perf_fields += [f'{mode}_nvidia_smi_observed_max_mib']
        for scope in ['forward', 'pipeline']:
            perf_fields += [f'{mode}_{scope}_{key}' for key in ['mean_ms', 'p95_ms', 'fps', 'peak_allocated_mib', 'peak_reserved_mib']]
    rows = []
    for model in models:
        for category in ['all'] + [c['class'] for c in model['per_class']]:
            values = model['overall'] if category == 'all' else next(c for c in model['per_class'] if c['class'] == category)
            row = {'row_type': 'individual_seed', 'model': model['model'], 'seed': model['seed'],
                   'scope': 'overall' if category == 'all' else 'class', 'class': category, 'n_seeds': 1,
                   'mAP50_95': values['mAP50_95'] if category == 'all' else values['AP50_95'],
                   'mAP50': values['mAP50'] if category == 'all' else values['AP50'],
                   'AR100': values['AR100'], 'AR50_100': values['AR50_100']}
            if category == 'all':
                row.update({key: model['summary'].get(key) for key in perf_fields})
                for key, measurement in model['accuracy_consistency']['measurements'].items():
                    row['reference_' + key] = measurement['reference']
                    row['delta_' + key] = measurement['delta']
            rows.append(row)
    for aggregate in repeats['aggregates']:
        row = {'row_type': 'three_seed_mean_std', 'model': aggregate['model'], 'seed': '42;43;44',
               'scope': aggregate['scope'], 'class': aggregate['class'], 'n_seeds': 3}
        for key in METRICS:
            row[key] = aggregate['metrics'][key]['mean']
            row[key + '_sample_std'] = aggregate['metrics'][key]['sample_std']
        rows.append(row)
    if len(rows) != 91:
        raise ValueError('Expected 77 individual overall/category rows and 14 aggregate rows')
    def write(path, text):
        temporary = path.with_suffix(path.suffix + '.tmp')
        temporary.write_text(text, encoding='utf-8')
        temporary.replace(path)
    write(REPORTS / 'final_all_models.json', json.dumps(result, ensure_ascii=False, indent=2))
    temporary = REPORTS / 'final_all_models.csv.tmp'
    with temporary.open('w', encoding='utf-8-sig', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=['row_type', 'model', 'seed', 'scope', 'class', 'n_seeds'] + METRICS + [k + '_sample_std' for k in METRICS] + ['reference_mAP50_95', 'delta_mAP50_95', 'reference_mAP50', 'delta_mAP50'] + perf_fields)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(REPORTS / 'final_all_models.csv')
    lines = ['# ' + result['title'], '', f"全部完成。生成时间：{result['generated_at']}。", '',
             '## 各次实验总体指标', '',
             '| 模型 | seed | mAP50–95 (%) | mAP50 (%) | AR@100 (%) | AR50@100 (%) |',
             '|---|---:|---:|---:|---:|---:|']
    for model in models:
        lines.append(f"| {model['name']} | {model['seed']} | " + ' | '.join(f"{model['overall'][k]*100:.3f}" for k in METRICS) + ' |')
    lines += ['', '## RT-DETR 与 DINO：三个 seed 均值 ± 样本标准差', '',
              '| 模型 | 类别 | AP50–95 (%) | AP50 (%) | AR@100 (%) | AR50@100 (%) |',
              '|---|---|---:|---:|---:|---:|']
    for aggregate in repeats['aggregates']:
        cells = [f"{aggregate['metrics'][k]['mean']*100:.3f} ± {aggregate['metrics'][k]['sample_std']*100:.3f}" for k in METRICS]
        lines.append(f"| {aggregate['model']} | {aggregate['class']} | " + ' | '.join(cells) + ' |')
    lines += ['', '## 各模型、各 seed 的类别明细', '',
              '| 模型 | seed | 类别 | 验证实例数 | AP50–95 (%) | AP50 (%) | AR@100 (%) | AR50@100 (%) |',
              '|---|---:|---|---:|---:|---:|---:|---:|']
    for model in models:
        for category in model['per_class']:
            cells = [f"{category[k]*100:.3f}" for k in ['AP50_95', 'AP50', 'AR100', 'AR50_100']]
            lines.append(f"| {model['name']} | {model['seed']} | {category['class']} | {category['instances']} | " + ' | '.join(cells) + ' |')
    lines += ['', '## 性能（最佳权重、batch 1、1280 输入）', '',
              '| 模型 | seed | 参数 (M) | FP32 前向 (ms) | FP32 FPS | FP32 NVML显存 (MiB) | AMP 前向 (ms) | AMP FPS | AMP NVML显存 (MiB) |',
              '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for model in models:
        keys = ['parameters_million', 'fp32_forward_mean_ms', 'fp32_forward_fps', 'fp32_nvidia_smi_observed_max_mib', 'autocast_fp16_forward_mean_ms', 'autocast_fp16_forward_fps', 'autocast_fp16_nvidia_smi_observed_max_mib']
        cells = [f"{model['summary'][k]:.3f}" if model['summary'].get(k) is not None else '未记录' for k in keys]
        lines.append(f"| {model['name']} | {model['seed']} | " + ' | '.join(cells) + ' |')
    lines += ['', '## 口径和限制', '',
              '- 原七个模型使用 seed 42；RT-DETR、DINO 各新增 seed 43、44，只有这四次重新训练。',
              '- 新实验由相同完整 COCO 预训练权重开始。1280 输入、有效 batch 6、最多 120 轮；其余配置不变。',
              '- 新实验从第一轮应用 mAP50–95 连续 20 轮无严格提升早停。原 RT-DETR seed 42 的早停在第 65 轮才应用，比较时需保留这一差异。',
              '- 总体为有效类别等权均值。各类别指标称 AP50–95/AP50，总体称 mAP50–95/mAP50。',
              '- AR@100 为 IoU 0.50–0.95 的 COCO 平均最大召回率；AR50@100 为 IoU 0.50 的最大召回率。maxDets=100，不是固定置信度阈值下的召回率。',
              '- 最佳权重在验证集选取，因此这些数值不是独立测试集结果。YOLO 使用原生 fitness 选 best.pt，并在同一权重上做共享 COCO 评估。',
              '- 均值与样本标准差包含 seed 42、43、44，ddof=1。JSON/CSV 指标以比例保存；Markdown 显示百分比。',
              '- 性能协议沿用原实验。完整配置、COCO 预训练来源、哈希、训练显存和推理前向/完整流水线明细保存在 JSON/CSV。',
              '- NVML 显存为采样得到的进程占用最大值；GFLOPs 无完整可靠计数，因此仍不报告。', '']
    lines += ['- 训练时/原报告 AP 与最佳权重重评 AP 分别保留，差异上限为 0.01 个百分点。权重、标注和类别严格核对；accuracy_consistency 与 reference_/delta_ 列保存校验依据。', '']
    write(REPORTS / 'final_all_models.md', '\n'.join(lines))
    print(json.dumps({'status': 'complete', 'models_and_seeds': len(models), 'csv_rows': len(rows), 'report': str(REPORTS / 'final_all_models.md')}), flush=True)


if __name__ == '__main__':
    main()

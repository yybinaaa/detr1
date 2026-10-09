#!/usr/bin/env python
"""Export/quantization accuracy and scoped FPS, latency and process memory tables."""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import common  # noqa: E402


def load(path):
    return json.loads(Path(path).read_text()) if Path(path).exists() else None


def pts(m, key='ap50_95'):
    value = None if m is None else m.get(key)
    return None if value is None else 100 * value


def cls(m, name):
    value = None if m is None else m.get('per_class', {}).get(name, {}).get('ap50_95')
    return None if value is None else 100 * value


def f(x, signed=False):
    return '—' if x is None else (f'{x:+.2f}' if signed else f'{x:.2f}')


def performance_rows(run_name, label, latency):
    """Never interpret historical engine-load delta gpu_memory_mb as an inference peak."""
    if not latency:
        return []
    phases = [('forward', latency['latency_ms'])] if 'latency_ms' in latency else [
        ('pure execution', latency.get('execute_only_ms')),
        ('NumPy I/O + execute (CPU)' if latency.get('device', '').startswith('cpu') else
         'H2D + execute + D2H', latency.get('transfer_inclusive_ms')),
        ('decode + preprocess + inference + postprocess', latency.get('end_to_end_ms')),
    ]
    rows = []
    for phase, stats in phases:
        if not stats:
            continue
        memory = stats.get('memory') or {}
        nvml = memory.get('nvml_process') or {}
        allocator = memory.get('pytorch_allocator') or {}
        # Old timing reports included transfers in execute_only; retain their uncertainty.
        if not stats.get('scope'):
            phase += ' (legacy scope unverified)'
        row = [run_name, label, phase, f(stats.get('mean')), f(stats.get('p95')),
               f(stats.get('fps')), f(nvml.get('baseline_mib')), f(nvml.get('peak_mib')),
               f(nvml.get('peak_increment_mib')), f(allocator.get('allocated_peak_mib')),
               f(allocator.get('reserved_peak_mib')),
               str(stats.get('runs', stats.get('images', '—'))),
               str(nvml.get('sample_count', '—'))]
        rows.append('| ' + ' | '.join(row) + ' |')
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--runs', nargs='+', required=True, help='directory names under output_root')
    a = p.parse_args()
    root = common.resolve(common.matrix()['output_root'])
    focus = common.matrix()['quant']['focus_classes']
    profiles = load(root / 'profile.json') or {}
    model_profiles = {item['experiment']: item for item in profiles.get('models', [])}
    md = ['# 表 13 导出与量化结果（验证集）', '',
          '| 模型 | 精度 | AP50:95 | AP50 | 相对 FP32 | ' + ' | '.join(focus) + ' | 未用 INT8 层数 | 引擎 MiB | FP32 一致性 |',
          '|---|---|---|---|---|' + '---|' * len(focus) + '---|---|---|']
    perf = ['## 推理性能', '',
            '| 实验 | 后端 | 计时范围 | 均值 ms | P95 ms | FPS | NVML 基线 MiB | NVML 峰值 MiB | NVML 增量 MiB | Torch allocated 峰值 MiB | Torch reserved 峰值 MiB | 计时样本 | NVML 样本 |',
            '|---|---|---|---|---|---|---|---|---|---|---|---|---|']
    data = {}
    for name in a.runs:
        run = root / name
        q = run / 'quant'
        meta = load(run / 'comparison_run.json') or {}
        experiment = meta.get('experiment', {})
        title = f"{experiment.get('title', name)} ({name})"
        export = load(q / 'export.json') or {}
        selection = export.get('weights_selection', 'last')
        metric_tag = selection if selection in ('last', 'best') else 'custom'
        fp32 = load(run / 'eval' / f'{metric_tag}_metrics.json')
        gate = load(q / 'fp32_verification.json')
        architecture = model_profiles.get(experiment.get('id', name.rsplit('_s', 1)[0]))
        stages = [
            ('PyTorch FP32', fp32, None, architecture),
            ('ONNX Runtime FP32', load(q / 'onnxruntime_fp32_metrics.json'), None,
             load(q / 'onnxruntime_fp32_latency.json')),
            ('TRT FP32', load(q / 'tensorrt_fp32_metrics.json'), load(q / 'fp32_build.json'),
             load(q / 'tensorrt_fp32_latency.json')),
            ('TRT FP16', load(q / 'tensorrt_fp16_metrics.json'), load(q / 'fp16_build.json'),
             load(q / 'tensorrt_fp16_latency.json')),
            ('TRT INT8', load(q / 'tensorrt_int8_metrics.json'), load(q / 'int8_build.json'),
             load(q / 'tensorrt_int8_latency.json')),
        ]
        data[name] = {'weights_selection': selection, 'fp32_verification': gate}
        for label, metrics, build, latency in stages:
            if metrics is None and label in ('ONNX Runtime FP32', 'TRT FP32'):
                continue  # optional stages: absent in runs that never built them
            baseline = pts(fp32)
            delta = None if pts(metrics) is None or baseline is None or label == 'PyTorch FP32' else pts(metrics) - baseline
            row = [title if label == 'PyTorch FP32' else '', label, f(pts(metrics)),
                   f(pts(metrics, 'ap50')), f(delta, True)]
            row += [f(cls(metrics, c)) for c in focus]
            row += [str(build['layers_not_int8']) if build and build.get('layers_not_int8') is not None else '—',
                    f(build.get('engine_mb')) if build else '—',
                    str((gate or {}).get('status', 'not_verified')) if label != 'PyTorch FP32' else 'reference']
            md.append('| ' + ' | '.join(row) + ' |')
            latency_label = label + (' (architecture profile)' if label == 'PyTorch FP32' else '')
            perf.extend(performance_rows(name, latency_label, latency))
            data[name][label] = {'ap50_95': pts(metrics), 'ap50': pts(metrics, 'ap50'),
                                 'delta_vs_fp32': delta, 'focus': {c: cls(metrics, c) for c in focus},
                                 'build': build, 'latency': latency,
                                 'latency_source': 'architecture-level FP32 profile, not checkpoint-specific' if label == 'PyTorch FP32' else 'this exported run and engine'}
        fp16 = data[name].get('TRT FP16', {}).get('ap50_95')
        int8 = data[name].get('TRT INT8', {}).get('ap50_95')
        data[name]['export_loss_fp32_to_fp16'] = None if fp16 is None or pts(fp32) is None else pts(fp32) - fp16
        data[name]['quant_loss_fp16_to_int8'] = None if fp16 is None or int8 is None else fp16 - int8
        ort = data[name].get('ONNX Runtime FP32', {}).get('ap50_95')
        trt32 = data[name].get('TRT FP32', {}).get('ap50_95')
        data[name]['backend_shift_ort_to_trt_fp32'] = None if ort is None or trt32 is None else trt32 - ort
        data[name]['precision_loss_trt_fp32_to_fp16'] = None if trt32 is None or fp16 is None else trt32 - fp16
    md += ['', '| 模型 | 导出损失 FP32→FP16 | 量化损失 FP16→INT8 | 后端变化 ORT FP32→TRT FP32 | 精度损失 TRT FP32→FP16 |',
           '|---|---|---|---|---|']
    for name, result in data.items():
        md.append(f"| {name} | {f(result['export_loss_fp32_to_fp16'])} | {f(result['quant_loss_fp16_to_int8'])} | "
                  f"{f(result['backend_shift_ort_to_trt_fp32'], True)} | {f(result['precision_loss_trt_fp32_to_fp16'])} |")
    md += ['', *perf, '',
           'FPS = batch × 1000 / 平均同步延迟；P95 使用线性分位数。纯执行先把输入和输出缓冲放到设备上；传输计时另含 H2D/D2H。',
           '',
           'NVML 只采样本进程 PID，数值为该 PID 各物理 GPU 显存之和；5 ms 采样峰值是下界。基线为预热后推理前，增量为峰值减基线。',
           '',
           'Torch allocated/reserved 仅覆盖 PyTorch 分配器，不能代表 ORT/TRT 引擎、上下文的总显存。引擎加载显存单列在 JSON loading_memory，不充当推理峰值；CPU/不可测字段为 null。',
           '',
           'PyTorch 性能来自对应架构的 FP32 profile；准确率来自本实验选中的 last/best 权重。验证流程计时包括读盘、解码与各张验证图，不能与预加载纯执行直接比较。',
           '',
           '延迟仅表示测量设备上的结果，Jetson 型号未定。历史报告若未记录计时范围或推理显存，不补造数值。']
    out = root / 'summary'
    out.mkdir(parents=True, exist_ok=True)
    (out / 'quant_table.md').write_text('\n'.join(md), encoding='utf-8')
    common.save_json(out / 'quant_table.json', data)
    print('\n'.join(md))


if __name__ == '__main__':
    main()

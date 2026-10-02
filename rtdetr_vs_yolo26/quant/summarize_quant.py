#!/usr/bin/env python
"""Table 13: PyTorch FP32 / TensorRT FP16 / TensorRT INT8 per exported run (doc 7.3).

    python quant/summarize_quant.py --runs A1_s42 A2_s42 A5_s42

Export loss = FP32 -> FP16 and quantisation loss = FP16 -> INT8 are reported separately; the
ONNX Runtime FP32 pipeline check is listed so a preprocessing mismatch is not mistaken for
quantisation loss. Writes <output_root>/summary/quant_table.md and .json.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import common  # noqa: E402

FOCUS = common.matrix()['quant']['focus_classes']


def load(path):
    return json.loads(Path(path).read_text()) if Path(path).exists() else None


def pts(m, key='ap50_95'):
    return None if m is None else 100 * m[key]


def cls(m, name):
    return None if m is None else 100 * m['per_class'][name]['ap50_95']


def f(x, signed=False):
    return '—' if x is None else (f'{x:+.2f}' if signed else f'{x:.2f}')


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--runs', nargs='+', required=True, help='run directory names under output_root, e.g. A1_s42')
    a = p.parse_args()
    root = common.resolve(common.matrix()['output_root'])
    md = ['# 表 13 导出与量化结果（验证集）', '',
          '| 模型 | 精度 | AP50:95 | AP50 | 相对 FP32 | ' + ' | '.join(FOCUS) + ' | 未用 INT8 层数 | 引擎 MB | 显存 MB | 纯执行 ms (P95) | 含前后处理 ms (P95) |',
          '|---|---|---|---|---|' + '---|' * len(FOCUS) + '---|---|---|---|---|']
    data = {}
    for name in a.runs:
        run = root / name
        q = run / 'quant'
        meta = load(run / 'comparison_run.json') or {}
        title = f"{meta.get('experiment', {}).get('title', name)} ({name})"
        fp32 = load(run / 'eval/last_metrics.json')
        stages = [('PyTorch FP32', fp32, None, None),
                  ('ONNX Runtime FP32（流程核对）', load(q / 'onnxruntime_fp32_metrics.json'), None,
                   load(q / 'onnxruntime_fp32_latency.json')),
                  ('TRT FP16', load(q / 'tensorrt_fp16_metrics.json'), load(q / 'fp16_build.json'), load(q / 'tensorrt_fp16_latency.json')),
                  ('TRT INT8', load(q / 'tensorrt_int8_metrics.json'), load(q / 'int8_build.json'), load(q / 'tensorrt_int8_latency.json'))]
        data[name] = {}
        for label, m, build, lat in stages:
            if m is None and label.startswith('ONNX'):
                continue
            delta = None if (m is None or fp32 is None or label == 'PyTorch FP32') else pts(m) - pts(fp32)
            row = [title if label == 'PyTorch FP32' else '', label, f(pts(m)), f(pts(m, 'ap50')), f(delta, True)]
            row += [f(cls(m, c)) for c in FOCUS]
            row += [str(build['layers_not_int8']) if build and build.get('layers_not_int8') is not None else '—',
                    f(build['engine_mb']) if build else '—', f(lat['gpu_memory_mb']) if lat and lat.get('gpu_memory_mb') else '—',
                    f"{lat['execute_only_ms']['mean']:.2f} ({lat['execute_only_ms']['p95']:.2f})" if lat else '—',
                    f"{lat['end_to_end_ms']['mean']:.2f} ({lat['end_to_end_ms']['p95']:.2f})" if lat else '—']
            md.append('| ' + ' | '.join(row) + ' |')
            data[name][label] = {'ap50_95': pts(m), 'ap50': pts(m, 'ap50'), 'delta_vs_fp32': delta,
                                 'focus': {c: cls(m, c) for c in FOCUS}, 'build': build, 'latency': lat}
        fp16 = data[name].get('TRT FP16', {}).get('ap50_95')
        int8 = data[name].get('TRT INT8', {}).get('ap50_95')
        data[name]['export_loss_fp32_to_fp16'] = None if fp16 is None or fp32 is None else pts(fp32) - fp16
        data[name]['quant_loss_fp16_to_int8'] = None if fp16 is None or int8 is None else fp16 - int8
    md += ['', '| 模型 | 导出损失 FP32→FP16 | 量化损失 FP16→INT8 |', '|---|---|---|']
    for name, d in data.items():
        md.append(f"| {name} | {f(d['export_loss_fp32_to_fp16'])} | {f(d['quant_loss_fp16_to_int8'])} |")
    md += ['', '延迟仅供参考，不作为结论（Jetson 型号未定）。']
    out = root / 'summary'
    out.mkdir(parents=True, exist_ok=True)
    (out / 'quant_table.md').write_text('\n'.join(md), encoding='utf-8')
    common.save_json(out / 'quant_table.json', data)
    print('\n'.join(md))


if __name__ == '__main__':
    main()

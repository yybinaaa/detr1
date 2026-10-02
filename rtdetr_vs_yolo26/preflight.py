"""Inspect reused environments, dataset and pinned weights without allocating model/GPU memory."""
import argparse
import importlib.metadata
import json
from pathlib import Path

import common


def inspect():
    datasets = {}
    for split in ('train', 'val'):
        data = json.loads(common.annotation_path(split).read_text())
        names = [c['name'] for c in sorted(data['categories'], key=lambda x: x['id'])]
        if names != common.CLASSES:
            raise ValueError(f'{split} classes differ: {names}')
        datasets[split] = {'images': len(data['images']), 'boxes': len(data['annotations']), 'classes': names}
    weights = {}
    for exp_id, exp in common.matrix()['experiments'].items():
        path = common.resolve(exp['weights'])
        digest = common.sha256(path) if path.exists() else None
        weights[exp_id] = {'path': str(path), 'exists': path.exists(), 'sha256': digest,
                           'valid': digest == exp['weights_sha256']}
    packages = {}
    for name in ('torch', 'torchvision', 'ultralytics', 'pycocotools', 'onnx', 'onnxruntime-gpu', 'tensorrt', 'nvidia-ml-py'):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    return {'root': str(common.ROOT), 'code': str(common.REPO), 'dataset': datasets,
            'environments': {'detr': str(common.ROOT/'benchmarks/.venv/bin/python'),
                             'yolo': str(common.ROOT/'benchmarks/weld_only/.venv_yolo/bin/python')},
            'packages_in_current_environment': packages, 'weights': weights,
            'split_manifest_exists': common.SPLIT_MANIFEST.exists(),
            'output_root': str(common.resolve(common.matrix()['output_root']))}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output')
    args = parser.parse_args()
    report = inspect()
    if args.output:
        common.save_json(common.resolve(args.output), report)
    print(json.dumps(report, indent=2, ensure_ascii=False))

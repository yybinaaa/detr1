#!/usr/bin/env python
"""Check the TabPFN environment and fetch the checkpoints (TabPFN environment).

    python rescore/check_tabpfn.py --versions v2 [v3.5 ...] [--device cuda] [--output report.json]

For each version: build the classifier the way rescore.py does, fit it on a small synthetic binary
problem (this downloads the checkpoint into $TABPFN_MODEL_CACHE_DIR on first use), predict, and
record the checkpoint path, its SHA256, the device and the time. Fails when a version cannot be
loaded or the synthetic problem is not solved (accuracy < 0.8).
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rescore import candidates  # noqa: E402
from rescore.rescore import TABPFN_VERSIONS, versions  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--versions', nargs='+', default=['v2'], choices=TABPFN_VERSIONS)
    p.add_argument('--device', default='auto')
    p.add_argument('--output', help='write the report here as well')
    a = p.parse_args()
    from tabpfn import TabPFNClassifier
    from tabpfn.constants import ModelVersion
    rng = np.random.default_rng(0)
    x = rng.normal(size=(400, 8)).astype(np.float32)
    y = (x[:, 0] + 0.5 * x[:, 1] > 0).astype(np.int64)
    report = {'environment': versions(), 'models': []}
    failed = []
    for version in a.versions:
        entry = {'version': version}
        try:
            clf = TabPFNClassifier.create_default_for_version(ModelVersion(version), device=a.device, random_state=0)
            started = time.time()
            clf.fit(x[:300], y[:300])
            accuracy = float((clf.predict(x[300:]) == y[300:]).mean())
            path = getattr(clf, 'model_path', None)
            path = path[0] if isinstance(path, (list, tuple)) and path else path
            entry.update(seconds=time.time() - started, accuracy=accuracy,
                         model_path=str(path) if path is not None else None,
                         model_sha256=candidates.sha256(path) if path is not None and Path(str(path)).is_file() else None,
                         device=str(getattr(clf, 'devices_', None) or a.device))
            if accuracy < 0.8:
                failed.append(f'{version}: accuracy {accuracy:.3f} on the synthetic check')
        except Exception as error:  # report every version, then fail
            entry['error'] = f'{type(error).__name__}: {error}'
            failed.append(f'{version}: {entry["error"]}')
        report['models'].append(entry)
        print('TABPFN_CHECK', json.dumps(entry, default=str), flush=True)
    if a.output:
        Path(a.output).parent.mkdir(parents=True, exist_ok=True)
        Path(a.output).write_text(json.dumps(report, indent=2, default=str))
    if failed:
        raise SystemExit('TabPFN check failed:\n  ' + '\n  '.join(failed))
    print('TABPFN_ENV_OK', json.dumps(report['environment'], default=str), flush=True)


if __name__ == '__main__':
    main()

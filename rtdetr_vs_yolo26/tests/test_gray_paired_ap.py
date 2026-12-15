import hashlib
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from quant import gray_paired_ap as paired


class PairedAPTests(unittest.TestCase):
    def test_plan_and_draws(self):
        self.assertEqual(paired.PLANS, dict(p56='p53', p57='p54', p58='p55'))
        self.assertEqual(paired.ROLES, 'FABMR')
        for n, expected in [(180, '255e113d9868dade587689c4d58a4d7503cd1bd35bd384a3ea60d5bae2301de9'),
                            (484, '7b581605435ab2784e164b0c527cf999154f6bff930c90e6366e57a4613649e5')]:
            draws = paired.indices(n)
            self.assertEqual(draws.shape, (2000, n))
            self.assertEqual(hashlib.sha256(draws.astype('<i4').tobytes()).hexdigest(), expected)

    def test_absent_category_is_not_silently_omitted(self):
        ann = dict(categories=[dict(id=0)], annotations=[dict(image_id=9, category_id=0),
                                                       dict(image_id=8, category_id=0, iscrowd=1)])
        paired.verify_coverage(ann, [8, 9], np.array([[1, 0], [1, 1]]))
        with self.assertRaises(ValueError):
            paired.verify_coverage(ann, [8, 9], np.array([[0, 0], [1, 1]]))

    def test_view_and_engine_identity(self):
        original = dict(backend='tensorrt', engine_sha256='h', precision='int8', engine_tag='int8',
                        preprocess='default', image_domain=None, split='val', ids=[8, 9])
        paired.verify_prediction(original, [8, 9], 'int8', 'h', None)
        shifted = dict(original, image_domain={'domain': 'neu_det_c050'})
        paired.verify_prediction(shifted, [8, 9], 'int8', 'h', 'neu_det_c050')
        for bad in [shifted, dict(original, engine_sha256='x'), dict(original, ids=[9, 8]),
                    dict(original, split='test'), dict(original, input_fake_quant=True)]:
            with self.assertRaises(ValueError):
                paired.verify_prediction(bad, [8, 9], 'int8', 'h', None)

    def test_contrasts_preserve_image_pairing_and_fixed_seeds(self):
        scores = {}
        samples = np.arange(paired.DRAWS + 1, dtype=float) / paired.DRAWS
        for n, role in enumerate(paired.ROLES):
            for seed in paired.SEEDS:
                for tag in paired.TAGS:
                    scores[role, seed, tag, 'native'] = 23 * samples + (seed - 42) * n
                    scores[role, seed, tag, 'shifted'] = 23 * samples + (seed - 42) * n + n * samples
        result = paired.summarize(scores)
        primary = result['int8']['AB']
        self.assertEqual(primary['native']['by_seed'], [0., -1., -2.])
        self.assertEqual(primary['native']['mean'], -1.)
        np.testing.assert_allclose(primary['native']['percentile_95'], [-1., -1.])
        self.assertEqual(primary['change']['mean'], 0.)
        np.testing.assert_allclose(primary['change']['percentile_95'], np.quantile(-samples[1:], [.025, .975]))
        self.assertEqual(len(result['fp16']), 6)
        scores.pop(('A', 42, 'fp16', 'native'))
        with self.assertRaises(ValueError):
            paired.summarize(scores)

    def test_partial_or_changed_scores_stop_replay(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'scores.npz'
            values = np.zeros(paired.DRAWS)
            digest = hashlib.sha256(values.tobytes()).hexdigest()
            np.savez(path, scores=values, sha256=digest, signature='s')
            np.testing.assert_array_equal(paired.load_scores(path, 's'), values)
            with self.assertRaises(ValueError):
                paired.load_scores(path, 'other')
            for bad in [values + 1, values[1:], values + np.nan]:
                np.savez(path, scores=bad, sha256=digest, signature='s')
                with self.assertRaises(ValueError):
                    paired.load_scores(path, 's')

    def test_replay_requires_complete_cache_and_correct_full_ap(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pred = root / 'pred.json'
            pred.write_text('{}')
            ids = [42, 43]
            reg = dict(phase='p56', draws_sha256=hashlib.sha256(paired.indices(2).astype('<i4').tobytes()).hexdigest())
            job = (('A', 42, 'int8', 'native'), pred, paired.common.sha256(pred), 'engine', 15.)
            with patch.object(paired.common, 'ROOT', root), patch.object(paired, 'verify_prediction'), \
                    patch.object(paired.stats, 'coco_cells', return_value=({}, .15)), \
                    patch.object(paired.stats, 'sample_ap', return_value=.15), \
                    patch.object(paired.shutil, 'disk_usage') as disk:
                (root / 'runs').mkdir()
                disk.return_value.free = 20 * 2**30
                with self.assertRaisesRegex(ValueError, 'Missing'):
                    paired.stream(job, ids, reg, 'report')
                with self.assertRaisesRegex(ValueError, 'AP replay'):
                    paired.stream((*job[:-1], 15.01), ids, reg, 'run')
                result = paired.stream(job, ids, reg, 'run')
                self.assertEqual(result[2], paired.stream(job, ids, reg, 'report')[2])
                self.assertTrue(np.all(result[1] == 15.))
                pred.write_text('changed')
                with self.assertRaisesRegex(ValueError, 'Changed predictions'):
                    paired.stream(job, ids, reg, 'report')

    @unittest.skipUnless(sys.platform.startswith('linux'), 'Server queue uses flock')
    def test_cpu_handoff_does_not_hold_gpu_or_hide_it_from_later_jobs(self):
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            (work / 'runs').mkdir()
            lock = work / 'gpu.lock'
            lock.touch()
            for name, body in [('df', 'echo header\necho "dev 0 0 20971520"'), ('nvidia-smi', 'exit 0')]:
                helper = work / name
                helper.write_text('#!/bin/bash\n' + body + '\n')
                helper.chmod(0o700)
            driver = work / 'driver'
            driver.write_text('#!' + sys.executable + '\n' + """import fcntl, os, sys
assert sys.argv[1] == '-Bu'
driver, action, flag, phase = sys.argv[2:6]
assert flag == '--phase'
cpu = phase == 'p56'
assert driver.endswith('gray_paired_ap.py' if cpu else 'gray_contrast_shift.py')
if action == 'plan':
    print('PAIRED neu_det_c050')
else:
    assert action == 'run'
    assert os.environ['DETR_DATASET'] == 'neu_det_c050'
    assert os.environ['CUDA_VISIBLE_DEVICES'] == ('' if cpu else '1')
    with open(os.environ['GPU_QUEUE_LOCK']) as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            assert not cpu
        else:
            assert cpu
""")
            driver.chmod(0o700)
            env = dict(os.environ, DETR_ROOT=tmp, DETR_PYTHON=str(driver), QUANT_PYTHON=str(driver),
                       GPU_QUEUE_LOCK=str(lock), CUDA_VISIBLE_DEVICES='1', PREVIOUS_RUNNER_LOCK='',
                       PATH=tmp + os.pathsep + os.environ['PATH'])
            script = Path(paired.__file__).with_name('run_gray_transfer.sh')
            result = subprocess.run(['bash', str(script), 'p56', 'p53'], env=env, timeout=15,
                                    capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertIn('done p56', result.stdout)
            self.assertIn('done p53', result.stdout)


if __name__ == '__main__':
    unittest.main()

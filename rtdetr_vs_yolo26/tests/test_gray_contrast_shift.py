import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from quant import gray_contrast_shift as shift


class ContrastShiftTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def test_five_paired_recipes(self):
        for i, views in enumerate([('neu_det_c050', 'neu_det'), ('neu_det', 'neu_det_c050'),
                                   ('lohi_weld', 'lohi_weld_c050')]):
            source, target, parents = shift.plan(f'p5{i+3}')
            self.assertEqual((source, target), views)
            ft, a, b, m, r = parents
            self.assertEqual(shift.gm.MATCHED_SPLITS[f'p5{i}'], (f'p3{i}', a, b))
            self.assertEqual(shift.gm.SPATIAL_SPLITS[f'p4{i+6}'], (f'p3{i}', m, r))
            self.assertEqual(ft, shift.gs.PAIRS[f'p3{i}'][1])
            self.assertEqual(parents[ft], parents[m])
            self.assertEqual(len(set(parents.values())), 4)
            self.assertEqual(shift.gs.MODELS[ft], source)

    def test_same_pixels_except_contrast(self):
        x, y = self.root / 'full', self.root / 'low'
        x.mkdir()
        y.mkdir()
        info = [dict(file_name='a.png', width=8, height=8)]
        values = np.arange(64, dtype=np.uint8).reshape(8, 8) * 4
        Image.fromarray(values).save(x / 'a.png')
        low = values // 2 + 63
        Image.fromarray(low).save(y / 'a.png')
        self.assertEqual(len(shift.paired_digest(x, y, info, False)), 64)
        self.assertEqual(len(shift.paired_digest(y, x, info, True)), 64)
        for bad in [values, low[::-1], low[:, :-1], np.stack((low, low, low + 1), axis=-1)]:
            Image.fromarray(bad).save(y / 'a.png')
            with self.assertRaises(ValueError):
                shift.paired_digest(x, y, info, False)
        (y / 'extra').touch()
        with self.assertRaisesRegex(ValueError, 'Unpaired'):
            shift.paired_digest(x, y, info, False)

    def test_parent_binds_inputs_and_measurement_protocol(self):
        frozen, path = self.root / 'inputs', self.root / 'native'
        frozen.write_text(json.dumps(dict(seeds=[dict(seed=42)], split='val')))
        digest = shift.common.sha256(frozen)
        data = dict(inputs_sha256=digest, split='val', evaluations=18, historical=12, protocol={'gpu': 'A'},
                    runs=[dict(seed=42, results={})])
        path.write_text(json.dumps(data))
        self.assertEqual(shift.parent_runs(path, frozen, digest, data['protocol']), data['runs'])
        with self.assertRaises(ValueError):
            shift.parent_runs(path, frozen, digest, {'gpu': 'B'})
        for change in [dict(inputs_sha256='other'), dict(runs=[]), dict(split='test'), dict(evaluations=17)]:
            path.write_text(json.dumps(dict(data, **change)))
            with self.assertRaises(ValueError):
                shift.parent_runs(path, frozen, digest, data['protocol'])

    @unittest.skipIf(sys.platform == 'win32', 'Linux queue uses symlinks')
    def test_only_engine_inputs_may_be_linked(self):
        source, run = self.root / 'native', self.root / 'new'
        (source / 'quant').mkdir(parents=True)
        for name in shift.INPUTS:
            (source / 'quant' / name).write_text(name)
        q = shift.bind_inputs(run, source, True)
        self.assertEqual(q, shift.bind_inputs(run, source, False))
        self.assertTrue(all(f.is_symlink() for f in q.iterdir()))
        alias = self.root / 'alias'
        alias.symlink_to(run, target_is_directory=True)
        with self.assertRaises(ValueError):
            shift.bind_inputs(alias, source, True)
        (q / 'fp16.engine').unlink()
        (q / 'fp16.engine').symlink_to(source / 'quant/int8.engine')
        with self.assertRaises(ValueError):
            shift.bind_inputs(run, source, True)
        (q / 'tensorrt_fp16_img-low_metrics.json').symlink_to(source / 'quant/export.json')
        with self.assertRaisesRegex(ValueError, 'Linked output'):
            shift.shifted(q, 'run', {}, 'fp16', {}, {'domain': 'low'}, [], {})

    def test_partial_results_are_preserved(self):
        with patch.object(shift.p1, 'invoke') as invoke:
            file = self.root / 'tensorrt_int8_img-low_metrics.json'
            file.write_text('partial')
            with self.assertRaisesRegex(ValueError, 'Incomplete'):
                shift.shifted(self.root, 'run', {}, 'int8', {}, {'domain': 'low'}, [], {})
            invoke.assert_not_called()
            self.assertEqual(file.read_text(), 'partial')

    def test_only_shifted_validation_runs(self):
        record = {'domain': 'neu_det'}
        with patch.object(shift.gs, 'ensure') as ensure, patch.object(shift.p1, 'evaluation') as verify, \
                patch.object(shift.shutil, 'disk_usage') as disk:
            disk.return_value.free = 16 * 2**30
            args = (self.root, 'run', {}, 'fp16', {}, record, [10], {'gpu': 'A'})
            with self.assertRaisesRegex(ValueError, 'disk'):
                shift.shifted(*args)
            ensure.assert_not_called()
            disk.return_value.free *= 2
            verify.return_value = ({}, {'gpu': 'B'})
            with self.assertRaisesRegex(ValueError, 'protocol'):
                shift.shifted(*args)
            paths = [self.root / f'tensorrt_fp16_img-neu_det_{k}.json' for k in shift.OUTPUTS]
            ensure.assert_called_once_with(paths, 'run', 'quant-eval', {}, self.root.parent, '--split', 'val',
                                           '--backend', 'tensorrt', '--precision', 'fp16', '--image-domain', 'neu_det')
            verify.assert_called_once_with(paths, 'fp16', {}, record, [10], split='val')


if __name__ == '__main__':
    unittest.main()

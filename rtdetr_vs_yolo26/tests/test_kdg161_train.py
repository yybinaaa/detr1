"""Production view selection, geometry, EMA identity and deploy-reference regressions for #161."""
from pathlib import Path
import os
import random
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import common
import kdg161_train as runner
import kdg161_views as views
import rtdetr_lib as lib
import training_updates as updates


class ViewTests(unittest.TestCase):
    def test_nested_seeded_views_preserve_native_rng(self):
        state = random.getstate()
        before = torch.get_rng_state()
        small = {i for i in range(1000) if views.select_draft(42, 0, i, .25)}
        big = {i for i in range(1000) if views.select_draft(42, 0, i, .5)}
        self.assertTrue(small and small < big)
        self.assertNotEqual(small, {i for i in range(1000) if views.select_draft(42, 1, i, .25)})
        self.assertEqual(state, random.getstate())
        self.assertTrue(torch.equal(before, torch.get_rng_state()))

    def test_all_configs_use_seed42_native_b0_weights_and_lr(self):
        base = common.experiment('PA18-B0')
        native = lib.make_config(base, 42)
        for arm, prob in zip(runner.ARMS, (0, .25, .5)):
            exp = common.experiment(arm)
            cfg = lib.make_config(exp, 42)
            self.assertEqual((cfg['jpeg_draft_probability'], cfg['batch_size'], cfg['early_stop_patience']),
                             (prob, 6, 0))
            for key in ('distill', 'pa18', 'weights_sha256', 'augment', 'native_config'):
                self.assertEqual(exp[key], base[key])
            self.assertEqual((cfg['lr'], cfg['lr_backbone']), (native['lr'], native['lr_backbone']))
            with self.assertRaises(ValueError):
                lib.make_config(exp, 43)
            with self.assertRaises(ValueError):
                lib.make_config(exp, 42, batch_size=3)

    def test_jpeg_pixels_change_while_original_box_geometry_is_preserved(self):
        with tempfile.TemporaryDirectory() as temp:
            w, h, size = 263, 193, 32
            iid = next(i for i in range(512) if views.select_draft(42, 0, i, .25))
            root = Path(temp)
            im = Image.fromarray(np.random.default_rng(9).integers(0, 256, (h, w, 3), dtype=np.uint8))
            im.save(root / 'frame.jpg')
            im.save(root / 'frame.png')
            row = dict(file_name='frame.jpg', id=iid, width=w, height=h)
            data = lib.ComparisonDataset.__new__(lib.ComparisonDataset)
            data.training, data.normalize, data.size, data.root = True, False, size, root
            data.images = [row]
            data.annotations = {iid: [dict(bbox=[23., 41., 128., 82.], category_id=1)]}
            data.augment_mode, data.resize_mode, data.epoch = 'official', 'stretch', 0
            data.photo = lambda image: image
            data._official = lambda image, boxes, labels: (image, boxes, labels)
            with patch('random.random', return_value=1.0):
                data.jpeg_draft_probability = None
                b0, target_b0 = data[0]
                data.jpeg_draft_probability = 0.0
                j0, target_j0 = data[0]
                data.jpeg_draft_probability = .25
                j25, target = data[0]
                self.assertEqual(target.pop('jpeg_view').tolist(), [1, 1])
                self.assertEqual(target_j0.pop('jpeg_view').tolist(), [0, 0])
                self.assertTrue(torch.equal(b0, j0))
                self.assertFalse(torch.equal(j25, j0))
                for key in ('boxes', 'labels', 'area', 'orig_size'):
                    torch.testing.assert_close(target_b0[key], target_j0[key], rtol=0, atol=0)
                    torch.testing.assert_close(target_b0[key], target[key])
                tensor, val = views.DraftValidation(data)[0]
                self.assertEqual(tuple(tensor.shape), (3, size, size))
                self.assertEqual(val['orig_size'].tolist(), [h, w])
                row['file_name'] = 'frame.png'
                self.assertEqual(data[0][1]['jpeg_view'].tolist(), [0, 0])


class CheckpointTests(unittest.TestCase):
    def test_clean_checkout_subprocess_uses_explicit_server_manifest(self):
        with tempfile.TemporaryDirectory() as temp:
            manifest = Path(temp).resolve() / 'locked.json'
            manifest.write_bytes(b'{"locked": true}')
            env = {**os.environ, 'DETR_SPLIT_MANIFEST': str(manifest)}
            result = subprocess.check_output([sys.executable, '-c',
                                              'import common; print(common.split_manifest_sha256())'],
                                             cwd=common.HERE, env=env, text=True)
            self.assertEqual(result.strip(), common.sha256(manifest))

    def test_moved_resume_must_verify_every_reached_milestone(self):
        with tempfile.TemporaryDirectory() as temp:
            src = Path(temp)
            dest = src / 'new'
            dest.mkdir()
            model = torch.nn.Linear(2, 1)
            cfg = dict(comparison={'experiment': runner.ARMS[1]}, seed=42, pa18={'method': 'baseline'},
                       annotations_sha256={'val': 'abc'}, batch_size=6, effective_batch_size=6)
            receipts = {str(s): updates.record_step(src, model, cfg, 0, s, s, 1., torch.save) for s in (0, 1500)}
            ck = dict(updates=1600, jpeg_steps=receipts)
            updates.restore_jpeg_steps(ck, src / 'checkpoint.pth', dest)
            self.assertEqual((dest / 'step_001500.pth').read_bytes(), (src / 'step_001500.pth').read_bytes())
            with self.assertRaisesRegex(ValueError, 'Incomplete'):
                updates.restore_jpeg_steps({**ck, 'updates': 3000}, src / 'checkpoint.pth')
            (src / 'step_000000.pth').write_bytes(b'tampered')
            with self.assertRaisesRegex(ValueError, 'receipt'):
                updates.restore_jpeg_steps(ck, src / 'checkpoint.pth')

    def test_export_reference_binds_exact_default_endpoint_and_rejects_tampering(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            run, out = root / 'run', root / 'views'
            run.mkdir()
            out.mkdir()
            arm = runner.ARMS[2]
            ck = run / 'step_003000.pth'
            ck.write_bytes(b'weights')
            digest = common.sha256(ck)
            common.save_json(run / 'comparison_run.json', {'experiment': {'id': arm}, 'seed': 42, 'smoke': False})
            common.save_json(run / 'run_report.json',
                             dict(status='success', stop_reason='fixed_updates', optimizer_updates=3000,
                                  jpeg_steps={'3000': dict(filename=ck.name, optimizer_updates=3000, sha256=digest)}))
            pred, metrics = out / 'default_predictions.json', out / 'default_metrics.json'
            common.save_json(pred, dict(preprocess='default', experiment=arm, seed=42, checkpoint_sha256=digest,
                                        checkpoint=str(ck)))
            common.save_json(metrics, dict(predictions=str(pred)))
            common.save_json(out / 'summary.json', dict(experiment=arm, complete=True, step=3000, seed=42,
                             run=str(run), checkpoint_sha256=digest, views={'default': {
                                 'predictions_sha256': common.sha256(pred), 'metrics_sha256': common.sha256(metrics)}}))
            runner.bind_export(run, out)
            runner.bind_export(run, out)
            self.assertEqual((run / 'eval/custom_metrics.json').read_bytes(), metrics.read_bytes())
            pred.write_text('{}')
            with self.assertRaisesRegex(ValueError, 'Changed'):
                runner.bind_export(run, out)


if __name__ == '__main__':
    unittest.main()

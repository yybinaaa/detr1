from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from quant import gray_guard_ap as g


def fixture():
    scores = {}
    for role in g.ROLES:
        for view in g.ap.VIEWS:
            for seed in g.ap.SEEDS:
                value = np.array([50., 47., 48.])[:, None] + np.linspace(0, .5, g.ap.DRAWS + 1)
                if role == 'B' and view == 'shifted':
                    value[2] += seed - 42
                scores[role, seed, view] = value
    return scores


class GuardAPTests(unittest.TestCase):
    def test_producer_domain_paths_and_digests(self):
        import tempfile
        with tempfile.TemporaryDirectory() as t:
            root = Path(t) / 'runtime'
            layout = g.common.DATASETS['neu_det_c050']
            images = root / layout['root']
            manifest = root.parent / 'source' / 'rtdetr_vs_yolo26' / layout['manifest']
            ann = images / 'annotations' / 'instances_val.json'
            ann.parent.mkdir(parents=True)
            manifest.parent.mkdir(parents=True)
            ann.write_bytes(b'annotations')
            manifest.write_bytes(b'split')
            local = root / 'local.json'
            local.write_bytes(b'split')
            domain = dict(domain='neu_det_c050', root=str(images), annotation_sha256=g.common.sha256(ann),
                          split_manifest=str(local), split_manifest_sha256=g.common.sha256(local))
            self.assertEqual(g.upstream_domain(domain, root), dict(domain, split_manifest=str(manifest)))
            self.assertEqual(domain['split_manifest'], str(local))
            with self.assertRaises(ValueError):
                g.upstream_domain(dict(domain, root=str(root)), root)
            with self.assertRaises(ValueError):
                g.upstream_domain(dict(domain, annotation_sha256='wrong'), root)
            manifest.write_bytes(b'changed')
            with self.assertRaises(ValueError):
                g.upstream_domain(domain, root)

    def test_references(self):
        self.assertEqual(g.PLANS, {'p110': ('p106', 'p56'), 'p111': ('p107', 'p57'), 'p112': ('p108', 'p58')})
        self.assertEqual(g.ap.TAGS, g.TAGS[:2])
        self.assertEqual(g.ap.AUDIT, (0, 999, 1999))

    def test_paired_recovery_and_interactions(self):
        rows = g.summarize(fixture())
        self.assertEqual(sum(len(values) for row in rows.values() for values in row.values()), 54)
        gain = rows['B']['shifted']['mixed_int8']
        self.assertEqual(gain['by_seed'], [1., 2., 3.])
        self.assertEqual(gain['mean'], 2.)
        np.testing.assert_allclose(gain['percentile_95'], [2., 2.])
        self.assertEqual(rows['B']['shifted']['mixed_fp16']['mean'], -1.)
        self.assertEqual(rows['B-F']['interaction']['mixed_int8']['mean'], 1.)
        self.assertEqual(rows['B-F']['native']['mixed_int8']['mean'], 0.)

    def test_draws_not_intervals_are_subtracted(self):
        x = fixture()
        for values in x.values():
            values[:, 1:] += np.arange(g.ap.DRAWS) % 10
        z = g.summarize(x)['B']['shifted']
        self.assertGreater(np.ptp(z['mixed']['percentile_95']), 8)
        np.testing.assert_allclose(z['mixed_int8']['percentile_95'], [2., 2.])

    def test_missing_seed(self):
        x = fixture()
        del x['B', 43, 'native']
        with self.assertRaises(ValueError):
            g.summarize(x)

    def test_invalid_ap(self):
        for v in (np.nan, np.inf, -1., 101.):
            x = fixture()
            x['F', 42, 'shifted'][1, 3] = v
            with self.assertRaises(ValueError):
                g.summarize(x)

    def test_reject_incomplete_parent(self):
        runs = [dict(role=k[0], seed=int(k[1:]), engine=dict(engine_sha256=k)) for k in g.guard.JOBS]
        report = dict(inputs_sha256='x', phase='p107', runs=runs)
        reg = dict(parent_inputs_sha256='x')
        base = dict(phase='p107')
        self.assertEqual(g.verify_parent(report, base, reg), runs)
        for bad in (dict(runs=runs[:-1]), dict(runs=runs[::-1]), dict(phase='p106'), dict(inputs_sha256='y')):
            with self.assertRaises(ValueError):
                g.verify_parent({**report, **bad}, base, reg)
        runs[-1]['engine'] = runs[0]['engine']
        with self.assertRaises(ValueError):
            g.verify_parent(report, base, reg)

    def test_no_cache_when_panel_missing(self):
        reg = {'parent': 'p107'}
        with patch.object(g, 'register', return_value=(reg, {}, {}, [], None, {})), \
                patch.object(g.guard, 'space'), patch.object(g.bap, 'FREEZE') as freeze, \
                patch.object(g, 'panel', side_effect=FileNotFoundError), patch.object(g, 'ProcessPoolExecutor') as pool:
            with self.assertRaises(FileNotFoundError):
                g.process('p111', 'run', False)
            pool.assert_not_called()
            freeze.assert_called_once_with(g.common.ROOT / 'p111_inputs.json', reg, 'report')

    def test_reject_crossed_precision_before_read(self):
        pair = [((('B', 42, tag, 'native'),),) for tag in reversed(g.ap.TAGS)]
        task = (('B', 42, 'native'), pair, None, None, None, None)
        with self.assertRaises(ValueError):
            g.stream(task, {}, '', [], None, {}, {}, 'report')

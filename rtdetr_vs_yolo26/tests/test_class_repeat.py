"""Class-aware repeat sampling (class_repeat.py) and the SQ1-RFS2 entry. The sampling rules need only the
standard library; the torch sampler and the trainer hook run where torch is installed (CPU workflow, server)."""
import importlib.util
import json
import random
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
import class_repeat  # noqa: E402
import common  # noqa: E402

HAS_TORCH = importlib.util.find_spec('torch') is not None
NAMES = ['overlap', 'porosity', 'slag', 'spatter', 'undercut', 'weld']
DESCRIPTIVE = {'id', 'title', 'role', 'base', 'change'}


def fake_split():
    """Ten images: 0-1 with spatter (one also with slag), 2 with slag only, 3 without boxes, 4-9 weld only."""
    images = [{'id': 100 + i} for i in range(10)]
    anns = {100: [{'category_id': 3}, {'category_id': 3}, {'category_id': 2}],
            101: [{'category_id': 3}],
            102: [{'category_id': 2}]}
    anns.update({100 + i: [{'category_id': 5}] for i in range(4, 10)})
    return images, anns


class Dataset:
    def __init__(self, training=True):
        self.images, self.annotations = fake_split()
        self.names, self.training = NAMES, training


class Subset:
    def __init__(self, dataset, indices):
        self.dataset, self.indices = dataset, indices


class RuleTests(unittest.TestCase):
    def test_factors(self):
        images, anns = fake_split()
        self.assertEqual(class_repeat.image_factors(images, anns, NAMES, {'spatter': 2}), [2, 2] + [1] * 8)
        # the largest factor of the image's classes
        self.assertEqual(class_repeat.image_factors(images, anns, NAMES, {'spatter': 2, 'slag': 3})[:4], [3, 2, 3, 1])

    def test_validate(self):
        self.assertEqual(class_repeat.validate({'spatter': 2}, NAMES), {'spatter': 2.0})
        for bad in ({}, [], {'spatters': 2}, {'spatter': 0.5}, {'spatter': True}, {'spatter': float('inf')},
                    {'spatter': '2'}):
            with self.assertRaises(ValueError, msg=repr(bad)):
                class_repeat.validate(bad, NAMES)

    def test_epoch_keeps_its_length_and_draws_boosted_images_more(self):
        factors = [2, 2] + [1] * 8
        counts = Counter()
        rng = random.Random(0)
        for _ in range(4000):
            epoch = class_repeat.epoch_indices(factors, 10, rng)
            self.assertEqual(len(epoch), 10)
            self.assertTrue(set(epoch) <= set(range(10)))
            counts.update(epoch)
        # expected draws per epoch: 2 * 10 / 12 for the boosted images, 10 / 12 for the rest
        for i in range(10):
            self.assertAlmostEqual(counts[i] / 4000, (2 if i < 2 else 1) * 10 / 12, delta=0.03)

    def test_all_ones_is_a_permutation(self):
        epoch = class_repeat.epoch_indices([1] * 7, 7, random.Random(3))
        self.assertEqual(sorted(epoch), list(range(7)))

    def test_fractional_factor(self):
        rng = random.Random(1)
        draws = [Counter(class_repeat.epoch_indices([1.5, 1, 1], 3, rng)) for _ in range(6000)]
        # half the epochs pool index 0 twice (4 copies, 3 drawn: 1.5 expected), half once (1 drawn)
        self.assertAlmostEqual(sum(d[0] for d in draws) / len(draws), 1.25, delta=0.03)
        self.assertEqual({sum(d.values()) for d in draws}, {3})

    def test_same_rng_same_epoch(self):
        f = [2, 1, 1, 3, 1]
        self.assertEqual(class_repeat.epoch_indices(f, 5, random.Random(7)),
                         class_repeat.epoch_indices(f, 5, random.Random(7)))
        with self.assertRaises(ValueError):
            class_repeat.epoch_indices([1, 1], 3, random.Random(0))

    def test_describe(self):
        images, anns = fake_split()
        factors = class_repeat.image_factors(images, anns, NAMES, {'spatter': 2})
        info = class_repeat.describe(factors, {'spatter': 2.0}, images, anns, NAMES)
        self.assertEqual(info['images'], 10)
        self.assertEqual(info['images_by_factor'], {'1': 8, '2': 2})
        self.assertAlmostEqual(info['expected_draws_per_epoch']['2'], 20 / 12)
        self.assertAlmostEqual(info['share_of_epoch']['2'], 4 / 12)
        self.assertEqual(info['per_class']['spatter'], {'images': 2, 'boxes': 3})
        self.assertEqual(info['per_class']['slag'], {'images': 2, 'boxes': 2})

    def test_describe_split(self):
        images, anns = fake_split()
        data = {'images': images, 'categories': [{'id': i, 'name': n} for i, n in enumerate(NAMES)],
                'annotations': [{**a, 'image_id': k} for k, v in anns.items() for a in v]}
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / 'instances_train.json'
            path.write_text(json.dumps(data))
            info = class_repeat.describe_split(path, {'spatter': 2})
        self.assertEqual(info['images_by_factor'], {'1': 8, '2': 2})


class LoaderTests(unittest.TestCase):
    def make(self, record=None):
        calls = []

        def data_loader(dataset, *args, **kwargs):
            calls.append((dataset, args, kwargs))
            return kwargs
        return class_repeat.loader_factory({'spatter': 2}, data_loader, record=record), calls

    def test_only_the_shuffled_loader_changes(self):
        make, calls = self.make()
        val = Dataset(training=False)
        self.assertEqual(make(val, batch_size=2, shuffle=False, num_workers=0), {'batch_size': 2, 'shuffle': False,
                                                                                 'num_workers': 0})
        kwargs = make(Dataset(), batch_size=2, shuffle=True, drop_last=True)
        self.assertNotIn('shuffle', kwargs)
        self.assertEqual((kwargs['batch_size'], kwargs['drop_last']), (2, True))
        sampler = kwargs['sampler']
        self.assertEqual(len(sampler), 10)
        self.assertEqual(sampler.factors, [2, 2] + [1] * 8)
        with self.assertRaises(ValueError):
            make(Dataset(training=False), shuffle=True)
        with self.assertRaises(ValueError):
            make(Dataset(), shuffle=True, sampler=object())

    def test_subset_and_record(self):
        with tempfile.TemporaryDirectory() as d:
            record = Path(d) / 'class_repeat.json'
            make, _ = self.make(record)
            sampler = make(Subset(Dataset(), [1, 4, 5]), shuffle=True)['sampler']
            self.assertEqual((len(sampler), sampler.factors), (3, [2, 1, 1]))
            info = json.loads(record.read_text())
        self.assertTrue(info['subset'])
        self.assertEqual(info['images_by_factor'], {'1': 2, '2': 1})
        self.assertEqual(info['per_class']['spatter'], {'images': 1, 'boxes': 1})

    @unittest.skipUnless(HAS_TORCH, 'needs torch')
    def test_torch_sampler_follows_the_global_generator(self):
        import torch
        sampler = class_repeat.ClassRepeatSampler([2, 2] + [1] * 8)
        torch.manual_seed(0)
        first, second = list(sampler), list(sampler)
        torch.manual_seed(0)
        self.assertEqual(list(sampler), first)
        self.assertEqual(len(first), 10)
        self.assertNotEqual(first, second)  # a new draw each epoch
        loader = torch.utils.data.DataLoader(list(range(10)), batch_size=5, sampler=sampler, drop_last=True)
        self.assertEqual(len(loader), 2)


class EntryTests(unittest.TestCase):
    def test_sq1_rfs2_is_sq1_with_spatter_repeat(self):
        e, sq1 = common.experiment('SQ1-RFS2'), common.experiment('SQ1')
        self.assertEqual(e['base'], 'SQ1')
        self.assertNotIn('SQ1-RFS2', common.matrix()['experiments'])
        self.assertEqual(e['class_repeat'], {'spatter': 2})
        self.assertEqual(class_repeat.validate(e['class_repeat'], common.CLASSES), {'spatter': 2.0})
        self.assertEqual({k: v for k, v in e.items() if k not in DESCRIPTIVE | {'class_repeat'}},
                         {k: v for k, v in sq1.items() if k not in DESCRIPTIVE})
        others = [k for k, v in {**common.matrix()['experiments'], **common.matrix()['improvements']}.items()
                  if 'class_repeat' in v]
        self.assertEqual(others, ['SQ1-RFS2'])


def rtdetr_lib():
    """rtdetr_lib, or None outside the server's torch / torchvision 0.15 environment; call only inside a test."""
    try:
        import rtdetr_lib as lib
    except Exception:  # needs the server's torch / torchvision 0.15 environment
        return None
    return lib


class HookTests(unittest.TestCase):
    # Checked when the test runs, not in a decorator: importing rtdetr_lib puts benchmarks/weld_only first on
    # sys.path, and doing that while run_checks.py is still discovering modules makes the later top-level
    # `test_early_stopping` resolve to benchmarks/weld_only/test_early_stopping.py (#137).
    def test_configure_installs_and_removes_the_sampler(self):
        lib = rtdetr_lib()
        if lib is None:
            self.skipTest('needs the server rtdetr_pytorch environment')
        from torch.utils.data import DataLoader
        with tempfile.TemporaryDirectory() as d:
            cfg_dir = Path(d) / 'experiment_config'
            cfg_dir.mkdir()
            repeat = lib.configure(common.experiment('SQ1-RFS2'), cfg_dir)
            plain = lib.configure(common.experiment('SQ1'), cfg_dir)
            self.assertIsNot(repeat.loader, DataLoader)
            self.assertIs(plain.loader, DataLoader)
            self.assertIs(lib.weld_train.DataLoader, DataLoader)


if __name__ == '__main__':
    unittest.main()

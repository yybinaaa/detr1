"""Public-dataset reproduction (PUBLIC.md): dataset registry, matrix entries and the two converters (CPU only)."""
import json
import os
import random
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import yaml
from PIL import Image

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
import common  # noqa: E402
import public_data  # noqa: E402

DESCRIPTIVE = {'title', 'change', 'role', 'base'}


def probe(dataset, code):
    """Run `code` in a fresh interpreter with DETR_DATASET=dataset and return its stdout as JSON."""
    env = {**os.environ, 'DETR_DATASET': dataset}
    env.pop('DETR_SPLIT_MANIFEST', None)
    out = subprocess.run([sys.executable, '-c', f'import json, common\n{code}'], cwd=HERE, env=env,
                         capture_output=True, text=True)
    return out


class RegistryTests(unittest.TestCase):
    def test_weld_is_the_default_and_unchanged(self):
        out = probe('', 'print(json.dumps([common.DATASET, common.CLASSES, common.INPUT_SIZE, list(common.SPLITS), '
                        'str(common.DATA_ROOT), str(common.SPLIT_MANIFEST), str(common.calibration_list())]))')
        self.assertEqual(out.returncode, 0, out.stderr)
        name, classes, size, splits, root, manifest, calib = json.loads(out.stdout)
        self.assertEqual((name, classes, size, splits), ('weld', ['overlap', 'porosity', 'slag', 'spatter', 'undercut',
                                                                 'weld'], 1280, ['train', 'val']))
        self.assertTrue(root.endswith('data/weld_only'))
        self.assertEqual(Path(manifest), HERE / 'split/split_manifest.json')
        self.assertEqual(Path(calib), common.repo_path(common.matrix()['quant']['calibration_list']))

    def test_public_datasets(self):
        for dataset, classes in (('lohi_weld', ['pore', 'deposit', 'discontinuity', 'stain']),
                                 ('neu_det', ['crazing', 'inclusion', 'patches', 'pitted_surface', 'rolled-in_scale',
                                              'scratches'])):
            with self.subTest(dataset):
                out = probe(dataset, 'import quant.pipeline as p\nprint(json.dumps([common.CLASSES, common.INPUT_SIZE, '
                                     'list(common.SPLITS), str(common.DATA_ROOT), str(common.SPLIT_MANIFEST), '
                                     'str(common.calibration_list()), p.SIZE]))')
                self.assertEqual(out.returncode, 0, out.stderr)
                got, size, splits, root, manifest, calib, canvas = json.loads(out.stdout)
                self.assertEqual((got, size, splits, canvas), (classes, 640, ['train', 'val', 'test'], 640))
                self.assertTrue(root.endswith(f'data/public/{dataset}'))
                self.assertEqual(Path(manifest), HERE / f'split/{dataset}/split_manifest.json')
                self.assertEqual(Path(calib), HERE / f'quant/calib_images_{dataset}.txt')

    def test_unknown_dataset_stops(self):
        self.assertNotEqual(probe('coco', 'print(1)').returncode, 0)

    def test_experiments_belong_to_one_dataset(self):
        self.assertEqual(common.dataset_of('KDG18'), 'weld')
        self.assertEqual(common.dataset_of('LW-KDG18'), 'lohi_weld')
        self.assertEqual(common.dataset_of('NEU-A6'), 'neu_det')
        with self.assertRaises(SystemExit):
            common.experiment('LW-A6')  # this process runs on the weld data
        out = probe('lohi_weld', "e = common.experiment('LW-KDG18')\nprint(json.dumps(e['distill']['teacher']))")
        self.assertEqual((out.returncode, out.stdout.strip()), (0, '"LW-A6"'), out.stderr)
        out = probe('lohi_weld', "common.experiment('KDG18')")
        self.assertNotEqual(out.returncode, 0)


class EntryTests(unittest.TestCase):
    """The public entries are the A6 / R18A / KDG18 recipes with only the data, the 640 input and early stopping changed."""

    @classmethod
    def setUpClass(cls):
        cls.mx = common.matrix()
        cls.public = cls.mx['public']
        cls.weld = {**cls.mx['experiments'], **cls.mx['improvements']}

    def test_entries(self):
        self.assertEqual(set(self.public), {f'{d}-{m}' for d in ('LW', 'NEU') for m in ('A6', 'R18A', 'KDG18', 'A3', 'A4')})
        for prefix, dataset in (('LW', 'lohi_weld'), ('NEU', 'neu_det')):
            for model in ('A3', 'A4'):
                with self.subTest(prefix=prefix, model=model):
                    entry, ref = self.public[f'{prefix}-{model}'], self.weld[model]
                    self.assertEqual(entry['dataset'], dataset)
                    self.assertEqual(entry['train_config'], 'rtdetr_vs_yolo26/configs/public/yolo26_heavy_640.yaml')
                    self.assertEqual(entry['epochs'], 300)  # the formal YOLO configuration (#13), not the matrix 200
                    fixed = {'dataset', 'train_config', 'epochs'} | DESCRIPTIVE
                    self.assertEqual({k: v for k, v in entry.items() if k not in fixed},
                                     {k: v for k, v in ref.items() if k not in fixed})
            for model, base in (('A6', 'A6'), ('R18A', 'R18A'), ('KDG18', 'KDG18')):
                with self.subTest(prefix=prefix, model=model):
                    entry, ref = self.public[f'{prefix}-{model}'], self.weld[base]
                    self.assertEqual(entry['dataset'], dataset)
                    self.assertEqual(entry['early_stop_patience'], 20)
                    fixed = {'dataset', 'train_config', 'native_config', 'distill', 'early_stop_patience'} | DESCRIPTIVE
                    self.assertEqual({k: v for k, v in entry.items() if k not in fixed},
                                     {k: v for k, v in ref.items() if k not in fixed})
                    self.assertEqual(entry['train_config'],
                                     f"rtdetr_vs_yolo26/configs/public/rtdetr_{entry['scale']}_640.json")
                    self.assertEqual(entry['native_config'], f"rtdetr_vs_yolo26/configs/public/"
                                                             f"rtdetr_{entry['scale']}_native_{dataset}.yml")

    def test_distillation_is_kdg18_with_the_dataset_teacher(self):
        kdg18 = self.weld['KDG18']['distill']
        for prefix, dataset in (('LW', 'lohi_weld'), ('NEU', 'neu_det')):
            with self.subTest(prefix):
                spec = self.public[f'{prefix}-KDG18']['distill']
                teacher = {'teacher': f'{prefix}-A6', 'teacher_weights': f'outputs/rtdetr_vs_yolo26/{prefix}-A6_s42/best.pth',
                           'teacher_native_config': self.public[f'{prefix}-A6']['native_config'],
                           'teacher_weights_sha256': spec['teacher_weights_sha256']}
                self.assertEqual(spec, {**kdg18, **teacher})
                sha = spec['teacher_weights_sha256']
                self.assertTrue(sha is None or (len(sha) == 64 and set(sha) <= set('0123456789abcdef')))
                self.assertNotIn('distill', self.public[f'{prefix}-R18A'])

    def test_yolo_recipe(self):
        ref = yaml.safe_load((HERE / 'configs/yolo26_heavy.yaml').read_text())['train']
        pub = yaml.safe_load((HERE / 'configs/public/yolo26_heavy_640.yaml').read_text())['train']
        self.assertEqual(pub['imgsz'], 640)
        self.assertNotIn('data', pub)  # train_yolo.py sets the active dataset's data.yaml
        self.assertEqual({k: v for k, v in pub.items() if k != 'imgsz'},
                         {k: v for k, v in ref.items() if k not in ('imgsz', 'data')})

    def test_yolo_class_count(self):
        import yolo_training_adapter

        class Shared:
            @staticmethod
            def DetectionModel(cfg=None, nc=None, ch=3, verbose=True):
                return nc
        yolo_training_adapter.install_classes(Shared, 4)
        self.assertEqual(Shared.DetectionModel(cfg={}, nc=6, ch=3, verbose=False), 4)

    def test_configs(self):
        for scale in ('r50', 'r18'):
            ref = json.loads((HERE / f'configs/rtdetr_{scale}.json').read_text())
            cfg = json.loads((HERE / f'configs/public/rtdetr_{scale}_640.json').read_text())
            self.assertEqual(cfg['size'], 640)
            dropped = {'classes', 'num_classes', 'dataset_root', 'native_config'}
            self.assertEqual({k: v for k, v in cfg.items() if k not in {'size', 'reference_config'}},
                             {k: v for k, v in ref.items() if k not in dropped | {'size', 'reference_config'}})
            source = {'r50': common.REPO / 'benchmarks/weld_only/configs/rtdetr_native.yml',
                      'r18': HERE / 'configs/rtdetr_r18_native.yml'}[scale]
            base = yaml.safe_load(source.read_text())
            entries = common.entries()
            datasets = sorted({e['dataset'] for e in entries.values()
                               if e.get('dataset', 'weld') != 'weld' and e.get('family') == 'rtdetr'
                               and e.get('scale') == scale})
            self.assertTrue(datasets)
            for dataset in datasets:  # only the datasets that have an entry of this scale (#188: r18 only)
                spec = common.DATASETS[dataset]
                with self.subTest(scale=scale, dataset=dataset):
                    native = yaml.safe_load((HERE / f'configs/public/rtdetr_{scale}_native_{dataset}.yml').read_text())
                    self.assertEqual(native['num_classes'], len(spec['classes']))
                    for block in ('HybridEncoder', 'RTDETRTransformer'):
                        self.assertEqual(native[block]['eval_spatial_size'], [640, 640])
                    same = lambda d: {k: v for k, v in d.items()  # noqa: E731
                                      if k not in {'num_classes', 'train_dataloader', 'val_dataloader', 'output_dir',
                                                   'HybridEncoder', 'RTDETRTransformer'}}
                    self.assertEqual(same(native), same(base))
                    for block in ('HybridEncoder', 'RTDETRTransformer'):
                        self.assertEqual({k: v for k, v in native[block].items() if k != 'eval_spatial_size'},
                                         {k: v for k, v in base[block].items() if k != 'eval_spatial_size'})


def jpeg(path, size, seed):
    path.parent.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    Image.new('RGB', size, tuple(rng.randrange(256) for _ in range(3))).save(path, quality=90)


class LohiWeldTests(unittest.TestCase):
    def make(self, root):
        source, lists = root / 'archive', root / 'repo'
        plan = {'low': {'train': 4, 'val': 2, 'test': 2}, 'high': {'train': 3, 'val': 1, 'test': 1}}
        files = {'train': 'fold0/train.txt', 'val': 'fold0/val.txt', 'test': 'test.txt'}
        labels = {}
        n = 0
        for tier, counts in plan.items():
            size = (201, 88) if tier == 'low' else (391, 194)
            for split, count in counts.items():
                stems = [f'{tier[0]}{n + i:03d}' for i in range(count)]
                n += count
                lst = lists / f'kfold_{tier}' / files[split]
                lst.parent.mkdir(parents=True, exist_ok=True)
                lst.write_text(''.join(f'weld-dataset/kfold_{tier}/{split}/images/{s}.jpg\n' for s in stems))
                for i, stem in enumerate(stems):
                    jpeg(source / f'{tier}_resolution_welds' / f'{stem}.jpg', size, hash(stem) % 1000)
                    text = '' if i == 0 and tier == 'low' else f'{i % 4} 0.5 0.5 0.2 0.25\n3 0.98 0.1 0.06 0.3\n'
                    label = lists / f'{tier}_resolution_welds' / f'{stem}.yolo'
                    label.parent.mkdir(parents=True, exist_ok=True)
                    label.write_text(text)
                    labels[(tier, split, stem)] = text
        return source, lists, plan, labels

    def test_conversion(self):
        import freeze_split
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source, lists, plan, labels = self.make(root)
            # an extra copy of one image elsewhere in the archive (identical bytes) is allowed
            first = next(iter(sorted((source / 'low_resolution_welds').glob('*.jpg'))))
            copy = source / 'kfold_low/test/images' / first.name
            copy.parent.mkdir(parents=True)
            copy.write_bytes(first.read_bytes())
            splits, report = public_data.lohi_weld_items(source, lists, pinned=None, counts=plan)
            classes = ['pore', 'deposit', 'discontinuity', 'stain']
            out = public_data.write_dataset(root / 'out', classes, splits, report)
            for split in public_data.SPLITS:
                expected = plan['low'][split] + plan['high'][split]
                self.assertEqual(out['splits'][split]['images'], expected)
                coco = json.loads((root / f'out/annotations/instances_{split}.json').read_text())
                self.assertEqual([c['name'] for c in coco['categories']], classes)
                for im in coco['images']:
                    tier = 'low' if im['file_name'].startswith('low_') else 'high'
                    stem = im['file_name'][len(tier) + 1:-4]
                    self.assertEqual((im['width'], im['height']), (201, 88) if tier == 'low' else (391, 194))
                    boxes = [(a['category_id'], (a['bbox'][0] + a['bbox'][2] / 2) / im['width'],
                              (a['bbox'][1] + a['bbox'][3] / 2) / im['height'], a['bbox'][2] / im['width'],
                              a['bbox'][3] / im['height']) for a in coco['annotations'] if a['image_id'] == im['id']]
                    rows = public_data.yolo_rows((root / f'out/labels/{split}/{Path(im["file_name"]).stem}.txt').read_text())
                    self.assertIsNone(freeze_split.compare_labels(boxes, rows))
                    # the box at the right edge is clipped to the image: x1 = 1.0
                    self.assertEqual(len(boxes), len(public_data.yolo_rows(labels[(tier, split, stem)])))
                    for b in boxes:
                        self.assertLessEqual(b[1] + b[3] / 2, 1 + 1e-9)
                    self.assertEqual((root / f'out/images/{split}' / im['file_name']).read_bytes(),
                                     (source / f'{tier}_resolution_welds' / f'{stem}.jpg').read_bytes())
            self.assertEqual(out['splits']['train']['images_without_boxes'], 1)
            data = yaml.safe_load((root / 'out/data.yaml').read_text())
            self.assertEqual((data['test'], data['names']), ('images/test', dict(enumerate(classes))))
            with self.assertRaises(SystemExit):  # the output must be a new data root
                public_data.write_dataset(root / 'out', classes, splits, report)

    def test_guards(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source, lists, plan, _ = self.make(root)
            with self.assertRaises(SystemExit):  # the pinned list hashes of the authors' commit
                public_data.lohi_weld_items(source, lists)
            with self.assertRaises(SystemExit):  # list lengths
                public_data.lohi_weld_items(source, lists, pinned=None, counts={**plan, 'low': {**plan['low'], 'val': 3}})
            image = next(iter(sorted((source / 'high_resolution_welds').glob('*.jpg'))))
            image.with_suffix('.yolo').write_text('0 0.5 0.5 0.1 0.1\n')  # archive label differs from the repository
            with self.assertRaises(SystemExit):
                public_data.lohi_weld_items(source, lists, pinned=None, counts=plan)
            image.with_suffix('.yolo').unlink()
            image.unlink()
            with self.assertRaises(SystemExit):  # listed image missing
                public_data.lohi_weld_items(source, lists, pinned=None, counts=plan)

    def test_pinned_lists(self):
        self.assertEqual(len(public_data.LOHI_LIST_SHA256), 6)
        totals = {t: sum(c.values()) for t, c in public_data.LOHI_COUNTS.items()}
        self.assertEqual(totals, {'low': 2000, 'high': 1022})


class NeuDetTests(unittest.TestCase):
    CLASSES = ['crazing', 'inclusion', 'patches', 'pitted_surface', 'rolled-in_scale', 'scratches']

    def make(self, root, per_class=10):
        (root / 'IMAGES').mkdir(parents=True, exist_ok=True)
        (root / 'ANNOTATIONS').mkdir(exist_ok=True)
        for cls in self.CLASSES:
            for i in range(1, per_class + 1):
                stem = f'{cls}_{i}'
                Image.new('L', (200, 200), i).save(root / 'IMAGES' / f'{stem}.jpg')
                (root / 'ANNOTATIONS' / f'{stem}.xml').write_text(
                    f'<annotation><filename>{stem}.jpg</filename><size><width>200</width><height>200</height>'
                    f'<depth>1</depth></size><object><name>{cls}</name><bndbox><xmin>1</xmin><ymin>11</ymin>'
                    f'<xmax>200</xmax><ymax>60</ymax></bndbox></object></annotation>')

    def test_conversion(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.make(root / 'src')
            splits, report = public_data.neu_det_items(root / 'src', self.CLASSES, expected=60)
            again, _ = public_data.neu_det_items(root / 'src', self.CLASSES, expected=60)
            self.assertEqual({s: [i['name'] for i in v] for s, v in splits.items()},
                             {s: [i['name'] for i in v] for s, v in again.items()})
            for split, n in (('train', 7), ('val', 1), ('test', 2)):
                per = {c: sum(1 for it in splits[split] if it['group'] == c) for c in self.CLASSES}
                self.assertEqual(per, dict.fromkeys(self.CLASSES, n))
            out = public_data.write_dataset(root / 'out', self.CLASSES, splits, report)
            coco = json.loads((root / 'out/annotations/instances_train.json').read_text())
            self.assertEqual(coco['annotations'][0]['bbox'], [0.0, 10.0, 200.0, 50.0])  # VOC 1-based inclusive
            self.assertEqual(out['splits']['test']['boxes'], 12)
            with self.assertRaises(SystemExit):
                public_data.neu_det_items(root / 'src', self.CLASSES)  # 1,800 images expected by default

    def test_guards(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.make(root, per_class=2)
            xml = root / 'ANNOTATIONS/crazing_1.xml'
            xml.write_text(xml.read_text().replace('<name>crazing</name>', '<name>rust</name>'))
            with self.assertRaises(SystemExit):
                public_data.neu_det_items(root, self.CLASSES, expected=12)
            xml.write_text(xml.read_text().replace('<name>rust</name>', '<name>crazing</name>'))
            (root / 'copy').mkdir()
            (root / 'copy/crazing_1.xml').write_text(xml.read_text().replace('<xmin>1</xmin>', '<xmin>2</xmin>'))
            with self.assertRaises(SystemExit):  # two different annotation files for one image
                public_data.neu_det_items(root, self.CLASSES, expected=12)


if __name__ == '__main__':
    unittest.main()


class ContrastVariantTests(unittest.TestCase):
    """#188: contrast-controlled copies and their R18A entries."""

    def test_contrast_image(self):
        import numpy as np
        import public_data
        img = np.array([[0, 100], [200, 100]], dtype=np.uint8)
        half = public_data.contrast_image(img, 'scale', 0.5)
        self.assertEqual(half.tolist(), [[50, 100], [150, 100]])
        flat = np.full((4, 4), 7, dtype=np.uint8)
        self.assertEqual(public_data.contrast_image(flat, 'stretch', 1.0).tolist(), flat.tolist())
        grad = np.arange(256, dtype=np.uint8).reshape(16, 16)[:, :] // 2 + 60
        out = public_data.contrast_image(grad, 'stretch', 1.0)
        self.assertLessEqual(int(out.min()), 3)
        self.assertGreaterEqual(int(out.max()), 252)

    def test_contrast_family(self):
        self.assertEqual({n: v[0] for n, v in public_data.CONTRAST_VARIANTS.items()}, common.CONTRAST_SOURCE)
        self.assertEqual(common.contrast_family('neu_det_c050'), 'neu_det')
        self.assertEqual(common.contrast_family('neu_det'), 'neu_det')
        with self.assertRaises(SystemExit):  # the test process runs on the weld data: no contrast sibling
            common.sibling_root('neu_det_c050', 'test')

    def test_entries_and_registry(self):
        mx = common.matrix()
        contrast = mx['contrast']
        plan = {  # entry: (reference public entry, dataset, source dataset)
            'LWC-R18A': ('LW-R18A', 'lohi_weld_c050', 'lohi_weld'),
            'LWC075-R18A': ('LW-R18A', 'lohi_weld_c075', 'lohi_weld'),
            'LWC030-R18A': ('LW-R18A', 'lohi_weld_c030', 'lohi_weld'),
            'NEUS-R18A': ('NEU-R18A', 'neu_det_stretch', 'neu_det'),
            'NEUC050-R18A': ('NEU-R18A', 'neu_det_c050', 'neu_det'),
            'NEUC075-R18A': ('NEU-R18A', 'neu_det_c075', 'neu_det'),
            'NEUC150-R18A': ('NEU-R18A', 'neu_det_c150', 'neu_det'),
            'NEUS-A6': ('NEU-A6', 'neu_det_stretch', 'neu_det'),
            'NEUS-KDG18': ('NEU-KDG18', 'neu_det_stretch', 'neu_det'),
        }
        self.assertEqual(set(contrast), set(plan))
        for exp, (ref, dataset, source) in plan.items():
            with self.subTest(exp):
                entry, base = contrast[exp], mx['public'][ref]
                self.assertEqual(entry['dataset'], dataset)
                self.assertEqual(common.dataset_of(exp), dataset)
                self.assertIn(dataset, public_data.CONTRAST_VARIANTS)
                self.assertEqual(public_data.CONTRAST_VARIANTS[dataset][0], source)
                fixed = {'dataset', 'native_config', 'distill'} | DESCRIPTIVE
                self.assertEqual({k: v for k, v in entry.items() if k not in fixed},
                                 {k: v for k, v in base.items() if k not in fixed})
                d, s = common.DATASETS[dataset], common.DATASETS[source]
                self.assertEqual((d['classes'], d['input_size'], d['splits']),
                                 (s['classes'], s['input_size'], s['splits']))
                self.assertEqual(d['root'], f'data/public/{dataset}')
                native = (HERE / '..' / entry['native_config']).resolve().read_text()
                self.assertIn(f"data/public/{dataset}/", native)
                self.assertNotIn(f"data/public/{source}/", native)
        student, ref = contrast['NEUS-KDG18']['distill'], mx['public']['NEU-KDG18']['distill']
        self.assertEqual(student['teacher'], 'NEUS-A6')
        self.assertEqual(student['teacher_weights'], 'outputs/rtdetr_vs_yolo26/NEUS-A6_s42/best.pth')
        self.assertTrue(student['teacher_native_config'].endswith('rtdetr_r50_native_neu_det_stretch.yml'))
        moved = {'teacher', 'teacher_native_config', 'teacher_weights', 'teacher_weights_sha256'}
        self.assertEqual({k: v for k, v in student.items() if k not in moved},
                         {k: v for k, v in ref.items() if k not in moved})

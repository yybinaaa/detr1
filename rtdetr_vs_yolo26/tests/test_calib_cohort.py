"""CPU-only checks of the C0/C1 cohort contract."""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from quant import calib_cohort as cohort


class CalibrationCohortTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.coco = self.root / 'instances_train.json'
        self.split = self.root / 'split.json'
        self.original = self.root / 'original_list.txt'
        self.build = self.root / 'baseline_build.json'
        images = [dict(id=i, file_name=f'im{i:02}.jpg', width=640, height=320) for i in range(64)]
        # 30 baseline welds, 10 true backgrounds, small porosity+slag images,
        # boundary-size spatter boxes, and one ignore-only image.
        annotations = []
        for i in range(30):
            annotations.append(dict(image_id=i, category_id=5, bbox=[0, 0, 32, 32]))
        for i in range(40, 55):
            for cat in (1, 2):
                annotations.append(dict(image_id=i, category_id=cat, bbox=[0, 0, 4, 5]))
        for i in range(55, 63):
            annotations.append(dict(image_id=i, category_id=3, bbox=[0, 0, 16, 16], area=1))
        annotations.append(dict(image_id=63, category_id=1, bbox=[0, 0, 4, 4], iscrowd=1))
        classes = [dict(id=i, name=c) for i, c in enumerate(cohort.common.CLASSES)]
        self.coco.write_text(json.dumps(dict(images=images, annotations=annotations, categories=classes)))
        train_sha = cohort.digest(self.coco.read_bytes())
        records = [dict(row, sha256=cohort.digest(row['file_name'].encode())) for row in images]
        # COCO numeric IDs need not be globally disjoint between splits.
        val = [dict(id=0, file_name='held_out.jpg', sha256=cohort.digest(b'validation'))]
        self.manifest = dict(problem_counts={}, fingerprint={'instances_train.json': train_sha},
                             splits={'train': dict(images=records, annotation_sha256=train_sha),
                                     'val': dict(images=val)})
        self.split.write_text(json.dumps(self.manifest))
        self.set_original([im['file_name'] for im in images[:20]])

    def set_original(self, names):
        self.original.write_bytes(('# original receipt\r\n' + '\r\n'.join(names) + '\r\n').encode())
        self.build.write_text(json.dumps(dict(precision='int8', calibration_images=len(names),
                                              calibration_list_sha256=cohort.digest(self.original.read_bytes()))))

    def run_cohort(self, folder='new', **kwargs):
        return cohort.generate(self.coco, self.split, self.original, self.build, self.root / folder,
                               seed=0, focus=['porosity', 'slag', 'spatter'], **kwargs)

    def test_byte_faithful_control_replay_and_multilabel_size_coverage(self):
        report = self.run_cohort()
        self.assertEqual((self.root / 'new/original.txt').read_bytes(), self.original.read_bytes())
        treatment = (self.root / 'new/stratified.txt').read_bytes()
        names = cohort.list_lines(treatment)
        self.assertEqual(len(names), 20)
        self.assertEqual(len(set(names)), 20)
        self.assertEqual(report['sha256']['stratified.txt'], cohort.digest(treatment))
        self.assertEqual(self.run_cohort('replay'), report)
        self.assertEqual((self.root / 'replay/stratified.txt').read_bytes(), treatment)
        coverage = report['coverage_images']
        self.assertEqual(coverage['train']['empty_background'], 10)
        self.assertEqual(report['unique_image_sha256_counts'], {'train': 64, 'original': 20, 'stratified': 20})
        self.assertEqual(coverage['train']['small:spatter'], 0)  # 16 px at 640 -> 32 at 1280
        self.assertEqual(report['scarce_small_strata'], {'small:spatter': 0})
        self.assertGreaterEqual(coverage['stratified']['spatter'], report['priority_target_images_per_stratum'])
        self.assertEqual(coverage['original']['small:porosity'], 0)
        for group in ('small:porosity', 'small:slag', 'empty_background', 'weld_only'):
            self.assertGreaterEqual(coverage['stratified'][group], 2)
        self.assertLess(report['overlap_images'], 20)
        with self.assertRaises(FileExistsError):
            self.run_cohort()
        self.assertEqual((self.root / 'new/stratified.txt').read_bytes(), treatment)

    def test_changed_baseline_or_out_of_pool_or_duplicate(self):
        self.original.write_bytes(self.original.read_bytes() + b'# changed\n')
        with self.assertRaisesRegex(ValueError, 'baseline INT8 build'):
            self.run_cohort()
        for bad in (['im00.jpg', 'held_out.jpg'], ['im01.jpg', 'im01.jpg']):
            self.set_original(bad)
            with self.assertRaisesRegex(ValueError, 'distinct filenames'):
                self.run_cohort()
        self.assertFalse((self.root / 'new').exists())

    def test_held_out_pixels_under_different_name_and_external_test_without_labels(self):
        sha = self.manifest['splits']['train']['images'][0]['sha256']
        heldout = self.root / 'test-digests.txt'
        heldout.write_text(sha + '\n')
        with self.assertRaisesRegex(ValueError, 'overlaps'):
            self.run_cohort(holdout_sha256=heldout)
        self.manifest['splits']['val']['images'][0]['sha256'] = sha
        self.split.write_text(json.dumps(self.manifest))
        with self.assertRaisesRegex(ValueError, 'overlaps'):
            self.run_cohort()

    def test_cli_pins_historical_control_and_split(self):
        args = ['calib_cohort', '--train-annotations', str(self.coco), '--split-manifest', str(self.split),
                '--baseline-build', str(self.build), '--baseline-list', str(self.original),
                '--output', str(self.root / 'new')]
        with patch.object(sys, 'argv', args):
            with self.assertRaisesRegex(ValueError, 'pinned #151 control'):
                cohort.main()
            with patch.object(cohort, 'ISSUE151_LIST_SHA256', cohort.digest(self.original.read_bytes())):
                with self.assertRaisesRegex(ValueError, 'split fingerprint'):
                    cohort.main()
        self.assertFalse((self.root / 'new').exists())

    def test_manifest_without_per_image_hash_is_rejected(self):
        del self.manifest['splits']['train']['images'][0]['sha256']
        self.split.write_text(json.dumps(self.manifest))
        with self.assertRaisesRegex(ValueError, 'per-image hashes'):
            self.run_cohort()

    def test_split_hash_and_untrusted_train_paths(self):
        self.coco.write_bytes(self.coco.read_bytes() + b'\n')
        with self.assertRaisesRegex(ValueError, 'frozen split'):
            self.run_cohort()
        self.coco.write_bytes(self.coco.read_bytes()[:-1])
        self.manifest['splits']['train']['images'][0]['file_name'] = '../val/image.jpg'
        self.split.write_text(json.dumps(self.manifest))
        with self.assertRaisesRegex(ValueError, 'Invalid relative train filename'):
            self.run_cohort()


if __name__ == '__main__':
    unittest.main()

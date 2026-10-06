"""Verify warmup cannot silently change the planned comparison batch policy."""
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from yolo_training_adapter import install


class FakeTrainer:
    def preprocess_batch(self, batch):
        return batch


class BatchPolicyTests(unittest.TestCase):
    def test_warmup_accumulation_is_restored_before_forward(self):
        shared = SimpleNamespace(RecordedDetectionTrainer=FakeTrainer)
        trainer = install(shared, 3)()
        trainer.batch_size, trainer.accumulate, trainer._oom_retries = 3, 1, 0
        trainer.report = {}
        self.assertEqual(trainer.preprocess_batch({'img': 'unchanged'}), {'img': 'unchanged'})
        self.assertEqual(trainer.accumulate, 2)
        self.assertEqual(trainer._oom_retries, 3)
        self.assertEqual(trainer.report['effective_batch_size'], 6)
        self.assertEqual(trainer.report['gradient_accumulation'], 2)

    def test_automatic_batch_reduction_is_rejected(self):
        shared = SimpleNamespace(RecordedDetectionTrainer=FakeTrainer)
        trainer = install(shared, 6)()
        trainer.batch_size, trainer.report = 3, {}
        with self.assertRaisesRegex(RuntimeError, 'physical batch changed'):
            trainer.preprocess_batch({})

    def test_batch_six_keeps_one_update_per_batch(self):
        shared = SimpleNamespace(RecordedDetectionTrainer=FakeTrainer)
        trainer = install(shared, 6)()
        trainer.batch_size, trainer.accumulate, trainer.report = 6, 3, {}
        trainer.preprocess_batch({})
        self.assertEqual(trainer.accumulate, 1)


if __name__ == '__main__':
    unittest.main()

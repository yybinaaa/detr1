"""Improvements added from 2026-10-28 on stop after 20 epochs without a new validation best; the earlier
entries keep the full 120-epoch schedule, and an early-stopped run's last checkpoint can be evaluated."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
import common  # noqa: E402

# Improvements that trained the full schedule before early stopping became the default.
FULL_SCHEDULE = {'C1', 'H1', 'N1', 'N2', 'F4', 'NF4'}
# These arms end at a fixed number of successful optimizer updates: the three #161 decode arms and the three
# INT8 quantization-aware fine-tuning entries (qat.updates, fixed endpoint step_<updates>.pth).
FIXED_UPDATE_SCHEDULE = {'KDG161-J0', 'KDG161-J25', 'KDG161-J50', 'QAT18-K', 'QAT18-KS', 'QAT18-RT'}


def rtdetr_lib():
    try:
        import rtdetr_lib as lib
    except Exception:  # needs the server's torch / torchvision 0.15 environment
        return None
    return lib


class PatienceTests(unittest.TestCase):
    def test_new_improvements_use_patience_20(self):
        improvements = common.matrix()['improvements']
        without_patience = FULL_SCHEDULE | FIXED_UPDATE_SCHEDULE
        self.assertTrue(without_patience <= set(improvements))
        for exp_id, entry in improvements.items():
            with self.subTest(exp_id):
                self.assertEqual(entry.get('early_stop_patience', 0), 0 if exp_id in without_patience else 20)

    def test_selection_matrix_keeps_full_schedule(self):
        for exp_id, entry in common.matrix()['experiments'].items():
            self.assertNotIn('early_stop_patience', entry, exp_id)

    def test_trainer_gets_the_entry_patience(self):
        import train_rtdetr
        argv = train_rtdetr.trainer_argv({'early_stop_patience': 20}, Path('/out'), Path('/out/checkpoint.pth'))
        self.assertEqual(argv[argv.index('--early-stop-patience') + 1], '20')
        self.assertEqual(Path(argv[argv.index('--resume') + 1]), Path('/out/checkpoint.pth'))
        argv = train_rtdetr.trainer_argv({'early_stop_patience': 0}, Path('/out'))
        self.assertEqual(argv[argv.index('--early-stop-patience') + 1], '0')
        self.assertNotIn('--resume', argv)

    @unittest.skipUnless(rtdetr_lib(), 'needs the server rtdetr_pytorch environment')
    def test_make_config_reads_patience(self):
        lib = rtdetr_lib()
        for exp_id in ('A6', 'N1', 'F4'):
            self.assertEqual(lib.make_config(common.experiment(exp_id), 42)['early_stop_patience'], 0)
        cfg = lib.make_config({**common.experiment('A6'), 'id': 'X1', 'early_stop_patience': 20}, 42)
        self.assertEqual(cfg['early_stop_patience'], 20)
        self.assertIn('best-validation EMA', cfg['comparison']['weights_rule'])


class StoppedEarlyTests(unittest.TestCase):
    def report(self, **fields):
        run = Path(tempfile.mkdtemp())
        (run / 'run_report.json').write_text(json.dumps(fields))
        return run

    def test_last_checkpoint_of_an_early_stopped_run(self):
        run = self.report(status='success', early_stopped=True, last_epoch=87)
        self.assertTrue(common.stopped_early_at(run, 87))
        self.assertFalse(common.stopped_early_at(run, 86))

    def test_unfinished_or_full_runs_are_not_early_stopped(self):
        self.assertFalse(common.stopped_early_at(self.report(status='failed', early_stopped=True, last_epoch=87), 87))
        self.assertFalse(common.stopped_early_at(self.report(status='success', early_stopped=False, last_epoch=120), 120))
        self.assertFalse(common.stopped_early_at(Path(tempfile.mkdtemp()), 87))


if __name__ == '__main__':
    unittest.main()

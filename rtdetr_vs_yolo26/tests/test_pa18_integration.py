"""Contracts shared by the twelve training arms, the deployment model and paired timing."""
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import common


class RegistryTests(unittest.TestCase):
    def test_twelve_arms_share_the_pinned_student_and_teacher(self):
        entries = common.matrix()['improvements']
        self.assertEqual({k[5:] for k in entries if k.startswith('PA18-') and 'pa18_lr_scale' not in entries[k]},
                         set('B0 M1 M2 M3 G2 G3 H1 H2 H3 C1 C2 C3'.split()))
        for key, exp in entries.items():
            if key.startswith('PA18-'):
                with self.subTest(key=key):
                    self.assertEqual(exp['distill'], entries['KDG18']['distill'])
                    self.assertEqual(exp['weights_sha256'], '4e0328ccf5e5f21bf935ebbcdf6de50de39046ea5d23c02a7b8e551ac3af80b1')
                    self.assertEqual((exp['epochs'], exp['lr_drop'], exp['early_stop_patience']), (120, 100, 20))

    def test_cross_model_timing_uses_b0_int8_as_denominator(self):
        from quant.paired_timing import summarize
        samples = {arm: {'execute_ms': [x], 'end_to_end_ms': [x + 1]}
                   for arm, x in [('baseline', 9), ('candidate', 9.5)]}
        timing = summarize([{'samples': samples}], ('baseline', 'candidate'))
        self.assertAlmostEqual(timing['end_to_end_ms']['candidate_delta_percent'], 5.0)


class WarmStartTests(unittest.TestCase):
    def test_strict_flat_ema_and_plain_deployment(self):
        import torch
        import pa18
        student = torch.nn.Linear(3, 2)
        source = {k: torch.full_like(v, 7) for k, v in student.state_dict().items()}
        student.pa18_aux = torch.nn.Linear(2, 2)
        auxiliary = student.pa18_aux.weight.detach().clone()
        with tempfile.TemporaryDirectory() as tmp:
            ck = Path(tmp) / 'student.pth'
            torch.save({'model': {}, 'ema': source, 'epoch': 115}, ck)
            report = pa18.load_student(student, ck, common.sha256(ck))
            self.assertEqual(set(report['matched_keys']), set(source))
            self.assertTrue(torch.equal(student.pa18_aux.weight, auxiliary))
            deployed = torch.nn.Linear(3, 2)
            spec = {'method': 'ms'}
            snapshot = {'ema': student.state_dict(), 'experiment': 'PA18-M2', 'seed': 42, 'pa18': spec}
            common.load_run_ema(deployed, snapshot, {'id': 'PA18-M2', 'pa18': spec})
            with self.assertRaises(ValueError):
                common.load_run_ema(deployed, snapshot, {'id': 'PA18-M1', 'pa18': spec})
            for name, value in deployed.state_dict().items():
                self.assertTrue(torch.equal(value, source[name]))
            with self.assertRaises(ValueError):
                pa18.load_student(student, ck, '0' * 64)
            for invalid in ({'model': source}, {'ema': {'module': source}}, {'ema': {'weight': source['weight']}}):
                torch.save(invalid, ck)
                with self.assertRaises(ValueError):
                    pa18.load_student(student, ck, common.sha256(ck))

    def test_group_average_preserves_dn_and_kd_once(self):
        import torch
        import pa18
        def native_loss(*args):
            return {k: torch.tensor(6.) for k in ('loss_vfl', 'loss_bbox_aux_0', 'loss_vfl_dn_0', 'loss_kd_cls')}
        class Aux:
            def losses(self, criterion, payload, targets):
                return {'loss_extra': torch.tensor(2.)}
        _, compute = pa18.wrap_training({'method': 'group', 'groups': 3}, None, native_loss)
        losses = compute('rtdetr', None, {'pred_logits': torch.zeros(1)}, [], (None, Aux(), {}))
        self.assertEqual({k: v.item() for k, v in losses.items()},
                         {'loss_vfl': 2., 'loss_bbox_aux_0': 2., 'loss_vfl_dn_0': 6.,
                          'loss_kd_cls': 6., 'loss_extra': 2.})


if __name__ == '__main__':
    unittest.main()

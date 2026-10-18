"""CPU check of the optional D-FINE early stopping (early_stop_patience) in repos/d_fine/src/solver/det_solver.py.

    python dfine_weld/test_early_stop.py

Runs DetSolver.fit() with training, evaluation and checkpoint saving replaced by stubs that replay
a fixed validation AP curve, so no data, GPU or weights are needed.
"""
import json
import sys
import tempfile
import types
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'repos' / 'd_fine'))

from src.solver import det_solver  # noqa: E402


def fit(curve, patience, epochs=None, out=None, last_epoch=-1):
    """Run fit() on a replayed AP curve; return (epochs trained, output dir)."""
    epochs = epochs or len(curve)
    out = Path(out or tempfile.mkdtemp(prefix='dfine_es_'))
    trained = []

    def train_one_epoch(*args, **kwargs):
        trained.append(args[5])
        return {'loss': 1.0}

    def evaluate(module, criterion, post, loader, evaluator, device, epoch, *args, **kwargs):
        return {'coco_eval_bbox': [curve[epoch]] + [0.0] * 11}, None

    det_solver.train_one_epoch = train_one_epoch
    det_solver.evaluate = evaluate
    det_solver.stats = lambda cfg: (0, '')
    det_solver.dist_utils.save_on_master = lambda *args, **kwargs: None

    s = det_solver.DetSolver.__new__(det_solver.DetSolver)
    s.train = lambda: None
    s.state_dict = lambda: {}
    s.cfg = types.SimpleNamespace(
        yaml_cfg={'early_stop_patience': patience}, epochs=epochs,
        clip_max_norm=0.1, print_freq=100, checkpoint_freq=1000)
    s.use_wandb, s.writer, s.ema, s.model = False, None, None, None
    s.criterion = s.postprocessor = s.val_dataloader = s.evaluator = s.device = s.optimizer = s.scaler = None
    s.train_dataloader = types.SimpleNamespace(
        set_epoch=lambda e: None, collate_fn=types.SimpleNamespace(stop_epoch=10 ** 8))
    s.lr_warmup_scheduler = None
    s.lr_scheduler = types.SimpleNamespace(step=lambda: None)
    s.output_dir, s.last_epoch = out, last_epoch
    s.fit()
    return trained, out


def main():
    checks = []

    def check(name, ok):
        assert ok, name
        checks.append(name)

    # D1's archived validation curve: best at one-based epoch 32, so patience 20 stops after epoch 52
    d1 = [json.loads(l)['test_coco_eval_bbox'][0]
          for l in (HERE.parent / 'results/runs/dfine_weld/D1_s42/log.txt').read_text().splitlines() if l.strip()]
    trained, out = fit(d1, 20)
    stop = json.loads((out / 'early_stop.json').read_text())
    check('D1 curve stops after epoch 52', len(trained) == 52 and stop['stopped_epoch'] == 52)
    check('D1 best epoch 32 kept', stop['best_epoch'] == 32 and stop['best_ap'] == max(d1))
    check('log has one line per trained epoch', len((out / 'log.txt').read_text().splitlines()) == 52)

    trained, out = fit(d1, 0)
    check('disabled keeps all 120 epochs', len(trained) == 120 and not (out / 'early_stop.json').exists())

    flat = [0.5] * 30
    check('ties do not reset: 20 stalls after epoch 1 stop at 21', len(fit(flat, 20)[0]) == 21)
    check('19 stalls continue', len(fit([0.5] * 20, 20)[0]) == 20)
    improved = [0.5] * 20 + [0.6] + [0.6] * 25
    check('improvement resets the counter', len(fit(improved, 20)[0]) == 41)

    # resume: epochs 0-14 already logged, checkpoint at epoch 14; best (0.6) at epoch 5
    curve = [0.5] * 5 + [0.6] + [0.5] * 40
    out = Path(tempfile.mkdtemp(prefix='dfine_es_resume_'))
    (out / 'log.txt').write_text(''.join(
        json.dumps({'epoch': e, 'test_coco_eval_bbox': [curve[e]]}) + '\n' for e in range(15)))
    trained, _ = fit(curve, 20, out=out, last_epoch=14)
    check('resume counts epochs logged before the interruption', trained == list(range(15, 26)))

    print('\n'.join('OK ' + c for c in checks))


if __name__ == '__main__':
    main()

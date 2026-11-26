"""Read-only validation before a comparison training entry point writes run files."""
import copy
import hashlib
import json
import os
from contextlib import contextmanager
from pathlib import Path


IDENTITY_KEYS = ('id', 'family', 'scale', 'model', 'train_config', 'native_config',
                 'weights', 'weights_sha256', 'resize', 'augment')
# Anything here means training produced state worth keeping: such an output is only
# continued with --resume. RT-DETR: train.py; YOLO: Ultralytics; both: later evaluation.
TRAINING_STATE = ('metrics.jsonl', 'checkpoint.pth', 'training_pending.pth', 'best.pth', 'step_006000.pth',
                  'results.csv', 'weights', 'eval', 'quant')
ABORTED_PREFIX = '.aborted_'


def _leftovers(out):
    return sorted(p for p in out.iterdir() if not p.name.startswith(ABORTED_PREFIX))


def _check_unstarted_attempt(out, experiment, seed, smoke):
    """Accept an output left by this launcher for the same run that died before saving state."""
    names = [p.name for p in _leftovers(out)]
    state = [n for n in names if n in TRAINING_STATE or (n.startswith(('checkpoint_', 'step_')) and n.endswith('.pth'))]
    if state:
        raise ValueError(f'Output already contains training state ({", ".join(state)}); '
                         f'use --resume or a new --output: {out}')
    record_path = out / 'comparison_run.json'
    if not record_path.is_file():
        raise ValueError(f'Output already contains files not written by this launcher; use a new --output: {out}')
    record = _read_json(record_path)
    if record.get('experiment', {}).get('id') != experiment['id'] or record.get('seed') != seed \
            or bool(record.get('smoke')) != bool(smoke):
        raise ValueError(f'Output already contains files of another experiment/seed; use a new --output: {out}')
    return names


def archive_unstarted_attempt(out):
    """Move a validated, never-trained attempt into .aborted_<n>/ instead of deleting it."""
    out = Path(out)
    if not out.is_dir() or not _leftovers(out):
        return None
    index = 1
    while (out / f'{ABORTED_PREFIX}{index}').exists():
        index += 1
    target = out / f'{ABORTED_PREFIX}{index}'
    target.mkdir()
    for path in _leftovers(out):
        if path != target:
            path.rename(target / path.name)
    return target


@contextmanager
def launcher_lock(out, lock_root):
    """Serialize new launchers before they touch metadata, including across YOLO execv.

    Locks live outside output directories so acquiring one does not turn an empty
    fresh output into an existing run. The original trainer keeps its own .run.lock.
    """
    import fcntl
    out = Path(out).resolve()
    lock_root = Path(lock_root)
    lock_root.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256(os.fsencode(str(out))).hexdigest()
    lock_path = lock_root / f'{digest}.lock'
    with lock_path.open('a+b') as lock:
        try:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(f'Another comparison launcher is using {out}') from error
        try:
            # Existing trainers do not know about the launcher lock. Probe their
            # original lock without creating or modifying anything in the output.
            trainer_lock = out / '.run.lock'
            if trainer_lock.exists():
                with trainer_lock.open('rb') as probe:
                    try:
                        fcntl.flock(probe.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                    except BlockingIOError as error:
                        raise RuntimeError(f'An active trainer is using {out}') from error
                    fcntl.flock(probe.fileno(), fcntl.LOCK_UN)
            os.set_inheritable(lock.fileno(), True)
            yield lock
        finally:
            fcntl.flock(lock.fileno(), fcntl.LOCK_UN)


def _read_json(path):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError) as error:
        raise ValueError(f'Missing or invalid recovery metadata: {path}') from error


def _load_checkpoint(path):
    import torch
    return torch.load(path, map_location='cpu', weights_only=False)


def _equal(actual, expected, label):
    if actual != expected:
        raise ValueError(f'Resume {label} mismatch: {actual!r} != {expected!r}')


def _check_record(record, experiment, seed, fingerprint, smoke):
    previous = record.get('experiment', {})
    for key in IDENTITY_KEYS:
        _equal(previous.get(key), experiment.get(key), f'experiment {key}')
    if 'pa18' in previous or 'pa18' in experiment:
        for key in ('pa18', 'distill'):
            _equal(previous.get(key), experiment.get(key), f'PA18 {key} configuration')
    _equal(record.get('seed'), seed, 'seed')
    _equal(bool(record.get('smoke')), bool(smoke), 'smoke/formal run')
    _equal(record.get('split_fingerprint'), fingerprint, 'dataset fingerprint')


def _config_changes(previous, requested, ignored=()):
    ignored = set(ignored)
    changed = [key for key, value in requested.items()
               if key not in ignored and previous.get(key) != value]
    if changed:
        raise ValueError(f'Resume training configuration changed: {", ".join(sorted(changed))}')


def _schedule(previous, requested, completed, explicit_epochs, explicit_lr_drop):
    old_epochs, new_epochs = int(previous['epochs']), int(requested['epochs'])
    old_drop, new_drop = int(previous['lr_drop']), int(requested['lr_drop'])
    if new_epochs != old_epochs:
        if not explicit_epochs or new_epochs < old_epochs:
            raise ValueError('Resume epochs may only increase with an explicit --epochs')
    if new_drop != old_drop:
        if not (explicit_epochs and explicit_lr_drop and new_epochs > old_epochs):
            raise ValueError('Moving the LR drop requires explicit --epochs and --lr-drop extension')
        if completed >= min(old_drop, new_drop):
            raise ValueError('Cannot move an LR drop already reached; use a new output for a full retrain')
    if not 0 < new_drop < new_epochs:
        raise ValueError('lr-drop must be strictly between 0 and epochs')


def preflight(out, experiment, seed, requested_config, fingerprint, *, resume=None,
              smoke=False, explicit_epochs=False, explicit_lr_drop=False,
              checkpoint_loader=None):
    """Reject a wrong checkpoint/output without creating or overwriting any files.

    A comparison checkpoint must retain its comparison_run.json and generated configuration.
    Resume into another empty output is supported for RT-DETR. Changing physical batch is
    allowed only while the effective batch remains unchanged.
    """
    out = Path(out)
    if not 0 <= int(seed) < 2 ** 32:
        raise ValueError('Seed must be in [0, 2**32)')
    if not resume:
        if out.exists() and not out.is_dir():
            raise ValueError(f'Output is not a directory: {out}')
        if out.exists() and _leftovers(out):
            # A crash before the first checkpoint leaves only launcher/trainer metadata;
            # the entry point archives it with archive_unstarted_attempt() and starts over.
            _check_unstarted_attempt(out, experiment, seed, smoke)
        return None
    checkpoint_path = Path(resume)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f'Missing resume checkpoint: {checkpoint_path}')
    family = experiment['family']
    source = checkpoint_path.parent if family == 'rtdetr' else checkpoint_path.parent.parent
    record = _read_json(source / 'comparison_run.json')
    _check_record(record, experiment, seed, fingerprint, smoke)
    if out.resolve() != source.resolve() and out.exists() and any(out.iterdir()):
        raise ValueError(f'Resume destination must be empty when importing another run: {out}')
    if family == 'rtdetr':
        config_path = source / 'experiment_config/configs/rtdetr.json'
        previous = _read_json(config_path)
        physical = requested_config['batch_size']
        if 'pa18' in requested_config:
            _equal(physical, previous.get('batch_size'), 'PA18 locked physical batch')
        if physical <= 0 or requested_config['effective_batch_size'] % physical:
            raise ValueError('Physical batch must divide the unchanged effective batch')
        # native_config is an absolute path into the checkout that launched the run; a resume from
        # another clone keeps the experiment's relative path (checked in _check_record) and must
        # match the copied file byte for byte (checked below).
        _config_changes(previous, requested_config, ignored=('epochs', 'lr_drop', 'batch_size', 'native_config'))
        native_path = source / 'experiment_config/configs/rtdetr_native.yml'
        actual_native = hashlib.sha256(native_path.read_bytes()).hexdigest()
        desired_native = hashlib.sha256(Path(requested_config['native_config']).read_bytes()).hexdigest()
        _equal(actual_native, desired_native, 'native model configuration')
    else:
        import yaml
        config_path = source / 'experiment_config/yolo_config.yaml'
        previous = yaml.safe_load(config_path.read_text())
        _config_changes(previous['experiment'], requested_config['experiment'], ignored=('output',))
        _config_changes(previous['train'], requested_config['train'], ignored=('batch',))
        if requested_config['train']['batch'] <= 0 or 6 % requested_config['train']['batch']:
            raise ValueError('Physical batch must be a positive divisor of the effective batch 6')
        _equal(previous['train']['nbs'], requested_config['train']['nbs'], 'effective batch')
    checkpoint = (checkpoint_loader or _load_checkpoint)(checkpoint_path)
    if not isinstance(checkpoint, dict):
        raise ValueError('Resume checkpoint must contain trainer state')
    if family == 'rtdetr':
        stored = checkpoint.get('config', {})
        if 'pa18' in requested_config:
            _equal(stored.get('batch_size'), physical, 'PA18 checkpoint physical batch')
            required = ('model', 'ema', 'optimizer', 'scheduler', 'scaler', 'updates', 'epoch',
                        'rng_python', 'rng_numpy', 'rng_torch', 'rng_cuda', 'pa18_elapsed_seconds')
            missing = [key for key in required if key not in checkpoint]
            if missing:
                raise ValueError(f'PA18 resume needs a full training checkpoint; missing {missing}')
            # The comparison entry has loaded rtdetr_lib and its weld trainer before preflight.
            # Validate the milestone before writing replacement launch metadata or run reports.
            from training_updates import restore_step
            restore_step(checkpoint, checkpoint_path)
            if 'jpeg_draft_probability' in requested_config:
                from training_updates import restore_jpeg_steps
                restore_jpeg_steps(checkpoint, checkpoint_path)
        _equal(stored.get('model'), 'rtdetr', 'checkpoint model')
        _equal(stored.get('seed'), int(seed), 'checkpoint seed')
        _equal(stored.get('comparison'), previous.get('comparison'), 'checkpoint experiment')
        if stored.get('native_config_sha256') is not None:
            _equal(stored['native_config_sha256'], actual_native, 'checkpoint native model configuration')
        _config_changes(stored, previous, ignored=('batch_size', 'epochs', 'lr_drop', 'experiment'))
        for key in ('epochs', 'lr_drop'):
            _equal(stored.get(key), previous.get(key), f'checkpoint {key}')
        if fingerprint is not None:
            _equal(stored.get('annotations_sha256'),
                   {key: value for key, value in fingerprint.items()
                    if key.startswith('instances_') and key.endswith('.json')},
                   'checkpoint annotations')
        completed = int(checkpoint.get('epoch', -1)) + 1
        _schedule(previous, requested_config, completed, explicit_epochs, explicit_lr_drop)
        if completed > int(requested_config['epochs']):
            raise ValueError('Checkpoint is beyond the requested final epoch')
        if out.resolve() == source.resolve():
            history_path = out / 'metrics.jsonl'
            if history_path.exists():
                rows = [json.loads(line) for line in history_path.read_text().splitlines() if line.strip()]
                if rows and int(rows[-1]['epoch']) > completed:
                    raise ValueError('Resume checkpoint is older than existing validation history')
    else:
        stored = checkpoint.get('train_args', {})
        _equal(stored.get('seed'), int(seed), 'checkpoint seed')
        # Ultralytics keeps its own model/checkpoint path in train_args. The original
        # model and pretraining identity are checked through the saved experiment above.
        keys = ('epochs', 'imgsz', 'nbs', 'optimizer', 'lr0', 'lrf', 'weight_decay',
                'cos_lr', 'mosaic', 'copy_paste', 'mixup', 'degrees', 'flipud',
                'translate', 'scale', 'fliplr', 'hsv_h', 'hsv_s', 'hsv_v')
        for key in keys:
            if key in previous['train']:
                expected = 1 if smoke and key == 'epochs' else previous['train'][key]
                _equal(stored.get(key), expected, f'checkpoint {key}')
        model = checkpoint.get('ema')
        if model is None:
            model = checkpoint.get('model')
        names = getattr(model, 'names', None)
        if isinstance(names, dict):
            names = [names[key] for key in sorted(names)]
        _equal(names, requested_config['experiment']['classes'], 'checkpoint classes')
    return {'path': str(checkpoint_path), 'source': str(source), 'record': record,
            'previous_config': previous}


def extended_scheduler_state(checkpoint, requested_config):
    """Return a copy with an explicitly validated future LR milestone extension applied."""
    previous = checkpoint['config']
    if previous['lr_drop'] == requested_config['lr_drop']:
        return checkpoint
    adjusted = copy.copy(checkpoint)
    adjusted['scheduler'] = copy.deepcopy(checkpoint['scheduler'])
    from collections import Counter
    adjusted['scheduler']['milestones'] = Counter([int(requested_config['lr_drop'])])
    return adjusted

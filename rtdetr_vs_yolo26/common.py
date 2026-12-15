"""Shared paths, experiment matrix and small helpers for the RT-DETR vs YOLO26 comparison."""
import hashlib
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
# The repository is checked out at /home/seu/Desktop/detr on the server; data, weights,
# virtual environments and outputs live under the same root. DETR_ROOT can override that root.
ROOT = Path(os.environ.get('DETR_ROOT', '/home/seu/Desktop/detr'))
# Dataset of this process. The weld data is the default; the public datasets of the reproduction (PUBLIC.md)
# are chosen with DETR_DATASET, which run.sh sets from the experiment's `dataset` entry. Every path, class list,
# input size and split below follows the active dataset, so one process never mixes two datasets.
DATASETS = {
    'weld': {'root': 'data/weld_only', 'classes': ['overlap', 'porosity', 'slag', 'spatter', 'undercut', 'weld'],
             'input_size': 1280, 'splits': ('train', 'val'), 'manifest': 'split/split_manifest.json',
             'calibration_list': None},  # None: quant.calibration_list of experiments.yaml
    # LoHi-WELD (Block et al., IEEE Access 2024): low- and high-resolution weld-bead crops, the authors' test split
    # and their fold0 train/val split of the rest (public_data.py lohi-weld)
    'lohi_weld': {'root': 'data/public/lohi_weld', 'classes': ['pore', 'deposit', 'discontinuity', 'stain'],
                  'input_size': 640, 'splits': ('train', 'val', 'test'),
                  'manifest': 'split/lohi_weld/split_manifest.json',
                  'calibration_list': 'rtdetr_vs_yolo26/quant/calib_images_lohi_weld.txt'},
    # NEU-DET (hot-rolled steel strip, 200x200): stratified 70/10/20 split, seed 0 (public_data.py neu-det)
    'neu_det': {'root': 'data/public/neu_det',
                'classes': ['crazing', 'inclusion', 'patches', 'pitted_surface', 'rolled-in_scale', 'scratches'],
                'input_size': 640, 'splits': ('train', 'val', 'test'),
                'manifest': 'split/neu_det/split_manifest.json',
                'calibration_list': 'rtdetr_vs_yolo26/quant/calib_images_neu_det.txt'},
    # Contrast-controlled copies (#188, public_data.py contrast): same images, labels and splits, every image's
    # contrast changed. LoHi-WELD halved (scale 0.5 about the image mean); NEU-DET stretched to its 1-99 percentiles.
    'lohi_weld_c050': {'root': 'data/public/lohi_weld_c050', 'classes': ['pore', 'deposit', 'discontinuity', 'stain'],
                       'input_size': 640, 'splits': ('train', 'val', 'test'),
                       'manifest': 'split/lohi_weld_c050/split_manifest.json',
                       'calibration_list': 'rtdetr_vs_yolo26/quant/calib_images_lohi_weld_c050.txt'},
    'neu_det_stretch': {'root': 'data/public/neu_det_stretch',
                        'classes': ['crazing', 'inclusion', 'patches', 'pitted_surface', 'rolled-in_scale', 'scratches'],
                        'input_size': 640, 'splits': ('train', 'val', 'test'),
                        'manifest': 'split/neu_det_stretch/split_manifest.json',
                        'calibration_list': 'rtdetr_vs_yolo26/quant/calib_images_neu_det_stretch.txt'},
}
# More contrast levels for the dose-response experiment (#189): same layout, own root, manifest and calibration list.
_DOSE_LEVELS = (('lohi_weld_c075', 'lohi_weld'), ('lohi_weld_c030', 'lohi_weld'),
                ('neu_det_c050', 'neu_det'), ('neu_det_c075', 'neu_det'), ('neu_det_c150', 'neu_det'))
for _name, _source in _DOSE_LEVELS:
    DATASETS[_name] = {**DATASETS[_source], 'root': f'data/public/{_name}',
                       'manifest': f'split/{_name}/split_manifest.json',
                       'calibration_list': f'rtdetr_vs_yolo26/quant/calib_images_{_name}.txt'}
# Contrast copy -> the dataset it was made from. Copies of one source share file names, labels and annotations,
# so a model of one level can be evaluated on another level's images (#191, evaluate_backend.py --image-domain).
# #195: test-image-only copies (public_data.TEST_ONLY): no training split, read through evaluate_backend.py
# --image-domain. The enhancement baselines (_he, _clahe, _match) are made from a lower-contrast level.
_TEST_LEVELS = (('neu_det_c030', 'neu_det'), ('neu_det_haze075', 'neu_det'), ('neu_det_haze050', 'neu_det'),
                ('neu_det_h050_c030', 'neu_det'),
                ('neu_det_dark025', 'neu_det'), ('neu_det_noisy025', 'neu_det'),
                ('neu_det_gray_dark025', 'neu_det'), ('neu_det_gray_noisy025', 'neu_det'),
                ('lohi_weld_haze075', 'lohi_weld'), ('lohi_weld_haze050', 'lohi_weld'),
                ('lohi_weld_h050_c030', 'lohi_weld'),
                ('lohi_weld_dark025', 'lohi_weld'), ('lohi_weld_noisy025', 'lohi_weld'),
                ('lohi_weld_gray_dark025', 'lohi_weld'), ('lohi_weld_gray_noisy025', 'lohi_weld'),
                ('neu_det_c050_he', 'neu_det_c050'), ('neu_det_c050_clahe', 'neu_det_c050'),
                ('neu_det_c050_match', 'neu_det_c050'), ('lohi_weld_c030_he', 'lohi_weld_c030'),
                ('lohi_weld_c030_clahe', 'lohi_weld_c030'), ('lohi_weld_c030_match', 'lohi_weld_c030'))
for _name, _source in _TEST_LEVELS:
    DATASETS[_name] = {**DATASETS[_source], 'root': f'data/public/{_name}',
                       'manifest': f'split/{_name}/split_manifest.json', 'test_images_only': True}
CONTRAST_SOURCE = {'lohi_weld_c050': 'lohi_weld', 'neu_det_stretch': 'neu_det', **dict(_DOSE_LEVELS),
                   **dict(_TEST_LEVELS)}
DATASET = os.environ.get('DETR_DATASET') or 'weld'
if DATASET not in DATASETS:
    raise SystemExit(f'DETR_DATASET={DATASET!r} is not one of {sorted(DATASETS)}')
DATA_ROOT = ROOT / DATASETS[DATASET]['root']
CLASSES = list(DATASETS[DATASET]['classes'])
INPUT_SIZE = DATASETS[DATASET]['input_size']
SPLITS = DATASETS[DATASET]['splits']  # train and val always; test for the public datasets
# A temporary code checkout can share the verified read-only server manifest.
SPLIT_MANIFEST = Path(os.environ.get('DETR_SPLIT_MANIFEST') or HERE / DATASETS[DATASET]['manifest'])


def load_yaml(path):
    import yaml
    return yaml.safe_load(Path(path).read_text())


def _experiment_matrix():
    if __package__:
        from . import experiment_matrix
    else:
        import experiment_matrix
    return experiment_matrix


def matrix():
    return _experiment_matrix().load(HERE)


def entries(mx=None):
    """Every runnable entry: the selection matrix, the improvements and the public-dataset reproduction."""
    return _experiment_matrix().entries(matrix() if mx is None else mx)


def explicit_qat(exp):
    """QAT entries deployed with explicit Q/DQ scales (no calibrator; qat.py). Entries with qat.deploy 'ptq' (#192)
    are saved as plain models and go through export, ORT check and calibration like any run."""
    return 'qat' in exp and exp['qat'].get('deploy', 'qdq') == 'qdq'


def dataset_of(exp_id):
    """The dataset an entry trains and evaluates on (`dataset` in experiments.yaml; the weld data if absent)."""
    exps = entries()
    if exp_id not in exps:
        raise SystemExit(f'Unknown experiment {exp_id}; choose from {", ".join(exps)}')
    return exps[exp_id].get('dataset', 'weld')


def experiment(exp_id):
    """An entry of the selection matrix (`experiments`), of the later `improvements` or of `public`. The entry must
    belong to this process's dataset (DETR_DATASET), so its paths, classes and input size are the ones in use."""
    exps = entries()
    if exp_id not in exps:
        raise SystemExit(f'Unknown experiment {exp_id}; choose from {", ".join(exps)}')
    dataset = exps[exp_id].get('dataset', 'weld')
    if dataset != DATASET:
        raise SystemExit(f'{exp_id} is a {dataset} experiment but DETR_DATASET is {DATASET!r}; '
                         f'run it through run.sh or export DETR_DATASET={dataset}')
    return {'id': exp_id, **exps[exp_id]}


def calibration_list():
    """INT8 calibration image list of the active dataset (built from its training split by quant/make_calib_list.py)."""
    path = DATASETS[DATASET]['calibration_list'] or matrix()['quant']['calibration_list']
    return repo_path(path)


def stopped_early_at(run, epoch):
    """True when the trainer's report says the run finished by early stopping after this one-based epoch."""
    path = Path(run) / 'run_report.json'
    if not path.is_file():
        return False
    report = json.loads(path.read_text())
    return (report.get('status') == 'success' and report.get('early_stopped') is True
            and report.get('last_epoch') == int(epoch))


def resolve(path):
    """Paths in experiments.yaml are relative to the server root."""
    path = Path(path)
    return path if path.is_absolute() else ROOT / path


def repo_path(path):
    """Config files that ship with this repository resolve against the checkout."""
    path = Path(path)
    return path if path.is_absolute() else REPO / path


def load_run_ema(model, checkpoint, exp):
    """Load the inference detector strictly, dropping the PA18 training branch when present."""
    state = checkpoint['ema']
    if 'pa18' in exp:
        config = checkpoint.get('config', {})
        identity = config.get('comparison', {}).get('experiment', checkpoint.get('experiment'))
        seed = config.get('seed', checkpoint.get('seed'))
        spec = config.get('pa18', checkpoint.get('pa18'))
        if (identity, seed, spec) != (exp['id'], 42, exp['pa18']):
            raise ValueError('PA18 inference checkpoint does not belong to this experiment and seed')
        state = {k: v for k, v in state.items() if not k.startswith('pa18_aux.')}
    model.load_state_dict(state, strict=True)


def checked_weights(exp):
    """COCO checkpoint of an experiment, verified against the SHA256 pinned in experiments.yaml."""
    path = resolve(exp['weights'])
    if not path.exists():
        if 'pa18' in exp:
            raise SystemExit(f'Missing KDG18 seed-42 student checkpoint: {path}')
        raise SystemExit(f'Missing COCO checkpoint {path}; run `bash rtdetr_vs_yolo26/download_weights.sh`')
    digest = sha256(path)
    if exp.get('weights_sha256') and digest != exp['weights_sha256']:
        raise SystemExit(f'{path} sha256 {digest} != pinned {exp["weights_sha256"]}')
    return path, digest


def run_dir(exp_id, seed, output_root=None):
    root = Path(output_root) if output_root else resolve(matrix()['output_root'])
    return root / f'{exp_id}_s{seed}'


def sha256(path, chunk=1 << 22):
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for block in iter(lambda: handle.read(chunk), b''):
            digest.update(block)
    return digest.hexdigest()


def save_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False, default=str))
    os.replace(tmp, path)


def annotation_path(split):
    return DATA_ROOT / 'annotations' / f'instances_{split}.json'


def contrast_family(name):
    """The original dataset of a contrast copy (followed through copies of copies, #195); a dataset that is no copy is
    its own family."""
    seen = set()
    while name in CONTRAST_SOURCE and name not in seen:
        seen.add(name)
        name = CONTRAST_SOURCE[name]
    return name


def sibling_root(domain, split):
    """Root of another contrast level of the active dataset whose `split` annotations are byte-identical to the
    active dataset's, so its images can stand in for ours under our labels (#191). Returns (root, record)."""
    if domain not in DATASETS:
        raise SystemExit(f'{domain!r} is not one of {sorted(DATASETS)}')
    if domain == DATASET or contrast_family(domain) != contrast_family(DATASET):
        raise SystemExit(f'{domain} is not another contrast level of {DATASET}')
    root = ROOT / DATASETS[domain]['root']
    theirs = root / 'annotations' / f'instances_{split}.json'
    if not theirs.is_file() or sha256(theirs) != sha256(annotation_path(split)):
        raise SystemExit(f'{theirs} is missing or differs from {annotation_path(split)}; the levels must share labels')
    manifest = HERE / DATASETS[domain]['manifest']
    return root, {'domain': domain, 'root': str(root), 'annotation_sha256': sha256(theirs),
                  'split_manifest': str(manifest), 'split_manifest_sha256': sha256(manifest) if manifest.is_file() else None}


def quick_fingerprint():
    """Read every image's bytes on each check; unchanged stat fields do not prove unchanged content."""
    fp = {f'instances_{s}.json': sha256(annotation_path(s)) for s in SPLITS}
    data_yaml = DATA_ROOT / 'data.yaml'
    if data_yaml.exists():
        fp['data.yaml'] = sha256(data_yaml)
    for split in SPLITS:
        images = DATA_ROOT / 'images' / split
        if not images.is_dir():
            raise SystemExit(f'Missing images directory {images}')
        digest = hashlib.sha256()
        for path in sorted(p for p in images.rglob('*') if p.is_file()):
            digest.update(path.relative_to(images).as_posix().encode() + b'\0')
            digest.update(sha256(path).encode() + b'\0')
        fp[f'images/{split}'] = digest.hexdigest()
        labels = DATA_ROOT / 'labels' / split
        if labels.is_dir():
            digest = hashlib.sha256()
            for p in sorted(labels.glob('*.txt')):
                digest.update(p.name.encode() + b'\0' + p.read_bytes() + b'\0')
            fp[f'labels/{split}'] = digest.hexdigest()
    return fp


def split_manifest_sha256():
    """Hash of split/split_manifest.json. The manifest stays on the server (see .gitignore),
    so each run records which manifest it was checked against."""
    return sha256(SPLIT_MANIFEST) if SPLIT_MANIFEST.exists() else None


def verify_split(allow_unfrozen=False):
    """Fail if images, annotations or YOLO labels differ from the frozen manifest."""
    if not SPLIT_MANIFEST.exists():
        message = (f'{SPLIT_MANIFEST} is missing: run `bash rtdetr_vs_yolo26/run.sh split` and retain the manifest '
                   'before formal runs (doc 3.1).')
        if allow_unfrozen:
            print('WARNING', message, file=sys.stderr, flush=True)
            return None
        raise SystemExit(message)
    manifest = json.loads(SPLIT_MANIFEST.read_text())
    if manifest.get('problem_counts') and not allow_unfrozen:
        raise SystemExit(f'The frozen split has unresolved problems: {manifest["problem_counts"]}')
    frozen = manifest['fingerprint']
    if any(f'images/{s}' not in frozen for s in SPLITS):
        raise SystemExit('The split manifest predates image-content verification; run run.sh split again.')
    current = quick_fingerprint()
    changed = sorted(k for k in set(frozen) | set(current) if frozen.get(k) != current.get(k))
    if changed:
        raise SystemExit(f'Dataset differs from the frozen split manifest: {changed}')
    return current


CODE_SUFFIXES = {'.py', '.sh', '.yaml', '.yml', '.json', '.md'}
CODE_SKIP = {'split', '__pycache__', 'tests'}


def code_fingerprint():
    """SHA256 of every code/config file of this folder (no data, manifests or tests)."""
    files = {}
    for path in sorted(HERE.rglob('*')):
        rel = path.relative_to(HERE)
        if not path.is_file() or path.suffix not in CODE_SUFFIXES or set(rel.parts) & CODE_SKIP \
                or rel.as_posix() == 'INTEGRATION.json' or rel.name.startswith('.'):
            continue
        files[rel.as_posix()] = sha256(path)
    combined = hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()
    return {'combined': combined, 'files': files}


def environment_record():
    record = {'python': sys.version.split()[0]}
    try:
        import torch
        record.update(torch=torch.__version__, cuda=torch.version.cuda,
                      cudnn=torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else None)
        if torch.cuda.is_available():
            record['gpu'] = torch.cuda.get_device_name(0)
    except ImportError:
        pass
    for module in ['torchvision', 'ultralytics', 'tensorrt', 'onnx', 'onnxruntime']:
        try:
            record[module] = __import__(module).__version__
        except Exception:
            pass
    try:
        import subprocess
        record['nvidia_driver'] = subprocess.run(
            ['nvidia-smi', '--query-gpu=driver_version', '--format=csv,noheader'],
            capture_output=True, text=True, timeout=20).stdout.strip() or None
    except Exception:
        record['nvidia_driver'] = None
    try:
        import subprocess
        # git -C HERE finds the innermost repository: detr1 here, the folder's own local
        # repository on the server. Status is limited to this folder.
        record['repo_commit'] = subprocess.run(['git', '-C', str(HERE), 'rev-parse', 'HEAD'],
                                               capture_output=True, text=True, timeout=20).stdout.strip() or None
        record['repo_dirty'] = bool(subprocess.run(['git', '-C', str(HERE), 'status', '--porcelain', '--', '.'],
                                                   capture_output=True, text=True, timeout=20).stdout.strip())
    except Exception:
        pass
    # Hashes of the code actually run, computed now. INTEGRATION.json is a hand-written
    # snapshot that goes stale after any edit, so only its labels are recorded, together
    # with whether the current files still match it.
    code = code_fingerprint()
    record['code_sha256'] = code['combined']
    record['code_files'] = len(code['files'])
    provenance = HERE / 'UPSTREAM.json'
    if provenance.exists():
        source = json.loads(provenance.read_text())
        record['upstream_repository'] = source['repository']
        record['upstream_branch'] = source['branch']
        record['upstream_commit'] = source['commit']
    if (HERE / 'INTEGRATION.json').exists():
        integration = json.loads((HERE / 'INTEGRATION.json').read_text())
        listed = integration.get('files_sha256', {})
        differing = sorted(k for k, v in listed.items() if not (HERE / k).is_file() or sha256(HERE / k) != v)
        record['integration'] = {
            'integration_version': integration.get('integration_version'),
            'upstream_commit': integration.get('upstream_commit'),
            'files_match_current_code': bool(listed) and not differing,
            'files_differing_from_record': differing,
        }
    return record


if __name__ == '__main__':
    # Tiny CLI used by run.sh: `python common.py family A1` / `python common.py rundir A1 42`.
    command, *args = sys.argv[1:]
    if command == 'dataset':  # read before DETR_DATASET is set, so no dataset check here
        print(dataset_of(args[0]))
    elif command == 'family':
        print(experiment(args[0])['family'])
    elif command == 'rundir':
        print(run_dir(args[0], int(args[1])))
    elif command == 'resolve':
        print(resolve(args[0]))
    elif command == 'outputroot':
        print(resolve(matrix()['output_root']))
    else:
        raise SystemExit(f'unknown command {command}')

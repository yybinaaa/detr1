#!/usr/bin/env python
"""Run RT-DETR/DINO seeds 43 and 44 sequentially with isolated outputs."""
import argparse
import datetime
import fcntl
import hashlib
import json
import os
import signal
import subprocess
import sys
import traceback
from pathlib import Path
from metric_consistency import verify_ap_reinference, reference_ap_from_training, verify_details_identity

ROOT = Path('/home/seu/Desktop/detr')
BASE = ROOT / 'benchmarks/weld_only'
REPORTS = ROOT / 'reports/weld_only_multiseed'
LOGS = ROOT / 'logs/weld_only_multiseed'
RUNS = [('rtdetr', 43), ('dino', 43), ('rtdetr', 44), ('dino', 44)]
ANNOTATION_HASHES = {
    'instances_train.json': '9b39f1bca8eed468db25ca88d892775deeb9d09e0eb893e2467018708d5e80f3',
    'instances_val.json': 'd0d14670a74b0e5f8b3e63bc00acc8a37f6275c1ba706734f557c6641e5a11d9',
}
WEIGHTS = {
    'rtdetr': (ROOT / 'weights/rtdetr_r50vd_coco.pth', 'dfaafa5a3d29958a360c35f1fad553a6f287bfae9967e8ee007e65cff21ddf45'),
    'dino': (ROOT / 'weights/dino/coco_r50.pth', '0bcd6b0c33d60ed33461ce6f02ce5797a819c7c02eb7e15b76adfb6df307955a'),
}


def read_json(path):
    return json.loads(path.read_text()) if path.is_file() else {}


def sha256(path):
    with path.open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--resume', action='store_true', help='Recover only checkpoints from these same seed-specific outputs')
    parser.add_argument('--check', action='store_true', help='CPU-only preflight, without creating a queue or starting training')
    args = parser.parse_args()
    manifest = read_json(ROOT / 'data/weld_only/dataset_manifest.json')
    if manifest['num_classes'] != 6 or manifest['splits']['train']['images'] != 1865 or manifest['splits']['val']['images'] != 349 or manifest['exact_train_val_duplicate_images_after_filter'] != 0:
        raise ValueError('Dataset manifest differs from the completed six-class experiment')
    for filename, expected in ANNOTATION_HASHES.items():
        if sha256(ROOT / 'data/weld_only/annotations' / filename) != expected:
            raise ValueError(f'Dataset fingerprint changed: {filename}')
    for model, (weight, expected) in WEIGHTS.items():
        if sha256(weight) != expected:
            raise ValueError(f'COCO initialization checkpoint changed: {model}')
        config = read_json(BASE / 'configs' / f'{model}.json')
        baseline = read_json(ROOT / 'outputs/weld_only' / f'{model}_r50_1280_120ep' / 'run_report.json')
        if baseline.get('status') != 'success' or not baseline.get('training_completed'):
            raise ValueError(f'Seed-42 baseline not complete: {model}')
        if any(value != baseline['config'].get(key) for key, value in config.items()):
            raise ValueError(f'Base training settings changed relative to seed 42: {model}')
        if config['seed'] != 42 or config['initialization'] != 'coco' or config['size'] != 1280 or config['epochs'] != 120 or config['effective_batch_size'] != 6 or config['early_stop_patience'] != 20:
            raise ValueError(f'Unexpected base protocol: {model}')
    for model, seed in RUNS:
        output = ROOT / 'outputs/weld_only_multiseed' / f'{model}_r50_1280_120ep_seed{seed}'
        if not args.resume and any((output / name).exists() for name in ['run_report.json', 'best.pth', 'checkpoint.pth', 'training_pending.pth', 'metrics.jsonl']):
            raise ValueError(f'Output already contains experiment state: {output}; explicit --resume required')
    print('PREFLIGHT_OK same six-class data, settings, and full COCO weights; seeds 43 and 44', flush=True)
    if args.check:
        return
    lock = (BASE / '.queue.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    REPORTS.mkdir(parents=True, exist_ok=True)
    LOGS.mkdir(parents=True, exist_ok=True)
    status_path = REPORTS / 'queue_status.json'
    state = {
        'pid': os.getpid(), 'status': 'running', 'started_at': datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'dataset': str(ROOT / 'data/weld_only'), 'seeds': [43, 44], 'baseline_seed': 42,
        'max_epochs': 120, 'early_stop_patience': 20,
        'initialization': 'independent full COCO checkpoint for every run',
        'runs': [{'model': model, 'seed': seed, 'status': 'pending'} for model, seed in RUNS],
        'baseline_details': [],
    }
    active = None

    def save():
        temporary = status_path.with_suffix('.tmp')
        temporary.write_text(json.dumps(state, indent=2))
        temporary.replace(status_path)

    def interrupted(signum, frame):
        raise KeyboardInterrupt(f'Queue stopped by signal {signum}')

    signal.signal(signal.SIGINT, interrupted)
    signal.signal(signal.SIGTERM, interrupted)

    def execute(command, log, stage, model, seed):
        nonlocal active
        with log.open('a') as handle:
            active = subprocess.Popen(command, cwd=ROOT, stdin=subprocess.DEVNULL, stdout=handle, stderr=subprocess.STDOUT, start_new_session=True)
            state['current'] = {'model': model, 'seed': seed, 'stage': stage, 'pid': active.pid, 'log': str(log), 'command': command}
            save()
            result = active.wait()
            active = None
        if result:
            raise RuntimeError(f'{model} seed {seed} {stage} failed with exit {result}; see {log}')

    def summarize():
        subprocess.run([sys.executable, str(BASE / 'multiseed_summary.py')], cwd=ROOT, check=True)

    def accuracy(model, seed, output):
        checkpoint = output / 'best.pth'
        detail_path = REPORTS / 'accuracy' / f'{model}_seed{seed}.json'
        detail = read_json(detail_path)
        def verify(detail):
            report = read_json(output / 'run_report.json')
            verify_details_identity(detail, model=model, seed=seed, checkpoint_sha256=sha256(checkpoint), annotation_sha256=ANNOTATION_HASHES['instances_val.json'])
            consistency = verify_ap_reinference(detail['overall'], reference_ap_from_training(report, output), context=f'{model} seed {seed}')
            verification_path = REPORTS / 'accuracy' / f'{model}_seed{seed}_verification.json'
            temporary = verification_path.with_suffix('.tmp')
            temporary.write_text(json.dumps(consistency, indent=2))
            temporary.replace(verification_path)
            print('BEST_AP_VERIFIED', model, seed, json.dumps(consistency), flush=True)
            return consistency
        if args.resume and detail.get('status') == 'success' and detail.get('checkpoint_sha256') == sha256(checkpoint):
            verify(detail)
            print('REUSE_ACCURACY', model, seed, flush=True)
            return
        evaluation_output = REPORTS / 'best_evaluation' / f'{model}_seed{seed}'
        log = LOGS / f'{model}_seed{seed}_best_evaluation.log'
        snapshot = read_json(output / 'best_validation_provenance.json')
        snapshot_matches = snapshot.get('checkpoint_sha256') == sha256(checkpoint) and snapshot.get('model') == model and snapshot.get('seed') == seed
        if snapshot_matches:
            predictions, metrics = output / 'best_validation_predictions.json', output / 'best_validation_metrics.json'
            if snapshot.get('validation_annotation_sha256') != ANNOTATION_HASHES['instances_val.json'] or snapshot.get('predictions_sha256') != sha256(predictions) or snapshot.get('metrics_sha256') != sha256(metrics):
                raise ValueError(f'{model} seed {seed}: best-epoch prediction snapshot integrity failed')
            print('REUSE_BEST_EPOCH_PREDICTIONS', model, seed, 'epoch', snapshot['epoch'], flush=True)
        else:
            execute(['bash', str(BASE / 'run.sh'), model, '--seed', str(seed), '--resume', str(checkpoint), '--eval-only', '--output', str(evaluation_output)], log, 'best_checkpoint_evaluation', model, seed)
            predictions, metrics = evaluation_output / 'validation_predictions.json', evaluation_output / 'validation_metrics.json'
        cpu_command = [sys.executable, str(BASE / 'coco_metric_details.py'), '--model', model, '--seed', str(seed),
                       '--checkpoint', str(checkpoint), '--predictions', str(predictions),
                       '--reference-metrics', str(metrics), '--output', str(detail_path)]
        if snapshot_matches:cpu_command += ['--prediction-provenance', str(output / 'best_validation_provenance.json')]
        execute(cpu_command, log, 'overall_and_category_metrics', model, seed)
        detail = read_json(detail_path)
        verify(detail)

    def profile(model, seed, output):
        checkpoint = output / 'best.pth'
        destination = REPORTS / 'performance' / f'seed_{seed}'
        previous = read_json(destination / f'{model}.json')
        precisions = previous.get('precisions', [])
        if args.resume and previous.get('status') == 'success' and len(precisions) == 2 and all(p.get('status') == 'success' and p.get('model_metadata', {}).get('checkpoint_sha256') == sha256(checkpoint) for p in precisions):
            print('REUSE_PERFORMANCE', model, seed, flush=True)
            return
        command = ['bash', str(BASE / 'profile_run.sh'), model, '--checkpoint', str(checkpoint), '--output-dir', str(destination)]
        if model == 'rtdetr':
            command += ['--config', str(BASE / 'configs/rtdetr_native.yml')]
        execute(command, LOGS / f'{model}_seed{seed}_performance.log', 'inference_performance', model, seed)

    save()
    try:
        summarize()
        for run in state['runs']:
            model, seed = run['model'], run['seed']
            output = ROOT / 'outputs/weld_only_multiseed' / f'{model}_r50_1280_120ep_seed{seed}'
            previous = read_json(output / 'run_report.json')
            completed = args.resume and previous.get('status') == 'success' and previous.get('training_completed')
            if completed:
                print('SKIP_COMPLETE', model, seed, flush=True)
            else:
                command = ['bash', str(BASE / 'run.sh'), model, '--seed', str(seed), '--init', 'coco', '--output', str(output)]
                if args.resume:
                    checkpoint = next((output / name for name in ['training_pending.pth', 'checkpoint.pth'] if (output / name).is_file()), None)
                    if checkpoint:
                        command += ['--resume', str(checkpoint)]
                print('TRAIN_START', model, 'seed', seed, flush=True)
                run['status'] = 'training'
                save()
                execute(command, LOGS / f'{model}_seed{seed}_training.log', 'training', model, seed)
            report = read_json(output / 'run_report.json')
            if report.get('status') != 'success' or not report.get('training_completed') or report['config']['seed'] != seed:
                raise ValueError(f'Training completion/seed verification failed: {model} seed {seed}')
            if not args.resume and report.get('coco_checkpoint_sha256') != WEIGHTS[model][1]:
                raise ValueError('Fresh run did not use the expected full COCO initialization')
            run.update(status='training_complete', output=str(output), last_epoch=report['last_epoch'],
                       best_epoch=report['best_epoch'], best_ap=report['best_ap'], early_stopped=report['early_stopped'])
            save()
            accuracy(model, seed, output)
            run['accuracy_status'] = 'success'
            save()
            summarize()
            profile(model, seed, output)
            run.update(status='success', performance_status='success')
            save()
            summarize()
        for model in ['rtdetr', 'dino']:
            print('BASELINE_BEST_DETAILS', model, 'seed 42', flush=True)
            accuracy(model, 42, ROOT / 'outputs/weld_only' / f'{model}_r50_1280_120ep')
            state['baseline_details'].append({'model': model, 'seed': 42, 'status': 'success'})
            save()
            summarize()
        final = read_json(REPORTS / 'final_comparison.json')
        if final.get('status') != 'complete':
            raise ValueError('Final report is missing training, category metrics, or verified performance')
        state['status'] = 'success'
        state.pop('current', None)
    except BaseException as error:
        state.update(status='stopped' if isinstance(error, KeyboardInterrupt) else 'failed', error=repr(error), traceback=traceback.format_exc())
        raise
    finally:
        if active is not None and active.poll() is None:
            os.killpg(active.pid, signal.SIGTERM)
            try:
                active.wait(timeout=20)
            except subprocess.TimeoutExpired:
                os.killpg(active.pid, signal.SIGKILL)
                active.wait()
        state['finished_at'] = datetime.datetime.now(datetime.timezone.utc).isoformat()
        save()


if __name__ == '__main__':
    main()

#!/usr/bin/env python
"""After repeat training succeeds, fill all original models' category metrics."""
import argparse
import datetime
import fcntl
import hashlib
import json
import os
import signal
import subprocess
import sys
import time
import traceback
from pathlib import Path
from metric_consistency import verify_ap_reinference, verify_details_identity

ROOT = Path('/home/seu/Desktop/detr')
BASE = ROOT / 'benchmarks/weld_only'
REPORTS = ROOT / 'reports/weld_only_multiseed'
LOGS = ROOT / 'logs/weld_only_multiseed'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--wait-for-queue', action='store_true')
    parser.add_argument('--queue-pid', type=int, help='Wait for this queue invocation, ignoring older saved status')
    args = parser.parse_args()
    REPORTS.mkdir(parents=True, exist_ok=True)
    LOGS.mkdir(parents=True, exist_ok=True)
    own_lock = (REPORTS / '.finalization.lock').open('a')
    fcntl.flock(own_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    status_path = REPORTS / 'finalization_status.json'
    state = {'pid': os.getpid(), 'expected_queue_pid': args.queue_pid, 'status': 'waiting_for_training_queue', 'started_at': datetime.datetime.now(datetime.timezone.utc).isoformat(), 'runs': []}
    active = None
    def save():
        temporary = status_path.with_suffix('.tmp')
        temporary.write_text(json.dumps(state, indent=2))
        temporary.replace(status_path)
    def interrupted(signum, frame):
        raise KeyboardInterrupt(f'Finalization stopped by signal {signum}')
    signal.signal(signal.SIGINT, interrupted)
    signal.signal(signal.SIGTERM, interrupted)
    def execute(command, log, stage, model):
        nonlocal active
        with log.open('a') as handle:
            active = subprocess.Popen(command, cwd=ROOT, stdin=subprocess.DEVNULL, stdout=handle, stderr=subprocess.STDOUT, start_new_session=True)
            state['current'] = {'model': model, 'stage': stage, 'pid': active.pid, 'log': str(log)}
            save()
            code = active.wait()
            active = None
        if code:
            raise RuntimeError(f'{model} {stage} failed with exit {code}; see {log}')
    save()
    try:
        while True:
            queue_path = REPORTS / 'queue_status.json'
            queue = json.loads(queue_path.read_text()) if queue_path.exists() else {}
            if args.queue_pid is not None and queue.get('pid') != args.queue_pid:
                if not args.wait_for_queue:
                    raise RuntimeError('The requested queue invocation has not published status yet')
                try:os.kill(args.queue_pid, 0)
                except ProcessLookupError as error:raise RuntimeError('Requested queue exited before publishing its status') from error
                time.sleep(2)
                continue
            if queue.get('status') == 'success':
                break
            if queue.get('status') in ['failed', 'stopped', 'training_complete_with_profile_failures']:
                raise RuntimeError(f"Training queue requires attention: {queue.get('status')} {queue.get('error')}")
            if not args.wait_for_queue:
                raise RuntimeError('Training queue is not complete')
            if queue.get('pid'):
                try:os.kill(queue['pid'], 0)
                except ProcessLookupError:
                    latest = json.loads(queue_path.read_text())
                    if latest.get('pid') == queue['pid'] and latest.get('status') == 'success':break
                    raise RuntimeError(f"Queue process exited without successful completion: {latest.get('status')} {latest.get('error')}")
            time.sleep(30)
        global_lock = (BASE / '.queue.lock').open('a')
        fcntl.flock(global_lock, fcntl.LOCK_EX)
        state['status'] = 'evaluating_original_best_checkpoints'
        save()
        source = json.loads((ROOT / 'reports/weld_only/final_comparison.json').read_text())
        for model in source['models']:
            name = 'yolo' if model['model'] == 'yolo26n' else model['model']
            checkpoint = Path(model['best_checkpoint'])
            if hashlib.sha256(checkpoint.read_bytes()).hexdigest() != model['best_checkpoint_sha256']:
                raise ValueError(f'Original best checkpoint hash changed: {name}')
            detail_path = REPORTS / 'accuracy' / f'{name}_seed42.json'
            existing = json.loads(detail_path.read_text()) if detail_path.exists() else {}
            if existing.get('status') == 'success' and existing.get('checkpoint_sha256') == model['best_checkpoint_sha256']:
                verify_details_identity(existing, model=name, seed=42, checkpoint_sha256=model['best_checkpoint_sha256'],
                    annotation_sha256=hashlib.sha256((ROOT / 'data/weld_only/annotations/instances_val.json').read_bytes()).hexdigest())
                consistency = verify_ap_reinference(existing['overall'], {'mAP50_95': model['unified_map50_95'], 'mAP50': model['unified_map50_same_weight']}, context=f'{name} seed 42')
                state['runs'].append({'model': name, 'seed': 42, 'status': 'reused_verified_details', 'accuracy_consistency': consistency})
                save()
                continue
            log = LOGS / f'{name}_seed42_best_evaluation.log'
            if name == 'yolo':
                output = ROOT / 'outputs/weld_only/yolo26n_1280_120ep'
                unified = json.loads((output / 'unified_coco_metrics.json').read_text())
                if unified['checkpoint_sha256'] != model['best_checkpoint_sha256']:
                    raise ValueError('Original YOLO prediction checkpoint differs')
                predictions = Path(unified['predictions'])
                reference = output / 'unified_coco_metrics_evaluator.json'
            else:
                output = REPORTS / 'best_evaluation' / f'{name}_seed42'
                execute(['bash', str(BASE / 'run.sh'), name, '--seed', '42', '--resume', str(checkpoint), '--eval-only', '--output', str(output)], log, 'best_checkpoint_evaluation', name)
                predictions, reference = output / 'validation_predictions.json', output / 'validation_metrics.json'
            execute([sys.executable, str(BASE / 'coco_metric_details.py'), '--model', name, '--seed', '42', '--checkpoint', str(checkpoint),
                     '--predictions', str(predictions), '--reference-metrics', str(reference), '--output', str(detail_path)], log, 'overall_and_category_metrics', name)
            details = json.loads(detail_path.read_text())
            verify_details_identity(details, model=name, seed=42, checkpoint_sha256=model['best_checkpoint_sha256'],
                annotation_sha256=hashlib.sha256((ROOT / 'data/weld_only/annotations/instances_val.json').read_bytes()).hexdigest())
            consistency = verify_ap_reinference(details['overall'], {'mAP50_95': model['unified_map50_95'], 'mAP50': model['unified_map50_same_weight']}, context=f'{name} seed 42')
            state['runs'].append({'model': name, 'seed': 42, 'status': 'success', 'accuracy_consistency': consistency})
            save()
        execute([sys.executable, str(BASE / 'all_models_multiseed_summary.py')], LOGS / 'final_all_models_summary.log', 'final_report', 'all')
        state.update(status='success', reports=[str(REPORTS / ('final_all_models.' + ext)) for ext in ['md', 'csv', 'json']])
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

"""Unit tests for the two archive skills. No PyTorch / GPU / network required.
Run: python -m unittest discover -s tests -v
"""
import hashlib
import importlib.util
import json
import shutil
import tempfile
import unittest
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
REC_PATH = BASE / '.agents/skills/paper-experiment-recorder/scripts/record_experiment.py'
ANA_PATH = BASE / '.claude/skills/paper-experiment-analyst/scripts/analyze_experiments.py'


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


rec = load_module(REC_PATH, 'record_experiment_test')
ana = load_module(ANA_PATH, 'analyze_experiments_test')


CLASSES = ['overlap', 'porosity', 'slag', 'spatter', 'undercut', 'weld']


def dump(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def make_run(root, exp='A6', seed=42, ap=0.49, *, base=None, full=True, dated=False, record=True):
    if dated:
        p = root / 'results/rtdetr_vs_yolo26_2026-10-06/runs' / f'{exp}_s{seed}'
    else:
        p = root / 'results/runs/rtdetr_vs_yolo26' / f'{exp}_s{seed}'
    p.mkdir(parents=True, exist_ok=True)
    exp_obj = {'id': exp, 'family': 'rtdetr', 'scale': 'r50', 'title': exp, 'augment': 'official',
               'resize': 'stretch', 'weights_sha256': 'abc', 'epochs': 3}
    if base:
        exp_obj['base'] = base
        exp_obj['change'] = 'VFL to MAL, gamma 1.5'
    dump(p / 'comparison_run.json', {
        'experiment': exp_obj, 'seed': seed, 'epochs': 3,
        'split_fingerprint': {'instances_val.json': 'datahash', 'images/val': 'imgshash'},
        'environment': {'repo_commit': 'abc123', 'gpu': 'NVIDIA RTX 4090'}})
    dump(p / 'config.json', {'size': 1280, 'seed': seed, 'epochs': 3, 'lr': 0.0001, 'lr_backbone': 0.00001,
                             'lr_drop': 2, 'batch_size': 6, 'effective_batch_size': 6, 'dataset_images': {'val': 349}})
    recs = [{'epoch': i, 'train_loss': 20-i, 'coco_metrics': [ap - (3 - i)*0.001],
             'early_stopping': {'best_epoch': 3}} for i in range(1, 4)]
    (p / 'metrics.jsonl').write_text('\n'.join(json.dumps(x) for x in recs) + '\n', encoding='utf-8')
    dump(p / 'best_validation_provenance.json', {'epoch': 3, 'seed': seed, 'checkpoint_sha256': 'testhash',
                                                  'validation_annotation_sha256': 'datahash'})
    settings = {'evaluator': 'pycocotools 2.x via StableCOCOeval', 'score_threshold': 0.001,
                'max_detections_per_image': 300, 'coco_summary_max_dets': 100, 'coordinates': 'original image pixels',
                'area': 'all', 'metric_units': 'proportions in [0, 1]; unavailable categories are null',
                'overall_aggregation': 'unweighted category mean over valid categories',
                'ap50_95': '101 recall points, IoU 0.50:0.05:0.95, maxDets=100',
                'ap50': '101 recall points, IoU 0.50, maxDets=100',
                'ar100': 'COCO maximum recall', 'ar50_100': 'COCO recall at IoU0.5'}
    for weight in ('best', 'last') if full else ('best',):
        value = ap if weight == 'best' else ap - 0.02
        dump(p / 'eval' / f'{weight}_metrics.json', {
            'ap50_95': value, 'ap50': value+0.15, 'ap75': value-0.03,
            'ar100': value+0.1, 'ar50_100': value+0.2, 'images': 349,
            'annotations_sha256': 'datahash',
            'split_fingerprint': {'instances_val.json': 'datahash', 'images/val': 'imgshash'},
            'size_ap_1280': {'small': value-0.1, 'definition': 'GT + predictions normalize long side 1280'},
            'per_class': {k: {'ap50_95': value} for k in CLASSES}, 'settings': settings})
    files = []
    for rel in ('comparison_run.json', 'config.json', 'metrics.jsonl', 'best_validation_provenance.json',
                'eval/best_metrics.json', 'eval/last_metrics.json'):
        f = p / rel
        if f.is_file():
            files.append({'path': rel, 'sha256': hashlib.sha256(f.read_bytes()).hexdigest(), 'bytes': f.stat().st_size})
    dump(p / 'autogit_manifest.json', {'execution_code_commit': 'abc123', 'files': files})
    if record:
        write_record(root, p)
    return p


def write_record(root, run_dir):
    """What Codex does after archiving: inspect the run and save the record where the analyzer looks."""
    dump(root / ana.RECORDS_DIR / f'{run_dir.name}.json', rec.inspect(run_dir, root))


def make_dfine_run(root, exp='D2', seed=42, ap=0.4998, epochs=3, best=2):
    """D-FINE archive layout: log.txt with 0-based epochs, execution.json, training_validation.json."""
    src = make_run(root, exp='X', seed=seed, ap=ap, record=False)
    p = root / 'results/runs/dfine_weld' / f'{exp}_s{seed}'
    (p / 'eval').mkdir(parents=True)
    for w in ('best', 'last'):
        shutil.copy(src / 'eval' / f'{w}_metrics.json', p / 'eval' / f'{w}_metrics.json')
    shutil.rmtree(src)
    lines = [{'epoch': i, 'train_loss': 40 - i, 'test_coco_eval_bbox': [ap if i == best - 1 else ap - 0.01] + [0.0] * 11}
             for i in range(epochs)]
    (p / 'log.txt').write_text('\n'.join(json.dumps(x) for x in lines) + '\n', encoding='utf-8')
    dump(p / 'execution.json', {'execution_code_commit': 'def456', 'configuration_source': 'dfine_weld/configs/x.yml'})
    dump(p / 'training_validation.json', {'passed': True, 'epochs_completed': epochs, 'best_epoch_one_based': best,
                                          'identities': {'best': {'sha256': 'ckpt', 'epoch': best}}})
    dump(p / 'autogit_manifest.json', {'code_commit': 'def456', 'files': ['eval/best_metrics.json', 'eval/last_metrics.json', 'log.txt']})
    return p


class ExperimentSkillsTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def test_recorder_valid_complete_and_source_unchanged(self):
        p = make_run(self.root, exp='C1', seed=42, ap=0.504, base='A6')
        old = (p / 'eval/best_metrics.json').read_bytes()
        r = rec.inspect(p, self.root)
        self.assertEqual(r['status'], 'complete', r['errors'])
        self.assertEqual(r['training']['best_epoch'], 3)
        self.assertEqual(r['evaluation']['best']['per_class_ap50_95']['weld'], 0.504)
        self.assertEqual(old, (p / 'eval/best_metrics.json').read_bytes())

    def test_recorder_partial_missing_last(self):
        p = make_run(self.root, exp='C1', seed=42, ap=0.504, base='A6', full=False)
        self.assertEqual(rec.inspect(p, self.root)['status'], 'partial')

    def test_public_size_sentinel_requires_zero_boxes(self):
        p = make_run(self.root, exp='NEU', record=False)
        path = p / 'eval/best_metrics.json'
        value = json.loads(path.read_text(encoding='utf-8'))
        value['per_class'] = {'crazing': {'ap50_95': 0.4}}
        for count in (0, None, 1, False):
            value['size_ap_1280'] = {'small': -1, 'val_boxes': {'small': count}}
            dump(path, value)
            record = rec.inspect(p, self.root, verify_manifest=False)
            if count is None or type(count) is not int or count != 0:
                self.assertEqual(record['status'], 'invalid')
            else:
                self.assertEqual(record['status'], 'complete', record['errors'])
                best = record['evaluation']['best']
                self.assertIsNone(best['ap_s_1280'])
                self.assertEqual(best['per_class_ap50_95'], {'crazing': 0.4})
        value['ap50_95'] = -1
        value['size_ap_1280']['val_boxes']['small'] = 0
        dump(path, value)
        self.assertEqual(rec.inspect(p, self.root, verify_manifest=False)['status'], 'invalid')

    def test_fixed_step_provenance_and_smoke(self):
        source = BASE / 'results/runs/rtdetr_vs_yolo26/FTKDG18_s42'
        if not source.is_dir():
            self.skipTest('sparse checkout without #196')
        p = self.root / source.name
        shutil.copytree(source, p)
        def check():
            return rec.inspect(p, self.root, verify_manifest=False)
        record = check()
        self.assertEqual(record['status'], 'complete', record['errors'])
        self.assertEqual(record['training']['fixed_step']['updates'], 3000)
        self.assertIsNone(record['evaluation']['best'])
        self.assertGreater(record['evaluation']['endpoint']['ap50'], 0)
        for name, field, bad, expected in [
                ('run_report.json', 'optimizer_updates', 2999, 'invalid'),
                ('quant/export.json', 'checkpoint_sha256', '0' * 64, 'invalid'),
                ('quant/fp32_verification.json', 'full_validation', False, 'invalid'),
                ('quant/fp32_verification.json', 'status', 'failed', 'partial'),
                ('eval/custom_metrics.json', 'ap50', 0, 'invalid'),
                ('comparison_run.json', 'smoke', True, 'partial')]:
            path = p / name
            value = json.loads(path.read_text(encoding='utf-8'))
            dump(path, {**value, field: bad})
            self.assertEqual(check()['status'], expected, field)
            dump(path, value)
        (p / 'qat_steps.json').unlink()
        self.assertEqual(check()['status'], 'partial')

    def test_recorder_detects_hash_tamper(self):
        p = make_run(self.root)
        s = json.loads((p / 'eval/best_metrics.json').read_text())
        s['ap50_95'] = 0.999
        dump(p / 'eval/best_metrics.json', s)
        r = rec.inspect(p, self.root)
        self.assertEqual(r['status'], 'invalid')
        self.assertTrue(any('哈希' in e for e in r['errors']))

    def test_recorder_detects_bad_epoch(self):
        p = make_run(self.root)
        dump(p / 'best_validation_provenance.json', {'epoch': 1, 'seed': 42, 'validation_annotation_sha256': 'datahash'})
        r = rec.inspect(p, self.root)
        self.assertEqual(r['status'], 'invalid')
        self.assertTrue(any('最佳权重 epoch' in e for e in r['errors']))

    def test_recorder_accepts_early_stopped_run(self):
        p = make_run(self.root, exp='X1', base='A6')
        for name in ('config.json', 'comparison_run.json'):
            d = json.loads((p / name).read_text())
            d['epochs'] = 5  # planned 5, stopped after 3
            if name == 'config.json':
                d['early_stop_patience'] = 2
            dump(p / name, d)
        self.assertEqual(rec.inspect(p, self.root, verify_manifest=False)['status'], 'partial')
        stop = {'patience': 2, 'should_stop': True, 'epochs_without_improvement': 2, 'best_epoch': 1}
        dump(p / 'run_report.json', {'status': 'success', 'early_stopped': True, 'last_epoch': 3, 'early_stopping': stop})
        r = rec.inspect(p, self.root, verify_manifest=False)
        self.assertEqual(r['status'], 'complete', r['errors'])
        self.assertTrue(r['training']['early_stopped'])
        dump(p / 'run_report.json', {'status': 'success', 'early_stopped': True, 'last_epoch': 4, 'early_stopping': stop})
        self.assertEqual(rec.inspect(p, self.root, verify_manifest=False)['status'], 'invalid')
        dump(p / 'run_report.json', {'status': 'success', 'early_stopped': True, 'last_epoch': 3,
                                     'early_stopping': {**stop, 'epochs_without_improvement': 1}})
        self.assertEqual(rec.inspect(p, self.root, verify_manifest=False)['status'], 'invalid')

    def test_recorder_catalog_idempotent(self):
        make_run(self.root)
        path = self.root / 'research_index/catalog.json'
        rec.main(['catalog', '--repo-root', str(self.root), '--out', str(path)])
        old = path.read_bytes()
        rec.main(['catalog', '--repo-root', str(self.root), '--out', str(path)])
        self.assertEqual(old, path.read_bytes())

    def test_analyzer_two_seeds_never_conclude_three_seed_task(self):
        for seed in (42, 43, 44):
            make_run(self.root, exp='A6', seed=seed, ap=0.49+seed*0.0001, dated=True)
        for seed in (42, 43):
            make_run(self.root, exp='C1', seed=seed, ap=0.50+seed*0.0001, base='A6')
        result = ana.generate_evidence(self.root, 'C1', 'A6', [42, 43, 44], 'best', {}, 0.56)
        self.assertEqual(result['status'], 'partial_missing_or_ambiguous_runs')
        self.assertEqual(result['missing_seeds'], [44])
        self.assertEqual(result['predefined_threshold']['assessment'], 'not_assessed')
        self.assertAlmostEqual(result['summary']['ap50_95']['paired_delta']['mean'], 0.01)

    def test_analyzer_complete_and_weight_explicit(self):
        for seed in (42, 43, 44):
            make_run(self.root, exp='A6', seed=seed, ap=0.49, dated=True)
            make_run(self.root, exp='C1', seed=seed, ap=0.502, base='A6')
        result = ana.generate_evidence(self.root, 'C1', 'A6', [42, 43, 44], 'best', {}, 0.56)
        self.assertEqual(result['status'], 'ready_for_scientific_review')
        self.assertEqual(result['predefined_threshold']['assessment'], 'threshold_met')
        self.assertAlmostEqual(result['summary']['ap50_95']['paired_delta']['mean'], 0.012)
        # last checkpoint stays its own source and never silently switches to best
        last = ana.generate_evidence(self.root, 'C1', 'A6', [42, 43, 44], 'last', {}, None)
        self.assertAlmostEqual(last['per_seed'][0]['candidate']['ap50_95'], 0.482)

    def test_duplicate_archive_conflict_requires_source_map(self):
        base = make_run(self.root, exp='A6', seed=42, dated=True)
        make_run(self.root, exp='C1', seed=42, ap=0.51, base='A6')
        dup = self.root / 'results/runs/rtdetr_vs_yolo26/A6_s42'
        shutil.copytree(base, dup)
        m = json.loads((dup / 'eval/best_metrics.json').read_text())
        m['ap50_95'] = 0.42
        dump(dup / 'eval/best_metrics.json', m)
        result = ana.generate_evidence(self.root, 'C1', 'A6', [42], 'best', {}, None)
        self.assertTrue(result['source_problems'])
        self.assertFalse(result['paired_seeds'])
        chosen = {'A6_s42': 'results/rtdetr_vs_yolo26_2026-10-06/runs/A6_s42'}
        result = ana.generate_evidence(self.root, 'C1', 'A6', [42], 'best', chosen, None)
        self.assertEqual(result['paired_seeds'], [42])

    def test_equivalent_duplicate_archive_counted_once(self):
        for seed in (42, 43, 44):
            make_run(self.root, exp='A6', seed=seed, ap=0.49, dated=True)
            make_run(self.root, exp='C1', seed=seed, ap=0.50, base='A6')
        old = self.root / 'results/rtdetr_vs_yolo26_2026-10-06/runs/A6_s42'
        shutil.copytree(old, self.root / 'results/runs/rtdetr_vs_yolo26/A6_s42')
        evidence = ana.generate_evidence(self.root, 'C1', 'A6', [42, 43, 44], 'best', {}, None)
        self.assertEqual(evidence['status'], 'ready_for_scientific_review')
        self.assertEqual(len(evidence['paired_seeds']), 3)

    def test_incomplete_epoch_history_is_partial(self):
        p = make_run(self.root)
        lines = (p / 'metrics.jsonl').read_text().splitlines()
        (p / 'metrics.jsonl').write_text('\n'.join([lines[0], lines[2]])+'\n')
        # SHA list is now outdated, so with hash validation skipped it is a partial run.
        record = rec.inspect(p, self.root, verify_manifest=False)
        self.assertEqual(record['status'], 'partial')
        self.assertTrue(any('epoch' in w for w in record['warnings']))

    def test_eval_fingerprint_mismatch_is_blocker(self):
        make_run(self.root, exp='A6', seed=42, ap=0.49)
        cand = make_run(self.root, exp='C1', seed=42, ap=0.50, base='A6')
        j = json.loads((cand / 'eval/best_metrics.json').read_text())
        j['annotations_sha256'] = 'changed'
        dump(cand / 'eval/best_metrics.json', j)
        result = ana.generate_evidence(self.root, 'C1', 'A6', [42], 'best', {}, None)
        self.assertEqual(result['status'], 'blocked_protocol_mismatch')
        self.assertTrue(result['evaluation_protocol_blockers'])

    def test_metric_percent_is_not_accepted_as_proportion(self):
        p = make_run(self.root)
        j = json.loads((p / 'eval/best_metrics.json').read_text())
        j['ap50_95'] = 50.4
        dump(p / 'eval/best_metrics.json', j)
        r = rec.inspect(p, self.root)
        self.assertEqual(r['status'], 'invalid')
        self.assertTrue(any('0–1' in e for e in r['errors']))

    def test_recorder_reads_dfine_layout(self):
        p = make_dfine_run(self.root)
        r = rec.inspect(p, self.root)
        self.assertEqual(r['status'], 'complete', (r['errors'], r['warnings']))
        self.assertEqual(r['archive_layout'], 'dfine_weld')
        self.assertEqual((r['training']['best_epoch'], r['training']['last_epoch_seen']), (2, 3))
        self.assertEqual(r['provenance']['execution_code_commit'], 'def456')

    def test_recorder_dfine_best_epoch_mismatch_is_invalid(self):
        p = make_dfine_run(self.root)
        dump(p / 'training_validation.json', {'passed': True, 'epochs_completed': 3, 'best_epoch_one_based': 3})
        self.assertEqual(rec.inspect(p, self.root)['status'], 'invalid')

    def test_analyzer_reads_dfine_single_seed(self):
        make_run(self.root, exp='A6', seed=42, ap=0.4971, dated=True)
        write_record(self.root, make_dfine_run(self.root))
        result = ana.generate_evidence(self.root, 'D2', 'A6', [42], 'best', {}, None)
        self.assertEqual(result['status'], 'ready_for_scientific_review', result['evidence_gaps'])
        self.assertAlmostEqual(result['summary']['ap50_95']['paired_delta']['mean'], 0.0027)

    def test_analyzer_requires_codex_record(self):
        make_run(self.root, exp='A6', seed=42, ap=0.49)
        make_run(self.root, exp='C1', seed=42, ap=0.50, base='A6', record=False)
        result = ana.generate_evidence(self.root, 'C1', 'A6', [42], 'best', {}, None)
        self.assertEqual(result['status'], 'needs_provenance_review')
        self.assertFalse(result['codex_records']['C1_s42']['found'])

    def test_analyzer_stops_on_invalid_codex_record(self):
        make_run(self.root, exp='A6', seed=42, ap=0.49)
        cand = make_run(self.root, exp='C1', seed=42, ap=0.50, base='A6')
        dump(cand / 'best_validation_provenance.json', {'epoch': 1, 'seed': 42})
        write_record(self.root, cand)
        result = ana.generate_evidence(self.root, 'C1', 'A6', [42], 'best', {}, None)
        self.assertEqual(result['status'], 'blocked_protocol_mismatch')
        self.assertEqual(result['codex_records']['C1_s42']['status'], 'invalid')

    def test_analyzer_flags_stale_codex_record(self):
        make_run(self.root, exp='A6', seed=42, ap=0.49)
        cand = make_run(self.root, exp='C1', seed=42, ap=0.50, base='A6')
        j = json.loads((cand / 'eval/best_metrics.json').read_text())
        j['ap75'] = 0.4
        dump(cand / 'eval/best_metrics.json', j)
        result = ana.generate_evidence(self.root, 'C1', 'A6', [42], 'best', {}, None)
        self.assertEqual(result['status'], 'needs_provenance_review')
        self.assertFalse(result['codex_records']['C1_s42']['matches_archive'])


if __name__ == '__main__':
    unittest.main()

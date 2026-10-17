#!/usr/bin/env python3
"""Build derived historical archive inventories without changing results or skills.

The original skill catalog remains the authoritative unmodified parser output.
This report adds source-byte verification, explicit parser limitations, and a
conservative contract review. It never ranks runs or chooses between conflicts.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import subprocess
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'research_index'
SOURCE = '913b7c811538b97a0d6a3ab10785ab9f02b1c273'
RESULTS_MAIN = SOURCE
CLASSES = ('overlap', 'porosity', 'slag', 'spatter', 'undercut', 'weld')


def read(path):
    return json.loads(path.read_text(encoding='utf-8')) if path.is_file() else None


def git_tree(ref):
    data = subprocess.check_output(['git', 'ls-tree', '-r', '-z', ref], cwd=ROOT)
    result = {}
    for row in data.split(b'\0'):
        if row:
            meta, path = row.split(b'\t', 1)
            mode, kind, sha = meta.decode('ascii').split()
            if kind == 'blob':
                result[path.decode('utf-8')] = sha
    return result


def file_hash(path):
    data = path.read_bytes()
    return {'sha256': hashlib.sha256(data).hexdigest(),
            'git_blob_sha': hashlib.sha1(b'blob ' + str(len(data)).encode() + b'\0' + data).hexdigest(),
            'bytes': len(data)}


def kind(name):
    if name == 'runs' or name == 'rtdetr_vs_yolo26_2026-10-06':
        return '训练与统一评估'
    if name.startswith('yolo_controls_'):
        return 'YOLO 300轮对照'
    if name.startswith('yolo_diagnostics_'):
        return 'YOLO诊断评估'
    if 'quant' in name:
        return '量化与推理后端'
    if 'size_probe' in name:
        return '推理分辨率探测'
    if name.startswith('dfine_weld_'):
        return 'D-FINE汇总与恢复记录'
    if 'c1_mal' in name:
        return 'C1两种子阶段归档'
    if name.startswith('server_health_'):
        return '硬件诊断'
    if name == 'handoff':
        return '任务交接'
    if name == 'improvements':
        return '改进实验台账与看板'
    if name.startswith('weld_only_'):
        return '旧焊缝实验汇总'
    if any(x in name for x in ('cases', 'errors', 'iou')):
        return '案例与错误分析'
    return '实验总结与选型报告'


def normalized_record_name(record, canonical):
    run_id = record['run_id']
    if canonical[run_id]['source_directory'] != record['source_directory']:
        suffix = hashlib.sha256(record['source_directory'].encode()).hexdigest()[:10]
        return f'archive_records/{run_id}__{suffix}.json'
    return f'records/{run_id}.json'


def csv_evidence(path):
    if not path.is_file():
        return None
    with path.open(encoding='utf-8-sig', newline='') as fp:
        reader = csv.DictReader(fp)
        rows = list(reader)
        fields = reader.fieldnames or []
    epoch_key = next((x for x in fields if x.strip() == 'epoch'), None)
    epochs = []
    if epoch_key:
        for row in rows:
            value = row.get(epoch_key, '').strip()
            try:
                number = float(value)
                if number.is_integer():
                    epochs.append(int(number))
            except ValueError:
                continue
    maximum = max(epochs, default=None)
    return {'source': path.relative_to(ROOT).as_posix(), 'rows': len(rows),
            'first_epoch': min(epochs, default=None), 'last_epoch': maximum,
            'duplicate_epochs': sorted(e for e, n in Counter(epochs).items() if n > 1),
            'missing_epochs_from_1': sorted(set(range(1, maximum + 1)) - set(epochs)) if maximum else [],
            'note': '原生CSV事实；不替代当前recorder要求的metrics.jsonl，不据此改写skill状态'}


def review_record(record, record_name):
    path = ROOT / record['source_directory']
    limitations = []
    reasons = list(record['errors'])
    manifest = record['archive_manifest_validation']
    if manifest.get('file_sha256_checked', 0) == 0:
        reasons.append('原始autogit清单缺失或未包含逐文件SHA256；当前Git内容校验不能补造历史证明')
    if not record['provenance']['execution_code_commit']:
        reasons.append('标准解析器未取得执行代码commit')
    if not record['provenance']['dataset_fingerprint']:
        reasons.append('标准解析器未取得训练/验证数据指纹')
    if not record['provenance']['checkpoint_best_sha256']:
        reasons.append('标准记录缺少best权重SHA证明')
    if record['model']['family'] == 'yolo':
        limitations.append('YOLO原生results.csv/args.yaml未被当前训练字段解析器读取')
    for weight in ('best', 'last'):
        ev = record['evaluation'][weight]
        if not ev:
            reasons.append(f'缺少{weight}正式评估')
            continue
        for key in ('ap50_95', 'ap50', 'ap75', 'ar100', 'ar50_100'):
            if ev.get(key) is None:
                reasons.append(f'{weight}缺少{key}')
        if not ev.get('annotations_sha256') or not ev.get('split_fingerprint'):
            reasons.append(f'{weight}数据绑定证明不全')
        if any(ev['per_class_ap50_95'].get(c) is None for c in CLASSES):
            reasons.append(f'{weight}六类AP未齐全')
    if record['status'] != 'complete':
        reasons.append('当前recorder训练/评估证明未达到complete；详见原始warnings')
    status = 'invalid' if record['errors'] else ('partial' if reasons or limitations else 'complete')
    report = read(path / 'run_report.json') or {}
    resource = {k: report[k] for k in ('status', 'resumed_from', 'elapsed_seconds', 'peak_allocated_mib',
                                     'peak_reserved_mib', 'epochs_completed', 'best_epoch') if k in report}
    if resource:
        resource['source'] = (path / 'run_report.json').relative_to(ROOT).as_posix()
        resource['scope_note'] = '保持run_report原字段；存在resumed_from时elapsed_seconds为该记录的恢复段，未推算累计耗时或全程峰值'
    native = [p.relative_to(ROOT).as_posix() for p in (
        path / 'args.yaml', path / 'configuration.yml', path / 'execution.json',
        path / 'training_validation.json', path / 'log.txt') if p.is_file()]
    return {'run_id': record['run_id'], 'source_directory': record['source_directory'],
            'record_path': record_name, 'skill_status': record['status'],
            'contract_review_status': status, 'contract_review_reasons': sorted(set(reasons)),
            'parser_limitations': limitations, 'skill_warnings': record['warnings'],
            'native_evidence_paths': native, 'native_csv_evidence': csv_evidence(path / 'results.csv'),
            'run_report_observations': resource or None}


def md_value(value):
    return '—' if value is None else f'{value * 100:.4f}'


def build():
    tree = git_tree(SOURCE)
    main_tree = git_tree(RESULTS_MAIN)
    result_entries = {p: s for p, s in tree.items() if p.startswith('results/')}
    if result_entries != {p: s for p, s in main_tree.items() if p.startswith('results/')}:
        raise RuntimeError('Skill/source branch results differ from captured main')
    actual_paths = {p.relative_to(ROOT).as_posix() for p in (ROOT / 'results').rglob('*') if p.is_file()}
    if actual_paths != set(result_entries):
        raise RuntimeError('Historical result file set changed')
    files = {}
    for rel, expected in sorted(result_entries.items()):
        item = file_hash(ROOT / rel)
        if item['git_blob_sha'] != expected:
            raise RuntimeError('Historical result bytes changed: ' + rel)
        files[rel] = item
    source_paths = [p for p in tree if p == 'AGENTS.md' or p.startswith('.agents/skills/paper-experiment-recorder/')]
    sources = {}
    for rel in sorted(source_paths):
        item = file_hash(ROOT / rel)
        if item['git_blob_sha'] != tree[rel]:
            raise RuntimeError('Skill/instruction bytes changed: ' + rel)
        sources[rel] = item
    catalog = read(OUT / 'experiment_catalog.json')
    records = catalog['records']
    counts = Counter(r['run_id'] for r in records)
    grouped = defaultdict(list)
    for record in records:
        grouped[record['run_id']].append(record)
    canonical = {}
    for run_id, candidates in sorted(grouped.items()):
        parent_path = f'research_index/records/{run_id}.json'
        official_shas = {tuple(c['source_files'].get(f'eval/{w}_metrics.json', {}).get('sha256')
                               for w in ('best', 'last')) for c in candidates}
        if len(candidates) > 1 and len(official_shas) > 1:
            raise RuntimeError('Non-equivalent records need explicit source selection: ' + run_id)
        if parent_path in tree:
            parent_record = json.loads(subprocess.check_output(['git', 'show', f'{SOURCE}:{parent_path}'], cwd=ROOT))
            selected = parent_record['source_directory']
            reason = '保留读取快照中既有标准记录的来源目录'
            if selected not in {c['source_directory'] for c in candidates}:
                raise RuntimeError('Existing canonical source is not in catalog: ' + run_id)
        else:
            selected = min(c['source_directory'] for c in candidates)
            reason = '唯一档案' if len(candidates) == 1 else 'best/last评估SHA完全相同的等价副本按路径字典序提供稳定入口；未按AP选优'
        canonical[run_id] = {'source_directory': selected, 'selection_rule': reason,
                             'all_source_directories': sorted(c['source_directory'] for c in candidates),
                             'official_evals_byte_identical': len(official_shas) == 1,
                             'manual_selection_required': False}
    reviews = []
    outputs = {}
    for record in records:
        name = normalized_record_name(record, canonical)
        outputs[name] = record
        reviews.append(review_record(record, name))
    groups = []
    for name in sorted({p.split('/')[1] for p in files}):
        prefix = f'results/{name}/'
        subset = [p for p in files if p.startswith(prefix)]
        docs = [p for p in subset if Path(p).suffix.lower() == '.md' and Path(p).name != 'console.log']
        groups.append({'directory': f'results/{name}', 'category': kind(name), 'files': len(subset),
                       'bytes': sum(files[p]['bytes'] for p in subset), 'entry_documents': docs})
    evaluation_inventory = []
    catalog_evals = {r['source_directory'] + f'/eval/{w}_metrics.json' for r in records for w in ('best', 'last')}
    for rel in sorted(files):
        if not rel.endswith('_metrics.json'):
            continue
        obj = read(ROOT / rel)
        if not isinstance(obj, dict):
            continue
        metrics = {k: obj[k] for k in ('ap50_95', 'ap50', 'ap75', 'ar100', 'ar50_100') if k in obj}
        if not metrics:
            continue
        bad = [k for k, v in metrics.items() if v is not None and
               (isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or not 0 <= v <= 1)]
        evaluation_inventory.append({'source': rel, 'category': kind(rel.split('/')[1]),
            'in_skill_catalog': rel in catalog_evals, 'metrics': metrics,
            'images': obj.get('images'), 'annotations_sha256': obj.get('annotations_sha256'),
            'split_fingerprint': obj.get('split_fingerprint'), 'settings': obj.get('settings'),
            'metric_range_errors': bad, 'sha256': files[rel]['sha256']})
    snapshot = {'schema_version': 'detr1-history-source/v1', 'results_main_commit': RESULTS_MAIN,
                'skill_source_commit': SOURCE, 'result_files_verified': len(files),
                'historical_results_unchanged': True, 'source_files': sources,
                'coverage': '固定Git提交中已归档的results；未扫描服务器未发布outputs或本地未发布产物',
                'source_commits_note': '这两个commit标识本次读取快照，不替代每次实验的执行代码commit',
                'catalog_sha256': file_hash(OUT / 'experiment_catalog.json')['sha256']}
    validation = {'schema_version': 'detr1-history-review/v1', 'skill_counts': catalog['counts'],
                  'contract_review_counts': dict(Counter(r['contract_review_status'] for r in reviews)),
                  'run_archive_paths': len(records), 'unique_run_ids': len(counts),
                  'canonical_record_count': len(canonical),
                  'duplicate_groups': catalog['duplicates'], 'records': reviews,
                  'c1_task': {'archived_seed_ids': sorted({r['seed'] for r in records if r['experiment_id'] == 'C1'}),
                              'seed44_archived': any(r['run_id'] == 'C1_s44' for r in records),
                              'three_seed_task_complete': False,
                              'note': '当前仅有42/43归档；不由缺少44档案推断服务器最新状态'},
                  'limitations': ['当前complete判定不强制原始逐文件SHA清单；因此另列严格合同复核，保留原始catalog不改写',
                                  '当前Git blob SHA匹配证明快照一致性，不补造训练时原始manifest',
                                  '当前recorder已支持D-FINE的log.txt、execution.json、training_validation.json；YOLO CSV仍只列原路径及直接事实，不强行转换',
                                  '同验证集选best不等于独立测试集；AR@100不等于固定置信度Recall',
                                  'FLOPs/FPS/延迟未在本次测量；不从硬件配置推算',
                                  '本次整理不作提升结论、不启动训练、不改变暂停状态']}
    outputs['archive_inventory.json'] = {'schema_version': 'detr1-history-inventory/v1',
                                        'groups': groups, 'files': files}
    outputs['evaluation_inventory.json'] = {'schema_version': 'detr1-history-evaluations/v1',
                                           'count': len(evaluation_inventory), 'evaluations': evaluation_inventory}
    outputs['validation_report.json'] = validation
    outputs['source_snapshot.json'] = snapshot
    outputs['canonical_sources.json'] = {'schema_version': 'detr1-canonical-record-sources/v1', 'runs': canonical}
    lines = ['# 历史实验归档索引', '', '本目录按 `paper-experiment-recorder` 整理，全部数字取自原始归档；`results/` 保持原字节。', '',
        f'- 结果快照：`{RESULTS_MAIN}`；skill：`{SOURCE}`。',
        f'- 范围：{len(groups)} 个顶层归档目录、{len(files)} 个文件；{len(records)} 份运行档案，涉及 {len(counts)} 个不同运行ID（不是独立种子数）。',
        f'- 标准交接记录：`records/<run_id>.json` 共{len(canonical)}份；等价备份的另外{len(records)-len(canonical)}份路径记录保留于`archive_records/`。',
        f'- skill 状态：`{json.dumps(catalog["counts"], ensure_ascii=False, sort_keys=True)}`。',
        f'- 严格合同复核：`{json.dumps(validation["contract_review_counts"], ensure_ascii=False, sort_keys=True)}`。',
        f'- {len(catalog["duplicates"])} 组重复档案；当前各组 best/last 正式评估字节一致，重复副本不增加独立样本。',
        f'- 收录 {len(evaluation_inventory)} 份含 AP/AR 的评估JSON；其中 {sum(e["in_skill_catalog"] for e in evaluation_inventory)} 份属于上述运行档案，其余为分辨率或诊断等评估。文件数含备份，不代表独立实验数。', '',
        '## 入口', '', '- [skill 原始全局索引](experiment_catalog.json)',
        '- [合同复核、缺失项与解析器限制](validation_report.json)',
        '- [全部文件及 SHA256/Git blob 清单](archive_inventory.json)',
        '- [包含诊断与分辨率探测的评估清单](evaluation_inventory.json)',
        '- [读取快照及 skill 来源](source_snapshot.json)', '',
        '- [标准交接记录与等价备份的来源映射](canonical_sources.json)', '',
        '## 阅读口径', '',
        '- `complete/partial/invalid` 原样来自 skill，不能把程序退出码 0 当成所有实验完整。',
        '- 旧档案缺少原始逐文件 SHA 清单时，即使 recorder 标为 complete，严格复核仍为 partial；当前 Git 快照校验不能补造历史清单。',
        '- 当前recorder已支持D-FINE的log.txt、execution.json和training_validation.json。YOLO使用results.csv/args.yaml，当前训练解析器未读取这些字段，partial不等于训练失败。',
        '- best/last 取自对应统一评估JSON，表中显示百分数（原JSON保持0–1）。训练曲线用于轮次核对，不覆盖独立重载评估。',
        '- C1 当前归档仅 seed42/43；没有把 seed44 或整个三种子任务标为完成。',
        '- 资源消耗保留 run_report 的原字段和来源；恢复段耗时/显存不能冒充全程累计值。',
        '- 本次范围是仓库已发布档案。服务器未发布 outputs、权重可读性和未归档运行不在本次核验范围。', '',
        '## 运行档案总表', '', '| 运行 | 原始目录 / 标准记录 | skill / 合同复核 | best AP50:95 (%) | last AP50:95 (%) | best轮 / 最后轮 |',
        '|---|---|---|---:|---:|---|']
    for record, review in zip(records, reviews):
        best, last = (record['evaluation'][w] or {} for w in ('best', 'last'))
        tr = record['training']
        lines.append(f'| {record["run_id"]} | [{record["source_directory"]}](../{record["source_directory"]}) · [JSON]({review["record_path"]}) | '
                     f'{record["status"]} / {review["contract_review_status"]} | {md_value(best.get("ap50_95"))} | {md_value(last.get("ap50_95"))} | '
                     f'{tr["best_epoch"] if tr["best_epoch"] is not None else "—"} / {tr["last_epoch_seen"] if tr["last_epoch_seen"] is not None else "—"} |')
    lines += ['', '## 其他分析与历史汇总入口', '', '| 目录 | 内容 | 文件数 | 说明入口 |', '|---|---|---:|---|']
    for group in groups:
        docs = group['entry_documents']
        preferred = [p for p in docs if Path(p).name.lower() in ('readme.md', 'report.md', 'final_comparison.md', 'final_summary.md', 'quant_table.md')]
        links = '、'.join(f'[{Path(p).name}](../{p})' for p in (preferred or docs)[:4]) or '见全文件清单'
        lines.append(f'| [{group["directory"]}](../{group["directory"]}) | {group["category"]} | {group["files"]} | {links} |')
    lines += ['', '## 重复与待补项', '']
    for dup in catalog['duplicates']:
        state = '正式best/last字节一致' if dup['identical_official_evals'] else '需人工选择，未自动选优'
        lines.append(f'- `{dup["run_id"]}`：{state}；' + '、'.join(f'[{p}](../{p})' for p in dup['source_directories']) + '。')
    downgraded = sum(r['skill_status'] == 'complete' and r['contract_review_status'] == 'partial' for r in reviews)
    lines += ['', f'- recorder标为complete的{downgraded}份旧档案没有可核验的原始逐文件SHA清单；保留原档案并标注复核限制。',
              '- YOLO 的原生CSV轮次事实和 D-FINE 原生证明路径已写入 validation_report.json，不补造 config.json/metrics.jsonl。',
              '- 缺失执行commit、数据绑定、权重证明等逐项见各记录的 contract_review_reasons；不静默合并或改写。', '',
              '## 重建', '', '```bash',
              'python3 .agents/skills/paper-experiment-recorder/scripts/record_experiment.py catalog --repo-root . --out research_index/experiment_catalog.json',
              'python3 research_index/build_history_review.py',
              'python3 research_index/build_history_review.py --check', '```', '',
              '重建固定针对本页所列快照。追加新实验时先更新读取快照再重建；历史目录仍保持原样。', '']
    outputs['README.md'] = '\n'.join(lines)
    return outputs


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--check', action='store_true', help='只核对派生文件和源文件，不写入')
    args = ap.parse_args()
    outputs = build()
    changed = []
    for rel, value in outputs.items():
        dest = OUT / rel
        content = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + '\n'
        if not dest.is_file() or dest.read_text(encoding='utf-8') != content:
            changed.append(rel)
            if not args.check:
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_text(content, encoding='utf-8')
    print(json.dumps({'mode': 'check' if args.check else 'build', 'derived_files': len(outputs),
                      'changed': changed, 'historical_results_unchanged': True}, ensure_ascii=False))
    return 1 if args.check and changed else 0


if __name__ == '__main__':
    raise SystemExit(main())

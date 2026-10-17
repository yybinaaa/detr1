#!/usr/bin/env python3
"""Deterministic evidence pack for Claude Code: paired seed comparisons from detr1 archives.

Does not run training, change original results, or post issues. Python >=3.9 stdlib only.
Usage: python .../analyze_experiments.py --repo-root . --baseline A6 --candidate C1 \
  --seeds 42 --weights best --out-dir research_reviews/drafts/C1_vs_A6_best
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path

SCHEMA = "detr1-analysis-evidence/v1"
RECORDS_DIR = "research_index/records"  # written by Codex: record_experiment.py inspect <run> --out <dir>/<run_id>.json
CORE = ("ap50_95", "ap50", "ap75", "ar100", "ar50_100")
CLASSES = ("overlap", "porosity", "slag", "spatter", "undercut", "weld")
METRICS_KEYS = CORE + ("ap_s_1280",)
COMPARE_EVAL_SETTINGS = (
    "evaluator", "score_threshold", "max_detections_per_image", "coco_summary_max_dets",
    "coordinates", "area", "metric_units", "overall_aggregation", "ap50_95", "ap50", "ar100", "ar50_100",
)
TRAIN_CONTROLS = ("size", "epochs", "lr", "lr_backbone", "lr_drop", "weight_decay", "batch_size",
                  "effective_batch_size", "ema_decay", "initialization", "early_stop_patience")
PLANNED_CONTROLS = ("augment", "resize", "weights_sha256")


def read_json(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, UnicodeError) as e:
        raise ValueError(f"无法读取 {path}: {e}") from e


def sha256(path: Path):
    d = hashlib.sha256()
    with path.open("rb") as f:
        for part in iter(lambda: f.read(1024 * 1024), b""):
            d.update(part)
    return d.hexdigest()


def safe_float(obj, key: str):
    v = obj.get(key)
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or not 0 <= v <= 1:
        raise ValueError(f"{key} 非 0–1 的有效比例: {v!r}")
    return float(v)


def candidates(repo_root: Path, exp: str, seed: int):
    result_root = repo_root / "results"
    if not result_root.is_dir():
        return []
    # Historical A6 lives under a dated results/.../runs/, C1 under results/runs/rtdetr_vs_yolo26/,
    # D-FINE under results/runs/dfine_weld/ (same unified eval JSON, no comparison_run.json/config.json).
    paths = [p for p in result_root.rglob(f"{exp}_s{seed}") if p.is_dir() and p.name == f"{exp}_s{seed}" and
             p.parent.name in ("runs", "rtdetr_vs_yolo26", "dfine_weld")]
    return sorted(set(paths))


def normalized_eval(path: Path):
    j = read_json(path)
    if not isinstance(j, dict):
        raise ValueError(f"评估指标必须是 JSON 对象: {path}")
    vals = {k: safe_float(j, k) for k in ("ap50_95", "ap50")}
    for k in CORE:
        if k not in vals:
            vals[k] = safe_float(j, k) if j.get(k) is not None else None
    small = (j.get("size_ap_1280") or {}).get("small")
    vals["ap_s_1280"] = None if small is None else safe_float({"small": small}, "small")
    per_class = {}
    for label in CLASSES:
        item = (j.get("per_class") or {}).get(label)
        if isinstance(item, dict) and item.get("ap50_95") is not None:
            per_class[label] = safe_float(item, "ap50_95")
        else:
            per_class[label] = None
    val_images = j.get("images")
    if not isinstance(val_images, int) or val_images <= 0:
        raise ValueError(f"无效验证图像数量: {val_images!r} ({path})")
    return {"metrics": vals, "per_class_ap50_95": per_class,
            "images": val_images, "annotations_sha256": j.get("annotations_sha256"),
            "split_fingerprint": j.get("split_fingerprint") or {},
            "size_definition": (j.get("size_ap_1280") or {}).get("definition"),
            "settings": j.get("settings") or {}}


def load_run(path: Path, weight: str, repo_root: Path):
    archive = path / "eval" / f"{weight}_metrics.json"
    if not archive.is_file():
        raise ValueError(f"缺少正式 {weight} 评估文件: {archive}")
    ev = normalized_eval(archive)
    comp = read_json(path / "comparison_run.json") if (path / "comparison_run.json").is_file() else {}
    config = read_json(path / "config.json") if (path / "config.json").is_file() else {}
    exp = comp.get("experiment") or {}
    # D-FINE archives (results/runs/dfine_weld/) carry execution.json + training_validation.json instead.
    dfine = (path / "execution.json").is_file() and not (path / "comparison_run.json").is_file()
    execution = read_json(path / "execution.json") if dfine else {}
    train_val = read_json(path / "training_validation.json") if dfine and (path / "training_validation.json").is_file() else {}
    epoch = None
    if dfine:
        epoch = train_val.get("best_epoch_one_based") if weight == "best" else train_val.get("epochs_completed")
    best_prov = path / "best_validation_provenance.json"
    if weight == "best" and best_prov.is_file():
        epoch = read_json(best_prov).get("epoch")
    if weight == "last":
        epoch = config.get("epochs")
    # Log can establish best epoch if the separate provenance file is absent (older archives).
    if epoch is None and (path / "metrics.jsonl").is_file():
        try:
            with (path / "metrics.jsonl").open(encoding="utf-8") as fp:
                data = [json.loads(line) for line in fp if line.strip()]
            if weight == "last" and data:
                epoch = max(row.get("epoch", 0) for row in data)
            if weight == "best" and data:
                epochs = [(row.get("epoch"), (row.get("coco_metrics") or [None])[0]) for row in data]
                epochs = [(e, m) for e, m in epochs if isinstance(e, int) and isinstance(m, (int, float))]
                if epochs:
                    epoch = max(epochs, key=lambda t: t[1])[0]
        except (ValueError, UnicodeError):
            pass
    return {
        "archive": path.relative_to(repo_root).as_posix(),
        "metric_sha256": sha256(archive),
        "metrics": ev["metrics"], "per_class_ap50_95": ev["per_class_ap50_95"],
        "evaluation": {k: ev[k] for k in ("images", "annotations_sha256", "split_fingerprint", "size_definition", "settings")},
        "experiment_info": {"id": exp.get("id"), "base": exp.get("base"), "change": exp.get("change"),
                            "title": exp.get("title"), "augment": exp.get("augment"),
                            "resize": exp.get("resize"), "weights_sha256": exp.get("weights_sha256")},
        "training": {k: config.get(k) for k in TRAIN_CONTROLS},
        "training_code_commit": (comp.get("environment") or {}).get("repo_commit") or execution.get("execution_code_commit"),
        "epoch": epoch,
        "warnings": [] if dfine else [f"缺失 {p.name}" for p in (path / "comparison_run.json", path / "config.json") if not p.is_file()],
    }


def resolve_run(repo_root: Path, exp: str, seed: int, weight: str, source_map: dict):
    key = f"{exp}_s{seed}"
    if key in source_map:
        requested = (repo_root / source_map[key]).resolve()
        if not requested.is_relative_to(repo_root.resolve()) or requested.name != key or not requested.is_dir():
            return None, {"run": key, "issue": "指定的归档目录不合法", "path": source_map[key]}
        return load_run(requested, weight, repo_root), None
    pool = candidates(repo_root, exp, seed)
    if not pool:
        return None, {"run": key, "issue": "未找到任何归档"}
    valid = []
    for path in pool:
        try:
            valid.append(load_run(path, weight, repo_root))
        except ValueError:
            continue
    if not valid:
        return None, {"run": key, "issue": f"存在目录，但没有合法的 {weight} 评估"}
    distinct = {v["metric_sha256"] for v in valid}
    if len(distinct) > 1:
        # JSONs may differ in non-metric metadata but APs agree. Never silently choose a provenance.
        return None, {"run": key, "issue": "多个归档的正式评估文件不一致，必须明确来源",
                      "paths": [v["archive"] for v in valid]}
    valid.sort(key=lambda v: (len(v["warnings"]), -len(v["evaluation"]["split_fingerprint"]), len(v["archive"])))
    chosen = valid[0]
    if len(valid) > 1:
        chosen["warnings"].append("有多个等价评估归档，已按资料完整度选择；来源列表请核对")
        chosen["equivalent_archives"] = [v["archive"] for v in valid]
    return chosen, None


def comparer(a, b):
    """a=baseline b=candidate. Output blockers and advisory differences."""
    blocking, controls, warnings = [], [], []
    aa, bb = a["evaluation"], b["evaluation"]
    for key in ("images", "annotations_sha256", "size_definition"):
        av, bv = aa.get(key), bb.get(key)
        if av is None or bv is None:
            warnings.append(f"无法确认评估 {key} 完全相同：有一方缺失")
        elif av != bv:
            blocking.append(f"评估协议 {key} 不同：{av!r} → {bv!r}")
    da, db = aa["split_fingerprint"], bb["split_fingerprint"]
    if not da or not db:
        warnings.append("至少一方缺少完整数据划分指纹；仅能检查标注哈希")
    elif da != db:
        blocking.append("训练/验证划分指纹不同，不能直接归因模型改动")
    for key in COMPARE_EVAL_SETTINGS:
        av, bv = aa["settings"].get(key), bb["settings"].get(key)
        if av is None or bv is None:
            warnings.append(f"正式评估字段未同时给出：settings.{key}")
        elif av != bv:
            blocking.append(f"正式评估 settings.{key} 不同：{av!r} → {bv!r}")
    for key in TRAIN_CONTROLS:
        av, bv = a["training"].get(key), b["training"].get(key)
        if av is not None and bv is not None and av != bv:
            controls.append({"field": f"training.{key}", "baseline": av, "candidate": bv})
    for key in PLANNED_CONTROLS:
        av, bv = a["experiment_info"].get(key), b["experiment_info"].get(key)
        if av is not None and bv is not None and av != bv:
            controls.append({"field": f"experiment.{key}", "baseline": av, "candidate": bv})
    if not a["training_code_commit"] or not b["training_code_commit"]:
        warnings.append("至少一个运行缺少训练代码 commit；需人工核实")
    return blocking, controls, warnings


def agg(nums):
    if not nums:
        return {"n": 0, "mean": None, "std_sample": None}
    return {"n": len(nums), "mean": statistics.mean(nums),
            "std_sample": statistics.stdev(nums) if len(nums) >= 2 else None}


def to_pp(v):
    return None if v is None else 100 * v


def fmt_pct(v):
    return "—" if v is None else f"{v * 100:.3f}"


def fmt_pp(v):
    return "—" if v is None else f"{v * 100:+.3f}"


def check_records(root: Path, records_dir: str, selected: dict, weight: str):
    """Match each selected run against the Codex record for it; a record counts only if it read the same eval file."""
    blockers, gaps, records = [], [], {}
    for label, runs in selected.items():
        for seed, run in sorted(runs.items()):
            rid = f"{label}_s{seed}"
            path = root / records_dir / f"{rid}.json"
            info = {"path": (Path(records_dir) / f"{rid}.json").as_posix(), "found": path.is_file()}
            records[rid] = info
            if not path.is_file():
                gaps.append(f"{rid} 没有 Codex 核对记录 {info['path']}")
                continue
            rec = read_json(path)
            want = ((rec.get("source_files") or {}).get(f"eval/{weight}_metrics.json") or {}).get("sha256")
            info.update(status=rec.get("status"), source_directory=rec.get("source_directory"),
                        matches_archive=want == run["metric_sha256"])
            if not info["matches_archive"]:
                gaps.append(f"{rid} 的 Codex 核对记录与当前归档的 {weight} 评估文件不一致，需重新 inspect")
            elif rec.get("status") == "invalid":
                blockers.append(f"{rid} 的 Codex 核对结果为 invalid：{'；'.join((rec.get('errors') or [])[:3])}")
            elif rec.get("status") != "complete":
                gaps.append(f"{rid} 的 Codex 核对结果为 {rec.get('status')}")
    return blockers, gaps, records


def generate_evidence(root: Path, candidate: str, baseline: str, seeds: list[int], weight: str,
                      source_map: dict, threshold_pp: float | None, threshold_sd_multiple: float | None = None,
                      records_dir: str | None = RECORDS_DIR):
    selected = {baseline: {}, candidate: {}}
    issues = []
    for label in (baseline, candidate):
        for seed in seeds:
            try:
                run, problem = resolve_run(root, label, seed, weight, source_map)
                if problem:
                    issues.append(problem)
                else:
                    selected[label][seed] = run
            except ValueError as e:
                issues.append({"run": f"{label}_s{seed}", "issue": str(e)})
    paired = sorted(set(selected[baseline]) & set(selected[candidate]))
    protocol_blockers, controlled_differences, warnings = [], [], []
    evidence_gaps = []
    seed_rows = []
    for seed in paired:
        base = selected[baseline][seed]
        run = selected[candidate][seed]
        blockers, diffs, cautions = comparer(base, run)
        protocol_blockers.extend([f"seed={seed} {v}" for v in blockers])
        controlled_differences.extend([{"seed": seed, **v} for v in diffs])
        warnings.extend([f"seed={seed} {v}" for v in cautions] + base["warnings"] + run["warnings"])
        if not base["evaluation"].get("split_fingerprint") or not run["evaluation"].get("split_fingerprint"):
            evidence_gaps.append(f"seed={seed} 缺少完整 split_fingerprint")
        if not base.get("training_code_commit") or not run.get("training_code_commit"):
            evidence_gaps.append(f"seed={seed} 缺少训练代码 commit")
        if any(msg.startswith("缺失") for msg in base["warnings"] + run["warnings"]):
            evidence_gaps.append(f"seed={seed} 缺少 comparison_run.json 或 config.json")
        vals = {name: {k: (run["metrics"].get(k) if name == "candidate" else base["metrics"].get(k))
                       for k in METRICS_KEYS} for name in ("baseline", "candidate")}
        diff = {k: run["metrics"][k] - base["metrics"][k] if run["metrics"].get(k) is not None and
                base["metrics"].get(k) is not None else None for k in METRICS_KEYS}
        per_class = {}
        for label in CLASSES:
            bval = base["per_class_ap50_95"].get(label)
            cval = run["per_class_ap50_95"].get(label)
            per_class[label] = {"baseline": bval, "candidate": cval,
                                "delta": cval - bval if bval is not None and cval is not None else None}
        seed_rows.append({"seed": seed, **vals, "paired_delta": diff, "per_class": per_class,
                          "source": {baseline: base["archive"], candidate: run["archive"]},
                          "checkpoint_epoch": {baseline: base["epoch"], candidate: run["epoch"]},
                          "code_commit": {baseline: base["training_code_commit"], candidate: run["training_code_commit"]}})
    stats = {}
    for key in METRICS_KEYS:
        stats[key] = {"baseline": agg([r["baseline"][key] for r in seed_rows if r["baseline"][key] is not None]),
                      "candidate": agg([r["candidate"][key] for r in seed_rows if r["candidate"][key] is not None]),
                      "paired_delta": agg([r["paired_delta"][key] for r in seed_rows if r["paired_delta"][key] is not None])}
    class_stats = {}
    for label in CLASSES:
        class_stats[label] = {k: agg([r["per_class"][label][k] for r in seed_rows
                                     if r["per_class"][label][k] is not None])
                              for k in ("baseline", "candidate", "delta")}
    record_checks = {}
    if records_dir:
        rec_blockers, rec_gaps, record_checks = check_records(
            root, records_dir, {label: {s: selected[label][s] for s in paired} for label in (baseline, candidate)}, weight)
        protocol_blockers.extend(rec_blockers)
        evidence_gaps.extend(rec_gaps)
    missing = sorted(set(seeds) - set(paired))
    complete = not missing and not issues
    baseline_all = agg([selected[baseline][seed]["metrics"]["ap50_95"] for seed in sorted(selected[baseline])])
    baseline_sd_ready = baseline_all["n"] == len(seeds) and len(seeds) >= 3
    if threshold_sd_multiple is not None:
        threshold_pp = (baseline_all["std_sample"] * 100 * threshold_sd_multiple) if baseline_sd_ready else None
    if protocol_blockers:
        status = "blocked_protocol_mismatch"
    elif not complete:
        status = "partial_missing_or_ambiguous_runs"
    elif controlled_differences:
        status = "needs_training_control_review"
    elif evidence_gaps:
        status = "needs_provenance_review"
    else:
        status = "ready_for_scientific_review"
    decision = {"criterion": "predefined_heuristic_not_statistical_significance", "threshold_pp": threshold_pp,
                "threshold_source": (f"{threshold_sd_multiple}x complete baseline sample SD" if threshold_sd_multiple is not None
                                     else "explicit pre-registered threshold" if threshold_pp is not None else "not_supplied"),
                "baseline_sd_pp": None if baseline_all["std_sample"] is None else baseline_all["std_sample"] * 100,
                "baseline_n": baseline_all["n"],
                "assessment": "not_assessed"}
    if threshold_pp is not None and status == "ready_for_scientific_review" and len(paired) >= 3:
        delta_pp = 100 * stats["ap50_95"]["paired_delta"]["mean"]
        decision["assessment"] = "threshold_met" if delta_pp > threshold_pp else "threshold_not_met"
        decision["observed_delta_pp"] = delta_pp
    return {
        "schema_version": SCHEMA,
        "baseline": baseline, "candidate": candidate, "weight_selection": weight,
        "expected_seeds": seeds, "paired_seeds": paired, "missing_seeds": missing,
        "status": status, "source_problems": issues,
        "evaluation_protocol_blockers": sorted(set(protocol_blockers)),
        "training_control_differences": controlled_differences,
        "evidence_gaps": sorted(set(evidence_gaps)),
        "codex_records": record_checks,
        "warnings": sorted(set(warnings)), "per_seed": seed_rows,
        "summary": stats, "per_class_summary": class_stats,
        "predefined_threshold": decision,
        "limitations": ["best 权重由同一验证集的训练曲线选出，报告不是独立测试集性能",
                        "AR@100 是 COCO IoU0.50:0.05:0.95 平均召回，不是固定分数阈值的 Recall",
                        "weld 是合格焊缝，undercut 是咬边缺陷",
                        "多种子样本量有限：均值±样本标准差与阈值规则不能替代显著性或因果证明",
                        "原始结果只读；本文件为派生证据，科学解释和实验方案需 Claude 复核"],
    }


def render_md(payload):
    exp, base = payload["candidate"], payload["baseline"]
    lines = [f"# {exp} 对比 {base}：自动证据汇总（非最终科研结论）", "",
             f"- 权重口径：**{payload['weight_selection']}**（不同口径不得混用）",
             f"- 预定种子：{payload['expected_seeds']}；可成对比较：{payload['paired_seeds']}；缺失：{payload['missing_seeds']}",
             f"- 状态：`{payload['status']}`", "", "## 总体指标", "",
             "| 指标 | Baseline mean ± sample SD (%) | Candidate mean ± sample SD (%) | 配对平均变化 (pp) |",
             "|---|---:|---:|---:|"]
    for k, vals in payload["summary"].items():
        def ms(d):
            return (f"{fmt_pct(d['mean'])} ± {fmt_pct(d['std_sample'])}" if d["mean"] is not None and d["std_sample"] is not None
                    else fmt_pct(d["mean"]))
        lines.append(f"| {k} | {ms(vals['baseline'])} | {ms(vals['candidate'])} | {fmt_pp(vals['paired_delta']['mean'])} |")
    lines.extend(["", "## 逐种子配对结果（mAP50:95）", "",
                  "| Seed | Baseline (%) | Candidate (%) | Δ (pp) | 来源 |",
                  "|---:|---:|---:|---:|---|"])
    for row in payload["per_seed"]:
        sources = "; ".join(f"{k}: `{v}`" for k, v in row["source"].items())
        lines.append(f"| {row['seed']} | {fmt_pct(row['baseline']['ap50_95'])} | {fmt_pct(row['candidate']['ap50_95'])} | {fmt_pp(row['paired_delta']['ap50_95'])} | {sources} |")
    lines.extend(["", "## 六类 AP50:95 配对变化", "", "| 类别 | Baseline 均值 (%) | Candidate 均值 (%) | 配对均值变化 (pp) |", "|---|---:|---:|---:|"])
    for cls, group in payload["per_class_summary"].items():
        lines.append(f"| {cls} | {fmt_pct(group['baseline']['mean'])} | {fmt_pct(group['candidate']['mean'])} | {fmt_pp(group['delta']['mean'])} |")
    lines += ["", "## 风险与完整性", ""]
    if payload["source_problems"]:
        lines += ["### 缺失或歧义"] + [f"- {x['run']}: {x['issue']}" for x in payload["source_problems"]]
    if payload["evaluation_protocol_blockers"]:
        lines += ["### 正式评估协议冲突或 Codex 核对无效"] + [f"- {x}" for x in payload["evaluation_protocol_blockers"]]
    if payload["training_control_differences"]:
        lines += ["### 训练控制变量差异（必须核对是否为预先设计的改动）"] + [
            f"- seed {x['seed']} {x['field']}: {x['baseline']} → {x['candidate']}" for x in payload["training_control_differences"]]
    if payload["evidence_gaps"]:
        lines += ["### 关键来源缺口"] + [f"- {x}" for x in payload["evidence_gaps"]]
    if payload["warnings"]:
        lines += ["### 警告"] + [f"- {x}" for x in payload["warnings"]]
    if not (payload["warnings"] or payload["source_problems"] or payload["evaluation_protocol_blockers"] or payload["training_control_differences"]):
        lines += ["- 未发现自动校验风险。仍需人工检查设计、模型实现和可解释性。"]
    if payload.get("codex_records"):
        lines += ["", "### Codex 核对记录", ""] + [
            f"- {rid}: " + (f"`{r['status']}`" + ("" if r["matches_archive"] else "（与当前归档不一致）")
                            if r["found"] else "缺失") + f"，`{r['path']}`"
            for rid, r in payload["codex_records"].items()]
    decision = payload["predefined_threshold"]
    lines += ["", "## 预定义判断规则", "",
              f"- 阈值：{decision['threshold_pp'] if decision['threshold_pp'] is not None else '无法计算/未提供'} pp",
              f"- 来源：{decision['threshold_source']}；Baseline 共有 {decision['baseline_n']} 个已归档种子",
              f"- 结果：`{decision['assessment']}`（仅预先定义的经验规则，非统计显著性检验）", "",
              "## 研究员待填：机制假设与替代解释", "", "- 有哪些真实证据支持机制？", "- 哪些因素可能造成混杂？", "- 应分析哪几类错误样本？", "",
              "## 下一轮实验草案（待 Claude 起草 / 用户批准）", "", "- 假设与失败预期：待填", "- 唯一受控改动：待填", "- Baseline 与匹配数据版本：待填", "- 种子、训练预算、评估、资源上限：待填", "- 停止条件与验收标准：待填", "- GitHub Issue 文本：待填（**不自动创建 Issue**）", "",
              "## 固定局限", ""]
    lines += [f"- {v}" for v in payload["limitations"]]
    return "\n".join(lines) + "\n"


def atomic(path: Path, text: str):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_file() and path.read_text(encoding="utf-8") == text:
        return False
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)
    return True


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo-root", default=".")
    p.add_argument("--baseline", required=True, help="基线实验ID，例如 A6")
    p.add_argument("--candidate", required=True, help="改进实验ID，例如 C1")
    p.add_argument("--seeds", nargs="+", type=int, required=True, help="预期种子；新实验只跑 42")
    p.add_argument("--weights", choices=["best", "last"], required=True, help="必须显式选定报告权重口径")
    p.add_argument("--source-map", help="可选的实验目录 JSON 映射，用于消解同一实验/种子的多份冲突归档")
    threshold = p.add_mutually_exclusive_group()
    threshold.add_argument("--threshold-pp", type=float, help="可选：Issue 中事先规定的提升阈值，单位百分点")
    threshold.add_argument("--threshold-sd-multiple", type=float, help="可选：从全部 baseline seed 的样本标准差推导阈值，例如 Issue #34 为 2")
    p.add_argument("--records-dir", default=RECORDS_DIR, help="Codex 核对记录目录（record_experiment.py inspect 的输出）")
    p.add_argument("--out-dir", help="输出目录（默认只打印摘要，不保存）")
    a = p.parse_args(argv)
    if a.baseline == a.candidate:
        p.error("baseline 和 candidate 不得相同")
    if len(set(a.seeds)) != len(a.seeds) or any(x < 0 for x in a.seeds):
        p.error("seeds 必须是不同的非负整数")
    if a.threshold_pp is not None and (a.threshold_pp < 0 or not math.isfinite(a.threshold_pp)):
        p.error("threshold-pp 必须是非负有限数字")
    if a.threshold_sd_multiple is not None and (a.threshold_sd_multiple <= 0 or not math.isfinite(a.threshold_sd_multiple)):
        p.error("threshold-sd-multiple 必须为正有限数字")
    root = Path(a.repo_root).resolve()
    mapping = {}
    if a.source_map:
        mp = Path(a.source_map)
        if not mp.is_absolute():
            mp = root / mp
        if not mp.resolve().is_relative_to(root):
            p.error("source-map 必须在仓库内")
        mapping = read_json(mp)
        if not isinstance(mapping, dict):
            p.error("source-map 必须是 JSON 对象")
    evidence = generate_evidence(root, a.candidate, a.baseline, sorted(a.seeds), a.weights, mapping, a.threshold_pp, a.threshold_sd_multiple,
                                 a.records_dir)
    summary = {"status": evidence["status"], "paired_seeds": evidence["paired_seeds"],
               "missing_seeds": evidence["missing_seeds"], "source_problems": evidence["source_problems"],
               "primary_delta_pp": to_pp(evidence["summary"]["ap50_95"]["paired_delta"]["mean"])}
    if a.out_dir:
        path = Path(a.out_dir)
        if not path.is_absolute():
            path = root / path
        if not path.resolve().is_relative_to(root):
            p.error("输出必须位于仓库内部")
        j = json.dumps(evidence, indent=2, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n"
        changed_json = atomic(path / "evidence.json", j)
        changed_md = atomic(path / "evidence.md", render_md(evidence))
        summary["output"] = str(path.relative_to(root))
        summary["changed"] = changed_json or changed_md
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0 if evidence["status"] == "ready_for_scientific_review" else 3


if __name__ == "__main__":
    sys.exit(main())

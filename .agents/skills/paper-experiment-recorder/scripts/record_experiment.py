#!/usr/bin/env python3
"""Read-only normalized record and catalog builder for detr1 archives.

Requires Python >=3.9; uses only the standard library. It does not train, git add,
commit, push, or modify source archives. Outputs are derived artifacts.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

SCHEMA = "detr1-record/v1"
EVAL_KEYS = ("ap50_95", "ap50", "ap75", "ar100", "ar50_100")
EXPECTED_CLASSES = ("overlap", "porosity", "slag", "spatter", "undercut", "weld")
RUN_NAME_RE = re.compile(r"^(?P<experiment>.+)_s(?P<seed>\d+)$")


def read_json(p: Path, errors: list[str], *, required: bool = False):
    if not p.is_file():
        if required:
            errors.append(f"缺失文件: {p.name} ({p})")
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (UnicodeError, json.JSONDecodeError) as e:
        errors.append(f"无法解析 JSON: {p}: {e}")
        return None


def digest(path: Path) -> str:
    sha = hashlib.sha256()
    with path.open("rb") as fp:
        for chunk in iter(lambda: fp.read(1024 * 1024), b""):
            sha.update(chunk)
    return sha.hexdigest()


def in_root(repo_root: Path, path: Path) -> str:
    try:
        return path.resolve().relative_to(repo_root.resolve()).as_posix()
    except ValueError:
        return str(path.resolve())


def as_float(value, name: str, errors: list[str]):
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        errors.append(f"非数值指标 {name}: {value!r}")
        return None
    f = float(value)
    if not math.isfinite(f) or not 0 <= f <= 1:
        errors.append(f"指标超出 0–1 范围 {name}: {value!r}")
        return None
    return f


def epoch_history(file_path: Path, errors: list[str], warnings: list[str]):
    if not file_path.is_file():
        warnings.append("缺失逐轮 metrics.jsonl，无法验证训练轮次与最佳轮次")
        return []
    values = []
    try:
        with file_path.open(encoding="utf-8") as fp:
            for line_no, line in enumerate(fp, 1):
                if not line.strip():
                    continue
                try:
                    x = json.loads(line)
                except json.JSONDecodeError as e:
                    errors.append(f"metrics.jsonl 第 {line_no} 行无法解析: {e}")
                    continue
                if isinstance(x, dict) and isinstance(x.get("epoch"), int):
                    values.append(x)
    except UnicodeError as e:
        errors.append(f"读取训练曲线失败: {e}")
    if not values:
        warnings.append("metrics.jsonl 没有可用的 epoch 记录")
    counts = Counter(x["epoch"] for x in values)
    dupe = sorted(k for k, n in counts.items() if n > 1)
    if dupe:
        warnings.append(f"重复轮次 {dupe[:15]}，可能包含续训叠写；需检查日志")
    return values


def dfine_history(file_path: Path, errors: list[str], warnings: list[str]):
    """D-FINE log.txt: one JSON line per epoch, 0-based epoch, AP in test_coco_eval_bbox[0]."""
    values = []
    try:
        with file_path.open(encoding="utf-8") as fp:
            for line_no, line in enumerate(fp, 1):
                if not line.strip():
                    continue
                try:
                    x = json.loads(line)
                except json.JSONDecodeError as e:
                    errors.append(f"log.txt 第 {line_no} 行无法解析: {e}")
                    continue
                if isinstance(x, dict) and isinstance(x.get("epoch"), int):
                    values.append({"epoch": x["epoch"] + 1, "coco_metrics": x.get("test_coco_eval_bbox")})
    except UnicodeError as e:
        errors.append(f"读取训练曲线失败: {e}")
    if not values:
        warnings.append("log.txt 没有可用的 epoch 记录")
    counts = Counter(x["epoch"] for x in values)
    dupe = sorted(k for k, n in counts.items() if n > 1)
    if dupe:
        warnings.append(f"重复轮次 {dupe[:15]}，可能包含续训叠写；需检查日志")
    return values


def eval_summary(run_dir: Path, weight: str, errors: list[str], warnings: list[str], classes=None):
    path = run_dir / "eval" / f"{weight}_metrics.json"
    obj = read_json(path, errors)
    if obj is None:
        return None
    if not isinstance(obj, dict):
        errors.append(f"评估文件不是 JSON 对象: {path}")
        return None
    metrics = {k: as_float(obj.get(k), f"{weight}.{k}", errors) for k in EVAL_KEYS}
    for k in ("ap50_95", "ap50"):
        if metrics[k] is None:
            errors.append(f"正式评估缺失 {weight}.{k}")
    pc = obj.get("per_class") or {}
    if not isinstance(pc, dict):
        errors.append(f"{weight}.per_class 格式错误")
        pc = {}
    per_class = {}
    for name in classes or pc.keys() or EXPECTED_CLASSES:
        payload = pc.get(name)
        if isinstance(payload, dict):
            per_class[name] = as_float(payload.get("ap50_95"), f"{weight}.{name}.ap50_95", errors)
        else:
            per_class[name] = None
            warnings.append(f"{weight} 未提供 {name} 的 AP50:95")
    size = obj.get("size_ap_1280") or {}
    small = size.get("small")
    n_small = (size.get("val_boxes") or {}).get("small")
    if small == -1 and type(n_small) is int and n_small == 0:
        small = None
        warnings.append(f"{weight} 没有小目标，COCO AP_s 不适用")
    val_images = obj.get("images")
    if not isinstance(val_images, int) or val_images <= 0:
        errors.append(f"{weight}.images 必须为正整数")
        val_images = None
    metric_units = (obj.get("settings") or {}).get("metric_units")
    if metric_units and "[0, 1]" not in metric_units:
        warnings.append(f"{weight} 单位声明不是预期的 0–1 比例：{metric_units}")
    return {
        **metrics,
        "ap_s_1280": as_float(small, f"{weight}.ap_s_1280", errors),
        "size_definition": size.get("definition"),
        "images": val_images,
        "per_class_ap50_95": per_class,
        "settings": obj.get("settings") or {},
        "annotations_sha256": obj.get("annotations_sha256"),
        "split_fingerprint": obj.get("split_fingerprint") or {},
        "source": path.name,
    }


def verify_archive_manifest(root: Path, obj, errors: list[str], warnings: list[str]):
    if obj is None:
        warnings.append("没有 autogit_manifest.json；执行来源仍需人工确认")
        return {"checked": 0, "file_sha256_checked": 0}
    files = obj.get("files", [])
    if not isinstance(files, list):
        errors.append("autogit_manifest.files 不是数组")
        return {"checked": 0, "file_sha256_checked": 0}
    checked = 0
    hashed = 0
    for item in files:
        rel, want = (item.get("path"), item.get("sha256")) if isinstance(item, dict) else (item, None)
        if not isinstance(rel, str):
            errors.append("autogit_manifest.files 包含无效路径")
            continue
        item_path = (root / rel).resolve()
        if not item_path.is_relative_to(root.resolve()):
            errors.append(f"归档清单路径越界: {rel}")
            continue
        if not item_path.is_file():
            errors.append(f"清单文件不存在: {rel}")
            continue
        checked += 1
        if want:
            hashed += 1
            if digest(item_path).lower() != str(want).lower():
                errors.append(f"归档哈希不匹配: {rel}")
    return {"checked": checked, "file_sha256_checked": hashed}


def fixed_step_evidence(run_dir, comparison, config, report, metric, errors, warnings):
    """Bind a QAT endpoint to the actual export and its independent full validation."""
    spec = config["qat"]
    target = spec.get("updates")
    if type(target) is not int or target <= 0:
        errors.append("固定步数必须是正整数")
        return None
    steps = read_json(run_dir / "qat_steps.json", errors)
    export = read_json(run_dir / "quant/export.json", errors)
    check = read_json(run_dir / "quant/fp32_verification.json", errors)
    if not all(isinstance(v, dict) and v for v in (steps, export, check, report, comparison, metric)):
        warnings.append("缺失固定步权重、导出或独立验证证明")
        return None
    exp = comparison.get("experiment") or {}
    final = steps.get(str(target)) or {}
    endpoint = f"step_{target:06d}.pth"
    sha = final.get("checkpoint_sha256")
    bindings = check.get("bindings") or {}
    annotations = (comparison.get("split_fingerprint") or {}).get("instances_val.json")
    val_images = (config.get("dataset_images") or {}).get("val")
    valid = {
        "训练状态": report.get("status") == "success" and report.get("optimizer_updates") == target
                   and (exp.get("qat") or {}).get("updates") == target,
        "运行标识": all(x.get("experiment") == exp.get("id") and x.get("seed") == comparison.get("seed")
                        for x in (report, export, check)),
        "固定步记录": report.get("steps") == steps and report.get("endpoint") == endpoint
                      and Path(final.get("checkpoint", "")).name == endpoint,
        "权重哈希": isinstance(sha, str) and bool(re.fullmatch("[0-9a-f]{64}", sha))
                   and sha == export.get("checkpoint_sha256") == bindings.get("checkpoint", {}).get("sha256"),
        "导出核验": export.get("weights") == "EMA" and check.get("status") in ("passed", "failed")
                   and check.get("full_validation") is True and check.get("weights_selection") == "custom"
                   and bool(export.get("onnx_sha256"))
                   and export["onnx_sha256"] == bindings.get("onnx", {}).get("sha256"),
        "验证集": bool(annotations) and annotations == metric["annotations_sha256"]
                 == bindings.get("annotations", {}).get("sha256")
                 and val_images == metric["images"] == check.get("images") == final.get("val_images"),
        "独立评估": all((check.get("differences") or {}).get("overall." + key, {}).get("pytorch") == metric[key]
                        for key in ("ap50_95", "ap50")),
    }
    errors.extend(f"固定步{key}不一致" for key, ok in valid.items() if not ok)
    if check.get("status") == "failed":
        warnings.append("固定步 FP32 核验失败，保留失败回执，不能作为已验证的部署结果")
        return None
    return {"updates": target, "checkpoint": endpoint, "checkpoint_sha256": sha}


def inspect(run_dir: Path, repo_root: Path, *, verify_manifest: bool = True):
    run_dir = run_dir.resolve()
    repo_root = repo_root.resolve()
    errors: list[str] = []
    warnings: list[str] = []
    match = RUN_NAME_RE.fullmatch(run_dir.name)
    if not match or not run_dir.is_dir():
        raise ValueError(f"不是包含 _s<seed> 的运行目录: {run_dir}")
    exp_name = match.group("experiment")
    seed = int(match.group("seed"))

    # D-FINE (results/runs/dfine_weld/) archives log.txt, execution.json and training_validation.json
    # instead of metrics.jsonl, comparison_run.json and config.json.
    dfine = (run_dir / "log.txt").is_file() and not (run_dir / "metrics.jsonl").is_file()
    auto = read_json(run_dir / "autogit_manifest.json", errors)
    execution = train_val = report = None
    if dfine:
        comparison = config = best_prov = None
        execution = read_json(run_dir / "execution.json", errors, required=True)
        train_val = read_json(run_dir / "training_validation.json", errors, required=True)
        hist = dfine_history(run_dir / "log.txt", errors, warnings)
        if train_val and not train_val.get("passed"):
            errors.append("training_validation.passed 不是 true")
    else:
        comparison = read_json(run_dir / "comparison_run.json", errors)
        config = read_json(run_dir / "config.json", errors)
        best_prov = read_json(run_dir / "best_validation_provenance.json", errors)
        report = read_json(run_dir / "run_report.json", errors)
        hist = [] if (config or {}).get("qat") else epoch_history(run_dir / "metrics.jsonl", errors, warnings)
    classes = (config or {}).get("classes")
    if classes is not None and (not isinstance(classes, list) or not all(isinstance(c, str) for c in classes)):
        errors.append("config.classes 必须为类别名称列表")
        classes = None
    evals = {weight: eval_summary(run_dir, weight, errors, warnings, classes) for weight in ("best", "last")}
    fixed = bool((config or {}).get("qat"))
    endpoint = None
    if fixed:
        evals["endpoint"] = eval_summary(run_dir, "custom", errors, warnings, classes)
        endpoint = fixed_step_evidence(run_dir, comparison, config, report, evals["endpoint"], errors, warnings)

    comp_exp = ((comparison or {}).get("experiment") or {})
    experiment = str(comp_exp.get("id") or exp_name)
    comp_seed = (comparison or {}).get("seed")
    config_seed = (config or {}).get("seed")
    if comp_seed is not None and comp_seed != seed:
        errors.append(f"comparison_run.seed={comp_seed} 与运行目录种子 {seed} 不符")
    if config_seed is not None and config_seed != seed:
        errors.append(f"config.seed={config_seed} 与运行目录种子 {seed} 不符")
    if comp_exp.get("id") and comp_exp["id"] != exp_name:
        warnings.append(f"矩阵实验 {comp_exp['id']} 与运行目录 {exp_name} 不同，可能为衍生控制实验")
    if not dfine and (not comparison or not config):
        warnings.append("缺失 comparison_run.json 或 config.json，训练设置不完整")

    last_epoch = max((x["epoch"] for x in hist), default=None)
    gaps = []
    if last_epoch is not None:
        gaps = sorted(set(range(1, last_epoch + 1)) - {x["epoch"] for x in hist})
        if gaps:
            warnings.append(f"逐轮指标缺失 {len(gaps)} 个 epoch（前20个: {gaps[:20]}）")
    planned = (config or {}).get("epochs") or (comparison or {}).get("epochs") or comp_exp.get("epochs")
    if dfine and planned is None:
        planned = (train_val or {}).get("epochs_completed")
    if planned is not None and (not isinstance(planned, int) or planned <= 0):
        errors.append(f"epochs 不是正整数: {planned}")
        planned = None
    if planned is not None and last_epoch is not None and last_epoch > planned:
        errors.append(f"最后轮次 {last_epoch} 大于计划轮次 {planned}")
    # RT-DETR improvements from 2026-10-28 on stop after early_stop_patience epochs without a new best;
    # the trainer's run_report.json then says early_stopped and the stopping epoch counts as the last one.
    early_stopped = False
    if (report or {}).get("early_stopped") is True:
        stop = report.get("early_stopping") or {}
        patience = stop.get("patience") or 0
        if report.get("status") != "success" or report.get("last_epoch") != last_epoch:
            errors.append(f"run_report 的早停轮次 {report.get('last_epoch')} 与逐轮指标最后一轮 {last_epoch} 不符")
        elif not (stop.get("should_stop") and patience > 0 and (stop.get("epochs_without_improvement") or 0) >= patience):
            errors.append("run_report 标记了早停，但早停状态没有达到 patience")
        elif (config or {}).get("early_stop_patience") not in (None, patience):
            errors.append(f"run_report 的 patience {patience} 与 config.early_stop_patience 不符")
        else:
            early_stopped = True
    epoch_ap = []
    for x in hist:
        m = x.get("coco_metrics")
        if isinstance(m, list) and len(m) and isinstance(m[0], (float, int)) and math.isfinite(m[0]):
            epoch_ap.append((x["epoch"], float(m[0])))
    first_best = None
    training_best = None
    if epoch_ap:
        first_best, training_best = max(epoch_ap, key=lambda pair: pair[1])
    best_epoch = (best_prov or {}).get("epoch") or (train_val or {}).get("best_epoch_one_based")
    if best_epoch is None and hist:
        best_epoch = (hist[-1].get("early_stopping") or {}).get("best_epoch")
    if best_epoch is None:
        best_epoch = first_best
    if first_best is not None and best_epoch is not None and first_best != best_epoch:
        errors.append(f"最佳权重 epoch={best_epoch} 与逐轮 AP 首次最大 epoch={first_best} 不符")
    if best_prov and best_prov.get("seed") not in (None, seed):
        errors.append("best_validation_provenance.seed 与目录不一致")
    if best_prov and best_prov.get("validation_annotation_sha256") and evals["best"]:
        if evals["best"]["annotations_sha256"] != best_prov["validation_annotation_sha256"]:
            errors.append("best 评估与最佳权重记录的数据指纹不一致")
    if evals["best"] and evals["last"]:
        a, b = evals["best"], evals["last"]
        for k in ("images", "annotations_sha256", "split_fingerprint", "settings"):
            if a.get(k) != b.get(k):
                errors.append(f"best/last 评估协议字段不一致: {k}")
    for weight in ("best", "last"):
        ev = evals[weight]
        if ev and (config or {}).get("dataset_images", {}).get("val"):
            if ev["images"] != config["dataset_images"]["val"]:
                errors.append(f"{weight} 的验证图像数与训练 config 不同")
    if (config or {}).get("max_train_batches") or (config or {}).get("max_val_images") or (comparison or {}).get("smoke"):
        warnings.append("检测到 smoke/截断运行，不可当作正式论文指标")

    env = (comparison or {}).get("environment") or {}
    execution_commit = ((auto or {}).get("execution_code_commit") or env.get("repo_commit")
                        or (execution or {}).get("execution_code_commit"))
    if (auto or {}).get("execution_code_commit") and env.get("repo_commit") and execution_commit != env["repo_commit"]:
        errors.append("执行 commit 来源冲突")
    if execution_commit is None:
        warnings.append("无法从当前档案确定训练时的代码 commit")
    split = (comparison or {}).get("split_fingerprint") or (config or {}).get("annotations_sha256") or {}
    if dfine and not split and evals["best"]:
        split = evals["best"]["split_fingerprint"]
    if evals["best"] and split and isinstance(split, dict):
        for k in ("instances_val.json",):
            if k in split and evals["best"].get("annotations_sha256") != split[k]:
                errors.append(f"best 正式评估 annotations_sha256 与 {k} 记录不一致")
    if not split:
        warnings.append("缺失训练/验证数据版本完整指纹")
    manifest_stats = verify_archive_manifest(run_dir, auto, errors, warnings) if verify_manifest else {"skipped": True}
    has_setup = bool(execution) and bool(train_val) if dfine else bool(comparison) and bool(config)
    complete = (bool(evals["best"]) and bool(evals["last"]) and bool(hist) and
                planned is not None and (last_epoch == planned or early_stopped) and not gaps and has_setup and
                not (config or {}).get("max_train_batches") and not (config or {}).get("max_val_images") and
                not (comparison or {}).get("smoke"))
    if fixed:
        planned = None
        complete = bool(endpoint and has_setup and not any((config or {}).get(key) for key in
                        ("max_train_batches", "max_val_images", "smoke")) and not comparison.get("smoke"))
    status = "invalid" if errors else ("complete" if complete else "partial")
    if not complete and status != "invalid":
        warnings.append("正式评估或训练证明不完整，不能标记 complete")

    files = {}
    for rel in ("comparison_run.json", "config.json", "eval/best_metrics.json", "eval/last_metrics.json",
                "metrics.jsonl", "best_validation_provenance.json", "autogit_manifest.json",
                "log.txt", "execution.json", "training_validation.json", "run_report.json",
                "qat_steps.json", "eval/custom_metrics.json", "quant/export.json", "quant/fp32_verification.json"):
        p = run_dir / rel
        if p.is_file():
            files[rel] = {"sha256": digest(p), "bytes": p.stat().st_size}

    return {
        "schema_version": SCHEMA,
        "run_id": run_dir.name,
        "experiment_id": experiment,
        "seed": seed,
        "status": status,
        "source_directory": in_root(repo_root, run_dir),
        "archive_layout": "dfine_weld" if dfine else "rtdetr_vs_yolo26",
        "model": {"family": comp_exp.get("family") or (config or {}).get("model"),
                  "scale": comp_exp.get("scale"), "title": comp_exp.get("title")},
        "hypothesis_context": {"base_experiment": comp_exp.get("base"), "change": comp_exp.get("change"),
                               "role": comp_exp.get("role")},
        "training": {**({"fixed_step": endpoint} if fixed else {}),
                     "planned_epochs": planned, "last_epoch_seen": last_epoch, "early_stopped": early_stopped,
                     "best_epoch": best_epoch, "training_best_ap50_95": training_best,
                     "config": {key: (config or {}).get(key) for key in
                        ("size", "batch_size", "effective_batch_size", "epochs", "lr", "lr_backbone", "lr_drop",
                         "ema_decay", "initialization", "early_stop_patience")}},
        "provenance": {"execution_code_commit": execution_commit, "environment": {
                        k: env.get(k) for k in ("python", "torch", "cuda", "gpu", "nvidia_driver")},
                       "dataset_fingerprint": split,
                       "initial_weights_sha256": comp_exp.get("weights_sha256"),
                       "checkpoint_best_sha256": ((best_prov or {}).get("checkpoint_sha256")
                                                  or (((train_val or {}).get("identities") or {}).get("best") or {}).get("sha256"))},
        "evaluation": evals,
        "archive_manifest_validation": manifest_stats,
        "source_files": files,
        "errors": sorted(set(errors)),
        "warnings": sorted(set(warnings)),
    }


def discover(root: Path):
    # Archive roots are deliberately not flattened: historical A6 runs occur in two different dated paths.
    result_root = root / "results"
    if not result_root.is_dir():
        return []
    found = set()
    for file in result_root.rglob("comparison_run.json"):
        if RUN_NAME_RE.fullmatch(file.parent.name):
            found.add(file.parent)
    for file in result_root.rglob("best_metrics.json"):
        if file.parent.name == "eval" and RUN_NAME_RE.fullmatch(file.parent.parent.name):
            found.add(file.parent.parent)
    return sorted(found)


def atomic_save_json(path: Path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    content = json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False, sort_keys=True) + "\n"
    if path.is_file() and path.read_text(encoding="utf-8") == content:
        return False
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(content, encoding="utf-8")
    temp.replace(path)
    return True


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="command", required=True)
    ins = sub.add_parser("inspect", help="生成单次实验的标准记录，不动原归档")
    ins.add_argument("run_dir", help="归档目录，例如 results/runs/rtdetr_vs_yolo26/C1_s42")
    ins.add_argument("--repo-root", default=".")
    ins.add_argument("--out", help="保存 JSON；省略则写标准输出")
    ins.add_argument("--skip-manifest-sha", action="store_true")
    cat = sub.add_parser("catalog", help="扫描已归档实验生成全局目录；不自行消解冲突")
    cat.add_argument("--repo-root", default=".")
    cat.add_argument("--out", help="保存 JSON；省略则写标准输出")
    cat.add_argument("--skip-manifest-sha", action="store_true")
    args = ap.parse_args(argv)
    root = Path(args.repo_root).resolve()
    if args.command == "inspect":
        run = Path(args.run_dir)
        if not run.is_absolute():
            run = root / run
        if not run.resolve().is_relative_to(root):
            ap.error("运行目录必须位于仓库根目录以内")
        try:
            result = inspect(run, root, verify_manifest=not args.skip_manifest_sha)
        except ValueError as e:
            ap.error(str(e))
    else:
        records = []
        for path in discover(root):
            try:
                records.append(inspect(path, root, verify_manifest=not args.skip_manifest_sha))
            except ValueError:
                continue
        buckets = defaultdict(list)
        for item in records:
            # Folder run_id preserves variants like A3_b6_e300_s42 vs A3_s42.
            buckets[(item["run_id"], item["seed"])].append(item)
        duplicates = []
        for (run_id, seed), items in sorted(buckets.items()):
            if len(items) < 2:
                continue
            eval_shas = {tuple((i["source_files"].get(f"eval/{w}_metrics.json") or {}).get("sha256") for w in ("best", "last")) for i in items}
            duplicates.append({"run_id": run_id, "experiment_id": items[0]["experiment_id"], "seed": seed,
                               "source_directories": [i["source_directory"] for i in items],
                               "identical_official_evals": len(eval_shas) == 1,
                               "manual_selection_required": len(eval_shas) > 1})
        result = {"schema_version": SCHEMA, "records": records, "duplicates": duplicates,
                  "counts": dict(Counter(r["status"] for r in records))}
    if args.out:
        dest = Path(args.out)
        if not dest.is_absolute():
            dest = root / dest
        if not dest.resolve().is_relative_to(root):
            ap.error("输出目录必须位于仓库根目录以内")
        changed = atomic_save_json(dest, result)
        print(json.dumps({"output": in_root(root, dest), "changed": changed,
                          "status": result.get("status"), "counts": result.get("counts")}, ensure_ascii=False))
    else:
        print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))
    if args.command == "inspect" and result["status"] == "invalid":
        return 2
    if args.command == "catalog" and any(r["status"] == "invalid" for r in result["records"]):
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())

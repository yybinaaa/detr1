---
name: 服务器任务
about: 交给服务器上的 Codex 执行的训练、评估或环境任务
title: "[任务] "
labels: server-task
---

<!-- 执行方：先按 AGENTS.md「任务交接」评估，再执行并回报 -->

## 背景

<!-- 为什么做，和之前哪个实验或 issue 有关 -->

## 前置条件

- 代码版本：`main` 最新 / commit `xxxxxxx`
- 数据、权重：

## 命令

```bash

```

## 归档核对

<!-- 训练或评估类任务必填；纯环境任务删掉本节。按 .agents/skills/paper-experiment-recorder/SKILL.md 执行 -->

```bash
python3 .agents/skills/paper-experiment-recorder/scripts/record_experiment.py inspect \
  results/runs/<目录>/<EXP>_s42 --repo-root . --out research_index/records/<EXP>_s42.json
python3 .agents/skills/paper-experiment-recorder/scripts/record_experiment.py catalog \
  --repo-root . --out research_index/experiment_catalog.json
git add research_index && git commit -m "docs(results): 核对 <EXP>_s42 归档" && git push
```

## 验收标准

- [ ]
- [ ] `research_index/records/<EXP>_s42.json` 已提交，`status` 为 `complete`（不是时在回报里说明原因）

## 预期

- 预计耗时：
- 预计显存或磁盘：

## 回报

<!-- 由执行方填写：评估结论、实际执行的命令、结果摘要、commit 与 results 路径、异常和建议 -->

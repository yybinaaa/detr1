# 变更记录

本文件记录本仓库的重要变更。格式参考 [Keep a Changelog](https://keepachangelog.com/zh-CN/1.1.0/)，版本号按实验阶段递增（`0.MINOR.PATCH`），日期为 YYYY-MM-DD。

分类：`新增`（Added）、`变更`（Changed）、`修复`（Fixed）、`移除`（Removed）、`实验`（实验结果归档），没有内容的分类省略。

## [Unreleased]

### 新增

- `AGENTS.md`、`CLAUDE.md`：协作者与编程助手的统一规范，含提交信息约定。
- `CHANGELOG.md`：变更记录。
- `scripts/autogit.py`：训练前自动提交未提交的代码改动，训练结束后自动把结果和终端日志归档到 `results/` 并推送，已接入 `run.sh`、`yolo_run.sh` 和训练队列。
- AGENTS.md「任务交接」与 `.github/ISSUE_TEMPLATE/server_task.md`：Claude 写任务、服务器上的 Codex 先评估再执行并回报的流程。
- `.gitattributes`：shell 脚本固定使用 LF 换行，避免 Windows 编辑后在服务器上无法运行。

## [0.2.0] - 2026-10-06

### 实验

- 归档 RT-DETR 与 YOLO26 的 17 组焊接对比实验，位于 `results/rtdetr_vs_yolo26_2026-10-06/`。

## [0.1.0] - 2026-10-01

### 新增

- 归档 YOLO26n 与六个 DETR 系列模型的焊接训练源码、配置与运行脚本。
- `.gitignore` 排除数据、权重、输出、日志、环境与本地凭据。

### 实验

- 六类焊接基准的最终对比结果，位于 `results/weld_only_2026-10-02/`。

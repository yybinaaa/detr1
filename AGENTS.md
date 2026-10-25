# AGENTS.md

本文件是编程助手（Claude Code、Codex、Cursor 等）和协作者在本仓库工作的统一规范。各工具专用文件（如 `CLAUDE.md`）只引用本文件，不重复内容。

## 仓库定位

焊接缺陷检测的训练源码归档：RT-DETR、DETR、Deformable DETR、DAB-DETR、DN-DETR、DINO、D-FINE 与 YOLO26n 的代码、配置、运行脚本和实验结果汇总。说明见 `README.md`。

- 只提交源码、配置、说明和结果汇总。数据、权重（`*.pt`、`*.pth` 等）、`outputs/`、`logs/`、`reports/`、虚拟环境和编译产物已由 `.gitignore` 排除，不要强制加入。
- 不提交密钥、服务器账号、`.env`。
- 配置中的 `/home/seu/Desktop/detr` 等绝对路径是服务器实际路径，不要顺手改成相对路径；需要迁移时单独提交并在 `CHANGELOG.md` 说明。

## 目录与改动边界

| 路径 | 内容 | 注意 |
|---|---|---|
| `benchmarks/weld_only/` | 六类焊接实验的训练、评估、早停、队列、性能测量 | 主要工作区 |
| `benchmarks/weld_only/configs/` | 各模型训练参数 | 改参数会影响实验可比性，须写进 CHANGELOG |
| `rtdetr_vs_yolo26/` | RT-DETR 与 YOLO26 对比实验（训练、统一评估、汇总、量化），入口 `bash rtdetr_vs_yolo26/run.sh` | 实验矩阵与配方在 `experiments.yaml`、`configs/`，改动同样影响可比性；`split/`、`quant/calib_images.txt` 只留在服务器 |
| `dfine_weld/` | D-FINE-L 焊缝实验（D1 完整损失、D2 去掉 GO-LSD），入口 `bash dfine_weld/run.sh` | 协议对齐 A6，改配置同样影响可比性 |
| `yolo26_sahi/` | YOLO26 + SAHI 切片推理、自适应重切片、V4E 双尺度复检，入口 `bash yolo26_sahi/run.sh` | 参数在 `config.yaml`，改动影响该流程结果的可比性；切片训练集只留在服务器 |
| `benchmarks/` 其余 | 共享环境、权重转换、早期七类实验 | 旧实验，非必要不改 |
| `repos/` | 六个官方模型的源码快照 | 不直接改；本地修复同步更新 `upstream_patches/` 和 `source_manifest.json` |
| `rtdetr_pytorch/` | RT-DETR 实现与原生配置 | 同上，属于上游代码 |
| `scripts/` | 数据转换、环境准备、资源监控 | |
| `results/<实验名>_<YYYY-MM-DD>/` | 已完成实验的汇总 | 归档后只追加，不改写历史结果 |
| `results/improvements/` | 在 A6 上做的优化实验台账 `ledger.yaml` 与生成的对比看板 | 台账只追加条目；`README.md`、`*.svg`、`board.html`、`summary.json` 由 `scripts/improvement_board.py` 生成，不手改 |
| `.claude/skills/`、`.agents/skills/` | Claude 的实验分析 skill（paper-experiment-analyst）与 Codex 的归档核对 skill（paper-experiment-recorder） | 规则须与本文件和台账 `rules` 一致 |
| `research_reviews/`、`research_index/` | 分析 skill 生成的证据与分析稿、归档 skill 生成的实验索引 | 派生文件，可重新生成；要留给后续对话读的分析稿随 PR 提交 |

## 修改前后检查

本仓库没有 CI。提交前至少做与改动相关的检查：

```bash
python -m py_compile <改动的 .py 文件>
bash -n <改动的 .sh 文件>
# 改动早停逻辑时（CPU 即可）
mkdir -p reports/weld_only/early_stopping_change_20261001
(cd benchmarks/weld_only && python test_early_stopping.py)
# 改动台账、看板或两个实验 skill 时
python3 -m unittest rtdetr_vs_yolo26.tests.test_improvement_board tests.test_dual_skills
```

需要 GPU、数据或权重的验证（`smoke_test.sh`、`benchmarks/weld_only/smoke_models.py` 等）无法在本地运行时，在提交说明或 PR 中写明“未在 GPU 上验证”。

## 提交规范

采用 [Conventional Commits](https://www.conventionalcommits.org/zh-hans/v1.0.0/)：

```
<type>(<scope>): <简短描述>

<正文：为什么改、影响什么（可选）>

<脚注：BREAKING CHANGE / Refs（可选）>
```

**type**

| type | 用途 |
|---|---|
| `feat` | 新模型、新脚本、新功能 |
| `fix` | 修复 bug |
| `exp` | 新增或归档实验结果（`results/`） |
| `config` | 只改训练/评估参数 |
| `perf` | 训练或推理性能优化 |
| `refactor` | 不改变行为的重构 |
| `docs` | 文档（README、AGENTS.md、CHANGELOG 等） |
| `chore` | 依赖、环境脚本、`.gitignore` 等杂项 |
| `upstream` | 同步或修补 `repos/`、`rtdetr_pytorch/` 的上游代码 |

**scope**（可选，取最贴近的一个）：模型名 `rtdetr`、`detr`、`deformable_detr`、`dab_detr`、`dn_detr`、`dino`、`dfine`、`yolo`，或模块名 `data`、`eval`、`queue`、`profile`、`env`、`results`、`autogit`。

**规则**

- 描述用中文，一句话说明做了什么，不加句号，不超过 50 个字符左右。type 和 scope 用英文小写。
- 一次提交只做一件事。代码改动与实验结果归档分开提交。
- 改变实验可比性的改动（训练参数、数据划分、评估口径）必须在正文写明，并在描述后加 `!` 或在脚注写 `BREAKING CHANGE:`。
- 用户可感知的改动同时更新 `CHANGELOG.md` 的 `[Unreleased]`。

**示例**

```
feat(dino): 支持 batch 3 梯度累积训练
fix(eval): 修复 COCO 评估子进程重试时未释放显存
exp(results): 归档 RT-DETR 与 YOLO26 的 17 组对比实验
docs: 补充迁移服务器时的路径修改说明
```

带正文的破坏性改动：

```
config(rtdetr)!: 学习率降为 5e-5

新结果与此前 RT-DETR 实验不可直接对比，旧结果保留在 results/。
```

## 改进实验台账

在基线 A6 上做的每个优化实验（换损失、换结构、改推理设置等），结果归档后都要登记到 `results/improvements/ledger.yaml`：

1. 在 `entries` 末尾追加一个条目：编号、改动、issue、结果说明路径，`runs` 指向 seed 42 已归档的 `eval/best_metrics.json`、`eval/last_metrics.json` 和逐轮曲线。台账里不抄数字。
2. 运行 `python3 scripts/improvement_board.py`，与台账一起提交（`docs(results): 登记 <编号> 到改进实验台账`）。
3. 新实验只跑 seed 42，不补种子。差值按同种子与 A6 配对，结论按台账里的 `rules` 自动给出：差值 ≥ 0.8 为有效提升，≤ 0.3 为无提升，中间为待定（看逐类 AP 和错误分解）；已有三个种子的条目以 2 倍 A6 种子标准差为有效提升线。

`rtdetr_vs_yolo26/tests/test_improvement_board.py` 会检查台账指向的文件都已归档、生成的看板是最新的。

## CHANGELOG 维护

- 格式见 `CHANGELOG.md` 顶部说明（Keep a Changelog）。
- 新条目写在 `## [Unreleased]` 下对应分类；完成一轮实验或打 tag 时，把 Unreleased 改为 `## [版本号] - YYYY-MM-DD`。
- 条目面向读者描述结果与影响，不照抄 commit 信息；纯重构、格式调整可不记。

## 自动提交

代码改动和训练结果都要进仓库，分两条路径保证：

**编程助手改代码**：每完成一项独立改动，按上面的提交规范立即提交并推送，不把多项改动攒在一起，也不留未提交的改动结束工作。

**训练前后自动提交**（`scripts/autogit.py`，已接入 `benchmarks/weld_only/` 的 `run.sh`、`yolo_run.sh`、`run_queue.py`，`rtdetr_vs_yolo26/run.sh` 的 `train`、`evaluate`、`summarize`、`quant-eval`、`quant-table`，`dfine_weld/run.sh` 和 `yolo26_sahi/run.sh` 的 `train`、`evaluate`）：

| 时机 | 动作 | 提交信息 |
|---|---|---|
| 训练开始前 | 工作区有未提交改动时全部提交；把当前 commit 追加到输出目录的 `git_commits.jsonl` | `chore(snapshot): 训练 <模型> 前自动提交未提交改动` |
| 单个模型训练结束 | 把输出目录里的 json/csv/md/yaml/log/png 等小文件和终端日志 `console.log` 复制到 `results/` 并提交 | `exp(<模型>): 归档 <输出目录> 训练结果` |
| 队列结束 | 提交 `queue_status.json` | `exp(queue): 训练队列结束，状态 <status>` |

- 单独运行归档到 `results/runs/<输出目录>_<日期>/`，队列归档到 `results/weld_only_queue_<开始日期>/`；对比实验的单次运行归档到 `results/runs/rtdetr_vs_yolo26/<运行目录名>/`（评估后在同一目录追加指标），汇总归档到 `results/rtdetr_vs_yolo26_summary_<日期>/`，量化表归档到 `results/rtdetr_vs_yolo26_quant_<日期>/`；D-FINE 的单次运行归档到 `results/runs/dfine_weld/<EXP>_s<seed>/`；YOLO26 SAHI 的单次运行归档到 `results/runs/yolo26_sahi/<模型>_s<seed>/`；每个目录带 `autogit_manifest.json` 记录对应的代码 commit。
- 终端输出由 `run.sh`、`yolo_run.sh` 同时写入输出目录的 `console.log`；队列还会归档性能测量日志 `performance.log`。日志归档时去掉进度条的回车刷新，超过 5200 行只保留开头 200 行和最后 5000 行（`AUTOGIT_LOG_HEAD`、`AUTOGIT_LOG_TAIL`），完整日志留在服务器。
- 权重等被 `.gitignore` 排除的文件不会提交；单个文件超过 20 MB（`AUTOGIT_MAX_MB`）跳过；`validation_predictions.json`、`*_predictions.json` 等原始预测和隐藏目录（如 `.aborted_<n>/`）不提交。对比实验的终端日志写在 `logs/rtdetr_vs_yolo26/<运行目录名>_console.log`，归档时改名为 `console.log`。
- 未提交改动里有超过上限的大文件时不做快照，只打印警告，请先加入 `.gitignore`。
- `--smoke`、`--max-train-batches`、`--max-val-images` 调试运行只做快照，不归档结果。
- Git 出错（无网络、无权限）只打印 `AUTOGIT_WARN`，不影响训练；推送失败时提交保留在本地，之后手动 `git push`。
- 关闭：`AUTOGIT=0`；只提交不推送：`AUTOGIT_PUSH=0`。
- 前提：训练目录（服务器上的 `/home/seu/Desktop/detr`）必须是本仓库的 Git 克隆，并配置好推送凭据（建议用仓库的 Deploy key）。

## 任务交接（Claude 与服务器上的 Codex）

GitHub 是中转站：Claude 负责写代码和任务，服务器（RTX 4090）上的 Codex 负责执行，用户只转达任务编号。

1. **派发**：Claude 用“服务器任务”模板开 issue，写明背景、命令、验收标准；需要改代码时先合并对应 PR。
2. **领取**：用户对 Codex 说“执行 issue #N”。Codex 先 `git pull --rebase`，再 `git push` 把之前推送失败、留在本地的自动提交推上去，然后读完 issue 和本文件。
3. **评估**：执行前，Codex 先判断任务是否合理，结论写进回报。
   - 只有小问题或可改进之处（参数可以更好、命令有冗余等）：照常执行，在回报里提出建议。
   - 有重大异议时**不执行**，在 issue 下说明原因和建议的改法，等确认。重大异议指：
     - 会删除或覆盖数据、权重、`outputs/` 或 `results/` 中的历史结果；
     - 与本文件的规则冲突，或改变实验可比性而 issue 没有说明；
     - 命令明显有误（路径、模型名、参数不存在），或与仓库代码对不上；
     - GPU 正被其他训练占用（先看 `nvidia-smi` 和 `benchmarks/weld_only/.queue.lock`）；
     - 预计耗时或磁盘占用远超 issue 的预期。
4. **执行**：按 issue 的命令运行，必要的小修正要写进回报。代码改动按提交规范提交；训练结果由自动提交归档。训练或评估结果归档后，按 issue 的「归档核对」一节运行 `paper-experiment-recorder` 的 `inspect`，把 `research_index/records/<run_id>.json` 和索引提交推送。
5. **回报**：完成或中止后在 issue 下回复（需要 `gh` 已登录），包括：
   - 评估结论：直接执行 / 有建议但已执行 / 有异议未执行；
   - 实际执行的命令；
   - 结果摘要：关键指标、耗时、显存，失败时附报错最后几十行；
   - 相关 commit 和 `results/` 路径；
   - 核对记录路径和 `status`（`invalid` 时附 `errors`）；
   - 异常和建议。

   没有 `gh` 时，把同样内容写到 `results/handoff/issue-<N>.md`，提交为 `docs(handoff): 回报 issue #N` 并推送。
6. **跟进**：用户告诉 Claude“#N 完成”，Claude 从 GitHub 读取回报和结果，用 `paper-experiment-analyst` 的分析脚本核对记录并比较，登记台账后再决定下一步。

## 分支与 PR

- 个人仓库，日常提交直接进 `main`，服务器训练目录也在 `main` 上，自动提交推送到当前分支。
- 较大或想先审阅的改动开 `<type>/<简述>` 分支和 PR，PR 标题沿用提交规范格式，合并时 squash。

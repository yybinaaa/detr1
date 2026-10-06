# AGENTS.md

本文件是编程助手（Claude Code、Codex、Cursor 等）和协作者在本仓库工作的统一规范。各工具专用文件（如 `CLAUDE.md`）只引用本文件，不重复内容。

## 仓库定位

焊接缺陷检测的训练源码归档：RT-DETR、DETR、Deformable DETR、DAB-DETR、DN-DETR、DINO 与 YOLO26n 的代码、配置、运行脚本和实验结果汇总。说明见 `README.md`。

- 只提交源码、配置、说明和结果汇总。数据、权重（`*.pt`、`*.pth` 等）、`outputs/`、`logs/`、`reports/`、虚拟环境和编译产物已由 `.gitignore` 排除，不要强制加入。
- 不提交密钥、服务器账号、`.env`。
- 配置中的 `/home/seu/Desktop/detr` 等绝对路径是服务器实际路径，不要顺手改成相对路径；需要迁移时单独提交并在 `CHANGELOG.md` 说明。

## 目录与改动边界

| 路径 | 内容 | 注意 |
|---|---|---|
| `benchmarks/weld_only/` | 六类焊接实验的训练、评估、早停、队列、性能测量 | 主要工作区 |
| `benchmarks/weld_only/configs/` | 各模型训练参数 | 改参数会影响实验可比性，须写进 CHANGELOG |
| `benchmarks/` 其余 | 共享环境、权重转换、早期七类实验 | 旧实验，非必要不改 |
| `repos/` | 五个官方模型的源码快照 | 不直接改；本地修复同步更新 `upstream_patches/` 和 `source_manifest.json` |
| `rtdetr_pytorch/` | RT-DETR 实现与原生配置 | 同上，属于上游代码 |
| `scripts/` | 数据转换、环境准备、资源监控 | |
| `results/<实验名>_<YYYY-MM-DD>/` | 已完成实验的汇总 | 归档后只追加，不改写历史结果 |

## 修改前后检查

本仓库没有 CI。提交前至少做与改动相关的检查：

```bash
python -m py_compile <改动的 .py 文件>
bash -n <改动的 .sh 文件>
# 改动早停逻辑时（CPU 即可）
mkdir -p reports/weld_only/early_stopping_change_20261001
(cd benchmarks/weld_only && python test_early_stopping.py)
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

**scope**（可选，取最贴近的一个）：`rtdetr`、`detr`、`deformable`、`dab`、`dn`、`dino`、`yolo`、`data`、`eval`、`queue`、`profile`、`env`、`results`。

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

## CHANGELOG 维护

- 格式见 `CHANGELOG.md` 顶部说明（Keep a Changelog）。
- 新条目写在 `## [Unreleased]` 下对应分类；完成一轮实验或打 tag 时，把 Unreleased 改为 `## [版本号] - YYYY-MM-DD`。
- 条目面向读者描述结果与影响，不照抄 commit 信息；纯重构、格式调整可不记。

## 分支与 PR

- `main` 保持可运行；改动在 `<type>/<简述>` 分支上进行，例如 `fix/eval-retry`。
- PR 标题沿用提交规范格式；合并时 squash，使最终提交符合规范。

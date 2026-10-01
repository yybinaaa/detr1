# rtdetr1001：焊缝缺陷检测模型训练代码

RT-DETR、DETR、Deformable DETR、DAB-DETR、DN-DETR、DINO 与 YOLO26n 在六类焊缝缺陷数据上的训练、评估与测速代码。
由 `detr1`（SEU 服务器 `/home/seu/Desktop/detr` 的代码快照）整理而来：**每个模型一个文件夹，每次版本迭代一个子文件夹**，
数据、权重、虚拟环境和训练输出仍在服务器原位置，路径没有变。

## 与 detr1 主分支的区别

本分支（`claude/rtdetr1001-restructure-e1fon7`）只调整目录结构和代码写法，**训练行为不变**。

| 方面 | 主分支 | 本分支 |
|---|---|---|
| 模型代码 | `repos/<模型>/`、`rtdetr_pytorch/` | `models/<模型>/v1_base/code/` |
| 训练参数 | `benchmarks/weld_only/configs/<模型>.json`、`rtdetr_native.yml` | `models/<模型>/v1_base/config.json`、`models/rtdetr/v1_base/rtdetr_native.yml` |
| 上游补丁 | `upstream_patches/`（另有一份重复的 `benchmarks/patches/`） | `models/<模型>/v1_base/upstream.patch`（去掉重复） |
| YOLO26n | `benchmarks/weld_only/yolo_*.py`、`yolo_config.yaml` | `models/yolo26n/v1_base/` |
| 训练框架 | `benchmarks/weld_only/train.py`（单文件 438 行，`main()` 约 200 行） | `common/`：拆成 `train.py`、`weld_data.py`、`model_factory.py`、`validation.py`、`checkpointing.py` |
| 版本迭代 | 不支持 | `--version` 选择 `models/<模型>/<版本>/`，新版本输出到独立目录 |
| 日志与结果 | 只在服务器 | 新增 `common/collect_results.py`，复制到各版本的 `logs/`、`results/` |
| 服务器路径 | 写死在多个脚本里 | 集中在 `env/paths.sh`、`common/project_paths.py`，取值相同 |
| 运行入口 | `benchmarks/weld_only/run.sh` 等 | `scripts/train.sh`、`yolo_run.sh`、`start_queue.sh`、`profile_run.sh` |
| 环境脚本与依赖 | 根目录、`benchmarks/`、`scripts/` 各处 | `env/`、`env/requirements/` |
| 数据整理 | `scripts/prepare_*.py`、`remove_validation_duplicates.py` | `data_tools/`（读写的仍是服务器 `data/`） |
| 自检脚本 | `benchmarks/weld_only/validate_*.py` 等 | `common/checks/`，结果写到服务器 `reports/weld_only/checks/` |
| 早期七类实验与权重转换 | `benchmarks/`、`scripts/` | `legacy/`（只读存档） |
| 代码格式 | 大量单行多语句、超长行 | black + ruff（`pyproject.toml`）；官方模型源码不动 |

几个细节：

- `v1_base` 的输出目录名与主分支相同，主分支训练出的 `checkpoint.pth` / `training_pending.pth` 可以直接用本分支恢复。
- 写入每次训练 `config.json` 的元数据多了 `model_version`、`repository_source` 两项；`repository_patch_sha256` 改为只统计该模型代码目录的 diff。
- 队列锁文件从代码目录移到服务器 `reports/weld_only/.queue.lock`。
- 验证方式：在 CPU 上用合成数据，把主分支与本分支的 DETR、DAB-DETR、DN-DETR、RT-DETR 各训练 1 轮，损失、mAP、权重、EMA、优化器状态逐位相同；本分支接着主分支的 checkpoint 继续训练，结果也相同。Deformable DETR、DINO 需要 CUDA 算子，YOLO 需要 ultralytics，未在 CPU 上跑通，建议先在服务器上小规模试跑。

## 目录

```
rtdetr1001/
├── models/                     每个模型一个文件夹
│   ├── rtdetr/
│   │   ├── README.md           该模型的版本列表
│   │   └── v1_base/            第一版：原模型（基线）
│   │       ├── code/           模型代码（上游源码快照）
│   │       ├── config.json     训练参数
│   │       ├── logs/           训练日志（训练后收集）
│   │       └── results/        最终结果（训练后收集）
│   ├── detr/  deformable_detr/  dab_detr/  dn_detr/  dino/   结构同上，另含 upstream.patch
│   └── yolo26n/v1_base/        code/ 为训练与评估入口，参数在 yolo_config.yaml
├── common/                     所有 DETR 系列共用的训练框架
│   ├── train.py                训练入口（参数解析、优化器、断点恢复、训练循环）
│   ├── weld_data.py            六类焊缝数据集
│   ├── model_factory.py        按“模型 + 版本”构建官方模型、加载 COCO 权重、计算损失
│   ├── validation.py           每轮验证、写 metrics.jsonl / checkpoint / best
│   ├── checkpointing.py        检查点保存、随机数状态、恢复前检查
│   ├── early_stopping.py       早停计数
│   ├── coco_eval_runner.py, evaluate_coco_cpu.py   独立 CPU 进程中的 COCO 评估
│   ├── run_queue.py            七个模型顺序训练 + 测速队列
│   ├── profile_models.py       推理速度/显存测量
│   ├── perf_training_summary.py  汇总训练与性能结果
│   ├── collect_results.py      把服务器上的日志和结果复制进 models/<模型>/<版本>/
│   ├── project_paths.py        所有路径的唯一定义处
│   └── checks/                 CPU/GPU 自检脚本
├── scripts/                    命令行入口：train.sh、yolo_run.sh、start_queue.sh、profile_run.sh
├── env/                        环境：paths.sh（服务器路径）、detr_env.sh、yolo_env.sh、环境搭建脚本、requirements/
├── data_tools/                 数据整理：焊缝/螺栓分离、验证集去重
├── docs/                       训练适配说明、性能字段说明、源码校验清单
└── legacy/                     早期七类实验与权重转换脚本（只读存档）
```

## 服务器路径（保持不变）

所有路径集中在 `env/paths.sh` 和 `common/project_paths.py`，数值与原项目完全相同：

| 内容 | 位置 |
|---|---|
| 数据 | `/home/seu/Desktop/detr/data/weld_only` |
| COCO 预训练权重 | `/home/seu/Desktop/detr/weights/` |
| DETR 系列虚拟环境 | `/home/seu/Desktop/detr/benchmarks/.venv`（基于 `/home/seu/Desktop/detr/.venv`） |
| CUDA 工具链 / 编译算子 | `/home/seu/Desktop/detr/benchmarks/toolchain`、`benchmarks/ops/` |
| YOLO 虚拟环境 | `/home/seu/Desktop/detr/benchmarks/weld_only/.venv_yolo`，复用 `/home/seu/anaconda3/envs/env1` |
| 训练输出（含权重） | `/home/seu/Desktop/detr/outputs/weld_only/` |
| 日志 / 报告 | `/home/seu/Desktop/detr/logs/`、`reports/weld_only/` |

本仓库可以克隆到服务器任意目录（例如 `/home/seu/Desktop/rtdetr1001`），脚本会自动定位代码，数据和环境仍从上表位置读取。
v1_base 的输出目录名与原来一致，所以原有的 `checkpoint.pth` / `training_pending.pth` 可以直接用新代码恢复训练。

## 运行

在服务器上、仓库根目录执行：

```bash
mkdir -p /home/seu/Desktop/detr/{logs,reports/weld_only,outputs/weld_only}

# 训练一个 DETR 系列模型（默认 v1_base）
bash scripts/train.sh detr
bash scripts/train.sh detr --version v2_xxx

# 断点恢复（评估待完成时优先用 training_pending.pth）
bash scripts/train.sh detr --resume outputs/weld_only/detr_r50_1280_120ep/checkpoint.pth

# YOLO26n
bash scripts/yolo_run.sh

# 七个模型后台顺序训练 + 测速；--resume 跳过已完成或已早停的模型
bash scripts/start_queue.sh
bash scripts/start_queue.sh --resume

# 推理性能测量
bash scripts/profile_run.sh detr --checkpoint /home/seu/Desktop/detr/outputs/weld_only/detr_r50_1280_120ep/best.pth

# 训练结束后，把日志和结果复制进对应版本文件夹，再提交到 Git
python3 common/collect_results.py detr          # 或 --all
```

`common/train.py` 支持 `--epochs`、`--early-stop-patience N`（0 为禁用）、`--batch-size`、`--output`、`--eval-only` 等参数，
`--output` 和 `--resume` 的相对路径以 `/home/seu/Desktop/detr` 为基准。输出目录已有训练状态时，需要 `--resume` 或换一个目录。

## 添加新版本（例如 v2：模型 + 优化）

1. 复制基线：`cp -r models/detr/v1_base models/detr/v2_<优化名>`，清空其中的 `logs/`、`results/`（保留 README）。
2. 在 `v2_<优化名>/code/` 里修改模型代码，或在 `config.json` 里修改训练参数；RT-DETR 的结构参数在 `rtdetr_native.yml`。
3. 在 `v2_<优化名>/README.md` 写清楚改了什么、为什么改，并在 `models/<模型>/README.md` 的版本表里加一行。
4. 训练：`bash scripts/train.sh detr --version v2_<优化名>`。输出写到
   `/home/seu/Desktop/detr/outputs/weld_only/detr_v2_<优化名>_r50_1280_120ep/`，不会覆盖基线。
5. 收集：`python3 common/collect_results.py detr --version v2_<优化名>`。

Deformable DETR / DINO 若改动了 CUDA 算子，需要用 `env/rebuild_environment.sh` 中的命令把新算子编译到另一个目录，
并相应调整 `common/model_factory.py` 中的 `OPS_ROOT` 用法。

## 模型与初始化

| 模型 | 来源 |
|---|---|
| RT-DETR R50-vd | `lyuwenyu/RT-DETR` 的 PyTorch 实现 |
| DETR R50 | `facebookresearch/detr` |
| Deformable DETR R50 | `fundamentalvision/Deformable-DETR` |
| DAB-DETR R50 | `IDEA-Research/DAB-DETR` |
| DN-DETR R50 | `IDEA-Research/DN-DETR` |
| DINO R50 4-scale | `IDEA-Research/DINO` |
| YOLO26n | `ultralytics==8.4.34` |

实验从各模型完整 COCO 检测预训练权重开始；分类头及类别相关嵌入适配为六类。权重来源与校验值见
`legacy/benchmarks/weights_manifest.json` 和 YOLO 配置。模型权重需要另行准备。

各模型 `code/` 是包含本地兼容性修复的上游源码快照，修改内容见同目录 `upstream.patch`；上游 commit 与源文件校验值见
`docs/source_manifest.json`（按整理前的目录记录）。RT-DETR 原始 checkout 的 commit 未留存，以源码文件校验值记录版本。各上游目录保留原许可证。

## 数据任务与训练参数

六个类别：`overlap`、`porosity`、`slag`、`spatter`、`undercut`、`weld`。螺栓 `luoshuan` 单独整理。

数据整理入口：`data_tools/prepare_separate_weld_bolts.py`；输出结构是 `data/weld_only` 与 `data/bolts_only`，各自含 images、labels 的
train/val 目录，以及 COCO annotations 和 YOLO data.yaml。焊接数据初始为 1865 张训练图、467 张验证图；按图片字节 SHA256 排除验证集与
训练集重合的 118 张图片后，实验使用 349 张验证图。训练集内部重复保留。

准备原始七类 COCO 数据到服务器 `data/weld` 后执行（脚本读写的都是服务器目录）：

```bash
mkdir -p /home/seu/Desktop/detr/reports/weld_only
python data_tools/prepare_separate_weld_bolts.py
python data_tools/remove_validation_duplicates.py --dataset /home/seu/Desktop/detr/data/weld_only
python data_tools/remove_validation_duplicates.py --dataset /home/seu/Desktop/detr/data/weld_only --apply
```

过滤脚本保存移出的图片、标签及原始元数据到数据目录内的 `excluded_validation_duplicates/`，保留 COCO 图片 ID。数据文件不随代码发布。

| 设置 | DETR 系列 | YOLO26n |
|---|---|---|
| 输入尺寸 | 1280×1280 | 1280×1280 |
| 轮次上限 | 120 | 120 |
| 有效 batch | 6 | 6，nbs=6 |
| seed | 42 | 42 |
| 优化器 | AdamW | AdamW |
| 学习率 | 主干外 1e-4，骨干 1e-5 | 0.001 |
| 调度 | 第 100 轮结束降低为 1/10 | 余弦，lrf=0.01 |
| AMP | 开启 | 开启 |
| 早停 | 验证 COCO mAP50-95，patience=20 | 原实验配置 patience=0 |

Deformable DETR 与 DINO 使用物理 batch 3、累积 2 次；其余 DETR 物理 batch 6。YOLO 参数保留其模型配方，包括 warmup 与数据增强。
六个 DETR 的早停规则是严格刷新最佳值才重置计数；相同值不重置，连续 20 个成功验证轮次无提升后结束。断点保存早停状态，恢复时结合检查点及
验证历史继续计数。评估前保存完整训练状态；COCO 评估使用独立 CPU 进程并可重试。队列在每个模型结束后测量最佳权重，再执行下一模型。

## 环境

验证环境为 Linux、Python 3.11、RTX 4090 和 CUDA 11.8：

- DETR：PyTorch 2.0.1+cu118、torchvision 0.15.2、NumPy 1.26.4；依赖见 `env/requirements/`。
- YOLO：PyTorch 2.1.0+cu118、torchvision 0.16.0、NumPy 1.24.1、Ultralytics 8.4.34；补充依赖见 `env/requirements/yolo.txt`。
- Deformable DETR、DINO 的自定义 CUDA 算子需要按本机 CUDA 工具链编译，产物位于服务器 `benchmarks/ops/`。

服务器已有环境无需重建；需要时按 `env/setup_environment.sh`、`env/rebuild_environment.sh` 的流程复用。

## 性能测量

RTX 4090、1280 方形输入、batch 1；GPU 空闲时，FP32 与混合精度分别使用独立进程，至少预热 20 次、测量 100 次。记录 Params、
模型前向延迟/FPS、包含 CPU 预处理/H2D/后处理的流程延迟，以及 PyTorch 和采样进程显存。流程计时不含读盘与解码。

完整 GFLOPs 尚未核算。部分 profiler 算子计数只作诊断，AMP 重入可能产生重复计数，不用于跨模型 GFLOPs 对比。
汇总工具为 `common/perf_training_summary.py`；字段定义见 `docs/perf_summary_fields.md`。

## 代码风格

本项目自己的代码用 black + ruff 格式化（配置在 `pyproject.toml`），`models/*/*/code/` 下的官方源码保持原样，以便和上游对照：

```bash
black . && ruff check .
```

本仓库只发布源码、配置、说明以及收集来的日志和结果。`.gitignore` 排除数据、模型权重、虚拟环境和本地凭据。

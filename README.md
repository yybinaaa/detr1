# detr1：焊接目标检测训练代码

保存 seu 服务器上使用的 YOLO26n 和六个 DETR 系列实验源码、配置与运行脚本。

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
| D-FINE-L（HGNetv2-B4） | `Peterande/D-FINE`，焊缝入口见 `dfine_weld/` |

实验从各模型完整 COCO 检测预训练权重开始；分类头及类别相关嵌入适配为六类。权重来源与校验值见 `benchmarks/weights_manifest.json` 和 YOLO 配置。模型权重需要另行准备。

上游 commit、本地兼容性补丁与源文件校验值见 `source_manifest.json`、`upstream_patches/`。RT-DETR 原始 checkout 的 commit 未留存，以本次源码文件校验值记录版本。各上游目录保留原许可证。

## 数据任务与训练参数

六个类别：`overlap`、`porosity`、`slag`、`spatter`、`undercut`、`weld`。螺栓 `luoshuan` 单独整理。

数据整理入口：`scripts/prepare_separate_weld_bolts.py`；输出结构是 `data/weld_only` 与 `data/bolts_only`，各自含 images、labels 的 train/val 目录，以及 COCO annotations 和 YOLO data.yaml。焊接数据初始为 1865 张训练图、467 张验证图；按图片字节 SHA256 排除验证集与训练集重合的 118 张图片后，实验使用 349 张验证图。训练集内部重复保留。

准备原始七类 COCO 数据到 `data/weld` 后，在仓库根目录执行：

```bash
mkdir -p reports/weld_only
python scripts/prepare_separate_weld_bolts.py
python scripts/remove_validation_duplicates.py --dataset data/weld_only
python scripts/remove_validation_duplicates.py --dataset data/weld_only --apply
```

过滤脚本是本次归档补充的可复用入口，未修改服务器正在使用的数据；它保存移出的图片、标签及原始元数据到数据目录内的 `excluded_validation_duplicates/`，保留 COCO 图片 ID。数据文件不随代码发布。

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

Deformable DETR 与 DINO 使用物理 batch 3、累积 2 次；其余 DETR 物理 batch 6。YOLO 参数保留其模型配方，包括 warmup 与数据增强。六个 DETR 的早停规则是严格刷新最佳值才重置计数；相同值不重置，连续 20 个成功验证轮次无提升后结束。断点保存早停状态，恢复时结合检查点及验证历史继续计数。YOLO 已执行实验的配置记录在 `yolo_config.yaml`。

## 目录

- `benchmarks/weld_only/`：六类训练器、YOLO 入口、早停、评估、性能测量、队列及验证脚本。
- `benchmarks/weld_only/configs/`：各模型训练参数与 RT-DETR 原生配置。
- `repos/`：六个官方模型的文本源码快照，包含本地兼容性修复。
- `dfine_weld/`：D-FINE-L 焊缝实验（GO-LSD 自蒸馏消融）的配置、训练与统一评估入口，协议对齐 `rtdetr_vs_yolo26` 的 A6，说明见 `dfine_weld/README.md`。
- `rtdetr_pytorch/`：RT-DETR 模型、损失、后处理与原生配置代码。
- `benchmarks/`：共享环境、COCO 权重转换、CUDA 算子检查，以及早期七类实验的代码。
- `scripts/`：数据转换、焊接/螺栓分离、环境准备与资源监控。

## 环境与路径

验证环境为 Linux、Python 3.11、RTX 4090 和 CUDA 11.8：

- DETR：PyTorch 2.0.1+cu118、torchvision 0.15.2、NumPy 1.26.4；依赖见根目录与 `benchmarks/` 的 requirements 文件。
- YOLO：PyTorch 2.1.0+cu118、torchvision 0.16.0、NumPy 1.24.1、Ultralytics 8.4.34；补充依赖见 `benchmarks/weld_only/yolo_requirements.txt`。
- Deformable DETR、DINO 等自定义 CUDA 算子需要按本机 CUDA 工具链编译。源码包含在上游模型目录，编译产物位于本地 `benchmarks/ops/`。

这是实际服务器代码快照。配置与部分脚本中使用 `/home/seu/Desktop/detr`，YOLO 环境复用 `/home/seu/anaconda3/envs/env1`。迁移到其他目录或机器时，先调整这些绝对路径与环境脚本，并准备数据、完整 COCO 权重和虚拟环境。服务器已有环境可按 `scripts/setup_environment.sh`、`benchmarks/rebuild_environment.sh` 的流程复用。虚拟环境、CUDA 工具链和编译产物需要本地准备。

## 运行

完成路径、环境、数据和权重准备后：

```bash
mkdir -p logs reports/weld_only outputs/weld_only benchmarks/ops

# 一个 DETR 系列模型
bash benchmarks/weld_only/run.sh detr

# 从保存状态恢复；评估待完成状态优先使用 training_pending.pth
bash benchmarks/weld_only/run.sh detr --resume outputs/weld_only/detr_r50_1280_120ep/checkpoint.pth

# YOLO26n
bash benchmarks/weld_only/yolo_run.sh

# 七个模型的后台顺序队列
bash benchmarks/weld_only/start_queue.sh

# 恢复队列：跳过已完成或已早停模型，复用同一最佳权重的成功性能报告
bash benchmarks/weld_only/start_queue.sh --resume
```

六类训练脚本允许 `--early-stop-patience N` 覆盖配置，0 为禁用。输出目录中已有检查点时，使用 `--resume` 或新目录。

评估前保存完整训练状态；COCO 评估使用独立 CPU 进程并可重试。队列在每个模型结束后测量最佳权重，再执行下一模型。

## 性能测量

```bash
bash benchmarks/weld_only/profile_run.sh detr \
  --checkpoint outputs/weld_only/detr_r50_1280_120ep/best.pth
```

RTX 4090、1280 方形输入、batch 1；GPU 空闲时，FP32 与混合精度分别使用独立进程，至少预热 20 次、测量 100 次。记录 Params、模型前向延迟/FPS、包含 CPU 预处理/H2D/后处理的流程延迟，以及 PyTorch 和采样进程显存。流程计时不含读盘与解码。

完整 GFLOPs 尚未核算。部分 profiler 算子计数只作诊断，AMP 重入可能产生重复计数，不用于跨模型 GFLOPs 对比。训练与性能汇总工具为 `perf_training_summary.py`；字段定义见 `perf_summary_fields.md`。

本仓库仅发布源码、配置和说明。`.gitignore` 将数据、预训练及训练权重、实验输出、日志、报告、虚拟环境和本地凭据排除在版本控制之外。

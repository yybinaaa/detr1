# 焊缝 7 类 DETR 模型实验

所有文件位于 `/home/seu/Desktop/detr`，沿用现有小写目录。原 RT-DETR 代码、环境、120 epoch 结果继续保留。

## 模型版本

| 名称 | 官方仓库目录 | 本次架构 |
|---|---|---|
| DETR | repos/detr | ResNet-50，100 queries，标准单尺度 |
| Deformable DETR | repos/deformable_detr | ResNet-50，4 scales，300 queries，官方基本版 |
| DAB-DETR | repos/dab_detr | ResNet-50，300 queries，标准 DAB |
| DN-DETR | repos/dn_detr | ResNet-50，DN-DAB-DETR，300 queries，启用 denoising |
| DINO | repos/dino | ResNet-50，4 scales，900 queries，官方 DINO_4scale 配置 |

`versions.json` 保存官方地址、完整 commit 和补丁校验值；`patches/` 保存修改记录。五个仓库各自保留 Git 历史标识。

## 数据和实验设置

直接复用 `data/weld/images/{train,val}` 和 `data/weld/annotations/instances_{train,val}.json`，不复制图像。2065 张训练图、517 张验证图；没有独立测试集。类别 ID 0–6：overlap、porosity、slag、spatter、undercut、weld、luoshuan。使用此前已清理的 COCO 标注，原始标注保留。

配置文件位于 `configs/`：固定 1280×1280、120 epochs、seed 42、AdamW、主学习率 1e-4、骨干 1e-5、第 100 epoch 后学习率乘 0.1、weight decay 1e-4、梯度裁剪 0.1、AMP、EMA。训练 photometric distort p=0.5、水平翻转 p=0.5；采用各官方 ResNet 骨干所需的 ImageNet normalization。

| 模型 | 训练微批量 | 梯度累积次数 | 有效 batch | 验证 batch |
|---|---:|---:|---:|---:|
| detr | 6 | 1 | 6 | 4 |
| deformable_detr | 3 | 2 | 6 | 4 |
| dab_detr | 6 | 1 | 6 | 4 |
| dn_detr | 6 | 1 | 6 | 4 |
| dino | 3 | 2 | 6 | 4 |

主要训练超参与此前 RT-DETR 的实际 resolved_config.yml 对齐；详细核对见 `../reports/training_protocol_comparison.json`。训练 AMP，验证 FP32；encoder/decoder bias 和 norm weight 不做权重衰减。数据进程 persistent_workers 与 prefetch_factor=2 对齐。模型结构、损失及所需输入归一化保留各官方实现。

训练 8 个 CPU 数据进程，验证 4 个。有效 batch 6，每个 epoch 使用随机打乱后的 2064/2065 张训练图；验证覆盖全部 517 张。物理 batch 6 放不下的模型使用梯度累积，具体差异如上表。

### 预训练权重与可比性

五个模型现已默认使用完整 COCO 检测预训练，文件均为 `weights/<模型名>/coco_r50.pth`。7 类分类输出层、去噪标签嵌入按任务重新初始化；骨干、Transformer 和框回归模块加载预训练参数。

DETR 使用官方原始文件；DAB-DETR 和 Deformable DETR 使用作者组织发布的 HF 版本，转换回原仓库参数名，并做数值输出对照。DINO 使用原始 `checkpoint0011_4scale.pth` 的镜像，SHA-256 已核验。DN-DETR 使用作者官方 detrex R50/50-epoch 发布（COCO AP 44.7），与最初 Google Drive AP 44.4 发布批次不同；转换只改参数名称并验证重复别名一致。

来源与哈希见 `weights_manifest.json`，转换映射见 `../reports/conversion_*.json`。所有模型统一为 COCO 检测预训练；但各官方预训练轮次和配方不同，仍需在比较中说明，不能称所有预训练条件完全相同。DINO 本文件为 COCO 12 epoch；DAB、Deformable、DN 本文件为 COCO 50 epoch。

此前 ImageNet 初始化的单 epoch 试跑作为流程检查历史保留，配置备份于 `configs_imagenet_smoke/`，不应当作新 COCO 配置的正式训练结果。新的 COCO 试跑记录单独保存。

## 环境复用和兼容修改

`benchmarks/.venv` 通过 `.pth` 复用原 `.venv` 的 torch 2.0.1+cu118、torchvision 0.15.2 等；额外包仅装入新环境。依赖见 `requirements-extra.txt`，实际版本见 `requirements-resolved.txt`。不要移动或删除原 `.venv`。

CUDA 11.8 编译工具位于 `benchmarks/toolchain`。Deformable DETR 和 DINO 的自定义算子分别编译到 `ops/` 两个子目录，运行时分进程加载。补丁修复 torchvision 版本比较、旧 THC 头文件、CUDA stream 头文件、AMP 下算子 FP32 执行及连续梯度输入，并让类别数可配置为 7。`check_operator.py` 对照官方 PyTorch 实现检查前向和反向；`rebuild_environment.sh` 可在现有项目与补丁仓库上重建环境及算子。

DN-DETR 原版注意力点积在本任务中检测到 FP16 分数溢出（约 98015，大于 FP16 上限 65504）；补丁仅将注意力分数计算转为 FP32，其余保持 AMP。对应日志与补丁均已保存。

共同训练入口 `train.py` 调用官方模型和损失实现，适配既有 COCO 数据、梯度累积、EMA、断点和评估。COCO 评估沿用此前验证过的 `StableCOCOeval`。

## 运行

```bash
cd /home/seu/Desktop/detr
# 单个模型，默认 120 epochs
./benchmarks/run.sh detr
# 或依次后台启动全部五个模型，默认每个 120 epochs
./benchmarks/start_all.sh
# 某个模型也可以单独选择
./benchmarks/start_all.sh --models dino
# 中断后恢复队列；已成功完成的模型会跳过
./benchmarks/start_all.sh --resume
```

队列顺序 DETR → Deformable DETR → DAB-DETR → DN-DETR → DINO；失败时停止，不继续吞掉错误。队列有锁，避免重复开启两个队列。单模型独立启动不受队列锁约束，请勿同时占用同一张卡。

```bash
# 单模型原目录断点续训
./benchmarks/run.sh detr --resume outputs/benchmarks/detr_r50_1280_120ep/checkpoint.pth
# 单独评估已有 EMA 权重，结果写新目录
./benchmarks/run.sh detr --resume outputs/benchmarks/detr_r50_1280_120ep/best.pth --eval-only --output outputs/benchmarks/detr_eval
# 选择 DETR 完整 COCO 预训练；输出分开
./benchmarks/run.sh detr --init coco --output outputs/benchmarks/detr_coco_120ep
```

全新训练不会覆盖已有 metrics.jsonl；需明确恢复或换输出目录。跨目录恢复会继承原目录 best.pth。

## 输出与检查

- `outputs/benchmarks/<模型>_r50_1280_120ep/`：正式训练输出。
- `checkpoint.pth`：最新断点；`best.pth`：验证 AP 最优；每 10 epochs 保存一个额外断点。
- `metrics.jsonl`：逐 epoch 损失、实际样本数、更新次数及 12 项 COCO 指标。
- `run_report.json`、`resources.json`：状态、显存、GPU、CPU 数据进程和检查结果。
- `config.json`、`upstream_args.json`：适配参数与官方模型参数；新运行记录 Git commit、补丁和标注哈希。
- `logs/<模型>_r50_1280_120ep.log`：队列日志；`reports/benchmark_queue_status.json`：队列状态。
- `reports/benchmark_smoke_v1.json`：五模型短试跑；`reports/benchmark_smoke_full_v2.json`：完整单 epoch 检查。

试跑输出 `smoke_*` 与正式输出隔离。单 epoch 指标用于检查流程，不代表收敛性能。已按用户要求启动五模型正式 120 epoch 队列，当前状态见 `../reports/benchmark_queue_status.json`。

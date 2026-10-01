# 六类焊接检测：七个模型最终对比

生成时间：2026-10-02T07:44:59.091834+08:00；服务器核验时间：2026-10-02T07:38:17.122192+08:00。

七个正式模型均已完成训练（包括正常早停）、统一 COCO 评估和 FP32/AMP 性能测量。逐一核验了最佳权重 SHA256、验证标注 SHA256、349张验证图以及推理输入和测量次数。

## 1. 主要结果

- RT-DETR 的统一 COCO mAP50–95 最高，为 47.57%；DINO 为 47.13%，相差 0.44 个百分点。

- 按最佳 mAP50–95 权重比较，DINO 的 mAP50 最高，为 67.83%，比 RT-DETR 高 0.62 个百分点。DINO 的独立最高 mAP50 为 68.01%（第 30 轮）。

- YOLO26n 参数量最少（2.51M），FP32 模型前向最快（4.10 ms，243.7 FPS）。RT-DETR 在本次 mAP50–95 和延迟的比较中取得较好的平衡。

上述差异来自同一划分、一次 seed=42 实验；未通过重复实验确认统计显著性，也不代表独立测试集或其他产线的表现。

## 2. 最佳权重的统一 COCO 精度

| 模型 | 实际轮次 | 最佳轮次 | mAP50–95 (%) | 同权重 mAP50 (%) | 结束原因 |
| --- | --- | --- | --- | --- | --- |
| RT-DETR R50-vd | 65 | 15 | 47.57 | 67.21 | 正常早停 |
| DINO R50 4-scale | 45 | 25 | 47.13 | 67.83 | 正常早停 |
| DN-DETR R50 | 99 | 79 | 43.96 | 61.92 | 正常早停 |
| Deformable DETR R50 | 68 | 48 | 43.46 | 61.91 | 正常早停 |
| DAB-DETR R50 | 62 | 42 | 42.96 | 61.30 | 正常早停 |
| DETR R50 | 120 | 115 | 42.84 | 60.92 | 达到120轮上限 |
| YOLO26n | 120 | 118 | 39.00 | 67.15 | 达到120轮上限 |

六个 DETR 模型按逐轮共享 StableCOCOeval 的最高 mAP50–95 选择 EMA 最佳权重。YOLO 的第118轮 best.pt 由 Ultralytics 原生 fitness 选择，再用同一 StableCOCOeval 进行一次重评；不能把该重评称为 YOLO 在所有轮次中的最高共享 COCO 分数。mAP50列为同一最佳权重的成绩。

YOLO 原生日志另计：最佳 mAP50–95 为 43.561%（第118轮），该轮 mAP50 为 67.448%；独立最高原生 mAP50 为 67.529%（第120轮）。原生指标和上述共享 COCO 指标不可混写。

### 独立最高 mAP50 与末轮结果

| 模型 | 独立最高共享 mAP50 (%) | 对应轮次 | 末轮共享 mAP50–95 (%) | 末轮共享 mAP50 (%) |
| --- | --- | --- | --- | --- |
| RT-DETR R50-vd | 67.21 | 15 | 46.29 | 64.95 |
| DINO R50 4-scale | 68.01 | 30 | 46.61 | 67.38 |
| DN-DETR R50 | 62.44 | 56 | 43.42 | 61.79 |
| Deformable DETR R50 | 62.76 | 61 | 42.80 | 62.02 |
| DAB-DETR R50 | 61.62 | 55 | 42.61 | 61.12 |
| DETR R50 | 61.08 | 118 | 42.73 | 61.04 |
| YOLO26n | 未记录 | 无逐轮共享历史 | 未记录 | 未记录 |

## 3. 推理参数、延迟和 FPS

测量设备为 RTX 4090。1280×1280、batch=1，FP32 与 AMP FP16 分别在独立进程中测量；每个范围至少预热20次、测量100次，开始时确认 GPU 空闲。原生模型未做 YOLO fuse 或 RT-DETR deploy。AMP 是 autocast 混合精度，不等同于将模型全部权重转换为纯 FP16。

### FP32

| 模型 | Params (M) | 前向均值 (ms) | 前向 p95 (ms) | 前向 FPS | 流程均值 (ms) | 流程 FPS |
| --- | --- | --- | --- | --- | --- | --- |
| RT-DETR R50-vd | 42.74 | 26.93 | 30.30 | 37.1 | 67.12 | 14.9 |
| DINO R50 4-scale | 46.83 | 53.27 | 66.62 | 18.8 | 95.82 | 10.4 |
| DN-DETR R50 | 43.65 | 25.03 | 25.13 | 39.9 | 65.70 | 15.2 |
| Deformable DETR R50 | 40.05 | 39.02 | 39.21 | 25.6 | 84.97 | 11.8 |
| DAB-DETR R50 | 43.65 | 28.13 | 30.44 | 35.5 | 64.20 | 15.6 |
| DETR R50 | 41.50 | 21.86 | 21.94 | 45.7 | 64.17 | 15.6 |
| YOLO26n | 2.51 | 4.10 | 4.40 | 243.7 | 68.97 | 14.5 |

### AMP FP16

| 模型 | Params (M) | 前向均值 (ms) | 前向 p95 (ms) | 前向 FPS | 流程均值 (ms) | 流程 FPS |
| --- | --- | --- | --- | --- | --- | --- |
| RT-DETR R50-vd | 42.74 | 21.27 | 23.30 | 47.0 | 62.15 | 16.1 |
| DINO R50 4-scale | 46.83 | 32.89 | 33.13 | 30.4 | 76.79 | 13.0 |
| DN-DETR R50 | 43.65 | 22.55 | 22.91 | 44.3 | 65.81 | 15.2 |
| Deformable DETR R50 | 40.05 | 27.82 | 27.95 | 35.9 | 72.10 | 13.9 |
| DAB-DETR R50 | 43.65 | 22.48 | 26.18 | 44.5 | 61.08 | 16.4 |
| DETR R50 | 41.50 | 17.93 | 18.10 | 55.8 | 58.25 | 17.2 |
| YOLO26n | 2.51 | 4.89 | 5.09 | 204.5 | 72.37 | 13.8 |

前向时间只包含模型计算及相应同步。流程时间包括已解码原图的 CPU 预处理、H2D、模型计算、后处理及结果返回 CPU，不含文件读盘与图片解码。原图分辨率较高，CPU预处理占较多时间；流程FPS不能与模型前向FPS互换。各模型使用原生后处理，详见完整 JSON 的来源字段。

Params为加载模型的全部参数；YOLO26n 包含检查点保留的训练检测分支，不等同于仅推理分支实际访问的参数。完整 GFLOPs 尚无可核验统计，全部标记未测量；部分 conv/matmul 计数不作为完整 GFLOPs。

## 4. 训练显存、耗时与停止情况

| 模型 | 训练 allocated峰值 (GiB) | 训练 reserved峰值 (GiB) | 报告耗时 (小时) | 实际/最佳轮次 |
| --- | --- | --- | --- | --- |
| RT-DETR R50-vd | 16.33 | 未记录 | 2.41 | 65/15 |
| DINO R50 4-scale | 14.23 | 16.76 | 2.63 | 45/25 |
| DN-DETR R50 | 16.55 | 17.26 | 3.19 | 99/79 |
| Deformable DETR R50 | 13.35 | 16.20 | 3.36 | 68/48 |
| DAB-DETR R50 | 13.86 | 14.95 | 1.82 | 62/42 |
| DETR R50 | 13.75 | 15.14 | 3.39 | 120/115 |
| YOLO26n | 5.03 | 7.53 | 1.03 | 120/118 |

显存峰值范围包含训练和原生验证；allocated为PyTorch实际分配，reserved为其缓存池预留，两者不能互换。RT-DETR在应用早停时关闭旧进程，reserved峰值未保存；allocated取累计训练日志的峰值，不用当前 nvidia-smi 占用替代历史峰值。

耗时按 run_report.json 的 elapsed_seconds，可能包含初始化、验证和最终评估；不是纯GPU计算时间，也不自动当作所有断点恢复阶段的累计时间。未建立跨恢复阶段的可靠累计计时。已记录的最高训练 reserved峰值为 DN-DETR 的17.26 GiB，RT-DETR 的该字段缺失。

### 早停说明

六个 DETR 模型以验证 mAP50–95 严格刷新最佳值重置计数，连续20个成功验证轮次未提升则停止，最大120轮。Deformable DETR、DAB-DETR、DN-DETR、DINO 分别在最佳轮次后20轮停止。DETR达到120轮上限。

RT-DETR在第65轮才按用户要求应用早停；当时最佳在第15轮，已有50轮无提升，所以保留第65轮最近完整状态并结束，不能描述成从第一轮启用patience=20。YOLO此前已完成120轮，历史patience=0，保留实际结果。多数早停模型未到第100轮的学习率下降阶段。

## 5. 推理显存

单位统一为MiB。PyTorch峰值取前向/流程两种范围的较大值；NVML为推理单进程采样峰值，包括CUDA上下文等开销，采样可能漏掉短暂峰值。不是整张GPU的占用。

### FP32

| 模型 | PyTorch allocated峰值 (MiB) | PyTorch reserved峰值 (MiB) | NVML进程采样峰值 (MiB) |
| --- | --- | --- | --- |
| RT-DETR R50-vd | 745.0 | 904.0 | 1372 |
| DINO R50 4-scale | 1080.6 | 1558.0 | 2026 |
| DN-DETR R50 | 639.8 | 734.0 | 1202 |
| Deformable DETR R50 | 788.6 | 1130.0 | 1598 |
| DAB-DETR R50 | 639.8 | 734.0 | 1202 |
| DETR R50 | 631.6 | 722.0 | 1190 |
| YOLO26n | 163.1 | 194.0 | 710 |

### AMP FP16

| 模型 | PyTorch allocated峰值 (MiB) | PyTorch reserved峰值 (MiB) | NVML进程采样峰值 (MiB) |
| --- | --- | --- | --- |
| RT-DETR R50-vd | 695.4 | 1084.0 | 1558 |
| DINO R50 4-scale | 868.5 | 1234.0 | 1708 |
| DN-DETR R50 | 589.8 | 954.0 | 1428 |
| Deformable DETR R50 | 706.3 | 928.0 | 1402 |
| DAB-DETR R50 | 589.8 | 952.0 | 1426 |
| DETR R50 | 581.6 | 930.0 | 1404 |
| YOLO26n | 227.2 | 328.0 | 850 |

## 6. 数据与训练设置

仅焊缝及五类缺陷：overlap、porosity、slag、spatter、undercut、weld；螺栓数据单独保存，未参加本次训练/验证。

训练1865张、13861个标注框；验证由467张排除与训练集字节完全相同的118张后，剩349张、2514个框。跨划分相同图片数为0。训练内部223个重复文件条目及5组标注变体保留，验证内部16个重复文件条目保留。本报告是参与最佳权重选择的验证集结果，没有新增独立测试集成绩。

| 类别 | 训练框数 | 验证框数 |
| --- | --- | --- |
| overlap | 2445 | 112 |
| porosity | 7981 | 1636 |
| slag | 2261 | 453 |
| spatter | 478 | 130 |
| undercut | 285 | 77 |
| weld | 411 | 106 |

共同设置：1280×1280，seed=42，有效batch=6，AMP训练，最多120轮。Deformable DETR和DINO使用物理batch3、累积2次，其他DETR物理batch6。DETR每轮训练记录1860张，由drop_last及累积批次对齐产生，数据成员仍为1865张；随机打乱后每轮舍弃的尾部不固定。

DETR系列：AdamW，主学习率1e-4、骨干1e-5、weight_decay=1e-4、betas=(0.9,0.999)、clip=0.1；第100轮结束后学习率×0.1，EMA decay=0.9999，warmups=2000。采用原生模型结构、损失和相应增强。YOLO保留其配方：AdamW，lr0=0.001、weight_decay=0.0005、余弦调度、lrf=0.01、warmup5轮、nbs=6；完整增强参数见JSON。

## 7. 预训练来源与可追溯性

七个模型均从完整 COCO 检测预训练模型初始化，再适配六类分类头/类别相关嵌入；没有从先前的七类焊接权重开始本次实验。各模型的COCO训练配方、训练轮数和权重来源存在差异，本次对比不能视作控制所有预训练因素的架构消融。

| 模型 | 预训练权重来源 | 格式/转换说明 |
| --- | --- | --- |
| RT-DETR R50-vd | [lyuwenyu/RT-DETR](https://github.com/lyuwenyu/storage/releases/download/v0.1/rtdetr_r50vd_6x_coco_from_paddle.pth) | official Paddle-trained COCO weights published for PyTorch |
| DETR R50 | [facebookresearch/detr](https://dl.fbaipublicfiles.com/detr/detr-r50-e632da11.pth) | original checkpoint |
| Deformable DETR R50 | [SenseTime](https://huggingface.co/SenseTime/deformable-detr/tree/83ecd26945199939cb82806f988debdb71e6f43e) | official HF tensors converted back to native repository; numerical parity checked |
| DAB-DETR R50 | [IDEA-Research](https://huggingface.co/IDEA-Research/dab-detr-resnet-50/tree/d8e2856ee1f7a28088f0b8069ceebf2a44cb5042) | official HF tensors converted back to native repository; numerical parity checked |
| DN-DETR R50 | [IDEA-Research/detrex](https://github.com/IDEA-Research/detrex-storage/releases/download/v0.1.0/dn_detr_r50_50ep.pth) | official detrex R50 checkpoint, exact tensor-key conversion to native DN-DETR |
| DINO R50 4-scale | [IDEA-Research/DINO](https://github.com/IDEA-Research/DINO) | original checkpoint0011_4scale.pth mirrored unchanged |
| YOLO26n | [Ultralytics](https://docs.ultralytics.com/models/yolo26/) | full 80-class COCO detection checkpoint, yolo26n.pt |

Deformable DETR、DAB-DETR官方HF张量转换回原生仓库，并做过数值一致性检查。DN-DETR采用官方detrex发布的R50 50轮COCO权重，进行张量键映射；该发布不同于最早Google Drive权重。DINO采用官方12轮4-scale checkpoint的未修改镜像。RT-DETR来自官方发布的Paddle训练权重的PyTorch版本。

### 预训练权重 SHA256

| 模型 | SHA256 |
| --- | --- |
| RT-DETR R50-vd | `dfaafa5a3d29958a360c35f1fad553a6f287bfae9967e8ee007e65cff21ddf45` |
| DETR R50 | `e632da11ec76ae67bac2f8579fbed3724e08dead7d200ca13e019b197784eadc` |
| Deformable DETR R50 | `0f23ec2a58955371d7c7f3e5b3f9422cb573437786adaad3d6e6d2a947b3220f` |
| DAB-DETR R50 | `6dc1f9f301ad8c9dc426fbc0975ba575e150080176bba09b60d661aec9fb09e2` |
| DN-DETR R50 | `635b1813bbb45c13739497307aa2254208247b4e4552e17e049d5eb3f1f861d1` |
| DINO R50 4-scale | `0bcd6b0c33d60ed33461ce6f02ce5797a819c7c02eb7e15b76adfb6df307955a` |
| YOLO26n | `9b09cc8bf347f0fc8a5f7657480587f25db09b34bf33b0652110fb03a8ad4fef` |

### 最佳权重 SHA256

| 模型 | SHA256 |
| --- | --- |
| RT-DETR R50-vd | `a56b70d3a33f72e8e40abcccc479e0ca9f997f81ba7529b3bc238269036ab7ac` |
| DETR R50 | `400ef5d476215ba69b4590ed878e341fabd1c43192b9392bedd16d1dd67e7449` |
| Deformable DETR R50 | `c0cc4726173353ad7c12aa8017bec1f05cc87cad531be73e246a2e06ea8d8277` |
| DAB-DETR R50 | `309d79e86ddc690f0fa6f0952f36e194504055e02fe2bc4d125ea029b16dc56e` |
| DN-DETR R50 | `dd7c4fd7e68ce14d87770e0305a7df0c3ce7a22d2247d310c48ef1f269e40388` |
| DINO R50 4-scale | `ceb2ad9929c8f6a779c4ec27cc46a02ddfff1c485f5fb42bb14f3e0f94222b53` |
| YOLO26n | `addbbccc05fa1ddcbba07232d4e0aea2dccb0c0d03a9ef194bc39ecba635908a` |

### 来源与文件

验证标注SHA256：`d0d14670a74b0e5f8b3e63bc00acc8a37f6275c1ba706734f557c6641e5a11d9`；训练标注SHA256：`9b39f1bca8eed468db25ca88d892775deeb9d09e0eb893e2467018708d5e80f3`。

来源：服务器 outputs/weld_only/*/{run_report.json,metrics.jsonl,results.csv,unified_coco_metrics.json} 与 reports/weld_only/performance/*.json；排除所有smoke和旧七类实验。性能报告与最佳权重逐一匹配。完整配置、预训练来源、报告路径、早停状态及核验记录在 final_comparison.json 中。

final_comparison.csv 为每模型一行的扁平指标表：共享AP以0–1比例保存，显存以MiB保存；列名直接区分fp32/autocast_fp16、forward/pipeline及allocated/reserved/NVML。空值表示未记录或不可核验。

报告保存在服务器 /home/seu/Desktop/detr/reports/weld_only/ 和本地 weld_only_final_results。数据、权重、日志和本次结果均未上传 GitHub。

# RT-DETR 与 YOLO26 对比实验

重复灰度通道的 INT8 部署实验见[首层权重重分配与配对复测](quant/GRAY_SPLIT.md)。

KDG18 的 INT8 实验使用 #151 已保存的预测和引擎。服务器命令见[配对诊断、校准和部署复验](quant/PTQ_FOLLOWUP.md)；蒸馏收益、分数与框、阈值及校准波动的对照见[扩展实验 5–10](quant/PTQ_ABLATIONS.md)。

#158 复用原始 KDG18 和 PA18 的归档，逐个核查漏检、解码速度和 ORT 重放，再按两级条件续训。[服务器命令与回报口径](KDG18_FOLLOWUP.md)

按《RT-DETR 与 YOLO26 对比实验设计》（2026-10-02，含第 7 节导出与量化）实现的焊缝六类对比实验代码。
训练循环复用 `benchmarks/weld_only/` 的两个训练器。实验配方按用途拆分，编辑和校验方法见[配方目录](experiments/README.md)。

### 在同一进程运行多个 RT-DETR 配方

命令行仍使用 `bash rtdetr_vs_yolo26/run.sh`。Python 调用方应保留 `hooks = rtdetr_lib.configure(exp, cfg_dir)` 的返回值。通过 `hooks.build('rtdetr')` 构建模型、`hooks.dataset(...)` 创建数据集，用 `weld_train.main(argv, hooks=hooks)` 启动训练。传入的参数列表含程序名。直接创建 `ComparisonDataset` 时显式传入 `experiment=exp`，让数据预处理跟随当前模型。

`TrainingHooks` 保存本次运行的路径、采样、权重加载、前向、损失、评估和 EMA 回调。`training_strategies.py` 按顺序组合蒸馏、辅助训练、剪枝、冻结 stem 与部署期显式 QAT。每次调用 `configure` 都从默认设置开始。数据集根目录和类别仍由进程启动时的 `DETR_DATASET` 选择，不同数据集继续用独立进程。

数据、权重、虚拟环境和输出仍在服务器 `/home/seu/Desktop/detr` 下的原位置；所有结果写到 `outputs/rtdetr_vs_yolo26/<编号>_s<种子>/`。

## SEU 集成修补版

已为现有服务器目录适配；入口、验证步骤和统计口径见 [SERVER_SETUP.md](SERVER_SETUP.md)。
总指标及六类均补齐 AP50:95、AP50、AR100、AR50_100，汇总每个 seed 及均值±样本标准差。
推理报告补齐 FPS、平均/P95 延迟、加载与推理阶段显存；GFLOPs 标为部分算子计数。
恢复训练会在写文件前核验实验、seed、配置、权重和冻结数据；TensorRT 构建前要求完整 ONNX FP32 核对通过。
所有正式入口核验图片内容哈希，子集试跑不能代替完整验证。

```bash
bash rtdetr_vs_yolo26/run.sh preflight
bash rtdetr_vs_yolo26/run.sh checks
```

## 实验矩阵（文档表 3、表 4）

| 编号 | 模型 | 配置 | 轮数 | 预训练权重 |
|---|---|---|---|---|
| A1 | RT-DETR-R50 | 现有 `rtdetr_native.yml`，拉伸 1280，颜色扰动 + 水平翻转 | 120（第 100 轮降学习率） | `weights/rtdetr_r50vd_coco.pth` |
| A2 | RT-DETR-R18 | `configs/rtdetr_r18_native.yml`，由官方 r18 配置派生 | 120 | `weights/rtdetr_r18vd_dec3_6x_coco.pth`（需下载） |
| A3 | YOLO26-n | `configs/yolo26_heavy.yaml`（现有重增强） | 200 | `yolo26n.pt` |
| A4 | YOLO26-l | 重增强 | 200 | `yolo26l.pt`（需下载） |
| A5 | YOLO26-x | 重增强 | 200 | `yolo26x.pt`（需下载） |
| A6 | RT-DETR-R50 | A1 + 官方 RandomZoomOut、RandomIoUCrop(p=0.8) | 120 | 同 A1 |
| B1_l / B1_x | YOLO26-l / x | `configs/yolo26_light.yaml`：mosaic、copy_paste、mixup、degrees、flipud 全为 0 | 200 | 同 A4 / A5 |
| B2 | RT-DETR-R50 | 长边缩放到 1280，居中填充（114）到 1280×1280，后处理先去填充再除缩放比 | 120 | 同 A1 |

全部定义在 `experiments.yaml`，包括主表的候选方案、表 10 的对比对、第 1/2 轮安排和权重的 SHA256。

### 改进实验（选型之后）

在 A6 上每次只改一处，其余（输入 1280、配方、轮数、种子和评估）都与 A6 相同，结果直接和 A6 比。定义在 `experiments.yaml` 的 `improvements` 段，不进选型矩阵（`experiments`），选型的汇总、队列和冻结选择不受影响。2026-10-17 起只跑 seed 42，按 best 与 A6 seed 42 配对，结论见 `results/improvements/`。

**早停**：2026-10-28 起新加的条目写 `early_stop_patience: 20`，验证 AP50:95 连续 20 轮没有创新高（持平不算）就停止训练，训练器在 `run_report.json` 里记 `early_stopped` 和停止轮次。用现有曲线回放，A6 三个种子、H1、F4、NF4 的 best 都不变，能省 11%–34% 的时间。last 变成停止那一轮的权重，`evaluate --weights last` 会接受它，但不再与跑满 120 轮的 last 可比，所以按 best 比较。C1 到 NF4 没有这个字段，仍是跑满 120 轮。

| 编号 | 相对 A6 的改动 | 针对的问题 |
|---|---|---|
| C1 | 分类损失 VFL 换成 DEIM 的 MAL（`mal_criterion.py`，gamma 1.5）；模型配置 `configs/rtdetr_native_mal.yml` 只有损失一段与 A6 不同 | #27 诊断中最大的漏检来源：同类框位置对（IoU ≥ 0.5）但分数低于阈值 |
| H1 | 训练和推理输入 1280 改为 1600（`configs/rtdetr_r50_1600.json`、`configs/rtdetr_native_1600.yml`）；显存不够放 batch 6，改为物理 batch 3、梯度累积 2，有效 batch 仍为 6 | 气孔缩到 1280 后中位数约 10 px；只放大推理时“完全没框”减少、大气孔变差，需要重训检验 |
| N1 | 框损失加 NWD（`nwd_criterion.py`，1 − NWD，权重 2，C = 12.8 px）；L1、GIoU、VFL 与匹配不变（`configs/rtdetr_native_nwd_loss.yml`） | 气孔框不准：同类 0.1 ≤ IoU < 0.5 的误检去掉后气孔 AP50 可涨 12–14；GIoU 对 10 px 的框太苛刻 |
| N2 | 同 N1，匈牙利匹配代价再加 NWD（权重 2）（`configs/rtdetr_native_nwd.yml`） | 小目标的标签分配也按 NWD |
| F4 | 加骨干 C2 的 stride-4 特征层，编码器与解码器都用四层（`configs/rtdetr_native_stride4.yml`）；COCO 权重逐层映射（`stride4_init.py`）；物理 batch 3、梯度累积 2（`configs/rtdetr_r50_stride4.json`） | 气孔在 stride 8 上只占 1–2 个格子；H1 放大输入只涨 0.15 |
| NF4 | F4 与 N2 的组合：stride-4 特征层 + NWD 损失与匹配（`configs/rtdetr_native_nwd_stride4.yml`），权重映射与 batch 同 F4 | 看更细的特征层和对小框更宽容的损失、分配能否叠加 |
| V2 | 分类损失 VFL 的权重 1 改为 2（`configs/rtdetr_native_vfl2.yml`），20 轮早停 | 气孔有 26% 是框对但分数低于阈值；D-FINE 上同样的改动（P4）比 D1 高 0.51 |
| Q5 | 解码器查询数 300 改为 500，后处理仍取前 300 个框（`configs/rtdetr_native_q500.yml`），20 轮早停 | 单张图最多 87 个气孔；D-FINE 上同样的改动（P6）比 D1 高 0.51 |
| V3 | VFL 权重 1 改为 3（`configs/rtdetr_native_vfl3.yml`），20 轮早停 | V2（权重 2）比 A6 seed 42 高 0.62、AP75 高 2.3，看权重继续加大是否更好 |
| V4 | VFL 权重 1 改为 4（`configs/rtdetr_native_vfl4.yml`），20 轮早停 | 与 V2、V3 一起看分类损失权重的剂量效应 |
| VC | 同 V2，匈牙利匹配的分类代价 2 改为 4（`configs/rtdetr_native_vfl2_cls4.yml`），20 轮早停 | 让匹配和损失一样更看重分类分数 |
| VM | 分类损失换成 MAL（同 C1），权重 1 改为 2（`configs/rtdetr_native_mal2.yml`），20 轮早停 | VFL 按 IoU 给正样本加权，小气孔 IoU 低、分数被压低；MAL 正样本权重为 1 |
| VH | 同 H1（1600 输入，物理 batch 3、梯度累积 2），VFL 权重 1 改为 2（`configs/rtdetr_native_1600_vfl2.yml`），20 轮早停 | 叠加两个比 A6 seed 42 高的改动（H1 +0.49、V2 +0.62） |
| V3G | 同 V3，VFL 的 gamma 2.0 改为 1.5（`configs/rtdetr_native_vfl3_gamma15.yml`），20 轮早停 | V3 是目前最高的单种子结果；gamma 变小后低分负样本在损失里占得更多 |
| V3A | 同 V3，VFL 负样本权重 alpha 0.75 改为 0.5（`configs/rtdetr_native_vfl3_alpha05.yml`），20 轮早停 | 正样本权重不变、负样本减轻，进一步偏向“框对但分数低”的目标 |
| V3D | 同 V3，去噪查询预算 100 改为 200（`configs/rtdetr_native_vfl3_dn200.yml`），20 轮早停 | 去噪组数 = 100 // batch 内单张图最多的目标数，多气孔的图一进 batch 就只剩 1 组 |
| V3K | 同 V3，匈牙利匹配的分类代价 2 改为 1（`configs/rtdetr_native_vfl3_cls1.yml`），20 轮早停 | VC（V2 上分类代价 2 改为 4）比 V2 低 0.68，看反方向 |
| V3W | 同 V3，AdamW 的 weight decay 1e-4 改为 5e-4（`configs/rtdetr_r50_wd5e4.json`），20 轮早停 | A6、C1、H1 的验证曲线 60–80 轮见顶后缓慢下降，第 100 轮降学习率后仍在下降，像过拟合 |
| KC5 | 同 V3K，匈牙利匹配的分类代价再从 1 降到 0.5（`configs/rtdetr_native_vfl3_cls05.yml`），20 轮早停 | 分类代价 4、2、1 依次为 V2−0.68、V3、V3+0.18，看继续降低是否还有用 |
| KG4 | 同 V3K，匈牙利匹配的 GIoU 代价 2 改为 4（`configs/rtdetr_native_vfl3_cls1_giou4.yml`），20 轮早停 | 从框的一侧降低分类在匹配代价里的占比，与 KC5 对照 |
| KD2 | 同 V3K，去噪查询预算 100 改为 200（`configs/rtdetr_native_vfl3_cls1_dn200.yml`），20 轮早停 | V3D（同样改动加在 V3 上）与 V3 打平，最好轮次从 77 提前到 43 |
| KL3 | 同 V3K，GIoU 损失权重 2 改为 3（`configs/rtdetr_native_vfl3_cls1_lgiou3.yml`），20 轮早停 | VFL 权重加到 3 后框损失在总损失里的占比下降，把 GIoU 部分补回一些 |
| KQ2 | 同 V3K，解码器查询数 300 改为 200（`configs/rtdetr_native_vfl3_cls1_q200.yml`），20 轮早停 | Q5（A6 上 500 个查询）气孔 −1.87、其余五类合计 −1.20，看反方向 |

**蒸馏到 RT-DETR-R18（轻量化部署）**：学生是 R18（20 M 参数，PyTorch 前向约为 R50 的 38%），先用 A6 的配方（官方增强、20 轮早停）跑学生基线 R18A，蒸馏实验再在 R18A 上加一个冻结的 R50 老师（`distill.py`），结论与 R18A 比。老师权重是服务器上老师 seed 42 的 `best.pth`，训练前校验 SHA256；老师只在训练时用，评估、EMA 和保存的权重里只有学生。

| 编号 | 相对 R18A 的改动 | 针对的问题 |
|---|---|---|
| R18A | 学生基线：同 A2（R18，COCO 预训练），增强改为 A6 的官方增强，20 轮早停 | A2 只有颜色扰动和翻转，seed 42 best 46.21，比 A6 低 3.5 |
| DF18 | A6 老师的编码器特征蒸馏：三层 256 通道特征逐通道做空间 softmax 的 KL（CWD，tau 1，权重 5） | 学生的特征图与老师同尺寸、同通道数，直接对齐 |
| DQ18 | A6 老师的查询蒸馏：学生在老师选出的 300 个编码器位置、以老师的初始框再解码一次，各层分数对齐老师最后一层（sigmoid KL），框对齐老师（5 L1 + 2 GIoU，按老师最高分加权）；编码器头在同样位置对齐老师的编码器头（KD-DETR 的一致蒸馏点） | 匈牙利匹配下学生和老师的输出没有一一对应，用同一组查询位置让它们对应上 |
| DFQ18 | DF18 与 DQ18 两种蒸馏同时加 | 看是否叠加 |
| DFQ18K | 同 DFQ18，老师换成 V3K（seed 42 best 50.63） | 看更强的老师能否带来更好的学生 |

**复现论文仓库里的蒸馏文献**：从论文阅读仓库收录的四篇 DETR 蒸馏论文（KD-DETR、RT-DETRv4、DETRDistill、D3ETR）里选了两条线复现，都只在训练时加损失，推理结构和速度不变。

| 编号 | 改动 | 来源与依据 |
|---|---|---|
| KDG18 | 同 DQ18，另加 300 个通用蒸馏点：每步从三层特征图的有效位置里均匀随机抽 300 个，以老师在该处的编码器框为初始框，老师再解码一次作为目标；与专用点一起按老师最高分加权、统一归一化 | KD-DETR（CVPR 2024）的通用加专用蒸馏点；论文消融里通用点在专用点和前景加权之上再加 1.2 AP，与 DQ18 比看这一项 |
| VD18 | 同 R18A，加语义注入（DSI）：AIFI 输出 F5 经训练期线性投影（256→768）与冻结 DINOv2 ViT-B/14 的 patch 特征逐位置对齐（1 − 余弦）；GAM 每轮按 AIFI 梯度占比调整权重（初始 5，目标 3.5% ± 0.25%） | RT-DETRv4（ECCV 2026）；老师是视觉大模型，带来检测器老师没有的语义信息 |
| VDA6 | 同 A6，加同样的语义注入（GAM 初始 15，目标 2% ± 0.1%） | 看能否抬高 R50 本身；与 A6 配对登记台账，有效的话它也是更强的蒸馏老师 |

**KDG18 之后的跟进**：KDG18 的 R18 学生 seed 42 best 50.97，比学生基线 R18A 高 1.33，也超过了老师 A6（49.71）。下面两组各只改一处：

| 编号 | 改动 | 看什么 |
|---|---|---|
| KDG50 | 学生换回 R50（与 A6 完全相同的配方），老师和蒸馏同 KDG18 | 同尺寸自蒸馏能否直接抬高 A6；与 A6 配对登记 |
| KDGK18 | 同 KDG18，老师换成 V3K（seed 42 best 50.63） | 老师强 0.9 时学生能跟着涨多少；与 KDG18 比 |

**气孔诊断之后**：#89 的诊断（`results/rtdetr_vs_yolo26_distill_r18_errors_2026-11-02/`）显示，在 0.5 阈值下 KDG18 检对的气孔与 R18A 一样多（43.2% 对 43.5%，A6 48.7%），与 A6 的差距在分数偏低（31.0% 对 26.3%）和最小的框（8 px 以下召回 26.5% 对 32.4%）。KD-DETR 按老师最高分给蒸馏点加权，小而分数低的气孔点权重小。下面两组各只改一处，都与 KDG18 比：

| 编号 | 改动 | 看什么 |
|---|---|---|
| KDS18 | 同 KDG18，每个蒸馏点的权重再乘 clamp(32 px ÷ 老师框边长, 1, 4)：1280 下边长 16 px 的框 2 倍、8 px 及以下 4 倍，32 px 以上不变；仍按权重之和归一化（`distill.small_boost: 4`，我们新加的） | 提高小目标蒸馏点的权重能否把老师对小气孔的检出传过来 |
| KDGF18 | 同 KDG18，另加编码器三层输出的 CWD 特征蒸馏（tau 1，权重 5，同 DF18） | 查询蒸馏只对齐输出；再对齐编码器特征能否把小气孔依赖的细节特征也传过来 |

**真值感知的查询蒸馏**：#94 的诊断（`results/rtdetr_vs_yolo26_distill_kd_followup_errors_2026-11-03/`）显示，学生丢掉的气孔大多是框对了但分数低（低分占全部气孔：KDG18 31.0%、KDGK18 36.7%、A6 26.3%），KDGK18 还把 V3K 老师的低分学了过去。KD-DETR 的采样和加权都跟着老师的置信度走：老师给低分的气孔很少被采到，采到了权重也小，还把低分教给学生。下面四组各用训练真值改其中一处（KDA18 三处都改），都与 KDG18 比：

| 编号 | 改动 | 看什么 |
|---|---|---|
| KDP18 | 同 KDG18，另为每个真值框加 10 个蒸馏点：老师编码器建议框与它 IoU 最高的 10 个位置，逐名次轮流取，每张图最多 300 个；由老师第二次解码，权重仍按老师最高分（`distill.gt_points: 10`） | 采样：在真值位置补点能否把老师对气孔的判断传过来（参考 KD-DETR 异构蒸馏的 IoU 采样、CLoCKDistill 的真值查询） |
| KDM18 | 同 KDG18，老师在全部蒸馏点上的预测与真值一对一匈牙利匹配（代价同 A6），匹配上的点权重由老师最高分改为老师框与真值的 IoU（`distill.matched_iou_weight: true`） | 加权：按定位质量给“框对分低”的点足够权重（参考 D-FINE 的 DDF 解耦加权、DETRDistill 的质量分） |
| KDR18 | 同 KDG18，匹配同 KDM18，匹配上的点在真值类别上的分数目标取 max(老师分数, IoU)，权重不变（`distill.matched_iou_target: true`） | 目标：不再把老师的低分教给学生（RT-DETR 自己的 VFL 目标就是 IoU） |
| KDA18 | 同 KDG18，三项合用 | 总效果；与前三组一起构成消融 |

三个选项默认关闭，已有实验的计算和 `DISTILL_TEACHER` 日志不变；开了匹配时 `DISTILL` 行多出本批匹配点的数量 `matched`、平均 IoU `matched_iou` 和老师平均最高分 `matched_score`。

**老师质量下限**：#101 的四组都没把气孔的低分比例从 R18A 的水平拉下来（九组诊断 `results/rtdetr_vs_yolo26_distill_gt_aware_errors_2026-11-06/`：低分占全部气孔，R18A 32.6%，七个 KD 学生 31.0%–32.9%，A6 26.3%）。这些改动都只作用在额外的蒸馏点上，学生自己检测头的分数由 VFL 训练，匹配查询的目标是学生自己框的 IoU；我们推测（未验证）：十个像素左右的气孔，框偏几个像素 IoU 就掉很多，学生于是被教成给找到的气孔打低分。下限让学生的 VFL 目标（VFL 按目标给正样本加权，所以权重也一起）不低于老师在同一个真值上的质量：老师 300 个查询的最终预测与真值一对一匈牙利匹配（代价同 A6），每个真值框的下限取老师匹配框与它的 IoU（`distill.score_floor: teacher_iou`）或老师在那里对该类别的分数（`teacher_score`）。下限作用于判据算 VFL 的所有地方（最终层、辅助层、编码器头、去噪查询），其余不变。

| 编号 | 改动 | 看什么 |
|---|---|---|
| TQI18 | 同 KDG18，加老师 IoU 下限 | 把学生对真值框的分数目标抬到老师的定位质量，能否减少框对分低的气孔 |
| TQS18 | 同 KDG18，加老师分数下限 | 下限取老师的定位质量还是老师的分数 |
| TQIF18 | 同 KDGF18，加老师 IoU 下限 | 下限加在目前最好的组合（KDGF18 51.00）上是否仍有用 |
| FLI18 | 同 R18A，只加老师 IoU 下限，不做查询蒸馏和特征蒸馏 | 下限本身的作用；与 TQI18 比看能否与查询蒸馏叠加 |
| FLS18 | 同 FLI18，下限换成老师分数 | 与 FLI18、TQS18 一起构成“下限类型 × 是否查询蒸馏”的消融 |

`score_floor` 默认关闭，已有实验的计算和日志不变。FLI18、FLS18 的 `feature_weight`、`logit_weight` 都是 0，老师只前向一次给出下限，学生不做额外解码。开了下限时 `DISTILL` 行多出本批真值框数 `floor_boxes`、平均下限 `floor_mean`，以及最终层匹配查询的平均 IoU `vfl_iou`、下限后的平均目标 `vfl_target` 和被抬高的比例 `vfl_raised`。#101 的日志里，训练批上老师匹配框的 IoU 约 0.8、分数约 0.6–0.7（单步记录值），所以 `teacher_iou` 的下限比 `teacher_score` 高。

**文献里的两种蒸馏改法**：从论文仓库 `literature_small_defects/`（2026-11-04 整理的 65 篇小缺陷文献）里，排除已经跑过的路线（NWD 框损失 N1/N2、stride 4 层 F4、切片推理 SL2/SL3、全图 CWD KDGF18、按框尺寸加权 KDS18）后选了两种，都针对“老师信心决定蒸馏什么”（#102）：

| 编号 | 改动 | 看什么 |
|---|---|---|
| DW18 | 同 KDG18，蒸馏点权重从老师最高分改为 BCKD 的师生分数差：分数项逐类按 \|老师分数 − 学生分数\| 加权，框项按各类差值的最大值加权 | 老师打 0.3、学生打 0.05 的小气孔不再因老师分数低而权重小 |
| DWC18 | 同 DW18，只改分数项，框项仍按老师最高分 | 收益或损失来自分数项还是框项 |
| FGD18 | 同 KDGF18，CWD 换成 FGD 的前景/背景分离蒸馏：真值框内每格按 1/框格子数加权（每个框分量相同），老师的空间与通道注意力加权，另加注意力 L1 项 | 让一个气孔与一条焊缝分量相同的特征蒸馏，能否传过老师对小气孔的特征 |
| FGDS18 | 同 FGD18，只蒸馏 stride 8 | 只蒸馏气孔所在的高分辨率层是否更好 |

- BCKD（Yang 等，ICCV 2023）的权重 |p_t − p_s| 不回传梯度；Cao 等（Sci. Rep. 2026）的 DW-BCDL 是同一个权重带指数（实验取 1）。分母仍是老师最高分之和（我们的做法；BCKD 除以计数），所以只改哪些点、哪些类算得多。
- FGD（Yang 等，CVPR 2022）的掩码、求和与按图平均照官方代码 `mmdet/distillation/losses/fgd.py` 的 `FeatureLoss`，测试里逐行移植了官方代码对照；权重用官方无锚单阶段配置（RepPoints：alpha 0.0016、beta 0.0008、gamma 0.0008、温度 0.5，论文正文把 gamma 印成 8e-3），`feature_weight: 1` 即原样使用。全局关系项（GcBlock）没做：它要训练额外模块，论文表 4 里加在前景项之上只多 0.2 mAP（RetinaNet，40.2→40.4）。
- 只蒸馏 stride 8 参考了《Model Scaling Degrades Small-Object Detection in PCB Inspection》（FAIA 2026，只读到摘要）加大 P3 层蒸馏权重的做法。
- 开 FGD 时 `DISTILL` 行多出本批未加权的前景项 `fgd_fg`、背景项 `fgd_bg`、注意力项 `fgd_att`（各层相加），以及老师第一张特征图上空间注意力最大一格占的比例 `fgd_top_cell`（越接近 1 越集中在少数格子），可以核对三项量级。FGD 用训练批增强后的真值框，只在训练蒸馏里用。

**特征先标准化**：#106 的冒烟里 FGD18、FGDS18 第一步 `loss_kd_feat` 为 4385、2218，是 KDGF18 的 CWD（116）的 38 倍、19 倍，超过门限（230）没有正式训练。FGD 的温度 0.5 是按 FPN 特征的量级调的，RT-DETR 编码器特征的通道均值大得多，注意力几乎全压到少数背景格上（我们的推断，`fgd_top_cell` 用来核对）。PKD（Cao 等，NeurIPS 2022）把师生特征逐通道在批和空间上标准化（均值 0、方差 1）再比较，量级与特征尺度无关：

| 编号 | 改动 | 看什么 |
|---|---|---|
| FGDN18 | 同 FGD18，师生特征先按 PKD 逐通道标准化再算 FGD（`feature_norm: standardize`） | 量级问题解决后，FGD 的前景/背景分离能否传过老师对小目标的特征 |
| PKD18 | 同 KDGF18，CWD 换成 PKD（`feature_loss: pkd`），权重 10 | 只做标准化 MSE 的特征蒸馏与 CWD、FGDN18 比 |

- PKD 的损失是标准化后特征的均方误差除以 2（约等于 1 − 皮尔逊相关系数），各层相加，与官方实现 mmrazor `PKDLoss` 相同，测试里移植了它对照。论文对单阶段老师用权重 10、两阶段老师用 6，这里取 10。
- 标准化在每个通道上对整批和全部空间位置求均值和标准差，加 1e-6 防止除零。
- #108 的冒烟里 FGDN18 第一步 `loss_kd_feat` 仍有 847，没有正式训练；`fgd_top_cell` 在 FGD18 是 0.9998、FGDN18 是 0.991，老师 stride 8 图上 FGD 的空间注意力几乎全在一格上，标准化不改变这一点。PKD18 第一步 27.5，正式训练了。

**去掉离群格的 CWD**（我们的改法）：#110 的诊断（`results/rtdetr_vs_yolo26_feature_focus_2026-11-08/`）显示，A6 编码器特征 mean_c |f| 最大的格子在 349 张验证图里有 327 张是左上角 (0, 0)，从不在框内；R18 学生（包括不蒸馏的 R18A）91%–96% 的图最大格也在同一处。KDGF18 的 CWD 在 stride 8 有 48% 的梯度落在老师最大的 1% 格子上，气孔框占 0.6% 的格子，只分到 0.8%。#114（`results/rtdetr_vs_yolo26_query_trace_2026-11-08/`）又显示学生丢掉的缺陷框都被查询选中了，起点在框内的 stride 8 格子，所以编码器在缺陷处的特征确实会进入解码器。下面两组在每张图每层把老师最大的 1% 格子（至少一格，同 `feature_focus.py` 的离群格）从师生两边的空间 softmax 里去掉（`distill.feature_outlier_share: 0.01`，只用于 CWD），都与 KDGF18 比：

| 编号 | 改动 | 看什么 |
|---|---|---|
| OCW18 | 同 KDGF18，CWD 去掉老师最大 1% 格子，权重 5 | CWD 不再模仿离群格后，能否把老师在缺陷处的特征传过来 |
| OCW18W | 同 OCW18，权重 10 | 约一半 CWD 梯度原本落在去掉的格子上，补回梯度量是否更好 |

**特征蒸馏的权重落在哪里**（`feature_focus.py`，不训练）：在验证图上逐层统计老师 A6 编码器特征的集中程度（FGD 注意力最大格的占比、最大格的位置、CWD 每通道 softmax 在前 1% 格子里的质量），以及学生对老师的 CWD 梯度和 PKD 损失有多少落在老师的离群格（mean_c |f| 最大的 1% 格子）、多少落在各类框内，并与框所占格子比例对比。用来判断 KDGF18 的 CWD、PKD18 的 PKD 是不是主要在模仿少数离群格，而不是气孔、飞溅、夹渣。

```bash
bash rtdetr_vs_yolo26/run.sh feature-focus --run KDGF18_s42 --output outputs/rtdetr_vs_yolo26/feature_focus
bash rtdetr_vs_yolo26/run.sh feature-focus --summarize outputs/rtdetr_vs_yolo26/feature_focus
```

**静态查询与选点查询融合**（SQ1–SQ5，`static_query.py`）：DETR 的内容查询是对整个数据集学出来的固定向量，RT-DETR 的内容取自编码器在选中的 300 个位置上的特征（`d`，不回传梯度）。这一组保留 RT-DETR 的选点和参考框，只改这 300 个查询的内容，引入 300 个可学习的静态向量 `S`（xavier 初始化，同上游 `tgt_embed`），比较五种融合方式。E0 即 A6。解码器换成注册类 `StaticQueryTransformer`（`static_fusion` 选方式），COCO 权重照常加载，只有 `decoder.static_query.*` 从头初始化；去噪查询、损失和后处理不变。

| 编号 | 方案 | 内容 c | 看什么 |
|---|---|---|---|
| SQ1 | E1 仅静态内容 + 动态参考框 | `S_i`（即上游 `learnt_init_query`、DINO 的混合查询选择） | 静态内容本身 |
| SQ2 | E2 Add | `d + S_i` | 最简单的融合 |
| SQ3 | E3 Concat + Linear | `W[S_i ; d] + b`，W 初始为 `[0 \| I]`，开始时等于 A6 | 可学习的特征投影 |
| SQ4 | E4 Concat + Gate + Residual | `d + g ⊙ S_i`，`g = sigmoid(W_g[S_i ; d] + b_g)` | 自适应加权 |
| SQ5 | E5 Cross-Attention + Gate + Residual | `d + g ⊙ r`，`r = MHA(d, S, S)`（8 头），`g = sigmoid(W_g[d ; r] + b_g)` | 软匹配和静态先验检索 |

- 选点按分数排序，SQ1–SQ4 的 `S_i` 对应的是第 i 名的选点，静态向量学到的是"名次先验"，上游和 DINO 也是这样；SQ5 让每个选点对整个静态库做注意力，不绑定名次。
- 融合只改变每个选点带什么内容，不改变选哪些位置，所以对"选点阶段就漏掉"的目标（A6 气孔里完全没框的 11.6%）帮助有限；它针对的是位置找对但分数偏低的那部分（A6 气孔 26.3%）。

**SQ 的后续**（2026-11-09）：

| 编号 | 改动 | 看什么 |
|---|---|---|
| SQ4Z | 同 SQ4，加的分支再乘逐通道 γ（LayerScale，`static_layer_scale: 0.0`），`c = d + γ ⊙ g ⊙ S_i`，开始时与 A6 完全相同 | SQ4 的门控开始时约 0.5，起点不等于 A6；看严格从 A6 起步（gMLP、ResMLP 的近恒等初始化）是否更好 |
| SQ5Z | 同 SQ5，`c = d + γ ⊙ g ⊙ r`，γ 从 0 开始 | 同上，对 SQ5 |
| SQ6 | 同 A6，另加 16 个可学习全局 token（`num_global_tokens: 16`），拼到 6 层解码器每层 self-attention 的键和值里 | SQ1–SQ5 只在解码器输入处融合一次；这里 300 个查询每一层都能读到全局先验 |
| SQ7 | 同 SQ6，再加 1 个图像 token：编码器输出在所有位置上的平均经一层线性变换（`global_image_token: true`） | 整张图的上下文是否有帮助 |

- 全局 token 不是查询：不更新、没有参考框，不参与可变形交叉注意力、匹配、损失和后处理，所有查询（包括去噪查询，token 不含目标信息）都能看到它们。6 层共用同一组 token，各层用自己的注意力投影。SQ6 的起点不严格等于 A6（每层 self-attention 多了 16 个键值）。
- 新选项的默认值不建任何新模块，SQ1–SQ5 的模型与 #112 训练的完全相同（测试逐项核对 `decoder.static_query.*` 的张量）。

**以 SQ1 为底的三种融合**（2026-11-11，设计见 #120）：#112 里保留编码器内容 d 的 SQ2–SQ5（49.90–50.27）都落在 A6 三个种子的范围附近（49.71、50.17、50.22），只有丢掉 d 的 SQ1（50.66）高于 A6 的全部种子。SQ1 本身已经是一种融合：参考框来自 RT-DETR 的选点，内容来自 DETR 式的可学习向量。下面三组各在 SQ1 上改一处，主要与 SQ1 比：

| 编号 | 改动 | 看什么 |
|---|---|---|
| SQ8 | 训练时再加一组 300 个查询，内容用 d，参考框与静态组相同（`train_content_group: true`）；两组在 self-attention 里互相不可见，各自逐层做匈牙利匹配；推理只有静态组 | 两类 query 在训练里并存，多一组一对一监督是否有帮助 |
| SQ9 | `c = S_i + Σ_k p_k·E_k`（`class_content: true`），p 是选点处编码器类别分数（sigmoid，detach），E 是去噪查询的类别嵌入 | 编码器信息里有用的是不是类别判断，而不是 256 维特征 |
| SQ10 | 第 2–6 层之前按上一层最高类别分数给匹配查询排名次，内容加 `R_l[名次]`（`layer_rank_content: true`，零初始化） | SQ1 只在输入处给一次名次内容；每层按当前分数再给是否更好 |

- SQ8 的内容组只在训练时存在：6 层输出追加在 `aux_outputs` 的编码器输出之后（下标 6–11），由上游 `SetCriterion` 各自匹配，损失权重与主组相同，不改损失函数。静态组和去噪查询看不到内容组，训练时它们的输出与 SQ1 相同（测试核对）。推理的结构、参数与 SQ1 完全相同。
- SQ9 不新增参数；SQ10 新增 5×300×256 的 `decoder.static_query.rank_embed`，训练开始时与 SQ1 的函数相同。SQ10 不实际重排查询（按名次取向量与排序后相加等价），查询顺序仍是选点顺序；它是 Rank-DETR（NeurIPS 2023）query rank layer 的加法形式，没有原文的拼接 MLP 和按名次的分类偏置。

**查询有没有选到小缺陷**（`query_trace.py`，不训练）：RT-DETR 按编码器每格的最高类别分数取前 300 格当查询。脚本在验证图上把每个查询从选中的格子追到最终输出，对每个 GT 框统计：选中的格子有没有与框重叠（覆盖）、框内格子的最好名次和编码器分数，以及最终 IoU ≥ 0.5 的查询里 GT 类分数最高的那个（检出查询）来自哪一层、起点是否在框内、起点框的 IoU。按阈值 0.5 把框分成检出、低分、没框，再按是否覆盖拆开；同时统计每张图 300 个查询在各层、各类框和背景上的占比。`--summarize` 以 A6 为参照逐框对比：A6 检出、其他运行没检出的框，是没被选中，还是被选中了却分数低。

```bash
bash rtdetr_vs_yolo26/run.sh query-trace --run A6_s42 --output outputs/rtdetr_vs_yolo26/query_trace
bash rtdetr_vs_yolo26/run.sh query-trace --summarize outputs/rtdetr_vs_yolo26/query_trace
```

- RT-DETRv4 官方用 DINOv3 ViT-B/16，DINOv3 权重需要向 Meta 申请许可；这里用权重公开的 DINOv2 ViT-B/14（官方代码同样支持），输入缩放到 patch 网格与 F5 相同（1280 输入时 560×560、40×40 个 patch）。GAM 的目标按参数量取官方最接近的档：R18（20 M）对应 RT-DETRv4-M，R50（43 M）对应 RT-DETRv4-L。
- 投影层是训练用模块，挂在 `encoder.dsi_projector`，随模型进优化器、EMA 和检查点（约 20 万参数），前向不调用；GAM 的权重历史写在输出目录的 `distill_gam.json`，续训时接着用。
- DINOv2 源码放在服务器的 `weights/dinov2_src_7764ea0/`（官方仓库 commit 7764ea0 的源码包解压），训练前校验构建 ViT 用到的源文件的 SHA256；权重放在 `weights/dinov2_vitb14_pretrain.pth`，SHA256 已钉进 `experiments.yaml`（#92 从官方地址首次下载得到 `0b8b82f8…`，346378731 字节），训练前校验。

```bash
bash rtdetr_vs_yolo26/run.sh train C1 --seed 42        # 训练、评估、归档命令与 A6 相同
bash rtdetr_vs_yolo26/run.sh evaluate C1 --seed 42 --weights best
```

## 在服务器上的执行顺序（对应文档第 9 节执行清单）

所有命令在仓库根目录 `/home/seu/Desktop/detr` 执行，`run.sh` 会为每一步切换到对应的虚拟环境（DETR：`benchmarks/.venv`；YOLO：`benchmarks/weld_only/.venv_yolo`）。

```bash
# 0. 下载 R18、YOLO26-l/x 的 COCO 权重（校验 SHA256）
bash rtdetr_vs_yolo26/download_weights.sh

# 1-2. 冻结划分并核对 YOLO/COCO 两种格式：图片清单、类别映射、逐图标注框、EXIF 旋转、训练/验证重复
bash rtdetr_vs_yolo26/run.sh split
# 冻结清单保留在服务器本地；代码提交通过 git -C rtdetr_vs_yolo26 管理。

# 3、7. 真值自检：统一评估、A1 拉伸后处理、B2 去填充后处理都应得到 AP≈100；A6 增强输出合法
bash rtdetr_vs_yolo26/run.sh selfcheck

# 4. 参数量与 GFLOPs（1280 输入、同一统计工具），并检查 YOLO26-l/x 是否夹住 R50
bash rtdetr_vs_yolo26/run.sh profile            # 加 --latency 可测桌面 GPU 延迟（仅参考）

# 8. 第 1 轮筛选：9 个配置、种子 42
bash rtdetr_vs_yolo26/run.sh plan --stage 1      # 打印 9 条训练命令
bash rtdetr_vs_yolo26/run.sh train A1 --seed 42  # 其余同理；断点续训加 --resume <checkpoint.pth>（RT-DETR）或 --resume（YOLO）

# 每个运行结束后：用最后一轮 EMA 权重出预测并统一评估；best 作为参考列
bash rtdetr_vs_yolo26/run.sh evaluate A1 --seed 42
bash rtdetr_vs_yolo26/run.sh evaluate A1 --seed 42 --weights best

# 汇总：表 8/9/10、全部候选、收敛检查、表 6 判读提示、两张图，写到 outputs/rtdetr_vs_yolo26/summary/
bash rtdetr_vs_yolo26/run.sh summarize

# 9. 第 2 轮：按汇总选出的方案补种子 43、44
bash rtdetr_vs_yolo26/run.sh plan --stage 2
```

RT-DETR 在第 120 轮仍在上升时（汇总表“状态”列为 `still_rising`），按 3.3 节重训：

```bash
bash rtdetr_vs_yolo26/run.sh train A1 --seed 42 --epochs 200 --lr-drop 170 --output outputs/rtdetr_vs_yolo26/A1_s42_200ep
```

显存不够时用 `--batch-size 3`：RT-DETR 用梯度累积、YOLO 保持 `nbs 6`，有效 batch 都仍是 6，学习率不用改；实际 batch 会写进每个运行的 `comparison_run.json`。

## 第 7 节：导出与量化

先在 YOLO 环境装好 TensorRT 和 ONNX Runtime（例如 `pip install tensorrt-cu11 onnx onnxruntime-gpu`，版本会自动记进结果文件），然后对主表模型（种子 42）：

```bash
bash rtdetr_vs_yolo26/run.sh calib                   # 训练集分层抽 500 张，写并保留 quant/calib_images.txt
bash rtdetr_vs_yolo26/run.sh evaluate A1 --seed 42   # 完整验证集的 PyTorch FP32 参考，默认 last 权重
bash rtdetr_vs_yolo26/run.sh export A1 --seed 42     # ONNX，1×3×1280×1280，opset 16
bash rtdetr_vs_yolo26/run.sh quant-eval A1 --seed 42 --backend onnxruntime   # FP32 流程核对，应与主表数字一致
bash rtdetr_vs_yolo26/run.sh engine A1 --seed 42 --precision fp16
bash rtdetr_vs_yolo26/run.sh engine A1 --seed 42 --precision int8
bash rtdetr_vs_yolo26/run.sh quant-eval A1 --seed 42 --backend tensorrt --precision fp16
bash rtdetr_vs_yolo26/run.sh quant-eval A1 --seed 42 --backend tensorrt --precision int8
bash rtdetr_vs_yolo26/run.sh quant-table A1_s42 A2_s42 A5_s42   # 表 13
```

新权重出来之前，可以先用旧权重把整条流程跑通（文档 7.1），这些数字只用来排查流程，不进结果表：

```bash
bash rtdetr_vs_yolo26/run.sh legacy --exp A1 --source outputs/weld_only/rtdetr_r50_1280_120ep
bash rtdetr_vs_yolo26/run.sh legacy --exp A3 --source outputs/weld_only/yolo26n_1280_120ep
L=outputs/rtdetr_vs_yolo26
bash rtdetr_vs_yolo26/run.sh evaluate A1 --run $L/legacy_A1 --allow-incomplete
bash rtdetr_vs_yolo26/run.sh export A1 --run $L/legacy_A1
bash rtdetr_vs_yolo26/run.sh quant-eval A1 --run $L/legacy_A1 --backend onnxruntime
bash rtdetr_vs_yolo26/run.sh engine A1 --run $L/legacy_A1 --precision int8
bash rtdetr_vs_yolo26/run.sh quant-eval A1 --run $L/legacy_A1 --backend tensorrt --precision int8
# A3 同理
```

两个系列走同一条路径：同一份构建脚本、同一个熵校准器（IInt8EntropyCalibrator2）、同一批校准图像，各自保持训练时的预处理（RT-DETR 拉伸、YOLO letterbox），输出经同一后处理转成 COCO json 再进统一评估。INT8 同时打开 FP16 标志，没有 INT8 实现的层回退到 FP16，回退层数和 grid_sample 层写在 `<run>/quant/int8_build.json`。

### 诊断（选型汇报审阅后补充）

```bash
# 逐 IoU 阈值 AP（0.50–0.95）、五类缺陷 AP（不含 weld 合格焊缝）、weld+undercut 合并 AP 与 GT 类别混淆表；只用 CPU
bash rtdetr_vs_yolo26/run.sh iou-breakdown --pred R50/s42=A6:42 --pred R50/s43=A6:43 \
    --pred YOLO26-n/s42=outputs/rtdetr_vs_yolo26/diagnostics/A3_b6_e300_s42/eval/last_predictions.json
# 误差分解：每类 GT 去向（检对/分数低于阈值/被大框合并/框不准/错类/完全没框）、误检来源、按大小的召回、
# 训练/验证集的尺寸统计，以及气孔、飞溅、夹渣漏检框的拼图和清单 missed_boxes.csv；EXP:SEED 默认取 best 预测；只用 CPU
bash rtdetr_vs_yolo26/run.sh error-breakdown --pred R50/s42=A6:42 --pred R50/s43=A6:43 --pred R50/s44=A6:44
# 分数排序：不设阈值，按 AP50 的 COCO 匹配比较每类检对框与误检的排序（TP–FP AUC、各召回下的精确率、
# 去掉每类误检后的 AP50），并逐 GT 写出排名，供不同模型在同一批框上配对比较；背景误检再按是否落在同类标注框内拆分，
# 列出每类排序最前的误检（top_fps.csv），并为 --tile-classes（默认飞溅）画高分背景误检拼图；EXP:SEED 默认取 best 预测；只用 CPU
bash rtdetr_vs_yolo26/run.sh score-ranking --pred R50/s42=A6:42 --pred R50/s43=A6:43 --pred R50/s44=A6:44
# 标注核对（不用模型）：训练/验证集里字节相同或近似重复（差异哈希）的图片两份标注是否一致（逐类匹配、只在一份里的框、F1），
# 同类框的重复/嵌套/部分重叠/大框套小框/异常大框统计，退化框，以及对不上的框和嵌套框的拼图；只用 CPU
bash rtdetr_vs_yolo26/run.sh label-audit --output outputs/rtdetr_vs_yolo26/label_audit
# 敏感性检查：剔除 --exclude 指定的验证图（按 file_name，可重复）后按统一评估的规则重算六类与逐类 AP，
# 与完整验证集并列给出差值；完整验证集一列须与归档的 metrics 文件一致。正式结果仍以完整验证集为准；只用 CPU
bash rtdetr_vs_yolo26/run.sh exclude-images --exclude spatter_IMG_6314.jpg --exclude spatter_IMG_6317.jpg \
    --pred R50/s42=A6:42 --pred R50/s43=A6:43 --pred R50/s44=A6:44
# 推理分辨率探测（只限 RT-DETR）：已训练权重直接在其他方形输入尺寸下推理并统一评估，不重训；
# 输出 eval/<weights>_s<size>_predictions.json 与 _metrics.json，不覆盖训练尺寸的结果；--size 1280 用于核对，应与原结果一致
bash rtdetr_vs_yolo26/run.sh evaluate A6 --seed 42 --weights best --size 1600
# 切片推理（只限 RT-DETR、拉伸缩放）：整图之外再把原图切成 G×G 个重叠小块（默认重叠 0.2），每块拉伸到训练尺寸推理；
# --tile-classes（默认气孔、夹渣）用整图和小块的检测按类 NMS 合并（--merge-iou，默认 0.5），贴着小块内侧边的框先丢掉，
# 其余类别只用整图。原图 4096×3072 以上，气孔在原图中位数约 36 px，缩到 1280 只剩 10 px，2×2 切片后约 18 px。
# 输出 eval/<weights>_tiles<G>_predictions.json 与 _metrics.json，不覆盖整图结果（sliced.py）
bash rtdetr_vs_yolo26/run.sh evaluate A6 --seed 42 --weights best --tiles 2
# TensorRT FP32 引擎：区分“换后端”和“降精度”，quant-table 自动加一行和两列差值
bash rtdetr_vs_yolo26/run.sh engine A6 --seed 42 --precision fp32
bash rtdetr_vs_yolo26/run.sh quant-eval A6 --seed 42 --backend tensorrt --precision fp32
# 端到端分段计时：读文件、解码、预处理、推理（含 H2D/D2H）、后处理，第一遍只热页缓存
bash rtdetr_vs_yolo26/run.sh stage-timing A6 --seed 42 --backend tensorrt --precision int8
# ONNX Runtime FP32 与 PyTorch 差距：默认 CUDA、关 TF32、CPU 三种设置重跑并逐框对比，不改 fp32_verification.json
bash rtdetr_vs_yolo26/run.sh fp32-gap A6 --seed 43
```

### 部署探针：免训练裁剪与预处理变体

都不训练，只换推理设置，默认结果不被覆盖：

```bash
# 解码层截断与查询数：用第 N 层解码器的输出（RT-DETR 的 eval_idx），只保留前 K 个编码器候选；
# 输出 eval/best_L<N>_Q<K>_predictions.json 与 _metrics.json。--time-runs R 另测 R 次 batch 1 前向
# （PyTorch，--time-half 加 FP16 autocast），写 eval/best_L<N>_Q<K>_pytorch_latency.json，只作相对比较
bash rtdetr_vs_yolo26/run.sh evaluate KDG18 --seed 42 --weights best --decoder-layers 2 --num-queries 150 --time-runs 300
# 预处理变体（只限 RT-DETR、TensorRT）：pil_draft（JPEG 解码时按 1/2、1/4、1/8 缩小，不小于 1280）、
# cv2_area（OpenCV 解码 + INTER_AREA）、cv2_reduced2（OpenCV 半分辨率解码 + INTER_AREA）；
# 文件名带 _pre-<变体>，ONNX Runtime FP32 核对仍用训练时的预处理
bash rtdetr_vs_yolo26/run.sh quant-eval KDG18 --seed 42 --backend tensorrt --precision int8 --preprocess pil_draft
bash rtdetr_vs_yolo26/run.sh stage-timing KDG18 --seed 42 --backend tensorrt --precision int8 --preprocess pil_draft
```

- 截断：`--decoder-layers` 取 1 到训练层数；`--num-queries` 不超过训练的 300，且查询数 × 类别数不少于后处理保留的 300 个框（6 类即 ≥ 50）；不能与 `--tiles`、`--size`、`--enc-score-fusion` 同用。测试核对：取满层数、满查询时输出不变；第 1 层的输出等于训练前向里第 1 层的辅助输出。
- 预处理变体都保留原图尺寸用来映射框，忽略 EXIF 方向（与 PIL 一致）；测试核对画布形状、取值范围、框映射，以及与训练预处理的像素差。

`--pred` 的名字按 `/` 前的部分分组，组内给均值 ± 样本标准差；值可以是预测文件路径，也可以是 `实验:种子`（取该 run 的 `eval/last_predictions.json`）。`engine --precision fp32 --no-tf32` 可关掉 TensorRT 默认的 TF32。

## 文件

| 文件 | 作用 |
|---|---|
| `experiments.yaml` | 实验矩阵、主表候选、受控对比、轮次安排、量化设置 |
| `configs/` | R50/R18 训练参数（json）、R18 模型配置、YOLO 重/轻增强配方 |
| `freeze_split.py` | 冻结划分并核对两种格式（3.1） |
| `train_rtdetr.py`、`rtdetr_lib.py` | RT-DETR 训练入口；在现有训练器上替换数据变换、权重、评估 |
| `mal_criterion.py` | C1 用的 MAL 分类损失（DEIM），注册为 `MALSetCriterion` |
| `nwd_criterion.py` | N1、N2 用的 NWD 框损失与匹配代价，注册为 `NWDSetCriterion`、`NWDHungarianMatcher` |
| `stride4_init.py` | F4 的 COCO 权重逐层映射（三层检查点到四层模型） |
| `sliced.py` | 切片推理的小块划分、内侧边过滤和按类 NMS 合并（`evaluate --tiles`） |
| `train_yolo.py` | YOLO 训练入口；生成配置后调用现有 `yolo_train.py` |
| `predict_rtdetr.py`、`predict_yolo.py` | 用最后一轮（或最佳）EMA 权重在验证集上出 COCO 预测，坐标还原到原图 |
| `unified_eval.py` | 统一评估（3.4、5.1） |
| `iou_breakdown.py` | 逐 IoU 阈值 AP、五类 AP、weld+undercut 合并 AP、混淆表 |
| `error_breakdown.py` | 漏检和误检的原因分解、按目标大小的召回、数据集尺寸统计、漏检框拼图 |
| `static_query.py` | SQ1–SQ10、SQ9 消融与 SQ1-R18、KDG18-SQ1、KDG18-SQ1E 的静态查询解码器 `StaticQueryTransformer` |
| `class_prior_trace.py` | SQ9 类别先验与静态内容、各层解码器输出的范数之比（`class-prior-trace`） |
| `score_fusion.py` | 推理时按编码器分数重打分（`evaluate --enc-score-fusion`） |
| `size_class_ap.py` | 按类别 × 尺寸的 AP 与每格 GT 数（`size-class-ap`） |
| `oracle_ap.py` | 分数修正与框修正的 AP 上限，分清小缺陷该修分数还是修框（`oracle-ap`） |
| `ensemble_ap.py` | 两个运行的预测融合后的 AP，看两种模型的错误是否互补（`ensemble-ap`） |
| `recheck_core.py` | 与检测器无关的复检：PR #47 的 SAHI + V4E 流水线移植，以及在整图预测上对弱响应区域做 CR 式复检的四种融合（追加、改分、重排、改框） |
| `recheck_predict.py` / `recheck_eval.py` | 复检探针的 GPU 推理（原始检测存 npz）与 CPU 派生、评估、关卡 1（`recheck predict` / `recheck evaluate`，配置 `configs/recheck.yaml`） |
| `class_repeat.py` | 按类别重复采样训练图，每轮步数不变（实验条目的 `class_repeat`，SQ1-RFS2） |
| `fp_review.py` | 一个运行的高分误检按分数编号出拼图和核查表，看误检里有多少是漏标（`fp-review`） |
| `gt_selfcheck.py` | 真值当预测的自检 |
| `profile_models.py`、`flops.py` | 参数量、GFLOPs、权重大小、延迟（3.5、5.2） |
| `summarize.py` | 结果表、收敛检查、判读提示、第 2 轮命令、图 |
| `quant/` | 校准清单、ONNX 导出、TensorRT 构建、各后端评估、表 13、旧权重试跑、分段计时、FP32 差距诊断 |
| `tests/make_fake_dataset.py` | 合成小数据集，用于离开服务器时的冒烟测试 |

## 文档没写死、这里取的默认做法

- **关闭早停**：文档规定报告最后一轮 EMA 权重，所以选型的所有运行固定跑满轮数（`--early-stop-patience 0`），不再按验证集早停（之后的改进实验见上文“早停”）。首批结果里的 RT-DETR seed 42 在第 65 轮早停、取的是最佳权重，不符合本协议，A1 需要重跑，不能复用。
- **B1 只改文档列出的五项**：translate 0.1、scale 0.5 保持重增强配方的值。
- **B2 只改几何**：缩放仍用 PIL 双线性（与 A1 相同），填充值 114、居中，与 YOLO 的 letterbox 一致。
- **A6 的顺序**：ZoomOut 和 IoUCrop 在缩放前做，为了速度先把原图按比例缩到长边 1280；之后的拉伸、颜色扰动、翻转与 A1 完全一样。
- **统一评估**：主数字是标准 COCO（maxDets=100）的 AP50:95、AP50、AP75；另记每图 300 框的 AP50:95。按尺寸 AP 先把真值和预测按图换算到长边 1280 再用 COCO 阈值。工作点指标是每类在精确率 0.9 时的召回率，以及每图 1 个误检时的漏检率（IoU 0.5）。
- **收敛判定**：最后 20 轮极差 ≤ 0.3 点，且线性拟合的 20 轮上升 ≤ 0.15 点。RT-DETR 用逐轮统一评估曲线，YOLO 用 Ultralytics 原生逐轮 mAP 曲线（训练中只有它）。
- **GFLOPs**：两个环境都用 `flops.py` 在算子层统计矩阵乘和卷积，报告部分算子 FLOPs（= 2×MACs），grid_sample 和逐元素运算两边都不计；未经完整覆盖的 `total_gflops` 为 null。原作者的 CPU 检查中 YOLO 结果与 Ultralytics 自带 thop 数字相差 1–6%（thop 不计 bmm）。
- **RT-DETR 导出**：按官方导出脚本的结构（`model.deploy()` + `postprocessor.deploy()`），但把 `orig_target_sizes` 固定为 1280 画布，还原到原图统一放在 Python 后处理里；torch 2.0 无法导出融合注意力算子，导出时让多头注意力走等价的 `need_weights=True` 路径。
- `yolo_train.py` 生成的 `run_report.json` 里 `model` 字段写死为 yolo26n；真实型号看同目录的 `comparison_run.json`。

## 云端已验证 / 需在服务器上验证

在没有 GPU 和真实数据的云端，用与服务器同版本的 CPU 环境（torch 2.0.1 / 2.1.0、ultralytics 8.4.34）和合成数据做了以下检查：

- 真值自检：统一评估、A1 拉伸、B2 去填充均为 AP 100；故意漏掉去填充时降到 10.0。
- 官方权重加载：R18、R50 都只有分类头（score head、denoising class embedding）没有加载；YOLO26-l/x 只有 `cv3` 分类分支被重新初始化。
- 实测规模（1280 输入）：RT-DETR-R18 20.09M / 239 GFLOPs，R50 42.74M / 537，YOLO26-n 2.51M / 25，l 26.19M / 375，x 58.82M / 838；l 和 x 在参数量和 GFLOPs 上都夹住 R50。
- ONNX Runtime FP32 与 PyTorch 预测逐框一致（RT-DETR 最大差 0.005 像素，YOLO 0.001 像素），说明导出和预处理复刻正确。
- 汇总脚本用模拟结果跑通，生成全部表格和两张图。

没有验证的：GPU 上的实际训练（现有训练器要求 CUDA）、TensorRT 引擎构建与 INT8 校准（云端没有 TensorRT 和 GPU）、真实数据上的划分核对结果。建议先跑 `split`、`selfcheck` 和一个冒烟训练：

```bash
bash rtdetr_vs_yolo26/run.sh train B2 --seed 42 --output outputs/rtdetr_vs_yolo26/smoke_B2 --max-train-batches 4 --max-val-images 16
bash rtdetr_vs_yolo26/run.sh train A4 --seed 42 --output outputs/rtdetr_vs_yolo26/smoke_A4 --smoke
```


## SQ9 类别先验消融（#124）

新增 SQ9-A025、SQ9-A050、SQ9-Gate、SQ9-ClsOnly，均沿用 SQ9 的训练配方。
类别先验 e = sigmoid(detach(encoder_logits)) @ E，E 复用可训练的去噪类别嵌入。
A025/A050 在 decoder 输入加 0.25e/0.5e；Gate 加 0.5 max(p)e；ClsOnly 在各层 matching query 的分类头前加 e，bbox 和递推状态不注入。
配置项 class_content_alpha/gate/target 默认 1.0/none/decoder_input，与旧 SQ9 一致。
ClsOnly 保留正常分类训练梯度；前向隔离不意味着训练时定位与分类完全解耦。

执行计划已由 #127 取代：四组里只训练 SQ9-ClsOnly，A025、A050、Gate 的代码和配置保留，等 #127 第 0 步的范数结果出来后再定是否训练强度组。

## SQ9 类别先验的后续（#127）

seed 42 下 SQ9 比 SQ1 低 0.36（50.30 对 50.66），但在 0.5 阈值下多检对 82 个框，1280 下 <8 px 气孔的召回 33.5% 对 28.7%；逐轮看第 50–68 轮，原图 APs（几乎全是气孔）19 轮全高于 SQ1、AP75 17 轮高，AP50:95 一轮也没有高过，差距主要在夹渣和飞溅的高 IoU。#127 先做三个不训练的诊断，再训练 SQ9-ClsOnly 与 SQ9-OwnE。

| 编号 | 改动 | 看什么 |
|---|---|---|
| SQ9-ClsOnly | 见上（#124、#126） | 收益若来自打分、损失来自先验占用了查询内容，应保住小气孔、收回夹渣和飞溅 |
| SQ9-OwnE | 先验用单独一份 6×256 的类别嵌入（`class_content_embed: own`，`decoder.static_query.class_embed`），不再与去噪查询共用；与重新初始化的去噪嵌入同为 N(0,1)，用固定种子的独立生成器生成，不消耗全局随机数，其余参数初值与 SQ9 相同 | SQ9 的匹配查询内容与去噪查询在同一个嵌入空间；共用是迁移还是干扰 |

第 0 步诊断：

- `class-prior-trace`（`class_prior_trace.py`，#126）：先验与静态内容、各层解码器输出的范数之比。去噪类别嵌入从 COCO 适配时按 N(0,1) 重新初始化（每行范数约 16），静态向量是 xavier（约 1），用来核对先验是否压过了静态内容。按模型配置取类别嵌入（SQ9-OwnE 用它自己的）。
- `evaluate --enc-score-fusion W`（`score_fusion.py`）：推理时把每个查询的类别分数换成 `p_dec^(1−W)·p_enc^W`（`p_enc` 是同一选点、同一类别的编码器分数），框、类别和查询集合都不变，只改排序；默认输出 `<weights>_esf<W>_predictions.json` 和同名指标，也可用 `--output` 写到别处。看编码器先验只作排序信号时能否拿到 SQ9 的小气孔收益。
- `size-class-ap`（`size_class_ap.py`）：按类别 × 尺寸给 AP 和每格 GT 数，三种口径（原图 COCO 档、1280 COCO 档、1280 √面积档）。逐轮验证和 `size_ap_1280` 的尺寸 AP 是对类别取平均，有的格子一个类只有 1–2 个框（1280 下 2 个焊瘤框是小目标、1 个夹渣框是大目标），却与气孔的 1600 个框同权，差值主要是噪声；这里逐格给出，并核对类别平均与 COCOeval 的汇总一致。

```bash
bash rtdetr_vs_yolo26/run.sh class-prior-trace --run SQ9_s42 --output outputs/rtdetr_vs_yolo26/<新目录>
bash rtdetr_vs_yolo26/run.sh evaluate SQ1 --seed 42 --weights best --enc-score-fusion 0.2
bash rtdetr_vs_yolo26/run.sh size-class-ap --pred SQ1=SQ1:42 --pred SQ9=SQ9:42 --weights best
```

### 分数修正与框修正的上限（U0）

`oracle-ap`（`oracle_ap.py`）回答小缺陷“该修分数还是修框”。#119 的选点追踪说明气孔、飞溅、夹渣框几乎都被选中，漏检出在选中之后（分数低于阈值或框不准）。这里不训练，只在已有预测上做理想修正：每个 GT 先按 IoU 一对一关联一个同类预测框（IoU ≥ 0.1，不看分数，所以位置好但分数低的框也算），再分别

- `score_cls`：关联框排到所有框之前，保持模型自己的顺序（前景、背景分得完全对）；
- `score_iou`：关联框排到最前，按与 GT 的 IoU 排序（分数完全跟随定位质量，即 VFL 的目标）；
- `box_fine`：只把 IoU ≥ 0.5 的关联框换成 GT 框，分数不变（只修精细定位）；
- `box`：所有关联框换成 GT 框，分数不变；
- `both`：分数和框都修正。

每个变体都走 `unified_eval.py` 的口径（StableCOCOeval），给出原图下的总体与六类 AP50:95、AP50、AP75，长边 1280 下按 √面积分档的各类 AP，以及每类每档有多少 GT 关联到框、IoU 和分数的分位数。不修正的 `base` 必须与运行自己的正式指标文件一致（差 ≤ 1e-9），否则报错退出。这些是同一模型已有框的上限，不是能达到的数，用来在尺度感知的 VFL 目标（修分数）和小框 L1 加权（修框）之间排先后。

```bash
bash rtdetr_vs_yolo26/run.sh oracle-ap --pred A6=A6:42 --pred SQ1=SQ1:42 --pred SQ9=SQ9:42 --weights best \
  --output outputs/rtdetr_vs_yolo26/<新目录>
```

### 两个运行的预测融合（U1）

`ensemble-ap`（`ensemble_ap.py`）回答“两种模型的错误是否互补”：把两个已有运行的预测按图像、类别融合后再评，看能不能高过两者中较好的一个，以及高出的部分是否超过“同一模型换个种子”也能得到的融合增益。融合方式：

- `wbf`：加权框融合（WBF），两组框按 IoU 聚类，框取分数加权平均；分数取两组各自在簇内最高分的平均，簇内没有某组的框按 0 算，所以只有一组有的框分数减半，同一组的重复框只算一次（`ensemble_boxes` 按框数算，这里按来源算）；
- `score_avg` / `score_avg_r`：只融合分数，用 X（或 Y）的框，分数取与另一组 IoU 最高的同类框的平均，框不动；
- `box_avg` / `box_avg_r`：只融合框，用 X（或 Y）的框和分数，框移到与另一组对应框的分数加权平均。

`--control` 指定的组（如 A6 的两个种子）给出只靠换种子能拿到的增益，其余各组另报“增益 − 对照组最大增益”。融合后同 `unified_eval.py` 的口径（score ≥ 0.001、每图最多 300 框、maxDets 100），各运行自身的 AP 与正式指标文件逐位核对。两次前向的融合不是方法，只是把两种查询合进一个模型时的参考上限；`score_avg` 与 `box_avg` 的差别说明互补在分数还是在框。

```bash
bash rtdetr_vs_yolo26/run.sh ensemble-ap --pair SQ1+SQ9=SQ1:42+SQ9:42 \
  --pair A6s42+A6s43=A6:42+A6:43 --control A6s42+A6s43 --weights best --output outputs/rtdetr_vs_yolo26/<新目录>
```

## 飞溅图加倍采样（SQ1-RFS2）

#131 的上限诊断里，飞溅的框已经准（SQ1 关联框 IoU 中位 0.77），损失主要在分数（只修分数 +27.8，只修框 +5.7）；飞溅也是框数最少的缺陷（训练集 478 个框、148 张图）。#134 的两两融合说明 SQ1 与 SQ9 的错误高度重合，查询融合这条线收尾，SQ1 作为查询设计不再改。

SQ1-RFS2 与 SQ1 只差训练采样（`class_repeat: {spatter: 2}`，`class_repeat.py`）：

- 图像的重复因子取其框里各类别因子的最大值，没有列出的类别为 1；含飞溅框的图因子为 2。
- 每轮把每张图放 ⌊r⌋ 份（小数部分按概率多放一份），打乱后取前 N 张，N 为训练图数，所以每轮步数、学习率下降轮次和早停的含义与 SQ1 相同；因子为 r 的图每轮约抽到 r·N/Σr 次。
- 打乱用的随机数从 torch 的全局生成器取（同 `RandomSampler`），从检查点续训时顺序不变。
- 只替换训练用的那个 `shuffle=True` 的 DataLoader；验证、模型、损失、增强不变。建 loader 时把因子、各因子的图数和每轮期望抽到次数写入 `<运行目录>/class_repeat.json`，并打印一行 `CLASS_REPEAT`。

## 高分误检核查（fp-review）

SQ1-RFS2（#137）多给飞溅图曝光反而让飞溅变差。漏检拼图里，标了的飞溅旁常有形状相似却没标的斑点，模型的高分飞溅框也常比标注框大。`fp-review`（`fp_review.py`）把一个运行里分数 ≥ `--conf` 却不算检对的检测（误差标签同 `error_breakdown.py`）按分数从高到低编号出拼图：红 = 该检测，黄 = 同类标注，青 = 他类标注，绿 = 该图检对的同类框。`fp_review.csv` 每张一行，给出与同类标注的最高 IoU、检测落在标注框里的比例（`ioa_det`）和盖住标注框的比例（`ioa_gt`），留空的 `review` 栏按下面的代码填：

- A：漏标的该类缺陷（框里明显是该类缺陷，附近没有该类标注）；
- B：已标，但框的范围不同（与该类标注重叠，只是框了不同的部分或大小）；
- C：不是该类缺陷（焊缝表面、气孔、划痕、污渍、字、边缘等）；
- D：看不清。

高分误检里 A、B 的比例，就是该类 AP 受标注影响的程度。注意 `error_breakdown.py` 把与标注 IoU < 0.1 的检测记为背景误检，即使它整个落在标注框里；这种情况看 `ioa_det`。

```bash
bash rtdetr_vs_yolo26/run.sh fp-review --pred SQ1=SQ1:42 --classes spatter --conf 0.5 --max 96 \
  --output outputs/rtdetr_vs_yolo26/<新目录>
```

## 静态查询与查询蒸馏的组合（SQ1-R18、KDG18-SQ1、KDG18-SQ1E）

到 #140 为止的两个改进点分别在两个尺寸上：静态内容查询 SQ1 在 R50 上（seed 42 best 比 A6 高 0.95），A6 老师的查询蒸馏 KDG18 在 R18 上（比 R18A 高 1.33）。下面三组把 SQ1 的解码器改动（同一份改法，`configs/rtdetr_r18_native_sq_replace.yml` 相对 R18 配置只改解码器名和三个静态键）搬到 R18 学生上，看两个点能不能叠加：

| ID | 与谁比 | 改动 |
|---|---|---|
| SQ1-R18 | R18A | 只换解码器内容：300 个选点查询的内容用可学习静态向量 `S_i`，不蒸馏 |
| KDG18-SQ1 | KDG18、SQ1-R18 | KDG18 的学生换成 SQ1-R18 的解码器；学生在蒸馏点上按自己建查询的规则取内容：一组点里第 i 个点用 `S_i`（`distill.student_query_content: static`） |
| KDG18-SQ1E | KDG18、KDG18-SQ1 | 同 KDG18-SQ1，但学生在蒸馏点上仍像 KDG18 那样用自己的编码器内容（默认 `encoder`），蒸馏部分与 KDG18 一字不差 |

- 蒸馏点在 RT-DETR 里是"位置 + 老师在那里的初始框"，两边各用自己的内容解码。静态查询学生自己的检测分支只用 `S_i`，所以蒸馏点内容有两种取法：`static` 让蒸馏查询和学生自己的查询同构（学生在自己的选点上走蒸馏分支，输出与检测分支完全一致，测试核对），专用点是老师按分数排好的 300 个选点，`S_i` 对上老师的第 i 名；通用点是随机抽的，按抽取顺序取 `S_i`，名次先验对它们没有意义。`encoder` 保留 KDG18 的蒸馏，但学生解码器要同时处理两种内容的查询，SQ8 在 R50 上这样训练比 SQ1 低 1.13。
- `student_query_content` 不写时就是 `encoder`，此前全部蒸馏条目的计算与日志都不变；`static` 只接受只用 `decoder.static_query` 建内容的学生（按名次配对的 `static_fusion`，不带 SQ6–SQ10 的选项），每组点数不能超过静态向量个数。
- 三组都只跑 seed 42，120 轮加 20 轮早停，按 best 比较；台账按规则与 A6 seed 42 配对给结论，与 R18A、KDG18 的比较写在说明里。

## 老师 × 学生的查询组合（SQ9-R18、KDG18-SQ9、KDG18-SQ1T、KDG18-SQ1TS、KDG18-SQ9T、KDG18-SQ9TS）

#143 只做了"只有学生用静态查询"一格。下面把静态内容查询（SQ1）和加类别先验的静态内容（SQ9）分别放到老师一侧、学生一侧、两侧，配方都是 KDG18（R18 学生，专用点加 300 个通用点，权重 1）：

| 老师 \ 学生 | 普通查询 | SQ1 学生 | SQ9 学生 |
|---|---|---|---|
| 不蒸馏 | R18A | SQ1-R18 | SQ9-R18 |
| A6 老师 | KDG18 | KDG18-SQ1（KDG18-SQ1E） | KDG18-SQ9 |
| SQ1 老师 | KDG18-SQ1T | KDG18-SQ1TS | — |
| SQ9 老师 | KDG18-SQ9T | — | KDG18-SQ9TS |

- 老师权重是 `SQ1_s42`、`SQ9_s42` 的 best（SHA256 与归档的 `best_validation_provenance.json` 一致，测试核对）。
- 老师在专用点上的目标就是它自己的检测输出；在通用点上，新选项 `distill.teacher_query_content: static` 让老师按自己的规则取内容（第 i 个点用 `S_i`，SQ9 再加该点编码器的类别先验）。不写时（`encoder`）老师在通用点上解码编码器内容，SQ1、SQ9 老师自己的前向从来不会产生这种输入。
- `student_query_content: static` 现在也覆盖 SQ9 学生：内容是 `S_i` 加学生自己编码器在该点的类别先验。测试核对两侧、两种解码器在各自的选点上按规则解码都与检测输出一致。
- 两个选项不写时，此前所有蒸馏条目的计算与日志都不变。新条目只跑 seed 42，120 轮加 20 轮早停。

## 共享查询与老师初始化（KDG18-SQ1SH、KDG18-SQ1TI）

两组都在 KDG18-SQ1TS（SQ1 老师、SQ1-R18 学生，两侧在蒸馏点上各用自己的 `S_i`）上只改一处，检验"老师与学生用同一组查询内容"是否让查询设计与蒸馏叠加：

| 条目 | 与 KDG18-SQ1TS 的唯一差别 |
|---|---|
| KDG18-SQ1SH（共享查询） | `distill.student_query_content: teacher`：专用点、通用点上学生都解码老师在该点用的内容（SQ1 老师即老师的 `S_i`），老师与学生解的是同一组查询；学生自己的 `S_i` 只出现在检测损失里，蒸馏损失不更新它 |
| KDG18-SQ1TI（老师初始化） | 条目级 `static_init: teacher`：从头训练时先载 COCO 权重，再把老师 checkpoint（按 `teacher_weights_sha256` 核对）EMA 里的 `decoder.static_query.*` 整体复制给学生，EMA 随后从模型复制，所以也从老师的向量开始；续训不再复制。日志多一行 `STATIC_INIT`，`run_report.json` 的 `pretrained.static_init` 记来源、SHA256 和复制的张量 |

- `student_query_content: teacher` 要求 `teacher_query_content: static`，老师、学生都必须是按名次配对的 StaticQueryTransformer。测试核对：共享内容就是老师的 `S_i`；学生解码结果与"把学生的 `S_i` 换成老师的再按自己规则解码"完全一致，与用学生自己的 `S_i` 不同；老师的目标不变；蒸馏损失不给学生的 `S_i` 梯度。
- `static_init: teacher` 只接受带 `distill.teacher_weights` 且学生是 StaticQueryTransformer 的条目；测试核对复制后学生（及之后复制出的 EMA）的静态向量与老师逐元素相同，不写时保持自己的初始化。
- 训练第一步两组在蒸馏点上的输入完全相同，之后 KDG18-SQ1TI 的学生向量随训练变化，KDG18-SQ1SH 的蒸馏点始终用老师的。两个选项不写时此前全部条目不变；只跑 seed 42，120 轮加 20 轮早停，按 best 与 KDG18-SQ1TS、KDG18 比较。

## 复检探针：V4E 整套流水线与 CR 弱响应区域复检（免训练）

回答两个问题：整套切片（SAHI → 重切片 V3E → 双尺度复检 V4E）在 RT-DETR 上有没有用；只对每图少数几个弱响应区域放大复检（CR 式，参考 Applied Sciences 2025 的置信度引导重检测）能不能用很小的代价找回气孔、飞溅这类弱目标。都不重训，用已有 best 权重。

- `recheck predict`：每张图跑整图（必须复现已归档的 AP50:95，差 ≤ 0.1 点）、免训练的 1600 输入、`configs/recheck.yaml` 里的 4 个 CR 预设（两档触发区间 × 两种裁块）、V4E 整套流水线。每次检测都是 batch 1 并计时。CR 预设保存全部复检框，所以融合方式、区域数 k、尺度子集都留到评估时派生，不再占用 GPU。
- `recheck evaluate`：派生全部变体（整图、1600、两种 TTA、V4E 六个阶段、CR 网格与代价扫描），按 unified_eval.py 的口径评估全验证集和固定的两半（排序后图像 id 的偶数位 A、奇数位 B），与同种子整图配对相减、多种子取均值 ± 标准差。关卡 1：在 A 半选出门控模型（KDG18）最好的 CR 变体，在 B 半核对，AP50:95 ≥ +0.3 点或气孔 / 飞溅每图 1 误检召回 ≥ +2 点，并且不输给同模型免训练 1600 推理（或比它省时）。在近 80 个变体里挑最好的，选择和报告用同一批图会高估增益，所以分开。
- 裁块：`square` 是原版 640 / 1280 正方形；`magnify` 保持原图长宽比，裁 `(W/f, H/f)`，拉伸到画布后目标正好放大 f 倍、畸变与训练一致。融合：`append` 原版追加（在全量 AP 口径下大多被已有弱框挡掉）、`rescore` 确认后取两次分数的较大值、`rerank` 再把复检没看到的候选分数减半、`refine` 再换成复检框。
- `v4e` 的 `sahi_base` / `v3e` / `v4e` 只保留 ≥0.18 的框（原方案口径，AP 被截断，看召回列），`*_all` 不截断。首轮下限从 0.05 降到 0.001 只为保留低分框，阈值后的三份结果与 PR #47 完全相同（随机场景对比，单元测试另核对了 NMS 与阈值的可交换性）。

```bash
OUT=outputs/rtdetr_vs_yolo26/recheck_probe
bash rtdetr_vs_yolo26/run.sh recheck predict --exp KDG18 --seed 42 --weights best --output $OUT   # 全部模式
bash rtdetr_vs_yolo26/run.sh recheck predict --exp KDG18 --seed 43 --weights best --output $OUT --modes base,s1600,cr
bash rtdetr_vs_yolo26/run.sh recheck predict --exp A3 --seed 42 --weights best --output $OUT --modes base,v4e
bash rtdetr_vs_yolo26/run.sh recheck evaluate --output $OUT --workers 8   # 归档到 results/rtdetr_vs_yolo26_recheck_<日期>/
```

## 公开数据集复现（LoHi-WELD、NEU-DET）

`PUBLIC.md` 写明数据转换、预先确定的协议与判定，以及全部命令。
- 数据集由 `DETR_DATASET`（`common.DATASETS`）选择，带实验名的命令会按条目的 `dataset` 自动设置。
- 条目在 `experiments.yaml` 的 `public` 段。
- 正式结果是 best 权重在 test 上的 AP（`evaluate --split test`、`quant-eval --split test`）。

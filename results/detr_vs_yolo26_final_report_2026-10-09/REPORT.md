# 焊缝缺陷检测：DETR 系列与 YOLO26 总对比报告

> 本文件由在线报告导出（2026-10-09 修订版），图表见[在线版](https://claude.ai/code/artifact/161a55d9-6026-45c4-8a5c-c6035441b0cb)。

Oct 8, 2026 · @bingo

## 结论摘要

在两轮共 7 种架构里，RT-DETR-R50 都是精度最高的方案（第二轮 49.36 ± 0.63 mAP50-95，第一轮 47.57 领先 DINO 等五个 DETR 变体），并且 TensorRT INT8 量化几乎无损，在 RTX 4090 上纯执行只要 2.50 ms；YOLO26 更小更快，但在拉齐到 batch 6、300 轮的正式配置下，最好的 YOLO26-n 仍低约 4.7 点，且 INT8 会再掉 3.6–13.4 点。

- **精度**：R50 49.36 ± 0.63 > R18 45.40 ± 0.53、YOLO26-n 44.69 ± 0.63 > YOLO26-l 39.32 ± 8.85（last，3 种子；YOLO 为正式配置 batch 6、300 轮）。R18 与 n 相差 0.71，三种子下无法区分；YOLO26-x 只有原 200 轮配置（42.36 ± 0.18）。排序在 best 口径下不变。
- **差距来源**：R50 对 YOLO26-l（200 轮配置）的 6.66 点里，约 3/4 来自 undercut 和 weld 在高 IoU 下的框精度。
- **YOLO 三种子补跑**：正式配置下 YOLO26-n 三种子稳定，低于 R50 约 4.7 点；YOLO26-l 跨种子不稳定，seed 44 只有 29.13。BN 重估使 seed 44 提高 2.36（last）/1.83（best），但远未回到 seed 43 的 43.83，即本次 BN 重估未解释主要掉分，具体机制尚未证明。
- **量化**：FP16 对全部 7 个模型无损；INT8 对 RT-DETR 无损（R50 −0.07、R18 +0.15），对 YOLO26 不可直接使用。
- **速度**：TensorRT INT8 纯执行都在 4 ms 以内，FP16 最慢为 YOLO26-x 的 6.08 ms；含读盘解码的验证流程为 64–107 ms/张，实际吞吐主要由 CPU 解码和前后处理决定。
- **主要限制**：没有独立测试集；量化只做了 seed 42；速度未在 Jetson 上测。

* **DETR 系列（第一轮，seed 42 best）**：RT-DETR 47.57 > DINO 47.13 > DN-DETR 43.96 > Deformable 43.46 > DAB 42.96 > DETR 42.84。DINO 精度接近但前向慢一倍（53.27 对 26.93 ms）；这五个变体尚未做 TensorRT 量化。

**量化后的 RT-DETR 是否仍优于未量化的 YOLO**

- **R50 成立**：RT-DETR-R50 INT8 为 49.64 mAP50-95，比最好的未量化 YOLO（YOLO26-n，batch 6、300 轮，FP32 45.79）高 3.85 点，约为 YOLO26-n 三种子 best 标准差（0.67）的 5.7 倍；三种子 last 均值也相差 4.67（49.36 对 44.69）。领先主要在 undercut（+10.0）和 weld（+11.7）。
- **R18 不成立**：R18 INT8 只比同一个 YOLO 高 0.57，小于 YOLO26-n 的种子标准差（best 0.67），且 R18 INT8 只有单种子，现有数据无法区分两者，不能说 R18 更好；对比旧 200 轮配置的 YOLO 则高 2.4–5.2。
- **前提是 mAP50-95**：换成 mAP50，R50 INT8 只比 YOLO 高 1.1，R18 INT8 反而低 4.5。RT-DETR 的优势在于框画得更紧，而不是找得更全，写论文时要明确采用 mAP50-95。

**建议**：部署首选 RT-DETR-R50 INT8；若更看重速度，选 RT-DETR-R18 INT8（46.36，1.44 ms）。

## 实验设置

所有模型使用同一份冻结划分、同一分辨率和同一套 COCO 评估脚本，差异只在模型和各自框架的训练配方。

| 项目 | 设置 |
| --- | --- |
| 类别 | 焊缝及五类缺陷：overlap、porosity、slag、spatter、undercut、weld（不含螺栓） |
| 数据 | 训练 1865 张，验证 349 张（2514 个目标框）；没有独立测试集 |
| 预训练 | 官方 COCO 检测权重，未从旧焊缝权重续训 |
| 输入 | 1280×1280，名义有效 batch 6 |
| RT-DETR | 物理 batch 6，120 轮，第 100 轮后降学习率 |
| YOLO26 | AdamW，初始学习率 0.001，余弦调度，200 轮；n 物理 batch 6，l/x 物理 batch 3 × 累积 2 |
| 早停 | 全部禁用 |
| 种子 | 先跑 9 个 seed 42 方案，选出 4 个方案补跑 seed 43、44，共 17 组；YOLO26-n 只跑 seed 42；之后 YOLO 正式配置改为 batch 6、300 轮，n、l 各跑 3 种子（issue #13） |
| 主指标 | mAP50-95，COCO maxDets=100，六类等权均值；另报 mAP50、AR100、AR50\_100 |
| 权重口径 | 主表用最后一轮 EMA（last），best 仅作参考 |
| 硬件 | 单卡 RTX 4090 |

实验编号：A2 = RT-DETR-R18，A3 = YOLO26-n，A4 = YOLO26-l，A5 = YOLO26-x，A6 = RT-DETR-R50 官方增强（ZoomOut + IoUCrop）。A1（R50 原增强）、B1（YOLO 轻增强）、B2（R50 保比例填充）是第一阶段落选方案。

### 两轮实验

报告合并了两轮实验。两轮用同一份训练/验证划分（验证标注 SHA256 均为 d0d14670…）和同一套 StableCOCOeval 口径，但训练协议不同，跨轮数字只能看大致位置。

|  | 第一轮：七模型基准 | 第二轮：RT-DETR 与 YOLO26 对比 |
| --- | --- | --- |
| 完成日期 | 2026-10-02 | 2026-10-06（量化 10-08） |
| 模型 | DETR、Deformable DETR、DAB-DETR、DN-DETR、DINO 4-scale（均 R50）、RT-DETR R50-vd、YOLO26-n | RT-DETR R50/R18、YOLO26-n/l/x |
| 种子 | 42 | 42/43/44（YOLO26-n 仅 42） |
| 轮数 | 最多 120 轮，patience 20 早停；YOLO26-n 120 轮 | RT-DETR 120 轮，YOLO 200 轮，禁用早停 |
| 权重 | best（逐轮共享 COCO 最高） | last 为主，best 参考 |
| 物理 batch | Deformable、DINO 为 3×累积 2，其余 6 | YOLO26-l/x 为 3×累积 2，其余 6 |
| 部署测量 | PyTorch FP32 与 AMP FP16 | PyTorch FP32、ONNX Runtime FP32、TensorRT FP16/INT8 |

第一轮的 DETR 系列共用 AdamW（主学习率 1e-4、骨干 1e-5），第 100 轮后降学习率；多数模型在第 100 轮前已早停。RT-DETR 在第 65 轮才启用早停，当时最佳在第 15 轮。

## 全系列总览

两轮合计 7 种架构、共 12 个模型设置里，RT-DETR-R50 精度最高（第一轮 47.57，第二轮 50.03），且前向只要约 27 ms；DINO 精度接近（47.13）但慢一倍（53.27 ms）。

> 图：7 种架构精度与速度对比图（交互图表仅在[在线版报告](https://claude.ai/code/artifact/161a55d9-6026-45c4-8a5c-c6035441b0cb)中显示）。数据来源：results/weld\_only\_2026-10-02/final\_comparison.md（第一轮）；results/rtdetr\_vs\_yolo26\_2026-10-06/README.md 与 summary（第二轮）

| 模型 | 轮次 | 种子 | 实际/最佳轮次 | mAP50 best | 参数 M |
| --- | --- | --- | --- | --- | --- |
| RT-DETR-R50（A6） | 第二轮 | 42/43/44 | 120 / — | 70.61 | 42.74 |
| RT-DETR R50-vd | 第一轮 | 42 | 65 / 15 | 67.21 | 42.74 |
| DINO R50 4-scale | 第一轮 | 42 | 45 / 25 | 67.83 | 46.83 |
| RT-DETR-R18（A2） | 第二轮 | 42/43/44 | 120 / — | 65.71 | 20.09 |
| DN-DETR R50 | 第一轮 | 42 | 99 / 79 | 61.92 | 43.65 |
| YOLO26-n（A3） | 第二轮 | 42 | 200 / — | 68.92 | 2.51 |
| Deformable DETR R50 | 第一轮 | 42 | 68 / 48 | 61.91 | 40.05 |
| DAB-DETR R50 | 第一轮 | 42 | 62 / 42 | 61.30 | 43.65 |
| DETR R50 | 第一轮 | 42 | 120 / 115 | 60.92 | 41.50 |
| YOLO26-l（A4） | 第二轮 | 42/43/44 | 200 / — | 67.32 | 26.19 |
| YOLO26-x（A5） | 第二轮 | 42/43/44 | 200 / — | 64.86 | 58.82 |
| YOLO26-n | 第一轮 | 42 | 120 / 118 | 67.15 | 2.51 |

按图中 mAP50-95 从高到低排列。

- **DETR 系列内部**：DINO 和 RT-DETR 明显领先，其余四个（DN、Deformable、DAB、原始 DETR）都在 42.8–44.0，彼此相差不到 1.2 点，单种子下不足以排序。
- **mAP50 上的差异更小**：YOLO26 的 mAP50 普遍在 67–69，高于 DETR、Deformable、DAB、DN（约 61–62），差距主要在高 IoU 的框精度。
- **同一模型两轮不同**：RT-DETR-R50 第二轮改用官方增强、训满 120 轮，比第一轮高 2.5 点；YOLO26-n 从 120 轮加到 200 轮，高 4.9 点。所以第一轮的其他 DETR 也可能没有训到最好。

## 精度结果

RT-DETR-R50 以 49.36 ± 0.63 mAP50-95 排第一，比 R18 高 3.96，比正式配置（batch 6、300 轮）的 YOLO26-n 高 4.67；这个排序在 last 和 best 两种口径下都不变。表中标“b6/300 轮”的两行是 YOLO 正式配置（issue #13），标“200 轮”的是第二轮原始配置，保留作对照。

| 模型（编号） | 种子 | mAP50-95 last | mAP50-95 best | mAP50 last | AR100 last | AR50\_100 last |
| --- | --- | --- | --- | --- | --- | --- |
| RT-DETR-R50（A6） | 42/43/44 | **49.36 ± 0.63** | 50.03 ± 0.28 | 70.27 ± 0.18 | 62.76 ± 0.21 | 90.66 ± 0.54 |
| RT-DETR-R18（A2） | 42/43/44 | 45.40 ± 0.53 | 46.28 ± 0.24 | 63.37 ± 0.20 | 58.84 ± 0.42 | 84.80 ± 0.36 |
| YOLO26-n（A3，b6/300 轮） | 42/43/44 | 44.69 ± 0.63 | 45.14 ± 0.67 | 69.19 ± 0.14 | 56.94 ± 0.43 | 87.15 ± 0.76 |
| YOLO26-l（A4，b6/300 轮） | 42/43/44 | 39.32 ± 8.85 | 39.60 ± 8.80 | 66.13 ± 3.37 | 51.85 ± 7.30 | 82.85 ± 4.48 |
| YOLO26-n（A3，200 轮） | 42 | 43.78 | 43.93 | 68.87 | 57.23 | 88.42 |
| YOLO26-l（A4，200 轮） | 42/43/44 | 42.70 ± 1.05 | 42.66 ± 1.00 | 67.32 ± 0.33 | 57.44 ± 1.00 | 88.18 ± 0.96 |
| YOLO26-x（A5，200 轮） | 42/43/44 | 42.36 ± 0.18 | 41.91 ± 0.65 | 65.51 ± 1.59 | 54.93 ± 1.56 | 83.10 ± 3.29 |

单位 %；± 为样本标准差（ddof=1），不是置信区间。YOLO 的 best 由 Ultralytics 自己的 mAP 挑选，统一复评可能低于 last。

- **R18 在三个种子上都超过 200 轮的 YOLO26-l**：逐种子 last 分别为 45.58/44.81/45.82 对 43.07/43.52/41.52。
- **YOLO 的 mAP50 并不低**：n 和 l 都在 67–69，高于 R18 的 63.37。YOLO 落后主要发生在高 IoU 阈值。
- **增强方案对 R50 有效**：同为 seed 42 last，官方增强 A6 为 48.72，原增强 A1 为 46.57；保比例填充 B2 为 46.66，与拉伸无差别。

### R50 与 YOLO26-l（200 轮）的分类别差距

约 3/4 的差距来自 undercut 和 weld 两类细长目标。

| 类别 | R50 mAP50-95 | YOLO26-l mAP50-95 | 差值 | 对总差距的贡献 |
| --- | --- | --- | --- | --- |
| undercut | 94.95 | 79.58 | +15.4 | 2.6 |
| weld | 94.85 | 79.73 | +15.1 | 2.5 |
| spatter | 14.51 | 9.37 | +5.1 | 0.9 |
| overlap | 50.38 | 46.90 | +3.5 | 0.6 |
| porosity | 13.75 | 13.19 | +0.6 | 0.1 |
| slag | 27.74 | 27.43 | +0.3 | 0.1 |

贡献 = 该类差值 ÷ 6。这两类在 mAP50 上 YOLO 也有约 97%（R50 为 99.5–99.96），所以差距出在框的紧度。porosity 的 AR100 反而是 YOLO 高（28.9 对 25.8）。

## YOLO 补充实验

正式结果里 YOLO26-l/x 低于 n，主要是物理 batch 3 和 200 轮未收敛造成的；拉齐到 batch 6、300 轮后，seed 42 上 l 与 n 均约 45；补齐三种子后，n 为 44.69 ± 0.63，与 R18 无法区分，比 R50 低约 4.7 点，l 则因 seed 44 掉到 39.32 ± 8.85。

### batch 与轮数对照（300 轮，seed 42，mAP50-95 last / best）

| 模型 | batch 6 | batch 3 | batch 6 比 batch 3 | 200 轮正式 last |
| --- | --- | --- | --- | --- |
| YOLO26-l | 45.01 / 45.38 | 43.43 / 43.13 | +1.58 | 43.07（batch 3） |
| YOLO26-n | 45.31 / 45.79 | 44.42 / 44.38 | +0.89 | 43.78（batch 6） |

- batch 3 吃亏，l 受影响更大，主要在 weld（+6.7）、spatter（+2.8）、undercut（+2.7）。梯度累积补齐了有效 batch，但 BN 统计仍只来自 3 张图。
- 多训 100 轮，n 提升 1.53。四组 300 轮在最后 20 轮都已不再上升。
- l 的参数量是 n 的 10 倍，在 1865 张训练图上没有换来更高精度（推断为数据规模限制，未验证）。
- 均为单种子；A4 在原 200 轮、batch 3 配置下跨种子标准差约 1.05，所以 +1.58 只能算方向明确。
- 公平性：RT-DETR 只训 120 轮，这里 YOLO 训了 300 轮。

### batch 6、300 轮三种子结果（issue #13，10-09）

YOLO26-n 三个种子很稳定，为 44.69 ± 0.63；YOLO26-l 的 seed 44 异常低（29.13），三种子为 39.32 ± 8.85。issue #14 的 BN 重估只使它提高 2.36（last）/1.83（best），本次 BN 重估未解释主要掉分，具体机制尚未证明，所以按原结果保留在正式结果里。

| 模型 | seed 42 | seed 43 | seed 44 | 均值 ± 标准差 | mAP50 均值 |
| --- | --- | --- | --- | --- | --- |
| YOLO26-n | 45.31 | 44.70 | 44.04 | 44.69 ± 0.63 | 69.19 |
| YOLO26-l | 45.01 | 43.83 | **29.13** | 39.32 ± 8.85 | 66.13 |

单位 %，统一 COCO 评估，last 权重。来源：[results/yolo\_controls\_300ep\_2026-10-09](https://github.com/yybinaaa/detr1/tree/main/results/yolo_controls_300ep_2026-10-09)，提交 0e23f15。

- **l seed 44 的异常**：掉分集中在 undercut（46.8，seed 43 为 82.9）和 weld（44.7 对 82.6）。它的统一评估比 Ultralytics 原生分数低 7.7 点，正常只差约 2 点；中途验证分类损失也曾上升。[issue #14](https://github.com/yybinaaa/detr1/issues/14) 的 BN 重估只把它从 29.13 提到 31.49，远未回到 seed 43 的 43.83（seed 43 重估后反而降 2.43）；FP16 与 FP32 几乎一致，检查点里也没有 inf/NaN。undercut 和 weld 的 AP50 只有 82–85（seed 43 为 98–99），说明这次训练得到的模型在这两类上既漏检又框不准。具体训练机制未查明；YOLO26-l 在 batch 6、300 轮下跨种子不稳定，这本身就是一个结果。
- **不影响主结论**：即使去掉 seed 44，l 的两种子均值也只有 44.42，仍低于 R50 的 49.36 ± 0.63。n 的 44.69 ± 0.63 与 R18 的 45.40 ± 0.53 相差 0.71，与两者各自的种子标准差同量级，三种子下无法区分谁更高；但标准差重叠本身不能证明两者相同。
- **收敛**：n 三个种子最后 20 轮都达标；l 的 seed 42（极差 0.35）和 seed 44（极差 1.68，持续下降）未达标。

### 轻增强崩溃是 BN 运行统计量漂移

B1\_l、B1\_x 训练后期 mAP 归零。只重新估计 BN 均值方差、不动权重，就能从 0 恢复到 42–43；FP32 与 FP16 结果几乎相同（最大差 0.64），排除半精度溢出。

| 检查点 | FP32 | FP16 | 重估 BN 后 |
| --- | --- | --- | --- |
| B1\_l 第 121 轮 | 0.00 | 0.00 | 42.20 |
| B1\_l 最后一轮 | 7.24 | 7.88 | 43.13 |
| B1\_x 第 131 轮 | 0.00 | 0.00 | 42.25 |
| B1\_x 最后一轮 | 37.99 | 37.98 | 41.76 |

BN 为何漂移尚未查明。B1 两组的 best 权重是在漂移期间按不可靠的训练内验证分数挑的，也不可用，因此“轻增强 vs 重增强”不下结论。

## 训练曲线

RT-DETR 约 20 轮就达到最终精度的 1 点以内，而 YOLO26 要 130–180 轮；两类模型的训练损失都平稳下降，没有发散。

> 图：验证集 mAP50-95 训练曲线（交互图表仅在[在线版报告](https://claude.ai/code/artifact/161a55d9-6026-45c4-8a5c-c6035441b0cb)中显示；曲线数据见同目录 [train_curves.csv](train_curves.csv)）。数据来源：第二轮 seed 42：RT-DETR 取 runs/\*/metrics.jsonl，YOLO 取 runs/\*/results.csv 与 yolo\_controls\_300ep\_2026-10-06

- **RT-DETR 提前见顶**：R50 在第 59 轮达到最高 49.71，之后在 49 附近波动，最后一轮 48.72；R18 也在第 65 轮见顶。这是 last 普遍低于 best 的原因。
- **YOLO26 收敛慢**：第 100 轮时 l 只有 38.6，x 只有 35.7，到第 200 轮才到 44–46。这支持了给 YOLO 延长到 300 轮的决定。
- **300 轮的提升来自更长的学习率调度**：同为第 200 轮，n 在 300 轮调度下是 47.4，在 200 轮调度下是 46.0。
- **口径提醒**：图中 YOLO 是 Ultralytics 训练时的原生 mAP，比统一 COCO 评估高约 2 点（例如 l 200 轮末轮 45.12 对 43.07），所以曲线末端不能直接拿来和 RT-DETR 比，正式对比以前面的统一评估为准。

> 图：训练损失曲线（交互图表仅在[在线版报告](https://claude.ai/code/artifact/161a55d9-6026-45c4-8a5c-c6035441b0cb)中显示；曲线数据见同目录 [train_curves.csv](train_curves.csv)）。数据来源：同上，YOLO 为 train/box\_loss + cls\_loss + dfl\_loss 之和

RT-DETR 在第 100 轮降学习率后损失有一次小台阶；YOLO 在最后 20 轮关闭 mosaic 增强，损失随之陡降（如 l 200 轮在第 181 轮）。第一轮 DETR 系列的逐轮日志只保存在服务器上，未上传仓库，所以这里没有它们的曲线。

## 推理速度（PyTorch FP32）

PyTorch FP32 下 R50 纯前向 27.09 ms，介于 YOLO26-l（17.77）和 x（34.66）之间；但全管线达 65.47 ms，比 YOLO26-l 多约 44 ms，多出来的主要是 RT-DETR 的 CPU 前后处理。

| 模型 | 参数量 M | 纯前向 ms | 全管线 ms | 全管线 FPS | 训练显存峰值 GiB | 推理 NVML 峰值 GiB |
| --- | --- | --- | --- | --- | --- | --- |
| RT-DETR-R50 | 42.74 | 27.09 | 65.47 | 15.27 | 16.33 | 1.34 |
| RT-DETR-R18 | 20.09 | 10.26 | 49.64 | 20.15 | 7.12 | 1.01 |
| YOLO26-n | 2.51 | 3.85 | 7.80 | 128.22 | 5.03 | 0.71 |
| YOLO26-l | 26.19 | 17.77 | 21.61 | 46.27 | 9.08 | 1.26 |
| YOLO26-x | 58.82 | 34.66 | 37.48 | 26.69 | 13.56 | 1.69 |

RTX 4090，batch 1，1280×1280，20 次预热、100 次测量，关闭 TF32。全管线 = CPU 预处理 + H2D + 前向 + D2H + 后处理，不含读盘解码。训练显存为 PyTorch allocated 峰值；推理显存为本进程 NVML 采样峰值（下界）。完整 GFLOPs 未测。

## 部署与量化

7 个运行全部完成 ONNX 导出和 TensorRT FP16/INT8 评估：FP16 对所有模型几乎无损（变化不超过 0.31 点），纯执行比 ONNX Runtime FP32 快 2.2–5.0 倍；INT8 对 RT-DETR 无损，但让 YOLO26 掉 3.6–13.4 点。

> 图：TensorRT INT8 量化精度变化图（交互图表仅在[在线版报告](https://claude.ai/code/artifact/161a55d9-6026-45c4-8a5c-c6035441b0cb)中显示）。数据来源：results/rtdetr\_vs\_yolo26\_quant\_2026-10-08/quant\_table.md（表 13），7 个运行

| 模型（seed 42 best） | FP32 mAP50-95 | FP16 | INT8 | ORT FP32 ms | TRT FP16 ms | TRT INT8 ms | 引擎 MiB FP16 / INT8 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| RT-DETR-R50（A6） | 49.71 | 49.40 | **49.64** | 18.29 | 3.67 | 2.50 | 89.0 / 58.4 |
| RT-DETR-R18（A2） | 46.21 | 45.94 | **46.36** | 7.47 | 1.88 | 1.44 | 46.1 / 32.6 |
| YOLO26-n b6/300 轮 | 45.79 | 45.68 | 40.11 | 2.79 | 0.97 | 0.85 | 8.9 / 8.6 |
| YOLO26-l b6/300 轮 | 45.38 | 45.36 | 41.79 | 12.11 | 3.35 | 2.23 | 53.2 / 32.7 |
| YOLO26-n（A3） | 43.93 | 43.88 | 36.52 | 2.74 | 1.26 | 0.80 | 8.9 / 9.0 |
| YOLO26-l（A4） | 43.07 | 43.10 | 39.23 | 12.07 | 3.34 | 2.22 | 53.6 / 33.2 |
| YOLO26-x（A5） | 41.17 | 41.17 | 27.77 | 21.72 | 6.08 | 3.64 | 112.3 / 62.2 |

- **ONNX 导出可信**：7 个运行的 ONNX Runtime FP32 与 PyTorch FP32 一致性核验全部通过（AP 容差 0.1 点，A2 单独放宽到 0.2 点；AR 0.2 点；单类 1 点）。
- **INT8 对小缺陷伤害最大**：例如 YOLO26-n（A3）的 porosity 从 11.48 掉到 3.11，YOLO26-x 的 weld 从 77.62 掉到 64.20；RT-DETR 在 porosity、undercut、weld 三类上的变化都在 0.5 点内。
- **端到端时间主要花在 CPU 上**：含读盘解码的验证流程，RT-DETR INT8 约 107 ms/张，YOLO26 约 64–67 ms/张，模型推理只占其中 1–4 ms。
- **INT8 校准**：冻结训练集中分层抽样 500 张，IInt8EntropyCalibrator2，TensorRT 10.13.3.9；未做逐层敏感度分析或 QAT。

延迟为纯执行，batch 1、1280×1280、50 次预热、300 次同步测量，RTX 4090；不能代表 Jetson。FP32 一列来自 best 权重，与精度结果一节的 last 主表口径不同。

### 量化后的 RT-DETR 对比未量化的 YOLO26

RT-DETR-R50 做完 INT8 后，仍比最好的未量化 YOLO26 高 3.85 点 mAP50-95；RT-DETR-R18 INT8 只高 0.57 点，小于 YOLO26-n 的种子标准差（best 0.67），且只有单种子，现有数据无法区分。

| 模型（seed 42 best） | 运行精度 | mAP50-95 | mAP50 | porosity | undercut | weld | 纯执行 ms |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **RT-DETR-R50（A6）** | **TRT INT8** | **49.64** | **70.91** | 14.43 | 94.22 | 95.64 | 2.50 |
| **RT-DETR-R18（A2）** | **TRT INT8** | **46.36** | 65.27 | 11.34 | 92.14 | 92.15 | 1.44 |
| YOLO26-n b6/300 轮 | PyTorch FP32 | 45.79 | 69.79 | 12.54 | 84.24 | 83.91 | 2.79 |
| YOLO26-l b6/300 轮 | PyTorch FP32 | 45.38 | 68.85 | 14.31 | 86.79 | 86.13 | 12.11 |
| YOLO26-n（A3） | PyTorch FP32 | 43.93 | 68.92 | 11.48 | 82.46 | 81.21 | 2.74 |
| YOLO26-l（A4） | PyTorch FP32 | 43.07 | 67.61 | 12.91 | 80.78 | 81.08 | 12.07 |
| YOLO26-x（A5） | PyTorch FP32 | 41.17 | 64.06 | 11.74 | 77.49 | 77.62 | 21.72 |

精度单位 %，来自表 13。YOLO 的纯执行延迟取 ONNX Runtime FP32（与 PyTorch FP32 精度一致）；YOLO 如改用 TRT FP16，精度几乎不变，延迟可降到 n 0.97 ms、l 3.35 ms。

- **R50 INT8 的领先是可靠的**：比最好的 YOLO（n b6/300 轮）高 3.85 点，约为 YOLO26-n 三种子 best 标准差（0.67）的 5.7 倍，远大于量化误差（0.07）。领先主要在 undercut（+10.0）和 weld（+11.7）。
- **R18 INT8 与拉齐条件的 YOLO 无法区分**：只高 0.57 点，小于 n 的种子标准差，且 R18 INT8 只有单种子；对比旧 200 轮配置的 YOLO 则高 2.4–5.2 点。
- **宽松 IoU 下差距很小**：mAP50 上 R50 INT8 只比 YOLO26-n 高 1.1 点，R18 INT8 反而低 4.5 点。RT-DETR 的优势是框更紧，不是找得更全。
- **第一轮的其余 DETR 变体不在此列**：DETR、DAB、DN、Deformable 的 FP32 精度（42.8–44.0）本就低于拉齐条件的 YOLO，且未量化。

### 第一轮 DETR 系列：只有 PyTorch AMP FP16

第一轮的五个 DETR 变体没有做 ONNX 导出和 TensorRT 量化，只测了 PyTorch autocast 混合精度；AMP 只提速 1.1–1.6 倍，远小于 TensorRT FP16 的 2.2–5.0 倍，所以这一列不能和上表的 TRT 延迟直接比。

| 模型（第一轮） | FP32 前向 ms | AMP FP16 前向 ms | AMP 加速 | AMP 全流程 ms | AMP 推理 NVML MiB |
| --- | --- | --- | --- | --- | --- |
| DETR R50 | 21.86 | 17.93 | 1.22× | 58.25 | 1404 |
| DN-DETR R50 | 25.03 | 22.55 | 1.11× | 65.81 | 1428 |
| RT-DETR R50-vd | 26.93 | 21.27 | 1.27× | 62.15 | 1558 |
| DAB-DETR R50 | 28.13 | 22.48 | 1.25× | 61.08 | 1426 |
| Deformable DETR R50 | 39.02 | 27.82 | 1.40× | 72.10 | 1402 |
| DINO R50 4-scale | 53.27 | 32.89 | 1.62× | 76.79 | 1708 |
| YOLO26-n | 4.10 | 4.89 | 0.84× | 72.37 | 850 |

全流程含 CPU 预处理、H2D、前向、后处理，不含读盘解码。第一轮未做 YOLO fuse 或 RT-DETR deploy。

要让 DETR 系列也进入表 13，需要给导出脚本加新模型家族（目前只支持 RT-DETR 和 YOLO）。DETR、DAB-DETR、DN-DETR 是标准算子，导出应较直接；Deformable DETR 和 DINO 依赖自定义 CUDA 算子 MSDeformAttn，要先换成仓库自带的纯 PyTorch 实现（grid\_sample）才能导出。以上可行性是读代码推断的，未验证。

## 讨论

精度优先选 RT-DETR-R50；精度与速度兼顾选 RT-DETR-R18 INT8；只有算力极紧、必须用 YOLO26-n 时，应用 FP16 而不是 INT8。

- **差距来源**：R50 的优势主要是 undercut 和 weld 的框更紧（高 IoU 阈值），而不是找得更全。YOLO 在 porosity 召回和 slag mAP50 上不弱。“框不够紧”是从数据推断的，原因未核实。
- **YOLO 的训练条件**：正式 200 轮结果低估了 YOLO26-l/x。按 batch 6、300 轮三种子，YOLO26-n 为 44.69 ± 0.63，与 R18 无法区分，YOLO26-l 跨种子不稳定；R50 领先的结论不变。
- **INT8 为什么只伤 YOLO**：TensorRT 在 RT-DETR 里只把 286 层中的 105 层（R50）、231 层中的 75 层（R18）转为 INT8，大部分层保持浮点；YOLO26 则有 71–84% 的层在 INT8 下运行（非 INT8 层含形状运算，不等于量化覆盖率）。这是从层计数推断的，未做逐层敏感度分析。
- **速度瓶颈在 CPU**：TensorRT INT8 纯执行都不超过 4 ms（FP16 最慢为 YOLO26-x 的 6.08 ms），而含解码的单张处理为 64–107 ms。要提升实际吞吐，应先优化解码与前后处理，尤其是 RT-DETR 的。

**DETR 系列的位置**：DINO 是其余 DETR 变体里唯一接近 RT-DETR 的，但前向慢一倍，又依赖自定义 CUDA 算子，部署成本最高。DETR、DAB-DETR、DN-DETR、Deformable DETR 比同轮 RT-DETR 低 3.6–4.7 点，速度也没有优势，没有理由优先部署。它们都是早停的单种子结果，充分训练后可能还会上升。

| 场景 | 推荐 | mAP50-95 | TRT 纯执行 ms |
| --- | --- | --- | --- |
| 精度优先 | RT-DETR-R50 INT8 | 49.64 | 2.50 |
| 精度与速度兼顾 | RT-DETR-R18 INT8 | 46.36 | 1.44 |
| 显存或体积极小 | YOLO26-n FP16（b6/300 轮） | 45.68 | 0.97 |

以上均为 seed 42 best 权重在 RTX 4090 上的实测，部署到 Jetson 前需在目标设备上重建引擎并复测。

## 局限与后续工作

最大的局限是没有独立测试集：验证集既用于选方案和权重，又用于报告结果，所有数字可能偏乐观。

**局限**

- 量化只做了 seed 42 的 best 权重，没有多种子量化结果。
- YOLO 的 batch 6 / 300 轮已补齐 n、l 三种子，但 YOLO26-l 跨种子不稳定（seed 44 掉到 29.13，原因未证明）；RT-DETR 仍是 120 轮，轮数不对等。
- YOLO26-x 在 4090 上放不下物理 batch 6，没有拉齐条件的对照。
- B1 轻增强的 BN 漂移原因未查明，增强方案对 YOLO 的影响无结论。
- 所有速度都在 RTX 4090 上测得，目标 Jetson 型号未定；完整 GFLOPs 未测。
- RT-DETR 的 last 普遍比 best 低 0.2–1.0 点，曲线在末尾波动。

* 第一轮 DETR 系列只有单种子，用 patience 20 早停，多数未到第 100 轮降学习率；与第二轮协议不同，跨轮只能看大致位置。
* 第一轮只测了 PyTorch AMP，没有 TensorRT FP16/INT8 结果。

**待决定的后续**

- [x] 已决定：正式表 YOLO 改用 batch 6 / 300 轮，l、n 的 seed 43/44 已派为 \[issue #13\](https://github.com/yybinaaa/detr1/issues/13)，已完成（提交 0e23f15），结果已并入本报告；seed 44 的 BN 诊断见 issue #14（提交 f84e1e6）
- [ ] 决定 YOLO26-x 的处理：冻结 BN、梯度检查点，或只在附录说明
- [ ] 若部署 YOLO26 INT8：尝试 MinMax 校准、敏感层保留 FP16，或 QAT
- [ ] 在目标 Jetson 上重建引擎并复测延迟
- [ ] 优化 RT-DETR 的 CPU 前后处理
- [ ] 处理服务器上未推送的本地自动提交（含 122 份旧训练日志）

* [ ] 已决定：第一轮 DETR 系列不补做 TensorRT 量化，它们不影响选型

## 附录

所有结果都在 GitHub 仓库 yybinaaa/detr1 的 main 分支。

| 内容 | 位置 | 提交 |
| --- | --- | --- |
| 17 组正式训练与 FP32 性能 | [results/rtdetr\_vs\_yolo26\_2026-10-06/](https://github.com/yybinaaa/detr1/tree/main/results/rtdetr_vs_yolo26_2026-10-06) | a1b5d83 |
| YOLO 300 轮 batch 对照 | [results/yolo\_controls\_300ep\_2026-10-06/](https://github.com/yybinaaa/detr1/tree/main/results/yolo_controls_300ep_2026-10-06) | 519e2c1 |
| BN/FP16 诊断 | [results/yolo\_diagnostics\_2026-10-06/](https://github.com/yybinaaa/detr1/tree/main/results/yolo_diagnostics_2026-10-06) | 1fd7de4 |
| 表 13 量化结果 | [results/rtdetr\_vs\_yolo26\_quant\_2026-10-08/](https://github.com/yybinaaa/detr1/tree/main/results/rtdetr_vs_yolo26_quant_2026-10-08) | c758a63 |
| 量化执行交接 | [results/handoff/issue-7-v6.md](https://github.com/yybinaaa/detr1/blob/main/results/handoff/issue-7-v6.md) | c758a63 |
| YOLO b6/300 轮三种子（issue #13） | [results/yolo\_controls\_300ep\_2026-10-09/](https://github.com/yybinaaa/detr1/tree/main/results/yolo_controls_300ep_2026-10-09) | 0e23f15 |
| YOLO26-l seed 44 BN 诊断（issue #14） | [results/yolo\_diagnostics\_2026-10-09/](https://github.com/yybinaaa/detr1/tree/main/results/yolo_diagnostics_2026-10-09) | f84e1e6 |

第一轮七模型基准：[results/weld\_only\_2026-10-02/final\_comparison.md](https://github.com/yybinaaa/detr1/blob/main/results/weld_only_2026-10-02/final_comparison.md)（提交 0e74912），含预训练来源与权重 SHA256。

**量化流程命令**（以 A6 为例，在服务器训练目录执行）

```
bash rtdetr_vs_yolo26/run.sh export A6 --seed 42
bash rtdetr_vs_yolo26/run.sh quant-eval A6 --seed 42 --backend onnxruntime
bash rtdetr_vs_yolo26/run.sh engine A6 --seed 42 --precision fp16
bash rtdetr_vs_yolo26/run.sh engine A6 --seed 42 --precision int8
bash rtdetr_vs_yolo26/run.sh quant-eval A6 --seed 42 --backend tensorrt --precision int8
bash rtdetr_vs_yolo26/run.sh quant-table A6_s42 A2_s42 diagnostics/A4_b6_e300_s42 diagnostics/A3_b6_e300_s42 A3_s42 A4_s42 A5_s42
```

诊断运行用 --run outputs/rtdetr\_vs\_yolo26/diagnostics/<运行名> 代替 --seed；其余参数以各脚本 `--help` 为准。

**量化环境**（`benchmarks/weld_only/.venv_quant`）：torch 2.1.2+cu121、onnxruntime-gpu 1.18.0（CUDA 12）、onnx 1.16.2、numpy 1.26.4、TensorRT 10.13.3.9。TensorRT 10.3 的 INT8 校准器有 Graph::regions 内部错误，升级后解决。

**量化相关修复**：PR #9（量化环境库路径）、#10（ORT 输出缓冲、召回容差、YOLO 导出禁自动安装）、#11（INT8 构建诊断选项）、#12（TensorRT 设备编号）。

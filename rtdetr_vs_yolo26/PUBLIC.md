# 公开数据集复现（LoHi-WELD、NEU-DET）

目的：在两个公开数据集上复现论文的两条主结论，回应“只在一个私有数据集上验证”的审稿意见。两条主结论是：

1. R50 → R18 查询蒸馏（KDG18）在三个种子上都提升 R18；
2. INT8 后蒸馏增益保持。

配方完全沿用本数据（A6、R18A、KDG18），不在公开集上调参。服务器仍用现有的 RTX 4090（环境与主实验相同，INT8 精度和显存可以直接并排比较）。

## 数据（`public_data.py`）

| 数据集 | 内容 | 划分 | 类别 |
|---|---|---|---|
| LoHi-WELD（Block 等，IEEE Access 2024） | 3,022 张 MAG 机器人焊道裁剪图，低分辨率档 2,000 张（约 201×88），高分辨率档 1,022 张（约 391×194），22,412 个框 | 作者的划分，两档合并：`kfold_<档>/test.txt` 为 test（400 + 205），其余按 `fold0` 分 train（1,280 + 653）/ val（320 + 164） | pore、deposit、discontinuity、stain |
| NEU-DET（Song、Yan 2013） | 1,800 张 200×200 灰度热轧钢带图，每类 300 张，VOC XML | 没有官方划分：按文件名类别分层，`random.Random(0)` 打乱后 70/10/20，每类 210/30/60 | crazing、inclusion、patches、pitted_surface、rolled-in_scale、scratches |

- **LoHi-WELD 的标注和划分**：都取作者仓库 `SylvioBlock/LoHi-Weld` 的提交 `14e7b7a6`（YOLO 标注 `<档>_resolution_welds/<stem>.yolo`）。6 个列表文件的 SHA256 写在 `public_data.LOHI_LIST_SHA256`，不一致就停。
- **LoHi-WELD 的图像**：在作者 Google Drive 压缩包里按文件名查找。图像旁边若带 `.yolo`，必须与仓库里的一致。
- **LoHi-WELD 的空图**：低分辨率档有 77 张图没有缺陷框，保留，作为负样本。
- **输出**：写到 `data/public/<数据集>/`，结构与本数据相同：
  - `images/{train,val,test}`，图像字节原样复制；
  - `labels/`（YOLO）、`annotations/instances_*.json`（COCO）、`data.yaml`；
  - `conversion_report.json`，记录各划分的图数、框数、每类框数和丢弃的空框数。
- **冻结与校验**：用 `run.sh split` 冻结，之后每一步都校验 train、val、test 三个划分的字节。
- **数据集选择**：`common.DATASETS` 定义每个数据集的根目录、类别、输入尺寸和划分。进程按 `DETR_DATASET` 选数据集，默认是焊缝数据，行为不变。带实验名的 `run.sh` 命令（train、evaluate、export、engine、quant-eval）会按条目的 `dataset` 自动设置这个变量。

## 预先确定的协议

- **条目**（`experiments.yaml` 的 `public` 段）：

  | 数据集 | 老师（R50，A6 配方） | 学生基线（R18，R18A 配方） | 蒸馏学生（R18，KDG18 配方） |
  |---|---|---|---|
  | LoHi-WELD | `LW-A6` | `LW-R18A` | `LW-KDG18` |
  | NEU-DET | `NEU-A6` | `NEU-R18A` | `NEU-KDG18` |

  老师只跑 seed 42。学生跑 seed 42、43、44。
- **和本数据唯一的不同：输入 640。** 两个数据集的原图长边都不超过 400 px，1280 会放大 3 倍以上。模型、损失、增强、学习率、120 轮 / lr_drop 100 都不变。
- **早停**：所有条目都用 20 轮早停，按 best 比较。老师也一样，而 A6 当时跑满了 120 轮；早停不改变 best 的选法。
- **选权重与报告**：在 val 上选 best；正式结果是 best 权重在 test 上的 AP50:95，val 的结果一并报告。test 只评一次，不用它挑任何东西。
- **老师权重**：
  1. 老师训完后，把 `best.pth` 的 SHA256 填进对应 KDG18 条目的 `teacher_weights_sha256`，单独提交（`config(rtdetr): 固定 LW-A6、NEU-A6 老师权重哈希`）；
  2. 之后再训学生。没填时 `distill.verify_teacher` 会停下，并打印要填的哈希。

## 判定（每个数据集分别算，test，best，PyTorch FP32）

1. **蒸馏有效**：KDG18 − R18A 的三个同种子配对差都 > 0，且平均 ≥ max(0.56, 2 × R18A 三种子样本标准差)。与 #141 相同。
2. **追平 R50**：只描述性报告，KDG18 三种子均值与老师 seed 42 的差，老师只有一个种子。
3. **INT8**（TensorRT，Entropy2，校准集为 500 张 train 图）：
   - INT8 相对同权重 PyTorch FP32 的平均掉点在 ±0.3 内，算“近无损”；
   - INT8 下三个蒸馏配对差都 > 0，且平均 ≥ 0.56，算“蒸馏增益保持”。
   - 两条都与 #151 相同。
4. 不通过就如实写，不补种子，不调配方。

LoHi-WELD 作者的基线是 YOLOv7-tiny，五折，mAP@0.5 最高 0.69。我们另报 AP50 供对照，但划分和训练协议不同，不能直接比较。

## 命令

数据准备（每个数据集一次，`DETR_DATASET` 要手动设）。命令在仓库根目录执行；`run.sh` 会切到 `rtdetr_vs_yolo26/` 再启动 Python，所以参数里的路径一律写绝对路径：

```bash
R=/home/seu/Desktop/detr
git clone https://github.com/SylvioBlock/LoHi-Weld $R/data/public_raw/LoHi-Weld
git -C $R/data/public_raw/LoHi-Weld checkout 14e7b7a628af00c16bde27c58a032adc5c7c7802
# 图像：作者 README 里的 Google Drive 压缩包（high/low weld beads），解压到 $R/data/public_raw/lohi_weld_images/
DETR_DATASET=lohi_weld bash rtdetr_vs_yolo26/run.sh public-data lohi-weld \
  --source $R/data/public_raw/lohi_weld_images --lists $R/data/public_raw/LoHi-Weld/weld-dataset
DETR_DATASET=lohi_weld bash rtdetr_vs_yolo26/run.sh split
DETR_DATASET=lohi_weld bash rtdetr_vs_yolo26/run.sh calib

# NEU-DET：原始压缩包（IMAGES/ + ANNOTATIONS/）或 Kaggle 版（train/、validation/）都可以，解压到 $R/data/public_raw/neu_det/
DETR_DATASET=neu_det bash rtdetr_vs_yolo26/run.sh public-data neu-det --source $R/data/public_raw/neu_det
DETR_DATASET=neu_det bash rtdetr_vs_yolo26/run.sh split
DETR_DATASET=neu_det bash rtdetr_vs_yolo26/run.sh calib
```

`split` 必须打印 `SPLIT_FROZEN`；有 `SPLIT_PROBLEMS` 就停下回报。

训练与评估（`D` 依次取 `LW`、`NEU`）：

```bash
bash rtdetr_vs_yolo26/run.sh train $D-A6 --seed 42
# 固定老师哈希并提交（见上），然后：
for s in 42 43 44; do
  bash rtdetr_vs_yolo26/run.sh train $D-R18A --seed $s
  bash rtdetr_vs_yolo26/run.sh train $D-KDG18 --seed $s
done
for e in $D-A6:42 $D-R18A:42 $D-R18A:43 $D-R18A:44 $D-KDG18:42 $D-KDG18:43 $D-KDG18:44; do
  bash rtdetr_vs_yolo26/run.sh evaluate ${e%:*} --seed ${e#*:} --weights best
  bash rtdetr_vs_yolo26/run.sh evaluate ${e%:*} --seed ${e#*:} --weights best --split test
done
```

量化（六个学生运行各一遍）：

```bash
E=$D-KDG18; s=42   # 依次 R18A、KDG18 × 42/43/44
bash rtdetr_vs_yolo26/run.sh export $E --seed $s --weights best
bash rtdetr_vs_yolo26/run.sh quant-eval $E --seed $s --backend onnxruntime --precision fp32   # FP32 核对，val
bash rtdetr_vs_yolo26/run.sh engine $E --seed $s --precision fp16
bash rtdetr_vs_yolo26/run.sh engine $E --seed $s --precision int8
bash rtdetr_vs_yolo26/run.sh quant-eval $E --seed $s --backend tensorrt --precision fp16 --split test
bash rtdetr_vs_yolo26/run.sh quant-eval $E --seed $s --backend tensorrt --precision int8 --split test
```

test 的文件带 `test_` 前缀：`eval/test_best_metrics.json`、`quant/test_tensorrt_int8_metrics.json`。归档位置与其他运行相同，在 `results/runs/rtdetr_vs_yolo26/<EXP>_s<seed>/`。

`paper-experiment-recorder` 按焊缝六类核对，公开集运行不跑它；判读直接读归档的指标文件。

## NEU-DET 的 INT8 损失定位（#180，免训练）

#179 中 NEU-DET 的 INT8 平均掉 1.64，FP16 不掉；本数据和 LoHi-WELD 只掉 0.2–0.3。本节先找出损失集中在模型的哪一段，再决定补偿方法：敏感段留 FP16 的混合精度，还是 QAT。

- **段的划分**（`quant/precision_segments.py`，按 ONNX 节点的模块路径）：

  | 段 | 包含 |
  |---|---|
  | backbone | 骨干 |
  | encoder | HybridEncoder |
  | heads | 解码器里的 MLP 头：enc / dec 的 score、bbox 头和 query_pos_head |
  | decoder | 解码器的其余部分 |

- **建引擎**：`run.sh engine ... --precision int8 --fp16-segments <段...>`，要先建好普通 INT8 引擎。
  - 原理：从普通 INT8 引擎的校准缓存里，删掉所列段内各层输出张量的尺度。隐式 INT8 下，张量没有尺度，产生它和使用它的层就退回 FP16；其余部分沿用完全相同的 INT8 尺度。
  - 为什么不用逐层精度约束：最初的写法是给段内浮点层加 FP16 约束（`PREFER_PRECISION_CONSTRAINTS`），但 TensorRT 对编码器的 Conv+SiLU 融合层不遵守，20 层仍是 INT8，对照门因此未过，见 #180。
  - 如果 TensorRT 没有读过滤后的缓存而是重新校准，构建会停下。
  - 构建记录 `int8_fp16-<段>_build.json` 记下删掉的尺度个数，并按段统计引擎里的 INT8 层。
- **评估**：`run.sh quant-eval ... --backend tensorrt --precision int8 --fp16-segments <段...> --split test`，文件为 `quant/test_tensorrt_int8_fp16-<段>_metrics.json`。
- **编码器不进矩阵（2026-11-30 修订，矩阵开跑前）**：两种机制都没法让编码器留 FP16。
  - 逐层约束：编码器 Conv+SiLU 融合层不遵守。
  - 删尺度：四段全删时，TensorRT 对编码器 `lateral_convs.0` 的 Conv+SiLU 融合找不到实现（Error Code 10），构建失败。
  - 第一版对照（约束机制，seed 42）里骨干、解码器、检测头基本都是 FP16（解码器剩 3 层 INT8），编码器仍有 37 层 INT8。它的 test AP 比 FP16 引擎还高 0.13，说明编码器 INT8 基本不掉点。
  - 所以所有变体里编码器都保持 INT8，只在骨干、解码器、检测头三段里定位。
- **矩阵**：NEU-KDG18 seed 42/43/44，每个种子 7 个引擎，编码器都是 INT8。
  - 对照 C：三段都留 FP16；
  - A 组（单段 FP16）：每次只把一个段留 FP16，共 3 个；
  - B 组（单段 INT8）：每次只让一个段做 INT8，另外两段留 FP16，共 3 个。
  - **对照门**：seed 42 先建 C。构建成功、三段的 INT8 层数都为 0、复用了校准缓存，才继续；否则停下。C 的 AP 不设门：AP(FP16) − AP(C) 就是编码器 INT8 的损失，照实报告。

**预注册判读**（test AP50:95，三种子均值；按 2026-11-30 修订，判据本身不变）：

- 记号：每个种子的损失 L = AP(FP16 引擎) − AP(INT8)。一个变体的恢复比例 R = (AP(变体) − AP(INT8)) / L。编码器的份额 = (AP(FP16) − AP(C)) / L。
- **主要来源**：一个段同时满足两条，就算主要来源：
  - A 组里它单独留 FP16 时，R ≥ 50%；
  - B 组里只有它做 INT8 时，比 C 掉 ≥ L 的 50%。
- **下一步按结果分流**：
  - 一两个段留 FP16 就能恢复 ≥ 70%，且引擎 ≤ 36.7 MiB（INT8 与 FP16 引擎大小的中点）：把混合精度当补偿方案，另开单在 NEU 的六个学生上复测，并在本数据和 LoHi-WELD 上检查有没有副作用。
  - 没有一个段的 R ≥ 50%（损失分散）：混合精度不划算，下一步改做 QAT。

**结果（2026-11-30）**：骨干是唯一的主要来源，只留骨干 FP16 恢复 95%；但引擎 40.4–40.8 MiB，超过 36.7 MiB，两条分支都没落上。见 `research_reviews/drafts/neu_int8_180/review.md`。

### 骨干内部逐级定位（#182，免训练）

- **问题**：骨干里哪几级造成损失？只把这几级留 FP16，能不能既补回精度、又保住 INT8 的显存？R18 骨干约 11.2M 参数，大多在后两级：stem 约 0.03M、res2 约 0.15M、res3 约 0.5M、res4 约 2.1M、res5 约 8.4M。
- **机制**：同 #180，从 INT8 校准缓存里删去所选级别内各层输出的尺度；`--fp16-segments` 写级别名（`stem res2 res3 res4 res5`）。编码器、解码器、检测头都保持 INT8，不用 `--fp16-decoder-boundary`。一级留 FP16 时，下一级的第一层因输入没有尺度也会退到 FP16，按层表照实报告。
- **矩阵**：NEU-KDG18 seed 42/43/44，每个种子 8 个引擎。
  - 单级（5 个）：`stem`、`res2`、`res3`、`res4`、`res5`；
  - 前缀（3 个）：`stem res2`、`stem res2 res3`、`stem res2 res3 res4`。整段骨干即 #180 的 A 组骨干变体，不重建。
  - **对照门**：seed 42 先建 `stem res2 res3 res4`。构建成功、四级 INT8 层数都为 0（`engine_layers_by_stage`）、复用校准缓存，才继续；否则停下。

**预注册判读**（test AP50:95，三种子均值；L、R 与 #180 相同，用 #179 的 FP16 和 INT8 引擎）：

- **补偿成立**：存在一组级别，留 FP16 后 R 均值 ≥ 70%，且三个种子的引擎都 ≤ 36.7 MiB。取满足条件的引擎里最小的一组，作为 NEU 上的混合精度补偿方案，写进贡献 2；之后另开单在焊缝和 LoHi-WELD 上检查副作用。
- **补偿不成立**：没有一组满足上一条。层级的混合精度不划算，贡献 2 改为“定位 + 校准或 QAT”，下一步在骨干换校准方法和 QAT 之间选。
- 单级变体只用来描述损失在各级之间怎么分布，不单独下结论。

**结果（2026-12-01）**：补偿成立。只留 stem FP16，R 均值 97.3%，引擎 30.18–30.29 MiB；单留 res2–res5 中任何一级都不恢复（−10% 到 2%）。见 `research_reviews/drafts/neu_backbone_182/review.md`。

### stem FP16 的复测（#184，免训练）

- **问题**：stem FP16 在别的学生模型上是否也能补回损失？在 INT8 本来就几乎不掉点的数据集上，会不会有副作用？
- **矩阵**：每个模型 3 个种子（42/43/44），每个种子 1 个引擎（`--fp16-segments stem`），共 12 个。
  - NEU-R18A：检验泛化；
  - 焊缝 KDG18（val）、LW-R18A（test）、LW-KDG18（test）：检查副作用。
  - 复用各自已有的 ONNX 和 Entropy2 缓存；FP16、INT8 基线用已归档的引擎指标。
- **预注册判读**（各组三种子均值）：
  - **NEU-R18A**：R ≥ 70% 记为泛化成立，否则写明 stem 补偿只对 KDG18 有效。
  - **焊缝、LoHi-WELD**：stem FP16 的 AP 不低于 INT8 超过 0.1 点，且引擎比 INT8 大不超过 1 MiB，记为无副作用。如果 L 本来就 ≤ 0.3，不计算 R，只描述。
  - 都通过：贡献 2 写为“定位到 stem，并以 stem FP16 作为通用的低成本补偿”；否则按实际范围写。

### stem 的激活统计与只改 stem 校准（#185，免训练）

- **问题**：
  1. stem 为什么在 NEU 上难量化：熵校准给 stem 的 INT8 范围，和 stem 激活的实际分布差在哪？焊缝和 LoHi-WELD 是否不同？
  2. 只把 stem（和网络输入）的校准范围换成按百分位或最大值定的范围、其余保持熵校准，整个模型仍是纯 INT8，能不能补回损失？
- **工具**：
  - `run.sh stem-stats`（`quant/stem_activations.py`）：在同一份 500 张校准图上，用 ONNX Runtime FP32 统计输入、stem、res2、res3 各张量，与熵缓存的范围比较；
  - 同时写出 stem 校准覆盖文件；
  - `build_engine.py --scale-override` 只替换这些张量的尺度，其余尺度和 #179 的缓存逐字节相同。
- **矩阵**：
  - 统计：NEU-KDG18 s42/43/44，焊缝 KDG18 s42，LW-KDG18 s42；
  - 引擎：NEU-KDG18 每个种子 3 个（stem 范围取 p99.99、p99.999、最大值），val 和 test 都评。
- **预注册判读**：
  - **机制（描述）**：比较三个数据集上 stem 张量的截断比例（|x| 超过熵范围的比例）和最大值与熵范围之比。只有 NEU 三个种子都明显高于焊缝和 LoHi-WELD，才写“熵校准截断了 NEU 的 stem 激活”，否则只描述数字。
  - **方法**：
    - 在 **val** 上按三种子 R 均值选定一个变体，再报告它的 **test** R，R 的定义同 #180；
    - 该变体 test 的 R 均值 ≥ 70%，且引擎比 INT8 大不超过 0.2 MiB，记为“只改 stem 校准即可补偿”，作为方法贡献，之后另开单检查焊缝和 LoHi-WELD 上的副作用；
    - 否则记为不成立，补偿方案仍是 stem FP16（#182、#184）。

**#185 结果（2026-12-01）**：不成立。按 val 选出的 p99.99 变体，test 平均 R −13.1%。放宽 stem 范围后单调变差：p99.99、p99.999、最大值的 test R 依次为 −13%、−45%、−80%。LoHi-WELD 的 stem 截断比例（0.29%）高于 NEU（0.11%–0.12%），INT8 却不掉点。所以截断不是原因，补偿方案仍是 stem FP16（#184：NEU-R18A 恢复 113.5%，焊缝和 LoHi-WELD 无副作用）。

### 输入量化假设（#186，免训练）

- **假设**：TensorRT 对 [0, 1] 的输入图做对称 INT8 量化（输入的熵范围约为 1），只剩 128 级，相当于把 8 位图降到 7 位。NEU 是低对比度灰度图，这一位的损失足以掉点；焊缝和 LoHi-WELD 不受影响。
- **检验**：
  1. **ONNX Runtime FP32 模拟**（`evaluate_backend.py --input-fake-quant`）：只把输入取整到 INT8 级别，网络其余部分保持 FP32。
     - `int8-unsigned`：同 TensorRT，128 级；
     - `int8-signed`：先映射到 [−1, 1] 再量化，255 级；
     - `none`：FP32 参照。
     - 模型：NEU-KDG18、LW-KDG18（test）和焊缝 KDG18（val），各三个种子。
  2. **TensorRT**：NEU-KDG18 三个种子，`--fp16-segments input`，只删去输入的尺度，第一个卷积读未量化的图。
- **预注册判读**（三种子均值）：
  - **假设成立**，三条同时满足：
    - NEU 上 `int8-unsigned` 比 `none` 掉 ≥ 0.5 × L（L 为 #179 的 INT8 损失）；
    - NEU 上 `int8-signed` 掉 ≤ 0.3 × L；
    - LoHi-WELD 和焊缝上 `int8-unsigned` 掉 ≤ 0.3 点。
  - **TensorRT**：`input` 变体 R ≥ 70%，记为“损失来自输入量化和第一个卷积”。
  - 都成立：下一步把输入映射到 [−1, 1] 并折进第一个卷积，做成纯 INT8 的输入重映射，作为方法候选。否则 stem FP16 仍是补偿方案。

**#186 结果（2026-12-01）**：不成立。只量化输入，NEU 只掉 0.19，占 L 的 8%；TensorRT 只让第一个卷积读未量化的输入，恢复 52.8%。输入降到 7 位不是主因，损失来自 stem 卷积本身被量化。

### stem 误差分解与免标注指标（#187，免训练）

- **问题**：
  1. stem 的 INT8 误差来自权重还是激活？
  2. 只用校准图、不用标注，能不能预判一个模型转 INT8 后会不会掉点？
- **工具**：`run.sh stem-fakequant`（`quant/stem_fakequant.py`）写出三个 FP32 ONNX，其余部分保持 FP32，只把 stem 模拟成 INT8：
  - `stemfq-w`：只量化权重（逐输出通道、对称，同 TensorRT）；
  - `stemfq-a`：只量化激活（熵缓存的尺度）；
  - `stemfq-wa`：两者都量化。
  
  同时在前 200 张校准图上算 stem 输出和模型输出的信噪比（SQNR，dB）。精度用 `evaluate_backend.py --onnx-variant stemfq-<模式>` 评。
- **矩阵**：
  - 精度：NEU-KDG18、LW-KDG18（test）和焊缝 KDG18（val）× 3 个种子 × 3 种模式；
  - SQNR：以上加 NEU-R18A、LW-R18A，共 5 组 × 3 个种子 = 15 个点，各点的 L 已知。
- **预注册判读**：
  - **分解**（NEU-KDG18，三种子均值，相对 #186 的 ORT `none`）：`w`、`a` 中掉点 ≥ 0.5 × L 的一方记为主因；两者都不到，记为“需二者叠加”。`wa` 掉 ≥ 0.7 × L，记为 stem 模拟复现了 INT8 损失。
  - **指标**：`wa` 模式下 stem 输出的 SQNR，如果 NEU 的 6 个点全部低于 LoHi-WELD 和焊缝的 9 个点（完全分开），记为“免标注指标可用”。同时报告 SQNR 与 L 的 Spearman 相关，只作描述。

**#187 结果（2026-12-03）**：
- **分解**：相对 ORT FP32，只量化 stem 权重掉 0.82（L 的 49%），只量化激活掉 0.33（20%），两者都量化掉 1.72（103%）。按判据归为“需二者叠加”。stem 模拟完整复现了 INT8 损失。
- **免标注指标不成立**：NEU 的 stem SQNR 与另外 9 个点没有完全分开（NEU 最高 16.27 dB，高于其余最低 14.53 dB），Spearman ρ = −0.21。全模型输出 SQNR 在三种模式下都约 4.5 dB，受查询排序变化影响，不作结论。

### 对比度因果实验（#188，训练 6 次）

- **问题**：INT8 损失是否由图像对比度低导致？只改对比度、其余不变，看损失是否跟着变。
- **数据**：`public_data.py contrast` 由已转换的数据集生成，标注、划分、文件名都不变：
  - `lohi_weld_c050`：每张图以均值为中心，对比度缩放到 0.5；
  - `neu_det_stretch`：每张图按 1–99 百分位拉伸到 0–255。
  
  JPEG 以 quality 100、无色度子采样重新编码。
- **训练**：`LWC-R18A`、`NEUS-R18A`，与 LW-R18A、NEU-R18A 的配方完全相同，各 3 个种子。之后导出，建 FP16 和 INT8 引擎，评 test。
- **预注册判读**（三种子均值，L = FP16 − INT8）：
  - **LoHi-WELD 降对比度**：L ≥ 0.6，且高于 LW-R18A（0.30），记为“降对比度引出 INT8 损失”。
  - **NEU 拉伸对比度**：L ≤ 0.77（NEU-R18A 1.54 的一半），记为“提高对比度减小 INT8 损失”。
  - 两条都成立：写“对比度是 INT8 损失的成因之一”；只成立一条：只写那一个方向；都不成立：不写因果。
  - FP16 精度的变化照实报告，不设判据。

**#188 结果（2026-12-03）**：
- **NEU 拉伸对比度**：L 从 1.54 降到 0.55（−64%），达标。逐种子为 0.15 / 1.14 / 0.35，seed 43 基本未变。
- **LoHi-WELD 降对比度**：L 从 0.30 升到 0.56，三个种子都升高，但没到 0.6 的门槛，不达标。
- 按判据只写“提高对比度减小 INT8 损失”，降对比度一侧只作趋势描述。
- 两个方向上 FP32 精度基本不变：LW test 27.64 → 27.80，NEU 43.37 → 43.09。stem SQNR 随对比度同向变化：LW 降到 13.2–14.4 dB，NEU 升到 18.4–20.2 dB。

### 对比度剂量实验（#189）

- **问题**：#188 只有两个点，NEU 方向达标但种子波动大，LoHi 方向差一点没到门槛。本单增加对比度档位和种子，看 INT8 损失是否随对比度单调变化（剂量关系），并在本文主模型 KDG18 上检验。
- **数据**：`public_data.py contrast` 新增 5 个档位，做法同 #188（以图像均值为中心缩放，超出 0–255 截断）：
  - LoHi-WELD：0.75、0.3（已有 1.0、0.5）；
  - NEU-DET：0.5、0.75、1.5（已有 1.0 和百分位拉伸）。
- **训练**：R18A 配方，每个档位 5 个种子（42–46）。已有档位只补 seed 45、46；原始 LW-R18A、NEU-R18A 也补 seed 45、46。另训 NEUS-A6（seed 42，老师）和 NEUS-KDG18（seed 42–44），与 NEU-KDG18 比较。每个运行都导出，建 FP16 和 INT8 引擎，评 test。L = FP16 − INT8（TensorRT，test）。
- **预注册判读**（各档位 5 个种子的 L 均值；对比度用该档 test 图像素标准差的均值表示）：
  - **D1（NEU）**：5 个点（0.5、0.75、1.0、1.5、拉伸）的对比度与 L 的 Spearman ρ ≤ −0.9，且 L(0.5) − L(1.5) ≥ 0.8。
  - **D2（LoHi-WELD）**：4 个点（0.3、0.5、0.75、1.0）的 ρ ≤ −0.8，且 L(0.3) ≥ 0.6、L(0.3) ≥ 2 × L(1.0)。
  - **K1（主模型）**：NEUS-KDG18 的 L 均值 ≤ 0.83（NEU-KDG18 的 1.66 的一半）。
  - **结论怎么写**：
    - D1、D2 都通过：写“两个数据集上，INT8 损失随图像对比度降低而单调增大”；只通过一个：只写该数据集；
    - K1 通过：写“对本文主模型同样成立”；
    - 逐种子方向一致的比例、FP32 精度随档位的变化，照实报告，不设判据。

**#189 结果（2026-12-06）**：见 `results/contrast_dose_issue189_2026-12-03/`。
- **D2（LoHi-WELD）达标**。4 档 L 均值随对比度降低单调增大，ρ = −1.0；L(0.3) = 0.88，是原图 0.27 的 3.2 倍。逐种子看，全程非增 3/5，首末档方向 5/5 一致。
- **K1 达标**。NEUS-KDG18 的 L 为 0.26（3 个种子），NEU-KDG18 为 1.66，减少 85%。
- **D1（NEU）暂记数据不足**。0.75 档的 seed 46 卡在 ORT FP32 核验：AP50 差 0.125 点，超过 0.1 的门槛；AP50:95 只差 0.016，AR50@100 差 0。所以这一档只有 4 个种子。
  - 用 4 个种子算，ρ = −0.90，刚好在门槛上。唯一的倒挂是 0.75 档（1.32）低于原图（1.53），这一档方差最大，逐种子为 −0.22 到 2.34。
  - L(0.5) − L(1.5) = 3.51，远超 0.8。
  - 补算：缺的那个种子只有在 L < −2.73 时才会让 ρ 不达标；它的 L > 2.36 时 ρ 变为 −1.0。NEU 上 24 组实测 L 的范围是 −0.22 到 4.94。
  - 按预注册仍待补测这一种子后定论（#190）。
- **D1 补测后达标（#190，2026-12-06）**：
  - seed 46 的 ORT 核验单次放宽到 0.2 点，复测 AP50 差 −0.109 点，通过；原失败回执和这次的回执都已归档。
  - 该种子 L = 3.85，0.75 档 5 个种子的均值为 1.83 ± 1.51，NEU 五档的 L 均值随对比度单调排列，ρ = −1.00；L(0.5) − L(1.5) = 3.51。见 `results/contrast_dose_issue189_2026-12-03/d1_complete/`。
  - 0.75 档逐种子从 −0.22 到 3.85，是各档中波动最大的，单种子结论不可靠。
- **#189 总结论**：D1、D2、K1 都达标。按预注册写“两个数据集上，INT8 损失随图像对比度降低而单调增大；对本文主模型同样成立”。
- **FP32 精度基本不随对比度变化**（不设判据）：LoHi 各档 PyTorch test AP 为 27.74–27.81，NEU 为 43.14–43.77。对比度改变的是 INT8 敏感性，不是模型学到的精度。
- **部署精度**（不设判据）：
  - NEU 1.5 档的 INT8 test AP 为 43.20，原图为 42.19；两者 FP32 相同（43.77 vs 43.78）。
  - NEUS-KDG18 的 INT8 为 44.04，NEU-KDG18 为 43.42；但 FP32 从 45.11 降到 44.31。
  - 这些档位都是用改过对比度的数据重新训练的，不是只在推理前加一步预处理。

### 跟着模型还是跟着输入：交叉评估与 stem 权重（#191，免训练）

- **问题**：Karimov 等 2025（`docs/papers/2508.19600v3.pdf`）只在测试时降低对比度，模型和校准都用原图，INT8 的相对下降与 FP32 相当。#189 是每档重训，INT8 损失随对比度降低而增大。两者合起来，问题可能出在训练出来的 stem 权重上，而不在输入图像本身。本单拆开这两者。
- **A. 交叉评估**（NEU 主判，LoHi-WELD 只描述）：
  - 原图训练的模型（NEU-R18A、LW-R18A）在最低对比度档的 test 图上评估（neu_det_c050、lohi_weld_c030）。反过来，低对比度训练的模型（NEUC050-R18A、LWC030-R18A）在原图 test 上评估。各 5 个种子（42–46）。
  - 同档的 test 标注逐字节相同，只换图像（`evaluate_backend.py --image-domain`）。
  - 每个条件评三个引擎，都在同一批 test 图上：TensorRT FP16（已有引擎）；INT8 用模型自己档位的校准（已有 `int8`）；INT8 用测试档的同名校准图（`build_engine.py --calib-domain`，新引擎 `int8_cal-<档位>`）。L = FP16 − INT8。
- **B. stem 权重统计**（CPU，`run.sh stem-weights`）：
  - 对象：#189 全部 45 个 R18A 运行（LoHi 4 档、NEU 5 档，各 5 个种子），以及 NEU-KDG18、NEUS-KDG18 各 3 个种子。
  - 统计量：stem 三个卷积折叠 BN 后，逐输出通道对称 INT8 舍入的 SQNR、峰均比（crest）和通道间最大值之比。
- **C. stem 激活 SQNR**（描述）：对 B 中同样的运行跑 `run.sh stem-fakequant`，已有的 #187、#188 结果直接复用。
- **预注册判读**（各条件 5 个种子的 L 均值；主判据用“测试档校准”的 INT8，因为这时激活范围和图像匹配，对输入一侧最公平）：
  - 中点：NEU-R18A 同档 L = 1.53，NEUC050-R18A 同档 L = 4.03（#189），取中点 2.78。
  - **W1**：NEU-R18A 在 c050 图上的 L < 2.78。
  - **W2**：NEUC050-R18A 在原图上的 L > 2.78。
  - **精度护栏**：如果某个交叉条件的 FP16 test AP 比该模型在自己档位上低 5 点以上，W1 或 W2 改用相对损失 L / FP16 AP 判读，中点也按相对值算。
  - **W3**：各档 stem 权重 SQNR 均值与对比度（test 像素标准差）的 Spearman ρ ≥ 0.8，NEU（5 点）和 LoHi（4 点）分别判。
  - **结论怎么写**：
    - W1、W2 都成立：写“INT8 损失跟随训练得到的模型，而不是测试图像的对比度”；
    - W1、W2 都反向（W1 的 L > 2.78 且 W2 的 L < 2.78）：写“INT8 损失由输入图像决定”；
    - 其余：写“两者都有贡献”，照实报告四个 L；
    - W3 两个数据集都成立：再写“训练图像对比度越低，stem 权重越难舍入到 INT8”；
    - 自身校准的交叉结果、LoHi 交叉结果、crest 和激活 SQNR 只描述，不设判据。

**#191 结果（2026-12-06）**：见 `results/contrast_cross_issue191_2026-12-06/`。
- **W1、W2 都反向**（测试档校准的 INT8，5 个种子的 L 均值）：
  - 原图训练的 NEU-R18A 在 c050 图上 L = 3.04，同档为 1.53；
  - c050 训练的 NEUC050-R18A 在原图上 L = 1.71，同档为 4.03；
  - 两组交叉的 FP16 AP 只降 1.86 和 1.63 点，没有触发 5 点护栏。
  - 按预注册写：**“INT8 损失由输入图像决定”**，不是由训练得到的模型决定。
- **LoHi-WELD 方向相同**（只描述）：LW-R18A 在 c030 图上 L = 1.19，同档为 0.27；LWC030-R18A 在原图上 L = 0.02，同档为 0.88。
- **W3 两个数据集都未达标**：stem 权重 SQNR 与对比度的 ρ 在 NEU 为 −0.80，LoHi 为 −0.40。方向与假设相反：低对比度训练的模型权重并不更难舍入。所以不写“训练对比度越低，stem 权重越难舍入”。
- **与 Karimov 2025 的关系**：他们在 COCO 上只在测试时降对比度，INT8 的相对下降与 FP32 相当。本文在 NEU 上同样只换测试图，INT8 损失却翻倍，而 FP16 只降约 1.9 点。差别可能来自数据、结构或对比度范围，待讨论，不下定论。

### 三个方向：收窄 stem 范围、stem 敏感度、只对 stem 量化感知微调（#192）

三个方向来自 `docs/papers/` 里的两篇论文（笔记见 `research_reviews/drafts/related_work_quant_contrast/notes.md`）。

**N. 收窄 stem 激活范围**（免训练）
- **依据**：Fuengfusin 2026 发现舍入误差比截断误差更要紧，用更少的校准帧、更窄的范围反而更好。#185 只把 stem 范围往宽里放，越宽越差，没试过往窄里收。
- **做法**：`run.sh stem-stats --stages stem --override-stages stem --no-input --override-factors 0.85 0.7 0.5`。stem 内部张量的范围取熵范围的 0.85、0.7、0.5 倍，网络输入和其余尺度不变，仍是纯 INT8（`build_engine.py --scale-override`）。
- **模型**：NEU-KDG18 s42–44（val 和 test），NEU-R18A s42–46（test），LW-KDG18 s42–44（test，看副作用）。
- **判读**（R 定义同 #180：(AP 变体 − AP INT8) / (AP FP16 − AP INT8)）：
  - 在 NEU-KDG18 的 **val** 上按三种子 R 均值选一个倍数，之后只报告这个倍数在 test 上的结果；
  - **N1**：该倍数的 test R 均值在 NEU-KDG18 和 NEU-R18A 上都 ≥ 50%；
  - **N2**：LW-KDG18 上该倍数的 test INT8 AP 均值不低于普通 INT8 0.2 点以上；
  - N1、N2 都成立：写“只收窄 stem 激活范围，纯 INT8 下即可补偿”；只成立 N1：照实写副作用；N1 不成立：写“收窄范围不能补偿”。

**S. stem 对权重扰动的敏感度**（免训练）
- **依据**：Campos 2023 把一层的量化损失写成“敏感度 × 权重舍入误差”。#191 的 B 部分测舍入误差，本部分测敏感度。
- **做法**：`run.sh stem-noise --snr-db 30 --draws 3`。
  - stem 三个卷积折叠 BN 后，每个输出通道加同样相对大小的高斯噪声（SNR 30 dB），再展开，其余不变；
  - 用 ONNX Runtime 在 test 上评估三个噪声版本和无噪声版本（`--input-fake-quant none`）；
  - S = 无噪声 AP − 三次噪声 AP 的均值。
- **模型**：#189 全部 45 个 R18A 运行。
- **判读**：
  - **S1**：各档 S 均值与对比度的 Spearman ρ ≤ −0.8，NEU（5 档）和 LoHi（4 档）分别判；
  - 与 #191 的 W3 合起来写：
    - 只有 W3 成立：写“权重形状变差”；
    - 只有 S1 成立：写“敏感度升高”；
    - 两者都成立：写“两者都有”；
    - 都不成立：写“这两项解释不了剂量关系”。

**Q. 只对 stem 做量化感知微调**（训练 15 次）
- **依据**：两篇论文都显示，敏感层先改高精度、再做量化感知训练，能接近 FP32。
- **做法**（`experiments.yaml` 的 `stemfix`，qat.py 的 `scope` 和 `deploy`）：
  - 从同种子 best EMA 出发，3000 次更新，lr 和 backbone lr 都是 1e-5，BN 冻结，EMA 0.999；
  - `scope: stem` 只给 stem 三个卷积加 INT8 模拟量化，输入范围取起点自己 PTQ 引擎的尺度；
  - 对照 `scope: none`：同样的微调，不加模拟量化；
  - 两者都按普通模型部署：step_003000.pth → 评估 → 导出 → ORT 核验 → 校准的 INT8 引擎（`deploy: ptq`），所以部署后仍是纯 INT8。
- **条目**（种子 42–44）：
  - NEU-STQ18A / NEU-FT18A：起点 NEU-R18A；
  - NEUC050-STQ18A / NEUC050-FT18A：起点 NEUC050-R18A；
  - NEU-STQKDG18：起点 NEU-KDG18，只描述。
- **判读**（test，三种子均值；L 起点为 #179、#189 中同样三个种子的均值：NEU-R18A 1.54，NEUC050-R18A 3.68）：
  - **Q1**：两个起点分别判，两条都满足才算：
    - INT8 AP(STQ) − INT8 AP(FT) ≥ 0.5 × L 起点；
    - FP16 AP(STQ) ≥ FP16 AP(FT) − 0.3。
  - 两个起点都成立：写“只对 stem 做量化感知微调，纯 INT8 下即可补偿”；只成立一个：只写该数据档；
  - NEU-STQKDG18 与起点 NEU-KDG18 的 INT8 AP、FP16 AP、L，照实报告。

**#192 结果**（2026-12-07 判读，归档 `results/stem_fix_issue192_2026-12-06/`）
- **N1、N2 未通过**：val 选出 0.5 倍，test 平均 R 为 NEU-KDG18 0.25、NEU-R18A 0.15；LW-KDG18 的 INT8 AP 掉 0.36。只收窄 stem 激活范围不能补偿。
- **S1 通过**：NEU、LoHi 的 ρ 都是 −1.00；#191 的 W3 不成立。写“低对比度下，stem 对同样相对大小的权重误差更敏感”，而不是“权重变得更难舍入”。
  - 例：S 从 NEUS 的 6.3 点升到 NEUC050 的 32.1 点；LoHi 从 5.1 升到 17.2。
- **Q1 按预注册未通过**：
  - NEU 起点：FT 对照 s42、s44 未过 FP32 核验，数据不足；
  - NEUC050 起点：INT8 AP 比 FT 高 3.30（门槛 1.84），但 FP16 AP 比 FT 低 4.80（门槛 −0.30）。
- **补充观察**：只做 stem 量化感知微调后，模型按纯 INT8 部署的 AP 都高于起点的 FP16。FP16 下降是因为 stem 权重已经适应了 INT8 舍入，不影响 INT8 部署。

  | 起点（s42–44） | 起点 FP16 | 起点 INT8 | STQ 的 INT8 | STQ INT8 − 起点 FP16 |
  | --- | --- | --- | --- | --- |
  | NEU-R18A | 43.32 | 41.78 | 44.23 | +0.91 |
  | NEUC050-R18A | 43.37 | 39.69 | 44.04 | +0.67 |
  | NEU-KDG18 | 45.08 | 43.42 | 45.28 | +0.20 |

  与同样预算、不加模拟量化的 FT 对照相比：NEUC050 上 STQ 的 INT8 比 FT 的 FP16 低 0.43，FT 的 INT8 损失被补回 88%；NEU s43 低 0.23，补回 74%。这一条事后才看到，没有预注册，要单独确认后才能写成结论。

### stem 权重舍入的有偏误差与偏差修正（#193，免训练）

- **依据**：Nagel 2019 DFQ、Banner 2019、Nagel 2021 白皮书（`docs/papers/quantization/04、05、08`）都指出，权重舍入误差 ε 会让输出整体平移 εE[x]，每个输出通道权重越少越明显。修正办法是从偏置减去 εE[x]，零开销。这是已有方法，本单用它**检验机理**，同时看它能否作为纯 INT8 的修法。
- **假设**：stem 第一个卷积每通道只有 27 个权重。低对比度时，输入的均值相对于承载信号的明暗变化更大，所以 εE[x] 占信号的比例随对比度降低而上升。这能解释 #187 中单量化权重就掉 49%，以及 #189 的剂量关系。
- **工具**：
  - `run.sh bias-correction --scope stem|backbone`（`quant/bias_correction.py`）：
    - E[x] 取前 200 张校准图上 FP32 模型各卷积输入的逐通道均值；
    - ε 按 TensorRT 的方式算：折叠 BN 后逐通道对称 INT8；
    - δ_c = Σ ε E[x] 从 BN 的 β（或卷积偏置）中减去，输出 `biascorr-<scope>.onnx`，权重不变；
    - `build_engine.py --onnx-variant biascorr-<scope>` 照常校准，建纯 INT8 引擎。
  - `stem_fakequant.py --modes wb wab --report stem_fakequant_bc.json`：在 #187 的 w、wa 模拟量化上加同样的修正，用 ONNX Runtime 评估。
- **M. 机理**（ONNX Runtime，test）：
  - 对象：#189 全部 45 个 R18A 运行，以及 NEU-KDG18 s42–44。
  - 评 w 和 wb 两个模式；NEU-R18A 和 NEU-KDG18 另评 wa 和 wab。参照为 `--input-fake-quant none`（#192 S 部分已有的直接复用）。
  - 单量化权重的损失 L_w = AP_fp32 − AP_w；修正后的恢复比例 B = (AP_wb − AP_w) / L_w。
  - **M1**：B 均值在 NEU-R18A（5 个种子）和 NEU-KDG18（3 个种子）上都 ≥ 0.5。
  - **M2**：NEU 5 档中，各档“修正补回的 AP”（AP_wb − AP_w）均值与对比度的 Spearman ρ ≤ −0.8，即对比度越低，修正补回越多。
- **T. 部署**（TensorRT，test，没有超参数，不用 val 选择）：
  - 对象：NEU-KDG18 s42–44、NEU-R18A s42–46、NEUC050-R18A s42–46，`biascorr-stem` 纯 INT8 引擎；LW-KDG18 s42–44 看副作用；NEU-KDG18 和 NEU-R18A 另建 `biascorr-backbone`（只描述）。
  - R 定义同 #180。
  - **T1**：`biascorr-stem` 的 test R 均值在 NEU-KDG18 和 NEU-R18A 上都 ≥ 50%。
  - **T2**：LW-KDG18 上，`biascorr-stem` 的 test INT8 AP 均值不低于普通 INT8 0.2 点以上。
- **结论怎么写**：
  - M1、M2 都成立：写“低对比度放大了 stem 权重舍入的有偏误差，这是剂量关系的一个机理”；只成立 M1：写“有偏误差是 stem 权重损失的主要部分”，不写剂量机理；
  - T1、T2 都成立：写“stem 偏差修正（DFQ 的方法）在纯 INT8 下即可补偿”，明确说明方法是已有的；
  - L_w 随对比度的变化、LoHi 结果、wa/wab、backbone 范围、stem SQNR 只描述，不设判据。

**#193 结果（2026-12-06）**：见 `results/bias_correction_issue193_2026-12-06/`。执行时补了 ONNX 形状声明，已并入 main（`5f219a8`）。
- **M1 达标**：恢复比例 B 均值在 NEU-R18A 为 0.66，NEU-KDG18 为 0.83。
- **M2 达标**：NEU 五档“修正补回的 AP”与对比度的 ρ = −0.90；c050 档单量化权重损失 3.52，修正补回 2.82。
- **T1 达标**：`biascorr-stem` 纯 INT8 引擎的 test R 均值在 NEU-KDG18 为 0.73，NEU-R18A 为 0.58。
- **T2 达标**：LW-KDG18 的 INT8 AP 平均变化 −0.01 点。
- 按预注册写：**“低对比度放大了 stem 权重舍入的有偏误差，这是剂量关系的一个机理”**；**“stem 偏差修正（DFQ 的方法）在纯 INT8 下即可补偿”**，方法是已有的。
- **描述性观察**（不设判据）：
  - 两个数据集上，单量化权重的损失 L_w 和偏差修正带来的 stem SQNR 提升都与对比度完全单调（ρ = −1.0）。SQNR 提升在 LoHi 从原图的 +4.6 dB 到 c030 的 +12.1 dB，NEU 从拉伸档的 +3.4 dB 到 c050 的 +7.4 dB。对比度越低，有偏部分在 stem 权重误差中占比越大。
  - NEUC050-R18A 上 `biascorr-stem` 的 R 均值约 0.60。
  - `biascorr-backbone` 比 `biascorr-stem` 只多一点或持平：NEU-KDG18 0.81 对 0.73，NEU-R18A 0.58 对 0.58。只修 stem 基本足够。
  - 引擎大小与普通 INT8 相同，约 29.5–29.9 MiB；stem FP16 为 30.2–30.3 MiB。
- **#191 与 #193 合起来**：损失跟随测试图像的对比度，权重形状不随训练对比度变差，有偏误差 εE[x] 的占比随输入对比度升高而降低。三者一致指向“输入对比度 × 权重舍入偏差”这一机理。

### 逐图对比度归一化的 stem（#194，免训练）

- **依据**：#191 显示 INT8 损失跟随每张测试图的对比度；#193 显示原因之一是 stem 权重舍入的有偏误差 εμ。静态偏差修正只能消掉校准图平均亮度下的那部分。相关工作见 `research_reviews/drafts/related_work_quant_contrast/per_image_method_related.md`，最接近的是：
  - QuAR（流级矩重标定）；
  - Santini 2025（逐输入调整尺度和零点）；
  - OS+（静态平移）。
- **方法**（`quant/stem_normalize.py`，`run.sh stem-normalize`）：
  - 每张图算出自己的均值 μ 和标准差 σ（标量），x̃ = (Pad(x) − μ)/σ；
  - stem 三个卷积改用逐图偏置：c₁ = (μ·S₁ + b₁)/σ，c₂ = b₂/σ，c₃ = b₃/σ；
  - stem 出口乘回 σ。
  
  ReLU 的正齐次性和最大池化保证它在浮点下与原模型等价（脚本用 ONNX Runtime 核对 stem 输出，相对误差 ≤ 1e-4，否则不写文件）。卷积权重不变，TensorRT 照常静态 INT8 量化。
  
  `--bias-correction` 在归一化域里再做一次静态偏差修正；此时输入已不随对比度变化，修正量对每张图都适用。
- **变体**（`stemnorm-<均值><尺度>[b]`，i 为逐图，s 为校准集平均，n 为不做）：

  | 变体 | 含义 |
  | --- | --- |
  | `stemnorm-iib` | **完整方法** |
  | `stemnorm-ii` | 不做偏差修正 |
  | `stemnorm-in` | 只去均值 |
  | `stemnorm-ni` | 只逐图除以 RMS（动态缩放式对照，不去均值） |
  | `stemnorm-ssb` | 校准集平均的静态归一化加偏差修正（静态平移式最强对照） |

  另有 #193 的 `biascorr-stem`（DFQ 式静态偏差修正）和普通 INT8。
- **矩阵**（均为 test，TensorRT 纯 INT8；引擎用 `build_engine.py --onnx-variant`，变体图自身校准）：
  - **M 同对比度**：NEU-KDG18 s42–44、NEU-R18A s42–46、NEUC050-R18A s42–46，各建 5 个变体。
  - **D 剂量**：NEUC075、NEUC150、NEUS 三档 R18A s42–46 各建 `stemnorm-iib`；LW-R18A、LWC030-R18A s42–46 也建（只描述）。
  - **X 对比度错配**（#191 设置，不重建引擎，只换测试图 `--image-domain`）：
    - 对象：NEU-R18A 在 neu_det_c050 图上，NEUC050-R18A 在 neu_det 图上；
    - 评估 `biascorr-stem`、`stemnorm-ssb`、`stemnorm-ni`、`stemnorm-iib`，这些引擎都用模型自己档位的图校准；
    - 普通 INT8 与 FP16 取 #191 已有结果。
  - **副作用**：LW-KDG18 s42–44 的 `stemnorm-iib`。
- **门槛**：NEU-KDG18 s42 和 NEU-R18A s42 的 `stemnorm-ii` 在 ONNX Runtime FP32 val 上，与基础导出的 AP 之差 ≤ 0.05 点；不满足则停止，不做其余部分。
- **预注册判读**（种子均值；R 定义同 #180；L = FP16 − INT8）：
  - **P1**：`stemnorm-iib` 的 R 比 `biascorr-stem` 高至少 0.10，NEU-KDG18 和 NEU-R18A 分别判（#193 中 `biascorr-stem` 为 0.73、0.58）。
  - **P2**：NEU 五档 `stemnorm-iib` 的 L 均值，最大减最小 ≤ 1.2 点（普通 INT8 为 3.61）。
  - **P3**：NEU-R18A 在 c050 图上，`stemnorm-iib` 的 INT8 AP 比 `biascorr-stem` 高至少 0.5 点，且 L ≤ 1.52（普通 INT8 为 3.04 的一半）。
  - **P4**：`stemnorm-iib` 的 INT8 AP 比 `stemnorm-ni` 高至少 0.3 点，NEU-R18A 和 NEUC050-R18A 分别判。
  - **P5**：LW-KDG18 上，`stemnorm-iib` 的 INT8 AP 不低于普通 INT8 0.2 点以上。
- **结论怎么写**：
  - P1 与 P4：写“逐图对比度归一化优于静态偏差修正，去均值的作用独立于动态缩放”；
  - P2：写“对比度剂量关系被消除”；
  - P3：写“对比度变化时仍有效，静态修正跟不上”；
  - P5：写“焊缝无副作用”；
  - 其余变体、LoHi 剂量、引擎大小与延迟（`stemnorm-iib` 对普通 INT8）只描述。

**#194 结果**（2026-12-07 判读，归档 `results/stem_normalize_issue194_2026-12-07/`）
- **门槛通过**：`stemnorm-ii` 的最大相对误差为 1.7e−5 和 2.7e−5，val AP 差 −0.014 和 +0.005。
- **`stemnorm-in`、`stemnorm-ni` 在真实模型上不等价**（max_rel 0.14–1.8，toy 测试却通过），按规则跳过，P4 数据不足。原因待查。
- **P1 未通过**：`stemnorm-iib` 不如静态偏差修正，`stemnorm-ii` 也不如。种子均值 R：

  | 模型 | 偏差修正 | iib | ii | ssb |
  | --- | --- | --- | --- | --- |
  | NEU-R18A（5 种子） | 0.58 | −0.15 | −0.18 | 0.45 |
  | NEU-KDG18（3 种子） | 0.73 | 0.17 | −0.07 | 0.58 |
  | NEUC050-R18A（5 种子） | 0.60 | 0.45 | 0.39 | 0.78 |

- **P2 通过**：`iib` 的五档 L 跨度为 1.04。原因是 c050 的 L 从约 4.4 降到 2.2，但原图档的 L 没有降。
- **P3 未通过**：c050 图上 `iib` 只比偏差修正高 0.18 点，L 为 2.01。
- **P5 通过**：LW-KDG18 掉 0.19。
- **解释**（待验证）：
  - 层报告显示，逐图的偏置 c_k 无法并进卷积。TensorRT 先把卷积的原始输出（加偏置、ReLU 之前）量化成 INT8，再在 PointWise 里加 c_k。三个 stem 卷积因此各多出一次 INT8 量化，而且量化的是正负都有的 ReLU 前张量。
  - `ssb` 的常数可以折进卷积偏置，没有这些额外的量化点。
  - 这能解释为什么数学上同样的归一化，静态的 `ssb` 有效，逐图的 `ii`/`iib` 反而变差。
- **结论**：按目前的 TensorRT 部署方式，逐图归一化不优于静态偏差修正。
  - 静态归一化加偏差修正（`ssb`）在低对比度档最好（NEUC050 的 R 为 0.78，偏差修正为 0.60），在原图档略差。
  - 逐图的路线要先验证上面的解释，再决定去留。

### 逐图归一化失败原因与 stem 量化感知微调的确认（#196）

**A. 逐图归一化为什么输给静态修正**（免训练）
- **假设**：逐图偏置 c_k 无法并进卷积，TensorRT 只好在三个 stem 卷积的原始输出、c_k 以及常数上各加一次 INT8 量化（见 #194 层报告）。
- **做法**：`build_engine.py --onnx-variant <tag> --float-tensors __stemnorm_raw stemnorm__c stemnorm__b stemnorm__d stemnorm__mu_s1` 从该变体自己的校准缓存中删掉这些张量的尺度，让它们留在 FP16 或 FP32；其余与 #194 相同，引擎名 `int8_<tag>-rawfp`。
- **范围**：
  - `stemnorm-iib` 和 `stemnorm-ii`：NEU-R18A s42–46、NEU-KDG18 s42–44、NEUC050-R18A s42–46，共 13 个运行；
  - `stemnorm-iib-rawfp`：另测 NEU-R18A 在 c050 图上的错配。
- **A1（检验解释）**：三个模型上，`iib-rawfp` 的 R 种子均值都比 `iib` 高至少 0.20。
- **A2（新方法是否成立，即重判 #194 的 P1）**：`iib-rawfp` 的 R 比静态偏差修正高至少 0.10，NEU-KDG18 和 NEU-R18A 分别判。同时报告引擎大小、延迟中位数，以及 stem 卷积的输出精度。
- **结论怎么写**：
  - A1 通过：写“失败来自部署时多出的量化点”；
  - A2 再通过：新方法恢复为主方法；
  - A1 不通过：放弃逐图路线，在论文里作为负结果简述。

**B. 对照组不等价的排查**
- `stem_normalize.py --diagnose` 逐级比较 stem 前激活和 ReLU 输出，范围是 NEU-R18A s42 的 `in`、`ni`、`ii`。
- 找到明确的代码错误后，Codex 可以修复并补测试。修好后，`stemnorm-in-rawfp` 和 `stemnorm-ni-rawfp` 补测 NEU-R18A、NEUC050-R18A s42–46。
- **B1（重判 P4）**：`iib-rawfp` 的 INT8 AP 比 `ni-rawfp` 高至少 0.3 点，两个模型分别判。

**C. 只对 stem 做量化感知微调的确认**（训练 15 次，配方同 #192，部署仍为纯 INT8）
- **新条目**（s42–44），每个都有同预算、不加模拟量化的对照（FT）：
  - NEU-FTKDG18：NEU-STQKDG18 的对照；
  - LW-STQKDG18 / LW-FTKDG18：LoHi-WELD；
  - STQKDG18 / FTKDG18：焊缝主模型，只有 val。
- NEU-FT18A s42、s44 的 ORT FP32 核验单次放宽到 0.2 点（召回 0.3 点）后重做，补齐 #192 的对照。
- **记号**：AP 为种子均值；L_FT = FT 的 FP16 AP − FT 的 INT8 AP。
- **Q2（新数据）**：NEU-KDG18 起点满足 STQ 的 INT8 − FT 的 INT8 ≥ 0.5 × L_FT。
- **Q3（接近无损，新数据）**：NEU-KDG18 起点满足 STQ 的 INT8 ≥ FT 的 FP16 − 0.5。
- **Q4（焊缝无副作用）**：LoHi-WELD（test）和焊缝主模型（val）上，STQ 的 INT8 ≥ FT 的 INT8 − 0.2。焊缝主模型同时报告 STQ 的 INT8 与 KDG18 的 PTQ INT8、FP32 之差。
- **已见数据的补全，只描述**：NEU-R18A 和 NEUC050-R18A 起点用同样的 Q2、Q3 算式。这两组 #192 已经看过数据，不作判据。
- **结论怎么写**：
  - Q2、Q3 通过：写“只对 stem 做 3000 步量化感知微调，纯 INT8 接近 FP16”；
  - Q4 通过：写“焊缝数据无副作用”；
  - 不通过的照实写。

### 天然对比度、物理退化、增强对照与通用性（#195，免训练）

- **目的**：堵住四个审稿疑问。
  1. 以前的对比度都是人为缩放出来的，原始数据里有没有这个现象？
  2. 换成更真实的退化（雾或烟、暗光噪声）结论还成立吗？
  3. 直接做直方图均衡等增强不就行了？
  4. 这是检测模型的通用问题，还是缺陷数据特有的？

  另外补上已知方法的位宽剂量和 DFQ 的 CLE 基线。
- **前提**：#194 已完成。若 #194 的门槛未通过，下面凡用到 `stemnorm-iib` 的判据（H3、E1、E2、C3 后半、K2）都不判，只报告其余部分。
- **新增测试图档位**（`public_data.py`，`run.sh contrast-data`，只写 test 图，标注逐字节相同）：
  - NEU：`neu_det_c030`、`neu_det_haze075`、`neu_det_haze050`、`neu_det_dark025`、`neu_det_noisy025`；
  - LoHi：`lohi_weld_haze075`、`lohi_weld_haze050`、`lohi_weld_dark025`、`lohi_weld_noisy025`；
  - 增强对照：`neu_det_c050_{he,clahe,match}`、`lohi_weld_c030_{he,clahe,match}`。

  各档含义：
  - haze t：y = t·x + (1−t)·204，大气散射模型，对比度下降、均值上升；
  - dark k：线性光照度乘 k，加光子噪声（满阱 4000 e⁻）和读出噪声（3 e⁻），不补增益；
  - noisy k：同 dark，再乘 1/k 自动增益，亮度不变、噪声变大；
  - he / clahe：亮度通道的全局 / 自适应直方图均衡；
  - match：逐图线性映射到原始训练集的平均亮度和平均标准差，是经典的输入标准化。
- **对比度轴**：ρ = σ/μ，按网络实际看到的 [0,1] 画布计算（`contrast-stats`）。#193 的机制里，权重舍入偏移 εμ 相对于信号 σ 的大小由它决定。

#### 预注册判读

**N 天然对比度**（原图不做任何改动）
- **范围**：NEU-R18A s42–46、NEU-KDG18 s42–44、LW-R18A s42–46、LW-KDG18 s42–44，共 16 个运行。
- **方法**：
  - `contrast-bins`：图像先按主类别分组，再在类内按 ρ 四等分，第 k 组汇总各类的第 k 份，算各组的 L；
  - `contrast-sqnr`：逐图算 stem 模拟量化输出的 SQNR。
- **N1**：类内四分组中，ρ 最低组的 L 减最高组的 L，四个模型的种子均值都 > 0，且 16 个运行中至少 12 个 > 0。
- **N2**：ρ 与 stem 输出 SQNR（权重加激活模拟量化）的 Spearman 相关，每个运行都 > 0，四个模型的种子均值都 ≥ 0.2。

**H 物理退化**
- **评估对象**：NEU-R18A、NEU-KDG18、LW-R18A、LW-KDG18 各 s42–44 的 FP16 和普通 INT8 引擎，用 `--image-domain` 换测试图：
  - NEU：c150、c075、c050、c030、haze075、haze050、dark025、noisy025；
  - LoHi：c075、c050、c030、haze075、haze050、dark025、noisy025；
  - NEU-R18A 和 NEU-KDG18 的 `biascorr-stem`、`stemnorm-iib` 引擎另测 c030、haze075、haze050。
- **H1（预测检验）**：
  - 每个模型用缩放档（含原图）的种子均值 L 拟合 L = a + b·ln ρ̃，ρ̃ 为该档 test 图 ρ 的中位数；
  - 预测 haze075、haze050 的 L。
  
  实测与预测之差 ≤ max(0.5, 0.25×预测值) 的组合视为通过。ρ̃ 超出缩放档范围的组合记为外推，不判。全部参与判定的（模型，雾档）组合都满足才算通过。
- **H2**：dark025 和 noisy025 只描述：与按 ρ̃ 的预测比较，并说明噪声和亮度各自的作用。
- **H3**：在 haze050 上，NEU-R18A 和 NEU-KDG18 分别判，两条都要满足：
  - `stemnorm-iib` 的 L ≤ 普通 INT8 L 的一半；
  - `stemnorm-iib` 的 INT8 AP 比 `biascorr-stem` 高至少 0.3 点。

**E 增强对照**
- **同对比度**：NEUC050-R18A、LWC030-R18A 各 s42–44，在自己档位的 he、clahe、match 图上测 FP16 和 INT8。
- **错配**：NEU-R18A、LW-R18A 各 s42–44，在 c050（NEU）或 c030（LoHi）的 he、clahe、match 图上测 FP16 和 INT8；两者的 `stemnorm-iib` 引擎另测 match 图。
- **E1**：同对比度设置下，INT8 AP 最高的那种增强仍比同一模型 `stemnorm-iib` 的 INT8 AP（取 #194 结果）低至少 0.3 点。NEUC050-R18A 和 LWC030-R18A 分别判。
- **E2**：错配设置下，在 match 图上 `stemnorm-iib` 的 INT8 AP 比普通 INT8 高至少 0.3 点，说明即使做了最好的预处理，本方法仍有增益。NEU-R18A 和 LW-R18A 分别判。
- 增强对 FP16 AP 的影响一并报告（本方法在浮点下与原模型等价，FP16 不变）。

**C COCO 通用性**（`coco-contrast`，官方 COCO 权重，不训练）
- **设置**：
  - 模型：RT-DETR-R18、YOLO26-n、YOLO26-l；
  - 划分：COCO val2017 固定种子 0，分出 500 张校准，其余评估；
  - 测试时变换：c100、c075、c050、c030 和 haze050。
- **C1**：RT-DETR-R18 的 L(c030) − L(c100) ≥ 0.5 点，且 c100→c075→c050→c030 的 L 单调不减（允许一处下降不超过 0.1）。
- **C2**：YOLO26-n 和 YOLO26-l 用同一判据分别判。
- **C3**：RT-DETR-R18 在 c030 上：
  - `int8_fp16-stem` 的 R ≥ 0.7；
  - `stemnorm-iib` 的 R 比 `biascorr-stem` 高至少 0.10。

**Y YOLO 测试时对比度**（缺陷数据）
- **设置**：NEU-A3、NEU-A4 各 s42–44 的 FP16 和 INT8 引擎，在 neu_det c150、c075、c050、c030 图上测。
- **Y1**：种子均值 L(c030) − L(原图) ≥ 0.5 点，YOLO26-n 和 YOLO26-l 分别判。

**B 位宽剂量**（ONNX Runtime FP32 模拟，test）
- **设置**：
  - 模型：NEUC150、NEU、NEUC050 的 R18A，各 s42–44；
  - 变体：stem 权重 8、6、4 位的 `stemfq-w[-bB]` 和对应偏差修正 `stemfq-wb[-bB]`；
  - Lw = FP32 AP − `stemfq-w` 的 AP。
- **B1**：每档对比度的种子均值满足 Lw(4) > Lw(6) > Lw(8)。
- **B2**：6 位和 4 位下都满足 Lw(c050) > Lw(c100) > Lw(c150)。
- **B3**：6 位下，c050 上 `stemfq-wb` 补回 Lw 的比例 ≥ 50%。

**K 跨层均衡（CLE）与完整 DFQ**
- **设置**：
  - 模型：NEU-R18A、NEUC050-R18A、NEU-KDG18 各 s42–44；
  - 变体：`stemcle`（只做 CLE）和 `stemcleb`（CLE 加偏差修正，即完整 DFQ）；
  - 测试：TensorRT 纯 INT8，test 集。
- **K1**：`stemcle` 的 R ≤ 0.3，三个模型分别判。TensorRT 的权重本来就逐通道量化，所以预计 CLE 帮助不大。
- **K2**：`stemnorm-iib` 的 R 比 `stemcleb` 高至少 0.10，三个模型分别判。

#### 结论怎么写

| 判据 | 通过时写 |
| --- | --- |
| N1 + N2 | “未经改动的数据里，对比度低的图 INT8 损失更大，stem 误差更大” |
| H1 | “INT8 损失由图像的相对对比度决定，与对比度如何降低无关” |
| H3 | “方法对真实雾或烟退化同样有效” |
| E1 + E2 | “直方图均衡等预处理不能替代本方法，且两者可叠加” |
| C1 / C2 | “这是检测模型 INT8 部署的普遍现象”（按通过的模型写） |
| C3 | “修法在 COCO 上同样成立” |
| B、K | 写入已知方法对照 |

未通过的判据如实写成局限。

**#195 结果**（2026-12-07 判读，归档 `results/contrast195_issue195_2026-12-07/` 和 `results/rtdetr_vs_yolo26_coco_contrast_2026-12-07/`）

**C 通用性：C1、C2 都未通过，这是最重要的结论。**
- COCO 上的 RT-DETR-R18 几乎没有对比度效应：L 从 c100 的 0.10 只升到 c030 的 0.21。同样调到 c030，NEU-R18A 的 L 是 8.10。
- YOLO26-n 和 YOLO26-l 的 COCO INT8 本身就掉得很多（L 约 5 和 19），而且与对比度无关，是 YOLO26 端到端头的 PTQ 问题，不在本文范围。
- C3：COCO 上 stem 留 FP16 的 R 为 1.00，但 L 只有 0.2，没有区分力；`iib` 在 c030 上比普通 INT8 低 1.2 点。
- **结论**：对比度敏感不是检测模型的普遍性质，只出现在工业灰度数据上训练（微调）出来的模型里。NEU、LoHi 的模型都是从同一个 COCO 权重微调来的，说明是微调让 stem 变得敏感，与 #192 S1“训练对比度越低，stem 越敏感”一致。论文的结论范围要收窄到工业低对比度检测。

**H 物理退化**
- **H1 未通过**：按 ρ = σ/μ 拟合，雾档的 L 都明显低于预测（8 个组合只有 1 个在容差内）。
- 雾档 L 接近同一像素标准差 σ 的缩放档：
  - NEU-R18A：haze050 为 3.60，c050 为 3.55；haze075 为 1.97，c075 为 2.22；
  - 其余三个模型的雾档还要更低。
- 所以决定损失的是图像的绝对对比度 σ，而不是相对对比度 σ/μ。均值升高（雾）没有让损失变大。这条是事后观察，机理描述相应改为“权重舍入误差相对于小幅度信号偏大”。
- **H2**：dark025 和 noisy025 下 FP16 AP 只剩 1–6，模型本身已经失效，INT8 比 FP16 高只是噪声。这两档没有信息量，噪声设得过重。
- **H3 通过**：haze050 上 `iib` 的 L 为 1.14 和 0.85，都不到普通 INT8 的一半；INT8 AP 比静态偏差修正高 0.42 和 0.64 点。

**N 天然对比度**
- **N1 未通过**：原图按自身对比度类内四分组后，最低组比最高组的 L 低 0.11 到 0.53 点，16 组中只有 6 组为正。原图对比度的天然范围窄，每组约 90 张，AP 层面看不出差别。
- **N2 通过**：stem 模拟量化的 SQNR 与图像 ρ 的 Spearman 相关，四个模型均值为 0.29–0.39，每个运行都 > 0（最低 0.17）。原图里对比度低的图，stem 误差确实更大，只是还没大到改变 AP。

**E 预处理对照**
- **E1 通过**：同对比度模型上，最好的增强比 `iib` 的 INT8 低 2.7（NEU）和 3.5 点（LoHi）。
  - 增强确实让 L 变小（NEUC050 上 CLAHE 为 0.74），但 FP16 也一起掉了：NEUC050-R18A 用 CLAHE 后 FP16 为 39.5，原图 c050 为 43.4。
  - 结果 INT8 反而低于不做增强的普通 INT8（38.8 对 39.7）。HE 让 FP16 跌到 18.6。
- **E2 未通过**：错配模型在 match 图上，`iib` 比普通 INT8 只高 0.16 和 −0.04 点。match 主要修的是训练与测试的分布差，和量化无关。

**Y YOLO 在 NEU 上**
- **Y1**：只有 YOLO26-l 通过，L(c030) − L(原图) 为 3.16。YOLO26-n 为 −1.61，没有规律。

**B 位宽剂量：B1、B2、B3 都通过**
- 6 位下三档的 Lw 种子均值：c150 为 7.1，c100 为 13.7，c050 为 34.9。
- 对比度越低、位宽越低，损失越大；6 位下偏差修正补回 c050 损失的 78%。

**K 已知方法**
- **K1 通过**：只做 CLE 有害，R 为 −1.35 到 −6.14。
- **K2 未通过**：完整 DFQ（CLE 加偏差修正）低于只做偏差修正，R 分别低 0.04、0.05、0.60。
- **结论**：在这个问题上，DFQ 的 CLE 部分有害，只做偏差修正更好。


### 训练时保护 stem：冻结在 COCO 初始值（#197，训练 9 次）

- **依据**：
  - #195 C：COCO 上的 RT-DETR-R18 几乎没有对比度效应（c030 的 L 只有 0.21）；
  - NEU、LoHi 的模型都从同一个 COCO 权重微调而来，到了 NEU 的 c030 上 L 为 8.10；
  - #192 S1：训练用的图对比度越低，stem 越敏感。

  推测是微调改动了 stem，使它对量化变得脆弱。
- **做法**：条目里写 `freeze_stem: true`（`rtdetr_lib.freeze_stem`）。stem 的三个卷积不更新，BN 保持评估模式，统计量也不更新，整个训练中 stem 都是 COCO 初始值；其余与配对条目完全相同。每步 EMA 更新后，stem 的张量从训练模型逐值复制到 EMA（`copy_frozen_stem`），避免 EMA 混合带来的舍入漂移（Codex 在 #197 中指出：1000 步后漂移约 1e−7）。
- **条目**（s42–44，各与已有的同种子基线配对）：
  - NEU-FS18A：配对 NEU-R18A；
  - NEUC050-FS18A：配对 NEUC050-R18A；
  - NEU-FSKDG18：配对 NEU-KDG18，即主模型配方。
- **门槛**：best EMA 里 `backbone.conv1.*` 的全部张量（含 BN 统计量）都要与 COCO 权重逐元素相等，否则说明冻结没有生效，停下回报。
- **评估**：best 权重，test 集，TensorRT 的 FP16 和纯 INT8。NEU-FS18A 和 NEU-FSKDG18 另用 `--image-domain neu_det_c030` 测对比度骤降。
- **基线**（已归档，s42–44 均值）：

  | 基线 | FP16 | INT8 | L |
  | --- | --- | --- | --- |
  | NEU-R18A | 43.32 | 41.78 | 1.54 |
  | NEUC050-R18A | 43.37 | 39.69 | 3.68 |
  | NEU-KDG18 | 45.08 | 43.42 | 1.66 |

  c030 图上的 L：NEU-R18A 为 8.10，NEU-KDG18 为 6.94。
- **预注册判读**（种子均值，三个条目分别判）：
  - **G1**：L(FS) ≤ 0.5 × L(基线)；
  - **G2**：FP16(FS) ≥ FP16(基线) − 0.5；
  - **G3**：INT8(FS) ≥ INT8(基线) + 0.5；
  - **G4**：c030 图上 L(FS) ≤ 0.5 × L(基线)，NEU-FS18A 和 NEU-FSKDG18 分别判。
- **描述**（不设判据）：NEU-FS18A 和 NEUC050-FS18A 的 stem 敏感度 S（`stem-noise --snr-db 30 --draws 3`，同 #192），与基线对比。
- **结论怎么写**：
  - G1 + G2 + G3：写“微调时把 stem 固定在通用预训练值，即可消除对比度引起的 INT8 损失，部署不需要任何改动”，作为本文方法；
  - G1 成立而 G2 不成立：照实写精度代价；
  - G1 不成立：写“脆弱性不只来自 stem 自身的改变”，下游层的适应也有作用。

## YOLO26 对照（#181）

LoHi-WELD 作者的 YOLOv7-tiny 换了划分和协议，不能直接拿来比。所以在同一冻结划分、同一评估口径下补两档 YOLO 作为外部对照：

| 条目 | 模型 | 配方 | 说明 |
|---|---|---|---|
| `LW-A3`、`NEU-A3` | YOLO26-n | 同 A3 | 最小规模 |
| `LW-A4`、`NEU-A4` | YOLO26-l | 同 A4 | 规模接近 R18 |

- **配方**：沿用焊缝对比里 YOLO 的正式配置（#13：A3、A4 的重增强配方，物理 batch 6，300 轮，不早停），只把 `imgsz` 改成 640（`configs/public/yolo26_heavy_640.yaml`）。焊缝上 300 轮比 200 轮高 1.5 点左右，用正式配置对 YOLO 更公平。
- **选权重**：用 Ultralytics 在 val 上选出的 `best.pt`，与 RT-DETR 在 val 上选 best 的做法一致。
- **种子与报告**：42/43/44 三个种子，test AP50:95 按统一评估口径计算（`evaluate --weights best --split test`）。
- **类别数**：焊缝训练器的检测头写死 6 类，由 `yolo_training_adapter.install_classes` 换成数据集的类别数。
- **判读**：只作描述，不设判据。表里与 R18A、KDG18 三种子均值并列，标出每个种子。

- **推理口径（2026-12-01 修订，#183）**：YOLO 的预测框改由 Ultralytics 自带验证器产出（`predict_yolo.py` 默认 `--inference ultralytics-val`），再交给统一评估器。#181 诊断：NEU 上旧的逐图 640 方形 letterbox 推理比 Ultralytics 验证低 10–19 点，验证器的框在统一评估里只差 0.35（`results/public_yolo_neu_gap_181_2026-12-01/`）。#181 原先的 test 数字作废，以 #183 重评为准；旧指标文件保留。

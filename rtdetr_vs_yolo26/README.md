# RT-DETR 与 YOLO26 对比实验

按《RT-DETR 与 YOLO26 对比实验设计》（2026-10-02，含第 7 节导出与量化）实现的焊缝六类对比实验代码。
训练循环复用 `benchmarks/weld_only/` 里已经在服务器上跑通的两个训练器，本目录只补充文档要求改动的部分；现有文件一个都没有改。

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

在 A6 上每次只改一处，输入 1280、配方、轮数、种子 42/43/44 和评估都与 A6 相同，结果直接和 A6 比，按每个种子的 best 报三种子均值 ± 标准差。定义在 `experiments.yaml` 的 `improvements` 段，不进选型矩阵（`experiments`），选型的汇总、队列和冻结选择不受影响。

| 编号 | 相对 A6 的改动 | 针对的问题 |
|---|---|---|
| C1 | 分类损失 VFL 换成 DEIM 的 MAL（`mal_criterion.py`，gamma 1.5）；模型配置 `configs/rtdetr_native_mal.yml` 只有损失一段与 A6 不同 | #27 诊断中最大的漏检来源：同类框位置对（IoU ≥ 0.5）但分数低于阈值 |

```bash
bash rtdetr_vs_yolo26/run.sh train C1 --seed 42        # 训练、评估、归档命令与 A6 相同
bash rtdetr_vs_yolo26/run.sh evaluate C1 --seed 42 --weights best
```

### TabPFN 重打分（检测之后的第二阶段，不重训）

同样针对 #27 的“框对但分数低”，但不改检测器：A6 照常出候选框，再由 TabPFN（表格基础模型，靠上下文里的带标签例子直接预测，不训练参数）给每个候选框重新打分，新分数是“这个框命中同类真值（IoU ≥ 0.5）”的概率。框、类别和候选集合都与 A6 相同，只有分数的排序变了，所以统一评估的图片、检测数上限和口径都不变，结果直接和 A6 的同一权重比。代码在 `rescore/`。

1. `rescore-extract`（DETR 环境，GPU）：用 run 的 EMA 权重在验证集和训练集上推理，预处理与 `predict_rtdetr.py` 相同。统一评估会看到的每个框（分数 ≥ 0.001、每图前 300）都记下框、类别、分数，以及它来自的 decoder query：最后一层隐状态（256 维）和该 query 的六类分数。每个 batch 都断言与 `rtdetr_lib.postprocess_batch` 逐框一致；验证集另与已有的 `eval/<weights>_predictions.json` 比对，结果写在候选文件的 `.json` 里。
2. `rescore`（TabPFN 环境）：特征为 33 维人工特征（分数、类别、query 的六类分数、图内排名、与更高分框的重叠、相对图像的位置和 1280 口径尺寸，见 `rescore/features.py`），加 query 隐状态在上下文行上拟合的 32 维 PCA；标签按检测器分数贪心匹配，同类 IoU ≥ 0.5 即为正，与 COCO 同口径，重复框为负。分数 ≥ `--min-score`（默认 0.01）的框得到新分数 `0.01 + 0.99·p`，其余框保留原分数、仍排在后面。随后自动用 `unified_eval.py` 写 `metrics.json`。
3. `rescore-summary`：三种子汇总，每个方案与检测器原分数逐种子配对相减。

TabPFN 参照的“上下文”有两种口径，两种都要跑：

| 口径 | 例子来自 | 说明 |
|---|---|---|
| `val-cv`（主比较） | 验证集按图片分 5 折（固定种子），每折用其他 4 折的候选框 | 每张图都由没见过它标签的模型打分。用到验证集标签（检测器从未用过），含义是“手里有约 280 张带标注图片作参照时”的效果 |
| `train` | 训练集的候选框，超过 `--max-context`（默认 1 万行）时均匀抽样 | 严格留出，但检测器在这些图片上训练过，训练集上的分数比新图片更自信，分布有偏 |

两个对照：`--classifier logreg` 用同样的特征和上下文做逻辑回归，判断提升是否来自 TabPFN 本身；`--classifier identity` 把原分数原样写出，指标必须与 `eval/<weights>_metrics.json` 完全相同，用来核对抽取到评估的整条链路。

```bash
bash rtdetr_vs_yolo26/run.sh tabpfn-setup        # 一次：.venv_tabpfn + TabPFN-2 权重（weights/tabpfn）
for s in 42 43 44; do
  bash rtdetr_vs_yolo26/run.sh rescore-extract A6 --seed $s --split val     # 默认 best 权重
  bash rtdetr_vs_yolo26/run.sh rescore-extract A6 --seed $s --split train
  bash rtdetr_vs_yolo26/run.sh rescore A6 --seed $s --classifier identity
  for ctx in val-cv train; do
    bash rtdetr_vs_yolo26/run.sh rescore A6 --seed $s --context $ctx --classifier tabpfn
    bash rtdetr_vs_yolo26/run.sh rescore A6 --seed $s --context $ctx --classifier logreg
  done
done
bash rtdetr_vs_yolo26/run.sh rescore-summary --exp A6 --seeds 42 43 44 \
  --variants identity valcv_tabpfn-v2 train_tabpfn-v2 valcv_logreg train_logreg
```

输出在 `<run>/rescore/`：`<weights>_<split>_candidates.npz/.json`（候选框，训练集每个种子约 300 MB，不进 git），`<weights>_<方案>/` 下的 `rescored_predictions.json`（留在服务器）、`report.json`（设置、各折行数、各类重打分前后的排序 AUC、版本和权重 SHA256）和 `metrics.json`；后两个归档到 `results/runs/rtdetr_vs_yolo26/<run>/rescore/<方案>/`，汇总归档到 `results/rtdetr_vs_yolo26_rescore_<日期>/`。

- **判定规则（预先声明）**：主比较是 `valcv_tabpfn-v2`。三种子 AP50:95 的配对提升超过 A6 种子标准差的 2 倍（A6 best 为 50.03 ± 0.28，即约 0.56 点）才算有效，与 C1 相同；其余方案只作辅助说明。
- **TabPFN 版本**：默认 TabPFN-2，权重用 Prior Labs License（Apache 2.0 加署名），不需要登录，上下文上限 1 万行。`--tabpfn-version v2.5|v2.6|v3|v3.5|v3.5-fast` 需要先在 ux.priorlabs.ai 接受非商用许可并设置 `TABPFN_TOKEN`，可配合更大的 `--max-context`。
- **环境**：`benchmarks/.venv_tabpfn`（Python 3.11、torch 2.5.1+cu121、tabpfn 9.1.0，版本见 `rescore/requirements-tabpfn.txt`）。tabpfn 9.1 需要 torch ≥ 2.5，所以不放进 DETR 环境，两个阶段之间只交换 `.npz/.json`。连不上 huggingface.co 时设 `HF_ENDPOINT`（如 `https://hf-mirror.com`），或把权重手动放进 `weights/tabpfn/`（`--model-path` 也可直接指定文件）。
- **限制**：只支持 RT-DETR 的 run；TabPFN 需要 GPU（CPU 上 TabPFN-2 只允许 1000 行）；`val-cv` 与 best 权重的选择用的是同一个验证集；验证集里若有近似重复的图片，`val-cv` 会偏乐观。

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
# 推理分辨率探测（只限 RT-DETR）：已训练权重直接在其他方形输入尺寸下推理并统一评估，不重训；
# 输出 eval/<weights>_s<size>_predictions.json 与 _metrics.json，不覆盖训练尺寸的结果；--size 1280 用于核对，应与原结果一致
bash rtdetr_vs_yolo26/run.sh evaluate A6 --seed 42 --weights best --size 1600
# TensorRT FP32 引擎：区分“换后端”和“降精度”，quant-table 自动加一行和两列差值
bash rtdetr_vs_yolo26/run.sh engine A6 --seed 42 --precision fp32
bash rtdetr_vs_yolo26/run.sh quant-eval A6 --seed 42 --backend tensorrt --precision fp32
# 端到端分段计时：读文件、解码、预处理、推理（含 H2D/D2H）、后处理，第一遍只热页缓存
bash rtdetr_vs_yolo26/run.sh stage-timing A6 --seed 42 --backend tensorrt --precision int8
# ONNX Runtime FP32 与 PyTorch 差距：默认 CUDA、关 TF32、CPU 三种设置重跑并逐框对比，不改 fp32_verification.json
bash rtdetr_vs_yolo26/run.sh fp32-gap A6 --seed 43
```

`--pred` 的名字按 `/` 前的部分分组，组内给均值 ± 样本标准差；值可以是预测文件路径，也可以是 `实验:种子`（取该 run 的 `eval/last_predictions.json`）。`engine --precision fp32 --no-tf32` 可关掉 TensorRT 默认的 TF32。

## 文件

| 文件 | 作用 |
|---|---|
| `experiments.yaml` | 实验矩阵、主表候选、受控对比、轮次安排、量化设置 |
| `configs/` | R50/R18 训练参数（json）、R18 模型配置、YOLO 重/轻增强配方 |
| `freeze_split.py` | 冻结划分并核对两种格式（3.1） |
| `train_rtdetr.py`、`rtdetr_lib.py` | RT-DETR 训练入口；在现有训练器上替换数据变换、权重、评估 |
| `mal_criterion.py` | C1 用的 MAL 分类损失（DEIM），注册为 `MALSetCriterion` |
| `train_yolo.py` | YOLO 训练入口；生成配置后调用现有 `yolo_train.py` |
| `predict_rtdetr.py`、`predict_yolo.py` | 用最后一轮（或最佳）EMA 权重在验证集上出 COCO 预测，坐标还原到原图 |
| `unified_eval.py` | 统一评估（3.4、5.1） |
| `iou_breakdown.py` | 逐 IoU 阈值 AP、五类 AP、weld+undercut 合并 AP、混淆表 |
| `error_breakdown.py` | 漏检和误检的原因分解、按目标大小的召回、数据集尺寸统计、漏检框拼图 |
| `gt_selfcheck.py` | 真值当预测的自检 |
| `profile_models.py`、`flops.py` | 参数量、GFLOPs、权重大小、延迟（3.5、5.2） |
| `summarize.py` | 结果表、收敛检查、判读提示、第 2 轮命令、图 |
| `quant/` | 校准清单、ONNX 导出、TensorRT 构建、各后端评估、表 13、旧权重试跑、分段计时、FP32 差距诊断 |
| `rescore/` | TabPFN 重打分：候选框抽取（`extract_candidates.py`，DETR 环境）、标签与特征（`features.py`）、重打分（`rescore.py`）、汇总、`.venv_tabpfn` 环境脚本与自检 |
| `tests/make_fake_dataset.py` | 合成小数据集，用于离开服务器时的冒烟测试 |

## 文档没写死、这里取的默认做法

- **关闭早停**：文档规定报告最后一轮 EMA 权重，所以所有运行固定跑满轮数（`--early-stop-patience 0`），不再按验证集早停。首批结果里的 RT-DETR seed 42 在第 65 轮早停、取的是最佳权重，不符合本协议，A1 需要重跑，不能复用。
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
- TabPFN 重打分（torch 2.0.1 / 2.5.1 两个 CPU 环境、合成数据）：随机初始化的 RT-DETR 在验证集和训练集上抽取候选框，每个 batch 与 `postprocess_batch` 逐框一致，验证集与 `predict_rtdetr.py` 的预测文件完全相同；`identity` 的统一评估与原指标逐位相同；在 query 特征含正例信号的合成候选上，`val-cv`/`train` 两种口径、逻辑回归和 TabPFN 调用链都提高了 AP，汇总表正确。云端下载不到 TabPFN 权重，TabPFN 调用链用接口相同的替身跑通，真实 TabPFN 只核对了构造参数。

没有验证的：GPU 上的实际训练（现有训练器要求 CUDA）、TensorRT 引擎构建与 INT8 校准（云端没有 TensorRT 和 GPU）、真实数据上的划分核对结果、真实 TabPFN 权重的推理和 `.venv_tabpfn` 的安装。建议先跑 `split`、`selfcheck` 和一个冒烟训练：

```bash
bash rtdetr_vs_yolo26/run.sh train B2 --seed 42 --output outputs/rtdetr_vs_yolo26/smoke_B2 --max-train-batches 4 --max-val-images 16
bash rtdetr_vs_yolo26/run.sh train A4 --seed 42 --output outputs/rtdetr_vs_yolo26/smoke_A4 --smoke
```

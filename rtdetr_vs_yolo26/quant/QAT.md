# INT8 量化感知训练与精度补偿（论文贡献二）

目的：KDG18（R50→R18 查询蒸馏学生）做 TensorRT INT8 后显存和引擎都变小，但精度下降。这里在 INT8 下微调，把下降补回来，并比较“先蒸馏再量化”与“先量化再蒸馏”。

## 流程

FP32 蒸馏（已完成的 KDG18）→ 训练后量化（PTQ，已归档）→ 量化感知训练（QAT），量化时用同种子 FP32 KDG18 自己当老师做查询蒸馏。

`qat_train.py` 由 `run.sh train` 自动进入（条目带 `qat` 块）：

1. 读同种子起点的 best EMA，SHA256 按种子固定在 `qat.start_sha256`。
2. RepVGG 分支先融合成一个卷积，再给全部卷积加模拟量化：输入按张量、权重按输出通道，对称 INT8。
3. 输入范围直接取起点运行自己的 TensorRT INT8 PTQ 引擎（#151：IInt8EntropyCalibrator2，500 张 `quant.calibration_list`）的校准缓存，经引擎所用的 ONNX 图对到每个卷积，之后固定。训练入口会核对：导出的是同一个起点权重（best EMA）、引擎由这份导出构建、校准器和校准清单与登记一致、57 个卷积都有范围。所以第 0 步就是 PTQ 引擎对同一权重的量化，⑦ 与 ⑤ 只差量化感知微调。（原先用自己实现的熵准则，#165 诊断后改掉，见下节。）
4. 固定 3000 次成功更新（有效 batch 6，约 9.6 个 epoch）。学习率固定为 1e-5，主干 1e-6；BN 统计量冻结；EMA 衰减固定 0.999，从起点权重开始，没有预热。端点固定为 `step_003000.pth`，不按验证集挑步数。
5. 第 0、1500、3000 步评估开着模拟量化的 EMA；第 0 步和最后一步另评估关掉量化的 EMA，看权重本身有没有漂移。结果写在 `qat_steps.json` 和 `qat_eval/`。
6. 不支持续训，失败就换新输出目录重跑。

学习率低、EMA 不预热、BN 冻结、端点固定、自蒸馏锚定 FP32：这几项都是为了避免回到均值。KDG18 的 best 是在 120 轮里挑出的，PA18-B0 即使用 3e-5 继续训练也从 50.97 掉到 50.51。

## 条目（`experiments.yaml`，seed 42、43、44）

| 行 | 条目 | 起点 | 量化时的损失 | 作用 |
|---|---|---|---|---|
| ① | A6 | — | — | R50 老师，FP32，已归档 |
| ② | R18A | — | — | 不蒸馏的 R18，FP32，已归档 |
| ③ | R18A PTQ | — | — | ② 的 TensorRT INT8，已归档（#151） |
| ④ | KDG18 | — | — | 蒸馏学生，FP32，已归档 |
| ⑤ | KDG18 PTQ | — | — | ④ 的 TensorRT INT8，已归档（#151） |
| ⑥ | QAT18-K | KDG18 best | 只用检测损失 | QAT 本身的补偿 |
| ⑦ | QAT18-KS | KDG18 best | 检测损失 + 查询蒸馏，老师是同种子 FP32 KDG18 | 本文方法 |
| ⑧ | QAT18-RT | R18A best | 检测损失 + 查询蒸馏，老师是 A6 seed 42 | 顺序对照：先量化再蒸馏 |

FP32 数字（①②④）一律用正式评估的 `eval/best_metrics.json`，INT8 数字一律用 TensorRT 引擎在 349 张验证图上的统一评估。

## 每个运行的命令

```bash
R=outputs/rtdetr_vs_yolo26/<EXP>_s<S>
bash rtdetr_vs_yolo26/run.sh train <EXP> --seed <S>
bash rtdetr_vs_yolo26/run.sh evaluate <EXP> --seed <S> --weights $R/step_003000.pth   # PyTorch 模拟量化
bash rtdetr_vs_yolo26/run.sh export <EXP> --seed <S> --weights $R/step_003000.pth     # 带 Q/DQ 的 ONNX
bash rtdetr_vs_yolo26/run.sh quant-eval <EXP> --seed <S> --backend onnxruntime --precision fp32
bash rtdetr_vs_yolo26/run.sh engine <EXP> --seed <S> --precision int8                 # 显式 INT8，不用校准器
bash rtdetr_vs_yolo26/run.sh quant-eval <EXP> --seed <S> --backend tensorrt --precision int8
```

QAT 导出的 ONNX 自带量化尺度，`build_engine.py` 按显式 INT8 构建（INT8 和 FP16 标志，不传校准器），没有 Q/DQ 的层（编码器的注意力层和 Transformer 解码器）跑 FP16；加任何校准器选项都会报错。

## 预注册判定

主比较按同种子配对，单位为 AP50:95 百分点：

- ⑦ 的 TensorRT INT8 在 3 个种子上都高于 ⑤，且 mean(⑦ − ④) ≥ −0.10：写“INT8 与 FP32 持平”。
- 否则只报补回的比例：(⑦ − ⑤) / (④ − ⑤)，按种子给出，不写“持平”。
- ⑦ 对 ⑥：自蒸馏在补偿中的作用。⑦ 对 ⑧：顺序的作用。这两项按三种子配对差值和样本标准差报告，不下“有效”结论。

QAT 是部署阶段的比较，不登记到改进实验台账（台账只收在 A6 上做的 FP32 改动）。

## #165 冒烟诊断（2026-11-28）

冒烟第 0 步还没训练，8 张图上 KDG18 起点关掉量化 59.10、开着量化 0.45；349 张图上 4 步后的模型 11.58，而同一权重的 PTQ 引擎是 50.66。`run.sh qat-probe` 在 KDG18 s42 best EMA 上不训练、逐项评估（349 张图，AP50:95，`results/rtdetr_vs_yolo26_qat_probe_2026-11-28/KDG18_s42/`，`9bfc1b0`）：

| 设置 | AP50:95 |
|---|---|
| FP32（融合前 / 融合后） | 50.97 / 50.97 |
| 只量化权重 | 50.98 |
| 全量化，输入范围取 PTQ 引擎校准缓存 | **50.72** |
| 全量化，本实现熵准则，500 张 / 12 张校准 | 16.62 / 11.10 |
| 只量化输入（熵准则） | 16.47 |
| 只量化主干 / 编码器 / 解码器（熵准则） | 17.27 / 48.88 / 50.93 |
| 全量化，熵准则，关掉 TF32 | 16.51 |

结论：

- 模拟量化本身没有问题：融合精确，权重量化无损，套用引擎的输入范围后与引擎只差 0.06。
- 问题全部出在本实现熵准则定出的输入范围，主要在主干：主干是 ReLU 输出，直方图里有大量精确的零，KL 准则在这种分布上一路缩到最小候选（最大值的 1/16），范围只有引擎的 0.13–0.57 倍，裁掉 1–7.5% 的激活。编码器是 SiLU 输出，几乎没有精确的零，本实现与引擎的范围比在 0.72–1.35 之间。本实现与 pytorch-quantization 的参考写法逐值一致（默认不跳过零），所以这是该写法在 ReLU 激活上的已知局限，不是笔误；TensorRT 的实现对这种分布给出的范围大得多。
- TF32 只让模拟量化 AP 动 0.11，说明舍入差异对 AP 的影响在 0.1 pp 量级。

因此 QAT 的输入范围改为直接取起点的 PTQ 引擎校准缓存（第 3 步），熵准则只保留在诊断里。这改变了预注册的校准设定，但改在任何正式运行之前，判定规则不变。

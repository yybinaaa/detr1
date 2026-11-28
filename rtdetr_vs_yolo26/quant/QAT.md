# INT8 量化感知训练与精度补偿（论文贡献二）

目的：KDG18（R50→R18 查询蒸馏学生）做 TensorRT INT8 后显存和引擎都变小，但精度下降。这里在 INT8 下微调，把下降补回来，并比较“先蒸馏再量化”与“先量化再蒸馏”。

## 流程

FP32 蒸馏（已完成的 KDG18）→ 训练后量化（PTQ，已归档）→ 量化感知训练（QAT），量化时用同种子 FP32 KDG18 自己当老师做查询蒸馏。

`qat_train.py` 由 `run.sh train` 自动进入（条目带 `qat` 块）：

1. 读同种子起点的 best EMA，SHA256 按种子固定在 `qat.start_sha256`。
2. RepVGG 分支先融合成一个卷积，再给全部卷积加模拟量化：输入按张量、权重按输出通道，对称 INT8。
3. 输入范围用 PTQ 引擎同一份 500 张校准图（`quant.calibration_list`），按 TensorRT 的熵准则（2048 桶、128 级）定出，之后固定。没用最大值或均方误差准则，因为 #155 里最大值校准会被少数离群值撑大范围。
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

冒烟里 QAT18-KS 训了 4 步，EMA 几乎还是起点权重，但模拟量化后 349 张图的 AP50:95 只有 11.58（ORT 11.20），而同一权重的 PTQ 引擎是 50.66。TensorRT 那台引擎几乎把所有卷积都跑在 INT8（只有 `decoder.input_proj.2` 是 FP16），量化位置和这里相同，所以 40 个点的落差不像是 INT8 本身的代价，更可能是模拟或校准的问题。

`run.sh qat-probe --run <KDG18_s42> --output <新目录>` 不训练，在同一个 best EMA 上逐项评估：融合、全量化（500 张或 12 张校准）、直接套 PTQ 引擎校准缓存里的尺度、只量化权重或只量化输入、只量化主干、编码器或解码器，以及关掉 TF32 的全量化。`ranges.csv` 按卷积列出本实现的熵准则 amax 和引擎 amax。根据结果再定修改，九个正式运行在此之前不启动。

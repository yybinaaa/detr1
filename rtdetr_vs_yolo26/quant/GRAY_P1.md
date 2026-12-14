# P1 灰度重分配的对照与消融

复用 [P0](GRAY_SPLIT.md) 的 NEU-KDG18、NEUC050-R18A 各三个已训练模型（种子 42、43、44），不再训练。每个模型在自身测试域和 neu_det_c030、neu_det_haze075、neu_det_haze050 三个退化域上测试，每域 360 张。每次只换图像，保持模型、校准集和标注不变。按 6 个模型、9 个引擎、4 个域共 216 项评估，包含已有的单项试跑。

| 对照 | 检验内容 |
| --- | --- |
| FP16、普通 INT8、stem 修正、全骨干修正 | 计算量化损失和单独偏差修正的贡献 |
| 等分、独立整数分配、带直流约束的整数分配 | 固定原偏置，分开估计更细网格和直流约束的贡献 |
| 带直流约束的重分配再做 stem 或全骨干修正 | 在相同范围、相同训练图均值下估计重分配的增量 |

等分将等效核的每个系数按三等份写入输入通道。独立整数分配将每个输出通道的等效核映射到 −381 到 381，逐系数就近取整。直流约束再要求整数和等于总和取整。后两种都将小数余量分给有空间的通道，维持原 FP32 等效核。这个等价性只针对三通道相同的图像，额外的偏差修正会改变输出。

## 准备

在独立目录中设置 `DETR_ROOT`、`DETR_PYTHON`、`QUANT_PYTHON`。沿用 P0 冻结划分和训练图校准清单。各退化域的测试标注必须与对应主域逐字节一致，测试集不能参与校准或均值估计。

在 `$DETR_ROOT/runs/<实验名>_s<种子>/quant/` 下准备 P0 的导出与验证文件、四个引擎以及原有 FP16 对照。每个引擎需要 `.engine`、`_build.json`、`_layers.json`，保留原记录指向的 ONNX、均值文件和验证文件。已有全骨干修正时一并放入该引擎和 `biascorr-backbone.{json,onnx}`。这些文件可用只读链接。不要链接旧预测、指标、计时文件或把新文件写回原实验目录。

在仓库根目录、独占 GPU 队列锁的环境中运行。下面的准备步骤仅针对尚未生成新变体的目录。每次偏差修正都使用原始模型的 200 张训练图均值，根据相应的权重重算偏差。各 INT8 引擎用同一份 500 张训练图清单独立校准。

```bash
set -euo pipefail
export AUTOGIT=0 AUTOGIT_PUSH=0
root="$DETR_ROOT/runs"
entry=rtdetr_vs_yolo26/run.sh
for exp in NEU-KDG18 NEUC050-R18A; do
  for seed in 42 43 44; do
    run="$root/${exp}_s$seed"
    args=("$exp" --seed "$seed" --run "$run")
    ref="$run/quant/biascorr-backbone.json"
    if [[ ! -e "$ref" ]]; then
      bash "$entry" bias-correction "${args[@]}" --scope backbone --images 200
    fi
    bash "$entry" gray-split "${args[@]}" --allocation equal
    bash "$entry" gray-split "${args[@]}" --allocation integer
    bash "$entry" gray-split "${args[@]}" --bias-scope backbone --bias-reference "$ref"
  done
done
```

## 执行与复核

```bash
driver=rtdetr_vs_yolo26/quant/gray_p1.py
"$DETR_PYTHON" -Bu "$driver" check --root "$DETR_ROOT/runs"
"$DETR_PYTHON" -Bu "$driver" run --root "$DETR_ROOT/runs"
"$DETR_PYTHON" -Bu "$driver" report --root "$DETR_ROOT/runs"
```

- `check` 检查已有引擎与评估，允许尚未开始的新任务缺失。`run` 补齐缺项并汇总，重复执行时重新验证已有结果。文件组不完整或核验失败时停止，保留原文件。先查明原因，将失败项单独移出后再续跑。
- `report` 从头核对完整结果并重新汇总，不构建、不推理。主域通过冻结清单核验。所有域的测试图内容摘要在该配方首次整批执行时写到 `$DETR_ROOT/<实验名>_inputs.json`，续跑和汇总时复核。首项试跑早于此记录。
- 检查导出与引擎哈希、变体、校准、三个 stem 权重的实际类型、完整测试 ID、图像域、标注和评估设置。FP16 要求 Half，INT8 要求 Int8。其他层可能使用混合精度。纯执行延迟使用预热 50 次后 300 次同步执行的中位数，不包括预处理与传输。各种子轮换引擎顺序，单次计时仍受 GPU 状态影响。
- `$DETR_ROOT/<实验名>_p1.json` 按域列出各引擎的平均 AP50–95、延迟、体积和相对 FP16 的损失（FP16 减候选）。配对差取候选减对照，单位为 AP 百分点，按 42、43、44 顺序保留全部差值。主要对比是组合方法相对单独全骨干修正的增量。两套配方分开报告。三种退化来自同一批图像，不能当作独立数据集或更多种子。

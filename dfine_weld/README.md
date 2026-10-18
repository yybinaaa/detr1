# D-FINE 焊缝实验

在六类焊缝数据上训练 D-FINE-L，并单独检验它的 GO-LSD 自蒸馏是否有用。源码快照在 `repos/d_fine/`（上游 `Peterande/D-FINE` commit `956d170`），本目录只放焊缝配置和入口。快照的本地补丁都在 `upstream_patches/d_fine.patch`，默认设置下不改变 D1–D3、G1–G5 的行为：

- 把 GO-LSD 写死的蒸馏温度 `T=5` 改成 `DFINECriterion.distill_temperature` 配置项，默认仍是 5。
- 可选早停 `early_stop_patience`，默认关闭，见下方“早停（可选）”。
- 全局最优匹配开关 `DFINECriterion.use_go_indices`，默认 True 与上游一致。D-FINE 默认把所有解码层（以及 pre_outputs、编码器辅助输出）的匈牙利匹配取并集，每层的 L1、GIoU、FGL、DDF 都在这个并集上算；设为 False 时各层改用自己的匹配，VFL 本来就用各层自己的匹配，不受影响。
- 加载 COCO 预训练权重时，`decoder.up`、`decoder.reg_scale` 这两个冻结参数保留配置里的值，不被预训练值覆盖。两者相同时（P8 以外的所有实验）行为不变。

## 实验矩阵

| 实验 | 配置 | 内容 |
|---|---|---|
| D1 | `configs/dfine_l_weld.yml` | D-FINE-L 官方损失：VFL + L1 + GIoU + FGL（0.15）+ DDF（1.5，GO-LSD 自蒸馏） |
| D2 | `configs/dfine_l_weld_no_golsd.yml` | 同 D1，只把 `loss_ddf` 置 0，即去掉 GO-LSD；FDR 分布回归保留 |
| D3 | `configs/dfine_l_weld_no_golsd_e60.yml` | 同 D2，按 D-FINE 自己的收敛速度缩短训练：60 轮、第 40 轮后学习率乘 0.1、最后 6 轮关闭三种强增强。**训练长度不再与 A6 一致** |
| G1 | `configs/dfine_l_weld_e60_golsd.yml` | D3 的训练长度 + 打开 GO-LSD（`loss_ddf` 1.5）；与 D3 只差自蒸馏 |
| G2 | `configs/dfine_l_weld_e60_golsd_w3.yml` | 同 G1，`loss_ddf` 加到 3.0；与 G1 只差蒸馏权重 |
| G3 | `configs/dfine_l_weld_e60_golsd_w05.yml` | 同 G1，`loss_ddf` 降到 0.5；与 D3、G1、G2 一起看蒸馏权重的趋势 |
| G4 | `configs/dfine_l_weld_e60_golsd_t2.yml` | 同 G1，蒸馏温度从 5 降到 2（老师分布更尖锐） |
| G5 | `configs/dfine_l_weld_e60_golsd_t10.yml` | 同 G1，蒸馏温度从 5 加到 10（老师分布更平滑） |
| G6 | `configs/dfine_l_weld_golsd_w3.yml` | 同 D1（120 轮，协议对齐 A6），`loss_ddf` 加到 3.0，20 轮早停；与 D1 只差蒸馏权重，按 best 比较 |
| M1 | `configs/dfine_l_weld_no_go_no_golsd.yml` | 同 D2，关掉全局最优匹配（`use_go_indices: False`），20 轮早停；M1 对 D2 即全局匹配的贡献 |
| M2 | `configs/dfine_l_weld_no_go.yml` | 同 D1，关掉全局最优匹配，20 轮早停；与 D1、D2、M1 组成“全局匹配 × 自蒸馏”的 2×2 消融 |
| P1 | `configs/dfine_l_weld_p1_lr_half.yml` | 同 D1，学习率减半：1e-4 → 5e-5，骨干 1e-5 → 5e-6，20 轮早停 |
| P2 | `configs/dfine_l_weld_p2_wd5e-4.yml` | 同 D1，权重衰减 1e-4 → 5e-4，20 轮早停 |
| P3 | `configs/dfine_l_weld_p3_enc_dropout.yml` | 同 D1，编码器 dropout 0 → 0.1，20 轮早停 |
| P4 | `configs/dfine_l_weld_p4_vfl2.yml` | 同 D1，`loss_vfl` 1 → 2，20 轮早停 |
| P5 | `configs/dfine_l_weld_p5_cost_class4.yml` | 同 D1，匹配的分类代价 `cost_class` 2 → 4，20 轮早停 |
| P6 | `configs/dfine_l_weld_p6_queries500.yml` | 同 D1，`num_queries` 300 → 500，20 轮早停 |
| P7 | `configs/dfine_l_weld_p7_denoising200.yml` | 同 D1，`num_denoising` 100 → 200，20 轮早停 |
| P8 | `configs/dfine_l_weld_p8_reg_scale8.yml` | 同 D1，`reg_scale` 4 → 8，20 轮早停 |
| P9 | `configs/dfine_l_weld_p9_fgl03.yml` | 同 D1，`loss_fgl` 0.15 → 0.3，20 轮早停 |
| P10 | `configs/dfine_l_weld_p10_no_zoomout.yml` | 同 D1，去掉 RandomZoomOut，20 轮早停 |

对照基线是 `rtdetr_vs_yolo26` 的 A6（RT-DETR-R50 + 官方增强）。A6 seed 42 统一评估：last 0.4872、best 0.4971 mAP50-95；三种子 last 均值 49.36±0.63（`results/detr_vs_yolo26_final_report_2026-10-09/REPORT.md`）。

## 训练协议

D1、D2 除模型本身外，其余设置对齐 A6，结果可以和 A6 直接比较（D3 的差别见上表）：

| 设置 | 值 |
|---|---|
| 输入 | 1280×1280 拉伸，训练、验证都固定尺寸 |
| 轮次 | 120，不早停 |
| 学习率 | AdamW 1e-4，骨干 1e-5；betas 0.9/0.999；weight decay 1e-4，encoder/decoder 的 norm 与 bias 不衰减 |
| 调度 | 第 100 轮结束乘 0.1，无学习率预热 |
| batch | 6（单卡，无梯度累积），验证 batch 4 |
| 其他 | AMP；梯度裁剪 0.1；EMA 0.9999，前 2000 步预热；seed 42 |
| 增强 | 先保比例把长边缩到 1280，再做 RandomPhotometricDistort(0.5)、RandomZoomOut、RandomIoUCrop(0.8)、水平翻转，全程开启 |
| 初始化 | D-FINE-L 的 COCO 检测权重 `dfine_l_coco.pth`（SHA256 `f1d76b20…3d78`），分类头和去噪类别嵌入重新初始化为六类 |
| 主报告 | 最后一轮 EMA 权重（`last.pth`）；验证集最优的 `best_stg1.pth` 只作参考 |

与 D-FINE 官方 custom 配置的差异，以及原因：

- **关闭官方“第二阶段”**（`collate_fn.stop_epoch` 设为极大值）。官方在 stop_epoch 之后会按验证集回滚到 `best_stg1.pth` 并调整 EMA，相当于用验证集选模型，与“报告最后一轮”的口径冲突；该阶段还会停止写 `last.pth`。
- **关闭多尺度训练**（`base_size_repeat: ~`），输入固定 1280，与 A6 一致。
- **最后几轮不关强增强**（policy epoch 设为极大值）。官方在最后几轮关掉 ZoomOut/IoUCrop/颜色扰动，A6 没有这一步。
- **无学习率预热**（`warmup_duration: 0`）。官方预热 500 步，预热期间 MultiStepLR 不计步，会把降学习率推迟到第 100 轮之后。
- **增强前先把长边缩到 1280**（`Resize size 1279 max_size 1280`，保持比例）。A6 也是先缩小再做 ZoomOut/IoUCrop（`rtdetr_vs_yolo26/rtdetr_lib.py`）。官方直接在原图上做：5712×4284 原图 4 倍 ZoomOut 后约 3.9 亿像素，CPU 上单张数秒、占数 GB 内存；而且 IoUCrop 从原图裁剪，小缺陷比 A6 训练时更清晰，D1 与 A6 的差距就混进了增强的差异。
- 学习率、batch、轮次、EMA 预热改为 A6 的值（官方 COCO 配方是 lr 2.5e-4、batch 32、72 轮）。
- 骨干 `pretrained: False`：不在构建时下载 ImageNet 权重，全部权重来自 COCO 检测权重。

模型本身不同于 A6：骨干是 HGNetv2-B4（约 31M 参数，640 输入下 COCO AP 54.0），A6 是 ResNet50-vd（约 43M）。CPU 上测得 1280 输入单次前向约 347 GFLOPs。

## 运行（服务器）

```bash
bash dfine_weld/run.sh setup-env                 # 一次：建 benchmarks/.venv_dfine，复用 DETR 环境的 torch 2.0.1
bash dfine_weld/run.sh weights                   # 一次：下载并校验 weights/dfine_l_coco.pth
bash dfine_weld/run.sh train D1 --seed 42
bash dfine_weld/run.sh evaluate D1 --seed 42 --weights last
bash dfine_weld/run.sh evaluate D1 --seed 42 --weights best
```

- 输出目录 `outputs/dfine_weld/<EXP>_s<seed>/`：`last.pth`、`best_stg1.pth`、每轮验证日志 `log.txt`、TensorBoard `summary/`。
- 中断后续训：`bash dfine_weld/run.sh train D1 --seed 42 --resume`。目录里已有结果而不加 `--resume` 时拒绝运行，不会覆盖。
- `evaluate` 用 `predict_dfine.py` 在验证集上导出原图坐标的 COCO 预测，再用 `rtdetr_vs_yolo26/unified_eval.py` 打分，口径与 A6 相同（分数阈值、每图最多 100 框、冻结划分校验）。指标写到 `eval/{last,best}_metrics.json`。
- 训练前自动快照代码，训练和评估成功后把日志与指标归档到 `results/runs/dfine_weld/<EXP>_s<seed>/`（`scripts/autogit.py`）；权重和原始预测不进仓库。
- **早停（可选）**：在实验配置里加 `early_stop_patience: 20`，验证 AP50:95 连续 20 轮没有创新高（持平不算）就停止训练，并在输出目录写 `early_stop.json`（停止轮次、best 轮次和 AP）。默认不早停。best 本来就按验证集逐轮选出，早停不改变 best，只省时间。但 last 会变成停止那一轮的权重，不再与 120 轮跑满的 last 可比，所以开了早停的实验以 best 为准比较。从 M1、M2 起，新实验统一用 120 轮配方加 20 轮早停。续训时会从已有的 `log.txt` 恢复 best 轮次，不会重新计数。`evaluate --weights last` 会接受早停轮次的 `last.pth`。CPU 检查：`python dfine_weld/test_early_stop.py`。
- `train` 在 `--` 之后的参数原样传给 D-FINE 的 `train.py`（如 `-u epochs=1`），这种调试运行不归档。

## 环境

`.venv_dfine` 通过 `.pth` 共享 DETR 环境（`benchmarks/.venv`）的 torch 2.0.1+cu118、torchvision 0.15.2、NumPy，只额外安装 faster-coco-eval、calflops、transformers 4.40.2（calflops 导入时需要）、loguru、scipy、sympy、matplotlib、tensorboard，不改动 DETR 环境。

## 验证情况

只在 CPU 上用合成数据（`rtdetr_vs_yolo26/tests/make_fake_dataset.py`）和真实 COCO 权重跑通：权重加载、1280 输入训练一轮、续训、last/best 预测和统一评估；用 GT 构造的模型输出经后处理和坐标换算后统一评估得到 AP 1.0。未在 GPU 上验证，显存和耗时以服务器实测为准。

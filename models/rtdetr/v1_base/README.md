# RT-DETR R50-vd · v1_base（原模型）

未做结构改动的原模型，作为后续优化版本的对照基线。

## 内容

- `config.json`：训练参数
- `rtdetr_native.yml`：RT-DETR 原生模型配置（数据路径指向服务器，不要改）
- `code/`：RT-DETR 源码（`src/zoo/rtdetr` 是模型本体）
- `logs/`：训练日志（从服务器收集）
- `results/`：最终结果（指标、配置、性能报告；从服务器收集）

## 训练设置

- 初始化：完整 COCO 检测预训练权重（服务器 `weights/rtdetr_r50vd_coco.pth`），只重置与类别数相关的参数
- 物理 batch 6，累积 1；其余设置见根目录 README 的训练参数表

模型、损失和后处理由 `rtdetr_native.yml` 构建；损失已由原生 criterion 加权。输入为 0–1，不做 ImageNet 归一化。

## 运行（在服务器上，仓库根目录执行）

```bash
bash scripts/train.sh rtdetr
# 断点恢复
bash scripts/train.sh rtdetr --resume outputs/weld_only/rtdetr_r50_1280_120ep/checkpoint.pth
# 训练结束后把日志和结果复制进本目录
python3 common/collect_results.py rtdetr
```

原始输出（含权重）保存在服务器 `/home/seu/Desktop/detr/outputs/weld_only/rtdetr_r50_1280_120ep/`。

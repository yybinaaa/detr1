# DINO R50 4-scale · v1_base（原模型）

未做结构改动的原模型，作为后续优化版本的对照基线。

## 内容

- `config.json`：训练参数
- `code/`：官方源码快照（`models/dino/`），已包含 `upstream.patch`
- `upstream.patch`：相对官方 commit 的修改
- `logs/`：训练日志（从服务器收集）
- `results/`：最终结果（指标、配置、性能报告；从服务器收集）

## 训练设置

- 初始化：完整 COCO 检测预训练权重（服务器 `weights/dino/coco_r50.pth`），只重置与类别数相关的参数
- 物理 batch 3，累积 2（有效 batch 6）；其余设置见根目录 README 的训练参数表

使用 `code/config/DINO/DINO_4scale.py`；需要编译 CUDA 算子，产物在服务器 `benchmarks/ops/dino/`。

## 运行（在服务器上，仓库根目录执行）

```bash
bash scripts/train.sh dino
# 断点恢复
bash scripts/train.sh dino --resume outputs/weld_only/dino_r50_1280_120ep/checkpoint.pth
# 训练结束后把日志和结果复制进本目录
python3 common/collect_results.py dino
```

原始输出（含权重）保存在服务器 `/home/seu/Desktop/detr/outputs/weld_only/dino_r50_1280_120ep/`。

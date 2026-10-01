# YOLO26n · v1_base（原模型）

未做结构改动的原模型，作为后续优化版本的对照基线。

## 内容

- `yolo_config.yaml`：训练参数与数据路径
- `code/yolo_train.py`：训练入口
- `code/yolo_evaluate_coco.py`：用统一 COCO 评估器评估 best.pt
- `logs/`：训练日志（从服务器收集）
- `results/`：最终结果（指标、配置、性能报告；从服务器收集）

## 训练设置

- 初始化：完整 COCO 检测预训练权重（服务器 `服务器 benchmarks/weld_only/.venv_yolo/assets/yolo26n.pt（80 类 COCO 检测权重）`），只重置与类别数相关的参数
- batch 6，nbs=6；其余设置见根目录 README 的训练参数表

训练参数全部在 `yolo_config.yaml`（沿用原实验配方，含 warmup 与数据增强；patience=0 即不早停）。评估使用与 DETR 系列相同的 StableCOCOeval。

## 运行（在服务器上，仓库根目录执行）

```bash
bash scripts/yolo_run.sh
# 断点恢复
bash scripts/yolo_run.sh --resume
# 训练结束后把日志和结果复制进本目录
python3 common/collect_results.py yolo
```

原始输出（含权重）保存在服务器 `/home/seu/Desktop/detr/outputs/weld_only/yolo26n_1280_120ep/`。

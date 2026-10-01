# DN-DETR R50（DN-DAB-DETR） · v1_base（原模型）

未做结构改动的原模型，作为后续优化版本的对照基线。

## 内容

- `config.json`：训练参数
- `code/`：官方源码快照（`models/DN_DAB_DETR/`），已包含 `upstream.patch`
- `upstream.patch`：相对官方 commit 的修改
- `logs/`：训练日志（从服务器收集）
- `results/`：最终结果（指标、配置、性能报告；从服务器收集）

## 训练设置

- 初始化：完整 COCO 检测预训练权重（服务器 `weights/dn_detr/coco_r50.pth`），只重置与类别数相关的参数
- 物理 batch 6，累积 1；其余设置见根目录 README 的训练参数表

加载 COCO 权重时保留与类别无关的最后一行 query 内容嵌入（label_enc 最后一行）。

## 运行（在服务器上，仓库根目录执行）

```bash
bash scripts/train.sh dn_detr
# 断点恢复
bash scripts/train.sh dn_detr --resume outputs/weld_only/dn_detr_r50_1280_120ep/checkpoint.pth
# 训练结束后把日志和结果复制进本目录
python3 common/collect_results.py dn_detr
```

原始输出（含权重）保存在服务器 `/home/seu/Desktop/detr/outputs/weld_only/dn_detr_r50_1280_120ep/`。

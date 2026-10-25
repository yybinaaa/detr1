# YOLO26 + SAHI + 自适应重切片 + V4E 双尺度复检

把历史初赛方案（SAHI 切片推理、自适应重切片、弱响应区域双尺度复检）移植到 YOLO26。网络本身来自 Ultralytics 8.4.34（`yolo26.yaml`，与 `rtdetr_vs_yolo26` 的 A3/A4/A5 相同），本目录只放切片数据、训练入口和推理流程。

| 文件 | 内容 |
|---|---|
| `config.yaml` | 全部参数：模型尺度与输入、四个推理阶段、切片训练集、训练配方 |
| `sahi_v4e.py` | 推理流程本体，只依赖 numpy，检测器可替换 |
| `predict.py` | 用 YOLO26 跑验证集，输出三个阶段的 COCO 预测和逐图轨迹 |
| `make_slice_dataset.py` | 生成 1024 切片 + 整图的 YOLO 训练集 |
| `train.py` | 在切片训练集上训练（复用 `benchmarks/weld_only/yolo_train.py`） |
| `run.sh` | 服务器入口，带自动提交 |
| `tests/test_sahi_v4e.py` | CPU 单元测试（假检测器） |

## 推理流程

每张原图依次经过四步，参数见 `config.yaml`，与历史方案一致：

1. **基础 SAHI**：1024×1024 切片，重叠 20%，步长 819，末端切片平移回图内；外加整图分支。所有视野统一送入 1024 输入，候选最低 0.05，视野内 NMS IoU 0.70，每视野最多 1000 框，推理 batch 4。
2. **自适应重切片**：低分候选（0.08 ≤ s < 0.25，优先级 1 + s）和切片边界候选（距切片内部边界 ≤ 96 px 且 0.10 ≤ s < 0.50，优先级 2 + s）以框中心重新裁 1024 块，靠边时平移回图内；起点横纵都相差 ≤ 192 px 的保留高优先级，跳过与固定切片起点相同的位置，每图最多 4 块。首轮与重切片候选按 s ≥ 0.18 筛选、同类 NMS 0.50，得到 **V3E**。
3. **弱响应区域**：0.05 ≤ s < 0.18 的候选，去掉与 V3E 同类框 IoU ≥ 0.30 的；同类按分数从高到低贪心聚类（与簇代表框 IoU ≥ 0.25 或 IoM ≥ 0.55）；区域优先级 = 最高分 + 0.025 × min(3, 独立视野数 − 1)；中心距 ≤ 192 px 的区域合并，每图最多 2 处。
4. **双尺度复检**：每个区域裁 640×640 与 1280×1280 两块，都送入 1024 输入，同一份权重。复检框 s ≥ 0.10、与区域内弱候选同类、IoU ≥ 0.10 或 IoM ≥ 0.50 即确认，任一视野满足即可。确认框先同类 NMS 0.50；V3E 框全部保留，新框与已有同类框 IoU 都 < 0.50 才追加，得到 **V4E**。

每张原图在基础 SAHI 之外最多多跑 8 个视野（4 个重切片 + 2 区域 × 2 尺度）。按本数据的图像尺寸，基础 SAHI 每图 20 或 35 个切片（验证集平均 25.5），加整图约 26.5 个视野。

与历史实现可能不同的地方（历史脚本不在仓库里，以下按方案描述实现）：

- YOLO26 默认是一对一头、免 NMS 输出（`end2end: true`），视野内 NMS 0.70 在其后由 `sahi_v4e.py` 再做一次；改成 `false` 则用一对多头 + Ultralytics NMS。
- 区域合并按中心距、不分类别；合并后的区域保留两个簇的弱候选，复检框与其中同类的候选匹配。历史脚本的细节未知。
- 输出分数阈值为 0.18（复检追加框 0.10），统一评估的 AP 因此与 `predict_yolo.py`（conf 0.001）不能直接比较；同一流程三个阶段之间可以比较。

## 训练

`make_slice_dataset.py` 把 1865 张训练图按推理同样的网格切成 1024 块（共 46,750 块，空块全部保留），再加入每张整图一次，共 48,615 张。跨切片边界的框裁剪后保留，条件是至少 10% 面积在块内、两边都 ≥ 2 px（SAHI 默认）。验证集保持原图，只用于 Ultralytics 每轮验证；报告数字来自 `evaluate`。

训练配方是 A3 的 `yolo26_heavy.yaml`，改为 imgsz 1024、200 轮、每 10 轮保存一次（历史方案用第 170 轮权重，`weights/epoch170.pt`）。默认 YOLO26-n（A3 是三个尺度里 mAP50 最高的），可用 `--model yolo26l|yolo26x` 切换。

每轮图像数是 A3 的 26 倍、单张计算量是 1280 输入的 0.64 倍。按 A3 每轮约 31 s 推算，YOLO26-n 每轮约 8–9 分钟，200 轮约 29 小时（推算，未实测；数据读取可能更慢）。切片图约 46,750 个 JPEG，预计十几到二十几 GB。

## 运行（服务器）

```bash
bash yolo26_sahi/run.sh slice                                     # 一次：生成 data/weld_only_sahi1024
bash yolo26_sahi/run.sh train --seed 42                           # YOLO26-n，outputs/yolo26_sahi/yolo26n_s42
bash yolo26_sahi/run.sh evaluate --seed 42 --weights last
bash yolo26_sahi/run.sh evaluate --seed 42 --weights epoch170
bash yolo26_sahi/run.sh evaluate --run outputs/rtdetr_vs_yolo26/A3_s42 --tag a3   # 不重训：A3 整图模型直接套 SAHI
```

- `evaluate` 写出 `eval/<tag>_{sahi_base,v3e,v4e}_predictions.json`，逐个用 `rtdetr_vs_yolo26/unified_eval.py` 打分到 `*_metrics.json`；`<tag>_sahi_summary.json` 记录每图视野数、重切片数、复检区域数、追加框数和耗时，`<tag>_sahi_trace.json` 是逐图明细。
- 调试：`slice --limit 20 --output DIR`、`train --smoke --output DIR`、`evaluate --limit 20`（子集只算 12 个标准指标，不归档）。
- 训练前自动快照，训练和评估成功后指标与日志归档到 `results/runs/yolo26_sahi/`；权重、切片图和原始预测不进仓库。

## 检查

```bash
python3 -m unittest yolo26_sahi.tests.test_sahi_v4e
```

测试用假检测器覆盖切片网格、边界距离、重切片优先级与去重、弱候选聚类（含 IoM）、区域合并与上限、双尺度确认、追加规则和“最多多 8 个视野”。未在 GPU 上验证。

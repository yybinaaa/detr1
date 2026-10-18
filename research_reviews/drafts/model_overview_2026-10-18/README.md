# 现有模型总览：逐类 AP、AP75、训练曲线与误差分解

2026-10-18，Claude。只读 `results/` 下已归档的统一评估和训练日志，不改归档。重新生成：

```bash
python3 research_reviews/drafts/model_overview_2026-10-18/collect.py
```

在线看板：<https://claude.ai/artifact/642RCZTcJszoWXLbiLAfdx>（数据即本目录的 CSV）。

## 覆盖范围

| 编号 | 模型 | 种子 | 统一评估（含逐类、AP75） | 逐轮曲线 | 误差分解 |
|---|---|---|---|---|---|
| A6 | RT-DETR-R50（基线） | 42/43/44 | 有 | `metrics.jsonl` | 有（#27） |
| A2 | RT-DETR-R18 | 42/43/44 | 有 | `metrics.jsonl` | 无 |
| C1 | RT-DETR-R50 + MAL | 42/43 | 有 | `metrics.jsonl` | 无 |
| A3 | YOLO26-n（batch 6，300 轮） | 42/43/44 | 有 | `results.csv`（Ultralytics 口径，无 AP75） | 有（#27） |
| A4 | YOLO26-l（batch 6，300 轮） | 42/43/44 | 有 | 同上 | 无 |
| A5 | YOLO26-x（200 轮） | 42/43/44 | 有 | 同上 | 无 |
| D1、D2、D3、G1、G2 | D-FINE-L 各组 | 42 | 有 | `log.txt` | 无 |

第一轮的 DETR、Deformable、DAB、DN、DINO（`results/weld_only_2026-10-02/`）只归档了 AP50:95 和 AP50，没有逐类 AP、AP75 和逐轮曲线，不在本表。

## 文件

- `runs.csv`：每个模型 × 种子 × 权重一行，AP50:95、AP50、AP75、AR100、尺寸 AP、六类 AP50:95，曲线最高轮次和归档路径。单位百分点，保留四位小数。
- `overall.csv`、`per_class.csv`：同样的数据，长表。
- `curves.csv`：逐轮验证 AP50:95、AP50、AP75（`source` 列区分训练期 COCO 验证与 Ultralytics 自带验证）。RT-DETR、D-FINE 的训练期值与重新加载权重后的统一评估相差小于 0.03 个百分点。
- `errors_gt.csv`、`errors_fp.csv`：复制自 `results/rtdetr_vs_yolo26_errors_2026-10-10/` 的真实框结局和误检来源汇总。

## 口径

- best 为主、last 对照。多种子为均值与样本标准差（ddof=1）；与 A6 的差按同种子配对后平均，单种子实验对 A6 seed 42。用四位小数计算后，与 `results/improvements/README.md` 的台账数字一致到 0.01。
- 曲线最高轮次取训练日志里 AP50:95 的最高轮，可能与 checkpoint 选择记录差一轮（并列时取先出现的一轮）。

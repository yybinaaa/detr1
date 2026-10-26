# Issue #71 执行回报

评估结论：直接执行。PR70已合并；仅CPU读图/标注，不训练、不运行模型、不修改数据；本任务不需要paper-experiment-recorder inspect，也不登记科学解释台账。

执行source c6fe6d6d52786b19f41df23a27b9435f9c773aa8；原临时克隆无本地独有提交，经fetch和ff-only更新至当时认证最新main。原R未执行任何Git命令，其Git元文件及queue原bytes保持。

## 实际执行

```bash
export DETR_ROOT=/home/seu/Desktop/detr AUTOGIT=0 AUTOGIT_PUSH=0 PYTHONUNBUFFERED=1 CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1
cd /tmp/detr1_issue_diag3
bash rtdetr_vs_yolo26/run.sh checks
bash rtdetr_vs_yolo26/run.sh label-audit --output /home/seu/Desktop/detr/outputs/rtdetr_vs_yolo26/label_audit
```

128项checks通过；原audit RC0并打印LABEL_AUDIT_DONE，实测wall 72.0083022620529秒（含2秒轮询等待）。归档commit b325591d9ec4cf9f9bb61d0a8312aa980d58b731，路径 results/label_audit_2026-10-26。全部输出均为小JSON/CSV/MD/PNG/log，不含原图或权重；完整console保留服务器。

## 阈值与目视核对

dHash=0有239对，1–21位均0，因此阈值8附近有空档；9–16位无图对，条件性的额外近重复图目视复核不触发。

拼图中的水平、竖直及斜向焊缝左右图像纹理、焊缝和缺陷位置一致；对应红框位置一致，但A侧显示porosity、B侧显示spatter的类别不一致。图对属于同一图的重复，真类别仍需人工确认，未修改任何标注。

训练内部仅5对标注不同的图对，一致性只供参考。F1是这些标注对的一致程度，不是经过验证的模型AP上界。缺失类别没有参与框，F1为null/不适用，不补0。

其他未列出的near范围及train-val/exact均为0。slag/undercut/weld无框参与这5对比较，F1=null/不适用。原脚本仅生成3张拼图，container候选0项所以无container.png。原console有2条Pillow超大图片DecompressionBombWarning，未屏蔽或改阈值，原命令正常RC0，输出已独立核验。原JSON/CSV及原Markdown保持不变；报告中的F1不得当作AP结论。

## 原报告表格及计数

# 标注核对：重复图一致性、框粒度、异常框

训练集 1865 张，验证集 349 张。不涉及模型。定义见 label_audit.py 开头。

## 重复图

差异哈希 256 位，≤ 8 位算近似重复。所有图对的位差分布（0–32）：

| 位差 | 0 | 2 | 4 | 6 | 8 | 10 | 12 | 14 | 16 | 18 | 20 | 22 | 24 | 26 | 28 | 30 | 32 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 图对数 | 239 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 1 | 0 | 0 | 0 | 0 | 1 |

（每格为该位差与下一位差之和，最后一格只含 32。阈值附近应有明显的空档。）

| 范围 | 类型 | 图对 | 标注完全相同 | 参与比对 |
|---|---|---|---|---|
| train-train | exact | 223 | 218 | 5 |
| val-val | exact | 16 | 16 | 0 |

### 标注不完全相同的图对：两份标注的一致程度（同类 IoU ≥ 0.5）

| 范围/类型 | 类别 | 匹配 | 只在 A | 只在 B | F1 |
|---|---|---|---|---|---|
| train-train/exact | overlap | 15 | 0 | 0 | 1.000 |
| train-train/exact | porosity | 0 | 5 | 0 | 0.000 |
| train-train/exact | spatter | 0 | 0 | 5 | 0.000 |
| train-train/exact | all | 15 | 5 | 5 | 0.750 |

### 标注不完全相同的图对：两份标注的一致程度（同类 IoU ≥ 0.75）

| 范围/类型 | 类别 | 匹配 | 只在 A | 只在 B | F1 |
|---|---|---|---|---|---|
| train-train/exact | overlap | 15 | 0 | 0 | 1.000 |
| train-train/exact | porosity | 0 | 5 | 0 | 0.000 |
| train-train/exact | spatter | 0 | 0 | 5 | 0.000 |
| train-train/exact | all | 15 | 5 | 5 | 0.750 |

这里F1仅衡量这些图对的标注一致程度，不是经过验证的模型AP上界。逐对结果在 duplicate_pairs.csv，对不上的框在 duplicate_unmatched_boxes.csv。

## 框粒度：train

| 类别 | 框数 | √面积 1280 p50/p90/p99 | 长短边比 p50/p90/p99 | double 框（图） | nested 框（图） | partial 框（图） | container 框（图） | large 框（图） |
|---|---|---|---|---|---|---|---|---|
| overlap | 2445 | 73.93/108.79/152.37 | 1.27/1.73/2.26 | 0 (0) | 0 (0) | 0 (0) | 0 (0) | 0 (0) |
| porosity | 7981 | 9.2/15.45/25.16 | 1.28/1.91/2.98 | 0 (0) | 4 (4) | 8 (3) | 0 (0) | 6 (6) |
| slag | 2261 | 33.1/56.41/85.12 | 1.37/2.2/3.64 | 0 (0) | 0 (0) | 0 (0) | 0 (0) | 0 (0) |
| spatter | 478 | 96.97/200.03/401.61 | 1.61/3.56/7.9 | 0 (0) | 1 (1) | 2 (1) | 0 (0) | 1 (1) |
| undercut | 285 | 461.15/667.45/785.59 | 3.06/10.44/15.37 | 0 (0) | 0 (0) | 0 (0) | 0 (0) | 0 (0) |
| weld | 411 | 405.02/657.08/755.6 | 3.63/9.7/12.41 | 0 (0) | 0 (0) | 0 (0) | 0 (0) | 0 (0) |

异常框：thin 6

## 框粒度：val

| 类别 | 框数 | √面积 1280 p50/p90/p99 | 长短边比 p50/p90/p99 | double 框（图） | nested 框（图） | partial 框（图） | container 框（图） | large 框（图） |
|---|---|---|---|---|---|---|---|---|
| overlap | 112 | 79.03/101.64/146.1 | 1.17/1.53/1.97 | 0 (0) | 0 (0) | 0 (0) | 0 (0) | 0 (0) |
| porosity | 1636 | 10.16/17.77/27.33 | 1.28/1.87/2.86 | 0 (0) | 0 (0) | 2 (1) | 0 (0) | 0 (0) |
| slag | 453 | 31.5/52.43/86.36 | 1.35/2.03/3.07 | 0 (0) | 0 (0) | 0 (0) | 0 (0) | 0 (0) |
| spatter | 130 | 110.09/190.9/415.53 | 1.65/3.39/8.8 | 0 (0) | 0 (0) | 2 (1) | 0 (0) | 0 (0) |
| undercut | 77 | 477.49/649.64/718.78 | 2.72/10.18/14.4 | 0 (0) | 0 (0) | 0 (0) | 0 (0) | 0 (0) |
| weld | 106 | 391.92/617.21/725.06 | 3.67/9.98/12.89 | 0 (0) | 0 (0) | 0 (0) | 0 (0) | 0 (0) |

异常框：无

## 拼图（训练集，类别 porosity、slag、spatter）

红框 = 被标记的框；重复图拼图左为 A 的图和标注（黄），右为 B 的图和标注（青）；其余拼图青框为同图其他同类框。

- dup_disagreements：共 10 个，拼图 10 个 [dup_disagreements.png](dup_disagreements.png)
- nested：共 5 个，拼图 5 个 [nested.png](nested.png)
- container：共 0 个，拼图 0 个
- large：共 7 个，拼图 7 个 [large.png](large.png)

全部被标记的框在 granularity_boxes.csv。


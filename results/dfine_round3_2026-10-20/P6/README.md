# P6 seed42 第三轮交付

计划上限 **120轮**，patience **20**；实际完成 **59轮**，最佳为第 **39轮**。
训练和 best/last 正式评估均真实RC0，独立验证通过。正式指标来自重载权重后的349张验证图；训练曲线值单独保留。

| 权重 | AP50:95 (%) | AP50 (%) | AP75 (%) | checkpoint轮次 |
|---|---:|---:|---:|---:|
| best | 50.07770099 | 69.98264593 | 48.88302405 | 39 |
| last | 49.49425281 | 69.57481976 | 47.50539379 | 59 |

| 权重 | overlap | porosity | slag | spatter | undercut | weld |
|---|---:|---:|---:|---:|---:|---:|
| best | 53.58944560 | 14.32008070 | 28.77868746 | 12.97558584 | 94.79772774 | 96.00467858 |
| last | 50.18843160 | 14.22090620 | 28.62564730 | 13.68170404 | 94.89006269 | 95.35876501 |

六类表为AP50:95百分数；weld为合格焊缝，undercut为咬边。CSV/JSON保留未舍入比例，原输出未提供的逐类AP75不补造。

| 同seed42基线best | AP50:95 (%) | AP50 (%) | AP75 (%) | best轮 | 当前best差值(pp) |
|---|---:|---:|---:|---:|---:|
| D1 | 49.57449287 | 69.62928233 | 48.10535647 | 32 | 0.503208118103643 |
| A6 | 49.71357677 | 71.10634889 | 47.15575351 | 59 | 0.3641242184838578 |

## 实际命令与资源

```text
cd /tmp/detr1_issue59_round3
bash dfine_weld/run.sh train P6 --seed 42
```
train：实际命令耗时 6935.178663150058 s；RC0；validation RC0。

```text
cd /tmp/detr1_issue59_round3
bash dfine_weld/run.sh evaluate P6 --seed 42 --weights best
```
best：实际命令耗时 26.200381538947113 s；RC0；validation RC0。

```text
cd /tmp/detr1_issue59_round3
bash dfine_weld/run.sh evaluate P6 --seed 42 --weights last
```
last：实际命令耗时 26.191229529911652 s；RC0；validation RC0。

训练日志PyTorch allocated峰值：16124 MiB。
三阶段整卡每2秒采样峰值下界：19776 MiB；这是整卡占用采样下界，不是精确trainer allocated峰值。命令总耗时不含CPU验证及发布等待。

## 来源、核对与限制

训练源码固定为 [96b6a4ed9cd10f4990de1ec70a59997386e51b79](https://github.com/yybinaaa/detr1/commit/96b6a4ed9cd10f4990de1ec70a59997386e51b79)，cwd=/tmp/detr1_issue59_round3。
归档在独立P：/tmp/detr1_issue59_publish_20261020；原生归档提交 [1dd3b76e398de767e0ef6d65635b019616901814](https://github.com/yybinaaa/detr1/commit/1dd3b76e398de767e0ef6d65635b019616901814)。
autogit_manifest.code_commit 是本组归档前P HEAD 0cd8b89f922480a9fee150307ead689a515b26b3，与执行源码CODE含义不同。后续index实际提交在交付index_record中记录，不能自引用其自身commit。

同一349图上选best并正式报告；单seed42，实际停止轮数59，计划上限120。未做独立测试集、显著性、速度/FLOPs测量，不作科研优劣结论。

[原生best](https://github.com/yybinaaa/detr1/blob/1dd3b76e398de767e0ef6d65635b019616901814/results/runs/dfine_weld/P6_s42/eval/best_metrics.json) | [原生last](https://github.com/yybinaaa/detr1/blob/1dd3b76e398de767e0ef6d65635b019616901814/results/runs/dfine_weld/P6_s42/eval/last_metrics.json)
本组recorder inspect已核实为complete且errors/warnings均空；其planned_epochs衍生字段等于实际N，本报告另列120上限。

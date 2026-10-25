# P9 seed42 第三轮交付

计划上限 **120轮**，patience **20**；实际完成 **52轮**，最佳为第 **32轮**。
训练和 best/last 正式评估均真实RC0，独立验证通过。正式指标来自重载权重后的349张验证图；训练曲线值单独保留。

| 权重 | AP50:95 (%) | AP50 (%) | AP75 (%) | checkpoint轮次 |
|---|---:|---:|---:|---:|
| best | 49.62784842 | 69.46735661 | 48.87487656 | 32 |
| last | 48.59587975 | 68.57639983 | 46.51677803 | 52 |

| 权重 | overlap | porosity | slag | spatter | undercut | weld |
|---|---:|---:|---:|---:|---:|---:|
| best | 53.89425701 | 14.16136879 | 29.78266748 | 12.07212075 | 94.03493681 | 93.82173965 |
| last | 50.00558272 | 14.21436412 | 28.56931424 | 11.08240277 | 93.88990400 | 93.81371068 |

六类表为AP50:95百分数；weld为合格焊缝，undercut为咬边。CSV/JSON保留未舍入比例，原输出未提供的逐类AP75不补造。

| 同seed42基线best | AP50:95 (%) | AP50 (%) | AP75 (%) | best轮 | 当前best差值(pp) |
|---|---:|---:|---:|---:|---:|
| D1 | 49.57449287 | 69.62928233 | 48.10535647 | 32 | 0.05335554768275408 |
| A6 | 49.71357677 | 71.10634889 | 47.15575351 | 59 | -0.0857283519370311 |

## 实际命令与资源

```text
cd /tmp/detr1_issue59_round3
bash dfine_weld/run.sh train P9 --seed 42
```
train：实际命令耗时 5918.631569237914 s；RC0；validation RC0。

```text
cd /tmp/detr1_issue59_round3
bash dfine_weld/run.sh evaluate P9 --seed 42 --weights best
```
best：实际命令耗时 26.197600895073265 s；RC0；validation RC0。

```text
cd /tmp/detr1_issue59_round3
bash dfine_weld/run.sh evaluate P9 --seed 42 --weights last
```
last：实际命令耗时 26.208662425051443 s；RC0；validation RC0。

训练日志PyTorch allocated峰值：15461 MiB。
三阶段整卡每2秒采样峰值下界：19074 MiB；这是整卡占用采样下界，不是精确trainer allocated峰值。命令总耗时不含CPU验证及发布等待。

## 来源、核对与限制

训练源码固定为 [96b6a4ed9cd10f4990de1ec70a59997386e51b79](https://github.com/yybinaaa/detr1/commit/96b6a4ed9cd10f4990de1ec70a59997386e51b79)，cwd=/tmp/detr1_issue59_round3。
归档在独立P：/tmp/detr1_issue59_publish_20261020；原生归档提交 [2af8ef1107da85ef4106ee1e356921ab1e6bd6f8](https://github.com/yybinaaa/detr1/commit/2af8ef1107da85ef4106ee1e356921ab1e6bd6f8)。
autogit_manifest.code_commit 是本组归档前P HEAD 23088568eb1be61b1016c0adbaf387fc4ac6ebb6，与执行源码CODE含义不同。后续index实际提交在交付index_record中记录，不能自引用其自身commit。

同一349图上选best并正式报告；单seed42，实际停止轮数52，计划上限120。未做独立测试集、显著性、速度/FLOPs测量，不作科研优劣结论。

[原生best](https://github.com/yybinaaa/detr1/blob/2af8ef1107da85ef4106ee1e356921ab1e6bd6f8/results/runs/dfine_weld/P9_s42/eval/best_metrics.json) | [原生last](https://github.com/yybinaaa/detr1/blob/2af8ef1107da85ef4106ee1e356921ab1e6bd6f8/results/runs/dfine_weld/P9_s42/eval/last_metrics.json)
本组recorder inspect已核实为complete且errors/warnings均空；其planned_epochs衍生字段等于实际N，本报告另列120上限。

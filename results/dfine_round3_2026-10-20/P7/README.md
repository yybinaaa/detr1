# P7 seed42 第三轮交付

计划上限 **120轮**，patience **20**；实际完成 **54轮**，最佳为第 **34轮**。
训练和 best/last 正式评估均真实RC0，独立验证通过。正式指标来自重载权重后的349张验证图；训练曲线值单独保留。

| 权重 | AP50:95 (%) | AP50 (%) | AP75 (%) | checkpoint轮次 |
|---|---:|---:|---:|---:|
| best | 49.59679653 | 69.59627652 | 47.36544580 | 34 |
| last | 49.02016070 | 69.31589297 | 46.90771202 | 54 |

| 权重 | overlap | porosity | slag | spatter | undercut | weld |
|---|---:|---:|---:|---:|---:|---:|
| best | 52.80080502 | 14.38158993 | 29.98375214 | 11.09053830 | 94.79149640 | 94.53259740 |
| last | 49.07811104 | 14.69550284 | 28.96845824 | 11.17036916 | 95.55196560 | 94.65655733 |

六类表为AP50:95百分数；weld为合格焊缝，undercut为咬边。CSV/JSON保留未舍入比例，原输出未提供的逐类AP75不补造。

| 同seed42基线best | AP50:95 (%) | AP50 (%) | AP75 (%) | best轮 | 当前best差值(pp) |
|---|---:|---:|---:|---:|---:|
| D1 | 49.57449287 | 69.62928233 | 48.10535647 | 32 | 0.02230366328599409 |
| A6 | 49.71357677 | 71.10634889 | 47.15575351 | 59 | -0.11678023633379109 |

## 实际命令与资源

```text
cd /tmp/detr1_issue59_round3
bash dfine_weld/run.sh train P7 --seed 42
```
train：实际命令耗时 6313.471601043944 s；RC0；validation RC0。

```text
cd /tmp/detr1_issue59_round3
bash dfine_weld/run.sh evaluate P7 --seed 42 --weights best
```
best：实际命令耗时 26.198684121016413 s；RC0；validation RC0。

```text
cd /tmp/detr1_issue59_round3
bash dfine_weld/run.sh evaluate P7 --seed 42 --weights last
```
last：实际命令耗时 26.20039935898967 s；RC0；validation RC0。

训练日志PyTorch allocated峰值：16311 MiB。
三阶段整卡每2秒采样峰值下界：19762 MiB；这是整卡占用采样下界，不是精确trainer allocated峰值。命令总耗时不含CPU验证及发布等待。

## 来源、核对与限制

训练源码固定为 [96b6a4ed9cd10f4990de1ec70a59997386e51b79](https://github.com/yybinaaa/detr1/commit/96b6a4ed9cd10f4990de1ec70a59997386e51b79)，cwd=/tmp/detr1_issue59_round3。
归档在独立P：/tmp/detr1_issue59_publish_20261020；原生归档提交 [8590f6d44a6dacca388f60786b7a5a67c8851ad9](https://github.com/yybinaaa/detr1/commit/8590f6d44a6dacca388f60786b7a5a67c8851ad9)。
autogit_manifest.code_commit 是本组归档前P HEAD 11a6d184c47d65d873b5016896a00ccc20046b2f，与执行源码CODE含义不同。后续index实际提交在交付index_record中记录，不能自引用其自身commit。

同一349图上选best并正式报告；单seed42，实际停止轮数54，计划上限120。未做独立测试集、显著性、速度/FLOPs测量，不作科研优劣结论。

[原生best](https://github.com/yybinaaa/detr1/blob/8590f6d44a6dacca388f60786b7a5a67c8851ad9/results/runs/dfine_weld/P7_s42/eval/best_metrics.json) | [原生last](https://github.com/yybinaaa/detr1/blob/8590f6d44a6dacca388f60786b7a5a67c8851ad9/results/runs/dfine_weld/P7_s42/eval/last_metrics.json)
本组recorder inspect已核实为complete且errors/warnings均空；其planned_epochs衍生字段等于实际N，本报告另列120上限。

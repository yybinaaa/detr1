# P4 seed42 第三轮交付

计划上限 **120轮**，patience **20**；实际完成 **84轮**，最佳为第 **64轮**。
训练和 best/last 正式评估均真实RC0，独立验证通过。正式指标来自重载权重后的349张验证图；训练曲线值单独保留。

| 权重 | AP50:95 (%) | AP50 (%) | AP75 (%) | checkpoint轮次 |
|---|---:|---:|---:|---:|
| best | 50.07905285 | 70.40562470 | 47.32193023 | 64 |
| last | 49.64931677 | 70.40726485 | 46.97669542 | 84 |

| 权重 | overlap | porosity | slag | spatter | undercut | weld |
|---|---:|---:|---:|---:|---:|---:|
| best | 53.53648573 | 14.52407371 | 28.89242315 | 13.63836248 | 95.21780814 | 94.66516393 |
| last | 51.85419261 | 14.42933550 | 28.40773026 | 13.64062853 | 95.57485423 | 93.98915947 |

六类表为AP50:95百分数；weld为合格焊缝，undercut为咬边。CSV/JSON保留未舍入比例，原输出未提供的逐类AP75不补造。

| 同seed42基线best | AP50:95 (%) | AP50 (%) | AP75 (%) | best轮 | 当前best差值(pp) |
|---|---:|---:|---:|---:|---:|
| D1 | 49.57449287 | 69.62928233 | 48.10535647 | 32 | 0.5045599870986128 |
| A6 | 49.71357677 | 71.10634889 | 47.15575351 | 59 | 0.36547608747882765 |

## 实际命令与资源

```text
cd /tmp/detr1_issue59_round3
bash dfine_weld/run.sh train P4 --seed 42
```
train：实际命令耗时 9563.246318461956 s；RC0；validation RC0。

```text
cd /tmp/detr1_issue59_round3
bash dfine_weld/run.sh evaluate P4 --seed 42 --weights best
```
best：实际命令耗时 26.19525347300805 s；RC0；validation RC0。

```text
cd /tmp/detr1_issue59_round3
bash dfine_weld/run.sh evaluate P4 --seed 42 --weights last
```
last：实际命令耗时 26.20353224198334 s；RC0；validation RC0。

训练日志PyTorch allocated峰值：15461 MiB。
三阶段整卡每2秒采样峰值下界：19076 MiB；这是整卡占用采样下界，不是精确trainer allocated峰值。命令总耗时不含CPU验证及发布等待。

## 来源、核对与限制

训练源码固定为 [96b6a4ed9cd10f4990de1ec70a59997386e51b79](https://github.com/yybinaaa/detr1/commit/96b6a4ed9cd10f4990de1ec70a59997386e51b79)，cwd=/tmp/detr1_issue59_round3。
归档在独立P：/tmp/detr1_issue59_publish_20261020；原生归档提交 [5ee905028fdc758b4e46a644f8a95a8d58565694](https://github.com/yybinaaa/detr1/commit/5ee905028fdc758b4e46a644f8a95a8d58565694)。
autogit_manifest.code_commit 是本组归档前P HEAD c2f28f7dbb354161349ad8b921d0d24b722f3733，与执行源码CODE含义不同。后续index实际提交在交付index_record中记录，不能自引用其自身commit。

同一349图上选best并正式报告；单seed42，实际停止轮数84，计划上限120。未做独立测试集、显著性、速度/FLOPs测量，不作科研优劣结论。

[原生best](https://github.com/yybinaaa/detr1/blob/5ee905028fdc758b4e46a644f8a95a8d58565694/results/runs/dfine_weld/P4_s42/eval/best_metrics.json) | [原生last](https://github.com/yybinaaa/detr1/blob/5ee905028fdc758b4e46a644f8a95a8d58565694/results/runs/dfine_weld/P4_s42/eval/last_metrics.json)
本组recorder inspect已核实为complete且errors/warnings均空；其planned_epochs衍生字段等于实际N，本报告另列120上限。

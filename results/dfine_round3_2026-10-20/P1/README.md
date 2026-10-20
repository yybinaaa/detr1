# P1 seed42 第三轮交付

计划上限 **120轮**，patience **20**；实际完成 **92轮**，最佳为第 **72轮**。
训练和 best/last 正式评估均真实RC0，独立验证通过。正式指标来自重载权重后的349张验证图；训练曲线值单独保留。

| 权重 | AP50:95 (%) | AP50 (%) | AP75 (%) | checkpoint轮次 |
|---|---:|---:|---:|---:|
| best | 49.29067105 | 68.71906252 | 47.91968008 | 72 |
| last | 49.11760518 | 68.47364312 | 47.08951008 | 92 |

| 权重 | overlap | porosity | slag | spatter | undercut | weld |
|---|---:|---:|---:|---:|---:|---:|
| best | 53.29043601 | 14.02106410 | 30.17585566 | 10.38095235 | 94.06670096 | 93.80901719 |
| last | 52.92739949 | 14.00979635 | 29.75711304 | 9.91173960 | 94.15939168 | 93.94019094 |

六类表为AP50:95百分数；weld为合格焊缝，undercut为咬边。CSV/JSON保留未舍入比例，原输出未提供的逐类AP75不补造。

| 同seed42基线best | AP50:95 (%) | AP50 (%) | AP75 (%) | best轮 | 当前best差值(pp) |
|---|---:|---:|---:|---:|---:|
| D1 | 49.57449287 | 69.62928233 | 48.10535647 | 32 | -0.2838218211785648 |
| A6 | 49.71357677 | 71.10634889 | 47.15575351 | 59 | -0.42290572079835 |

## 实际命令与资源

```text
cd /tmp/detr1_issue59_round3
bash dfine_weld/run.sh train P1 --seed 42
```
train：实际命令耗时 10467.83015910699 s；RC0；validation RC0。

```text
cd /tmp/detr1_issue59_round3
bash dfine_weld/run.sh evaluate P1 --seed 42 --weights best
```
best：实际命令耗时 26.196144203073345 s；RC0；validation RC0。

```text
cd /tmp/detr1_issue59_round3
bash dfine_weld/run.sh evaluate P1 --seed 42 --weights last
```
last：实际命令耗时 26.202858527074568 s；RC0；validation RC0。

训练日志PyTorch allocated峰值：15461 MiB。
三阶段整卡每2秒采样峰值下界：19074 MiB；这是整卡占用采样下界，不是精确trainer allocated峰值。命令总耗时不含CPU验证及发布等待。

## 来源、核对与限制

训练源码固定为 [96b6a4ed9cd10f4990de1ec70a59997386e51b79](https://github.com/yybinaaa/detr1/commit/96b6a4ed9cd10f4990de1ec70a59997386e51b79)，cwd=/tmp/detr1_issue59_round3。
归档在独立P：/tmp/detr1_issue59_publish_20261020；原生归档提交 [d51521e6386df07bce89a7947b5f101fe9efe814](https://github.com/yybinaaa/detr1/commit/d51521e6386df07bce89a7947b5f101fe9efe814)。
autogit_manifest.code_commit 是本组归档前P HEAD 96b6a4ed9cd10f4990de1ec70a59997386e51b79，与执行源码CODE含义不同。后续index实际提交在交付index_record中记录，不能自引用其自身commit。

同一349图上选best并正式报告；单seed42，实际停止轮数92，计划上限120。未做独立测试集、显著性、速度/FLOPs测量，不作科研优劣结论。

[原生best](https://github.com/yybinaaa/detr1/blob/d51521e6386df07bce89a7947b5f101fe9efe814/results/runs/dfine_weld/P1_s42/eval/best_metrics.json) | [原生last](https://github.com/yybinaaa/detr1/blob/d51521e6386df07bce89a7947b5f101fe9efe814/results/runs/dfine_weld/P1_s42/eval/last_metrics.json)
本组recorder inspect已核实为complete且errors/warnings均空；其planned_epochs衍生字段等于实际N，本报告另列120上限。

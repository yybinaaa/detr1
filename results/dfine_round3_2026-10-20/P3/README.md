# P3 seed42 第三轮交付

计划上限 **120轮**，patience **20**；实际完成 **62轮**，最佳为第 **42轮**。
训练和 best/last 正式评估均真实RC0，独立验证通过。正式指标来自重载权重后的349张验证图；训练曲线值单独保留。

| 权重 | AP50:95 (%) | AP50 (%) | AP75 (%) | checkpoint轮次 |
|---|---:|---:|---:|---:|
| best | 49.59209066 | 69.36460754 | 49.07906155 | 42 |
| last | 49.02568479 | 68.49230635 | 47.91364262 | 62 |

| 权重 | overlap | porosity | slag | spatter | undercut | weld |
|---|---:|---:|---:|---:|---:|---:|
| best | 53.93735213 | 13.69857603 | 29.83481363 | 10.47791137 | 94.38567002 | 95.21822078 |
| last | 50.86538897 | 14.14956654 | 29.18136411 | 10.25505967 | 94.42177203 | 95.28095743 |

六类表为AP50:95百分数；weld为合格焊缝，undercut为咬边。CSV/JSON保留未舍入比例，原输出未提供的逐类AP75不补造。

| 同seed42基线best | AP50:95 (%) | AP50 (%) | AP75 (%) | best轮 | 当前best差值(pp) |
|---|---:|---:|---:|---:|---:|
| D1 | 49.57449287 | 69.62928233 | 48.10535647 | 32 | 0.01759779175317666 |
| A6 | 49.71357677 | 71.10634889 | 47.15575351 | 59 | -0.12148610786660852 |

## 实际命令与资源

```text
cd /tmp/detr1_issue59_round3
bash dfine_weld/run.sh train P3 --seed 42
```
train：实际命令耗时 7124.856754192966 s；RC0；validation RC0。

```text
cd /tmp/detr1_issue59_round3
bash dfine_weld/run.sh evaluate P3 --seed 42 --weights best
```
best：实际命令耗时 26.20406370400451 s；RC0；validation RC0。

```text
cd /tmp/detr1_issue59_round3
bash dfine_weld/run.sh evaluate P3 --seed 42 --weights last
```
last：实际命令耗时 26.202451643999666 s；RC0；validation RC0。

训练日志PyTorch allocated峰值：15596 MiB。
三阶段整卡每2秒采样峰值下界：18514 MiB；这是整卡占用采样下界，不是精确trainer allocated峰值。命令总耗时不含CPU验证及发布等待。

## 来源、核对与限制

训练源码固定为 [96b6a4ed9cd10f4990de1ec70a59997386e51b79](https://github.com/yybinaaa/detr1/commit/96b6a4ed9cd10f4990de1ec70a59997386e51b79)，cwd=/tmp/detr1_issue59_round3。
归档在独立P：/tmp/detr1_issue59_publish_20261020；原生归档提交 [c17414ddc835aa8eb3716d3f74f0415178152525](https://github.com/yybinaaa/detr1/commit/c17414ddc835aa8eb3716d3f74f0415178152525)。
autogit_manifest.code_commit 是本组归档前P HEAD a2a412d4c54dbde37fbed8a2ed6d4700674f5729，与执行源码CODE含义不同。后续index实际提交在交付index_record中记录，不能自引用其自身commit。

同一349图上选best并正式报告；单seed42，实际停止轮数62，计划上限120。未做独立测试集、显著性、速度/FLOPs测量，不作科研优劣结论。

[原生best](https://github.com/yybinaaa/detr1/blob/c17414ddc835aa8eb3716d3f74f0415178152525/results/runs/dfine_weld/P3_s42/eval/best_metrics.json) | [原生last](https://github.com/yybinaaa/detr1/blob/c17414ddc835aa8eb3716d3f74f0415178152525/results/runs/dfine_weld/P3_s42/eval/last_metrics.json)
本组recorder inspect已核实为complete且errors/warnings均空；其planned_epochs衍生字段等于实际N，本报告另列120上限。

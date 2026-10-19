# Issue #64：高分背景误检位置与飞溅拼图

## 执行评估

直接执行。使用最新 main `3edef3bc99a45e7ddd6a50d1be024248f150d3e9`，在独立临时克隆 `/tmp/detr1_issue_fp_tiles` 只读 D2、D1 与 A6 seed42/43/44 的既有best预测，不训练、不重新推理。执行时无GPU计算进程。

五组EMA及checkpoint轮次40/32/59/76/114、同349个唯一验证ID、预测SHA与#62一致，验证原图349张均存在；冻结划分及标注SHA核验通过。

## 实际执行

```bash
export DETR_ROOT=/home/seu/Desktop/detr AUTOGIT=0 AUTOGIT_PUSH=0 PYTHONUNBUFFERED=1
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2
export SKIP_ENV=1 DETR_PYTHON=/home/seu/Desktop/detr/benchmarks/.venv/bin/python
cd /tmp/detr1_issue_fp_tiles
bash rtdetr_vs_yolo26/run.sh score-ranking --pred D2/s42=outputs/dfine_weld/D2_s42/eval/best_predictions.json --pred D1/s42=outputs/dfine_weld/D1_s42/eval/best_predictions.json --pred R50/s42=outputs/rtdetr_vs_yolo26/A6_s42/eval/best_predictions.json --pred R50/s43=outputs/rtdetr_vs_yolo26/A6_s43/eval/best_predictions.json --pred R50/s44=outputs/rtdetr_vs_yolo26/A6_s44/eval/best_predictions.json --output /home/seu/Desktop/detr/outputs/dfine_weld/summary/score_ranking_fp_best
```

辅助进程设置nice=19、ionice idle；stdout/stderr直接写新日志，实际返回码 **RC=0**，日志末尾包含 `SCORE_RANKING_DONE`；统计 43.152217秒，子进程最大RSS 448780 KiB。GPU compute apps前后均为空。

## 与 #62 的15行核对

```text
D2/s42 porosity OK {'bg_inside': 144, 'bg_outside': 12334} {'bg_inside': 5, 'bg_outside': 56}
D2/s42 slag OK {'bg_inside': 48, 'bg_outside': 13001} {'bg_inside': 2, 'bg_outside': 29}
D2/s42 spatter OK {'bg_inside': 205, 'bg_outside': 10164} {'bg_inside': 10, 'bg_outside': 84}
D1/s42 porosity OK {'bg_inside': 147, 'bg_outside': 10223} {'bg_inside': 5, 'bg_outside': 46}
D1/s42 slag OK {'bg_inside': 48, 'bg_outside': 16042} {'bg_inside': 1, 'bg_outside': 30}
D1/s42 spatter OK {'bg_inside': 194, 'bg_outside': 11761} {'bg_inside': 13, 'bg_outside': 95}
R50/s42 porosity OK {'bg_inside': 144, 'bg_outside': 11207} {'bg_inside': 4, 'bg_outside': 46}
R50/s42 slag OK {'bg_inside': 85, 'bg_outside': 20690} {'bg_inside': 1, 'bg_outside': 33}
R50/s42 spatter OK {'bg_inside': 162, 'bg_outside': 15017} {'bg_inside': 11, 'bg_outside': 70}
R50/s43 porosity OK {'bg_inside': 156, 'bg_outside': 8108} {'bg_inside': 7, 'bg_outside': 51}
R50/s43 slag OK {'bg_inside': 54, 'bg_outside': 17610} {'bg_inside': 1, 'bg_outside': 25}
R50/s43 spatter OK {'bg_inside': 177, 'bg_outside': 9834} {'bg_inside': 11, 'bg_outside': 68}
R50/s44 porosity OK {'bg_inside': 161, 'bg_outside': 14855} {'bg_inside': 3, 'bg_outside': 47}
R50/s44 slag OK {'bg_inside': 64, 'bg_outside': 16980} {'bg_inside': 1, 'bg_outside': 31}
R50/s44 spatter OK {'bg_inside': 135, 'bg_outside': 9491} {'bg_inside': 2, 'bg_outside': 40}
```

以上15项的原AP50、n_det、n_tp、FP类型计数、高于TP中位数计数均完全一致；原各类移除FP后的AP50绝对差<1e-12。两种背景位置计数之和等于背景误检总数，高于TP中位数的两部分也与旧总数一致。所有其他旧字段完全一致；`gt_ranks.csv`与旧归档逐字节SHA相同。

## 飞溅：背景误检按位置拆分

背景误检按位置拆分（“在同类标注框内”= 检测框面积的 ≥ 70% 落在某个同类标注框里，例如飞溅团里只框住几个点的小框）：个数（分数高于 TP 中位数的个数）与去掉后的 AP50 变化。

| 运行 | 背景·在同类标注框内 | 背景·其他 | 去掉背景·在同类标注框内 | 去掉背景·其他 |
|---|---|---|---|---|
| D2/s42 | 205 (10) | 10164 (84) | +3.00 | +7.78 |
| D1/s42 | 194 (13) | 11761 (95) | +2.97 | +6.55 |
| R50/s42 | 162 (11) | 15017 (70) | +1.02 | +8.22 |
| R50/s43 | 177 (11) | 9834 (68) | +0.96 | +7.37 |
| R50/s44 | 135 (2) | 9491 (40) | +0.84 | +6.55 |

表中AP50变化为百分点；括号是分数高于该运行TP中位数的个数。“在同类标注框内”为检测框至少70%面积位于某个同类GT内。“其他”仍可能含未标注的飞溅和真实背景，当前几何拆分不将两者自动判为同一原因。

## 交付与验收

- 归档目录：`results/dfine_weld_fp_tiles_2026-10-19`。
- `top_fps.csv` 共3000条，每运行/类别最多200个误检，已核对分数降序和唯一排序位置。
- `score_ranking.md/json`、`gt_ranks.csv`、`top_fps.csv`、5张飞溅拼图及日志完整；每张48格，5张均通过PNG解码核验。
- 原训练目录未执行任何Git操作，原Git元数据、预测、已有指标/权重、#62统计与冻结数据前后SHA不变；未改写历史归档或新增results/runs目录。
- 本项无新训练/统一评估运行，按issue要求不执行record_experiment.py inspect；核对记录为 `provenance/validation.json`。

## 文件

- [完整分数排序报告](score_ranking/score_ranking.md)
- [未舍入统计JSON](score_ranking/score_ranking.json)
- [误检位置CSV](score_ranking/top_fps.csv)
- [逐GT排名CSV](score_ranking/gt_ranks.csv)
- [D2/s42/spatter背景误检拼图](score_ranking/tiles/D2_s42/spatter_top_bg.png)
- [D1/s42/spatter背景误检拼图](score_ranking/tiles/D1_s42/spatter_top_bg.png)
- [R50/s42/spatter背景误检拼图](score_ranking/tiles/R50_s42/spatter_top_bg.png)
- [R50/s43/spatter背景误检拼图](score_ranking/tiles/R50_s43/spatter_top_bg.png)
- [R50/s44/spatter背景误检拼图](score_ranking/tiles/R50_s44/spatter_top_bg.png)

## 异常与建议

辅助预检第一次抄写A6_s44预期SHA时多写一位，输入实际与#62完全相同；仅修正辅助预检并加64字符长度检查。该次在统计启动前退出，旧状态和日志已保留，没有修改实验脚本或数据。正式统计一次成功。

去掉某类FP后的AP50为事后诊断量，不代表已经获得的模型提升；拼图用于进一步核查标注粒度、漏标与真实背景，不自动修改标注。

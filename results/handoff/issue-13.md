# issue #13 任务交接

评估结论：直接执行。issue已明确披露配置变化；源码前置SHA一致且GPU空闲，无重大异议。按每组train后last/best评估的顺序执行。

## 实际命令

```bash
cd /tmp/detr1_issue13_20261008
export DETR_ROOT=/home/seu/Desktop/detr AUTOGIT=0 AUTOGIT_PUSH=0 PYTHONUNBUFFERED=1
bash rtdetr_vs_yolo26/run.sh train A4 --seed 43 --batch-size 6 --epochs 300 --output outputs/rtdetr_vs_yolo26/diagnostics/A4_b6_e300_s43
bash rtdetr_vs_yolo26/run.sh evaluate A4 --run outputs/rtdetr_vs_yolo26/diagnostics/A4_b6_e300_s43
bash rtdetr_vs_yolo26/run.sh evaluate A4 --run outputs/rtdetr_vs_yolo26/diagnostics/A4_b6_e300_s43 --weights best
bash rtdetr_vs_yolo26/run.sh train A4 --seed 44 --batch-size 6 --epochs 300 --output outputs/rtdetr_vs_yolo26/diagnostics/A4_b6_e300_s44
bash rtdetr_vs_yolo26/run.sh evaluate A4 --run outputs/rtdetr_vs_yolo26/diagnostics/A4_b6_e300_s44
bash rtdetr_vs_yolo26/run.sh evaluate A4 --run outputs/rtdetr_vs_yolo26/diagnostics/A4_b6_e300_s44 --weights best
bash rtdetr_vs_yolo26/run.sh train A3 --seed 43 --batch-size 6 --epochs 300 --output outputs/rtdetr_vs_yolo26/diagnostics/A3_b6_e300_s43
bash rtdetr_vs_yolo26/run.sh evaluate A3 --run outputs/rtdetr_vs_yolo26/diagnostics/A3_b6_e300_s43
bash rtdetr_vs_yolo26/run.sh evaluate A3 --run outputs/rtdetr_vs_yolo26/diagnostics/A3_b6_e300_s43 --weights best
bash rtdetr_vs_yolo26/run.sh train A3 --seed 44 --batch-size 6 --epochs 300 --output outputs/rtdetr_vs_yolo26/diagnostics/A3_b6_e300_s44
bash rtdetr_vs_yolo26/run.sh evaluate A3 --run outputs/rtdetr_vs_yolo26/diagnostics/A3_b6_e300_s44
bash rtdetr_vs_yolo26/run.sh evaluate A3 --run outputs/rtdetr_vs_yolo26/diagnostics/A3_b6_e300_s44 --weights best
```

## 结果摘要

完成时间：2026-10-09T04:57:54.779098+08:00。issue #13；代码 `c758a630260ccca11d31f741a031e219f78d8dcb`。

四组新训练全部300轮、8次统一评估退出码均为0。总耗时19.986小时。完整性核验通过，**收敛验收未全部通过**：A4 seed44最后20轮波动超标；已有A4 seed42也超标。

## 三种子总体结果

以下单位为%，标准差为样本标准差(ddof=1)，seeds42/43/44；last为主，best为参考。

| 模型 | 权重 | mAP50-95 | mAP50 | AR100 | AR50_100 |
|---|---|---:|---:|---:|---:|
| yolo26l | last | 39.32 ± 8.85 | 66.13 ± 3.37 | 51.85 ± 7.30 | 82.85 ± 4.48 |
| yolo26l | best | 39.60 ± 8.80 | 66.05 ± 4.32 | 52.21 ± 7.75 | 82.84 ± 5.62 |
| yolo26n | last | 44.69 ± 0.63 | 69.19 ± 0.14 | 56.94 ± 0.43 | 87.15 ± 0.76 |
| yolo26n | best | 45.14 ± 0.67 | 69.44 ± 0.31 | 58.44 ± 0.49 | 88.34 ± 0.33 |

YOLO26-n的last均值高于l约5.37百分点，且种子波动较小；l的seed44显著下降，不能仅凭seed42认定l优于n。建议后续单独诊断l seed44，未经授权不追加训练。

## 每个种子的统一评估

| 运行 | 权重 | AP50-95 | AP50 | AR100 | AR50_100 |
|---|---|---:|---:|---:|---:|
| A4_b6_e300_s42 | last | 45.0089 | 68.6075 | 56.4887 | 85.8659 |
| A4_b6_e300_s42 | best | 45.3769 | 68.8496 | 57.2816 | 86.5167 |
| A4_b6_e300_s43 | last | 43.8258 | 67.5041 | 55.6358 | 84.9853 |
| A4_b6_e300_s43 | best | 43.9417 | 68.2226 | 56.0542 | 85.6346 |
| A4_b6_e300_s44 | last | 29.1258 | 62.2925 | 43.4332 | 77.7019 |
| A4_b6_e300_s44 | best | 29.4700 | 61.0778 | 43.2892 | 76.3746 |
| A3_b6_e300_s42 | last | 45.3126 | 69.0306 | 57.4263 | 86.8136 |
| A3_b6_e300_s42 | best | 45.7882 | 69.7868 | 58.9991 | 88.1448 |
| A3_b6_e300_s43 | last | 44.7003 | 69.2432 | 56.7546 | 86.6077 |
| A3_b6_e300_s43 | best | 45.1831 | 69.1985 | 58.2020 | 88.1530 |
| A3_b6_e300_s44 | last | 44.0440 | 69.2951 | 56.6337 | 88.0223 |
| A3_b6_e300_s44 | best | 44.4526 | 69.3270 | 58.1115 | 88.7175 |

## 收敛检查

Ultralytics原生训练曲线，单位为百分点。最后20轮极差max-min≤0.3、OLS拟合升幅(slope×19)≤0.15；负升幅不截断。原生曲线与统一COCO评估不同，不能混用。

| 运行 | 极差 | 拟合升幅 | 达标 |
|---|---:|---:|---|
| A4_b6_e300_s42 | 0.3510 | -0.2697 | 否 |
| A4_b6_e300_s43 | 0.2210 | -0.0297 | 是 |
| A4_b6_e300_s44 | 1.6780 | -1.6756 | 否 |
| A3_b6_e300_s42 | 0.1760 | -0.0546 | 是 |
| A3_b6_e300_s43 | 0.2070 | -0.1588 | 是 |
| A3_b6_e300_s44 | 0.2310 | -0.0147 | 是 |

## 逐类结果与指标口径

- 三种子总体汇总：[overall_metrics.csv](overall_metrics.csv)（4数据行）。
- 六类均值/样本标准差：[per_class_metrics.csv](per_class_metrics.csv)（24数据行，含AP50-95/AP50/AR100/AR50_100）。
- 每个种子的六类完整指标在各run/eval的last_metrics.json与best_metrics.json；seed42原记录引用[历史归档](../yolo_controls_300ep_2026-10-06/README.md)，原字节保持。
- COCO AP和AR的maxDets=100。AR100为IoU0.50:0.05:0.95最大召回率均值，AR50_100为IoU0.50最大召回率，均不是固定置信度Recall。候选conf=0.001、max_det=300，FP32、1280正方形letterbox、batch1。
- 验证集349张、六类；标注SHA256为`d0d14670a74b0e5f8b3e63bc00acc8a37f6275c1ba706734f557c6641e5a11d9`。

## 可比性与限制

YOLO正式配置由200轮改为300轮、物理batch6；l此前物理batch3×累积2改为物理6。RT-DETR仍为120轮。旧200轮结果保留，不能将新旧差异只归因于模型。YOLO26-x本次未跑。best在同一验证集上选择，last为主；三种子仅估计种子波动，未做独立测试集验证。

99项启动检查通过；5个指定源码SHA与seed42一致；冻结数据、初始COCO权重、三个环境及242受保护文件核验通过。未改实验代码/参数/门槛，未安装依赖；字体初始化曾超时，复用同一现有字体缓存后原进程继续，无重启。原训练目录HEAD与3个未推送提交保留。

## 实际命令、耗时与显存

cwd为`/tmp/detr1_issue13_20261008`；DETR_ROOT为原训练根目录；AUTOGIT=0、AUTOGIT_PUSH=0、PYTHONUNBUFFERED=1。每组train→last→best，完整命令与环境覆盖见provenance/verification.json。

| 运行 | 阶段 | RC | 秒 |
|---|---|---:|---:|
| A4_b6_e300_s43 | train | 0 | 25120.61 |
| A4_b6_e300_s43 | last | 0 | 55.28 |
| A4_b6_e300_s43 | best | 0 | 55.14 |
| A4_b6_e300_s44 | train | 0 | 27665.19 |
| A4_b6_e300_s44 | last | 0 | 54.74 |
| A4_b6_e300_s44 | best | 0 | 55.06 |
| A3_b6_e300_s43 | train | 0 | 9428.31 |
| A3_b6_e300_s43 | last | 0 | 51.31 |
| A3_b6_e300_s43 | best | 0 | 51.61 |
| A3_b6_e300_s44 | train | 0 | 9302.99 |
| A3_b6_e300_s44 | last | 0 | 51.59 |
| A3_b6_e300_s44 | best | 0 | 51.83 |

| 运行 | PyTorch峰值allocated MiB | 峰值reserved MiB |
|---|---:|---:|
| A4_b6_e300_s43 | 17850.56 | 20490.00 |
| A4_b6_e300_s44 | 17850.56 | 20490.00 |
| A3_b6_e300_s43 | 5151.61 | 7714.00 |
| A3_b6_e300_s44 | 5151.61 | 7714.00 |

以上是PyTorch内存统计，并非整卡或完整进程NVML峰值。所有阶段RC=0，无训练/评估失败末30行；历史字体下载警告保留在本地完整日志，不上传日志。

## 来源核验

[来源与阶段记录](provenance/verification.json)、[12份指标来源及权重SHA](provenance/run_records.json)、[归档文件SHA256](provenance/file_sha256.json)。不上传权重、预测、数据、日志、虚拟环境或原训练目录未推送提交。

## 原训练目录未推送提交

原目录HEAD、工作区、索引和受保护字节核验保持不动，未pull/rebase/reset/checkout/push，122份旧日志保留。

- `daf048026372dd27d89f7eb9204411ed501c3ba7` docs(quant): 回报v5引擎成功及评估失败
- `3c633e4e8b100bae97cd038649f5d131dd2c3f85` exp(quant): 归档量化汇总表
- `cb2e883595a4e260f8267b387399499e1e98e5ee` exp(quant): 归档 A2_s42 onnxruntime fp32 量化评估结果

## 本轮归档和提交

归档路径：`results/yolo_controls_300ep_2026-10-09`。本任务定向暂存该目录、此交接和CHANGELOG；正常推送后的实际提交哈希另在issue回报及本地publication.json记录，避免在提交自身中制造循环哈希。

## 本轮待发布文件清单

- `CHANGELOG.md`
- `results/handoff/issue-13.md`
- `results/yolo_controls_300ep_2026-10-09/A3_b6_e300_s43/comparison_run.json`
- `results/yolo_controls_300ep_2026-10-09/A3_b6_e300_s43/eval/best_metrics.json`
- `results/yolo_controls_300ep_2026-10-09/A3_b6_e300_s43/eval/last_metrics.json`
- `results/yolo_controls_300ep_2026-10-09/A3_b6_e300_s43/results.csv`
- `results/yolo_controls_300ep_2026-10-09/A3_b6_e300_s44/comparison_run.json`
- `results/yolo_controls_300ep_2026-10-09/A3_b6_e300_s44/eval/best_metrics.json`
- `results/yolo_controls_300ep_2026-10-09/A3_b6_e300_s44/eval/last_metrics.json`
- `results/yolo_controls_300ep_2026-10-09/A3_b6_e300_s44/results.csv`
- `results/yolo_controls_300ep_2026-10-09/A4_b6_e300_s43/comparison_run.json`
- `results/yolo_controls_300ep_2026-10-09/A4_b6_e300_s43/eval/best_metrics.json`
- `results/yolo_controls_300ep_2026-10-09/A4_b6_e300_s43/eval/last_metrics.json`
- `results/yolo_controls_300ep_2026-10-09/A4_b6_e300_s43/results.csv`
- `results/yolo_controls_300ep_2026-10-09/A4_b6_e300_s44/comparison_run.json`
- `results/yolo_controls_300ep_2026-10-09/A4_b6_e300_s44/eval/best_metrics.json`
- `results/yolo_controls_300ep_2026-10-09/A4_b6_e300_s44/eval/last_metrics.json`
- `results/yolo_controls_300ep_2026-10-09/A4_b6_e300_s44/results.csv`
- `results/yolo_controls_300ep_2026-10-09/README.md`
- `results/yolo_controls_300ep_2026-10-09/convergence.json`
- `results/yolo_controls_300ep_2026-10-09/overall_metrics.csv`
- `results/yolo_controls_300ep_2026-10-09/per_class_metrics.csv`
- `results/yolo_controls_300ep_2026-10-09/provenance/file_sha256.json`
- `results/yolo_controls_300ep_2026-10-09/provenance/run_records.json`
- `results/yolo_controls_300ep_2026-10-09/provenance/verification.json`

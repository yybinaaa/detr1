# Issue #137：SQ1-RFS2执行事实回报

执行源码冻结`7677cd605e214b8a09896a721a0c5a14ce027bc7`，按已合并#138及Claude评论6941242427从检查重新执行。旧的两次检查失败证据保留；导入冲突修复后，原生checks真实RC0（321项、1跳过），专项13项实际运行、HookTests通过、0跳过。
仅seed42，SQ1底座，含飞溅图采样因子2；R50/COCO/1280/stretch/batch6、120轮上限/lr_drop100/早停20不变。执行侧未修改训练源码、配方、batch或种子。科学判读和台账由Claude负责。

## 正式best/last与轮次

| 运行 | 权重 | AP50:95 % | AP50 % | AP75 % | overlap % | porosity % | slag % | spatter % | undercut % | weld（合格焊缝） % | 飞溅AP50 % | best轮 | 停止轮 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|A6|best|49.71357677|71.10634889|47.15575351|51.22330964|14.77901960|28.31643434|13.35031612|94.63443311|95.97794780|32.25693392|59|120|
|A6|last|48.72104016|70.43659277|45.00146041|46.60981969|14.53366186|26.58972987|14.13602206|95.09335237|95.36365510|35.51612949|59|120|
|SQ1|best|50.66049388|71.31399323|50.54332113|55.45870399|14.02866598|29.56639105|16.10866527|94.40919561|94.39134137|33.17169759|48|68|
|SQ1|last|50.55745615|71.53903649|49.40303278|54.48789793|14.14502533|29.59154650|16.30329304|94.19205116|94.62492290|33.91953781|48|68|
|SQ1-RFS2|best|49.76922888|70.50280208|48.35042853|55.41963577|12.86674131|28.59478058|13.80614237|93.41825947|94.50981380|30.53982778|36|56|
|SQ1-RFS2|last|48.63409028|70.04225405|45.58922653|51.34194218|13.51279725|28.15177623|11.50069575|93.09838905|94.19894121|29.11949544|36|56|

所有AP来自各运行已有或本次成功生成的eval/best_metrics.json与last_metrics.json；训练期metrics.jsonl不替代正式评估。A6/SQ1没有重训或重新运行正式评估。

| best口径 | 除overlap外五类平均 % | 总体相对SQ1 pp | 飞溅相对SQ1 pp | 总体相对A6 pp | 飞溅相对A6 pp |
|---|---:|---:|---:|---:|---:|
|A6|49.41163019|-0.946917110|-2.758349146|+0.000000000|+0.000000000|
|SQ1|49.70085186|+0.000000000|+0.000000000|+0.946917110|+2.758349146|
|SQ1-RFS2|48.63914751|-0.891264995|-2.302522893|+0.055652115|+0.455826252|

## 采样与每轮步数

正式class_repeat.json的实际内容摘要：

```json
{
  "class_repeat": {
    "spatter": 2.0
  },
  "images": 1865,
  "epoch_length": 1865,
  "images_by_factor": {
    "1": 1717,
    "2": 148
  },
  "expected_draws_per_epoch": {
    "1": 0.9264778936910084,
    "2": 1.8529557873820168
  },
  "share_of_epoch": {
    "1": 0.8529557873820169,
    "2": 0.14704421261798312
  },
  "per_class.spatter": {
    "images": 148,
    "boxes": 478
  }
}
```

第1至56轮每轮均310训练批、1860训练图、349验证图，与SQ1原有步数相同；完整逐轮表见epoch_steps137.csv。
每轮采样池截取1865个索引，DataLoader drop_last后实际训练1860图；不是将每轮训练长度加倍。

## 实际耗时、显存与评分失败

| 阶段 | 原生命令墙钟秒 | 报告耗时秒 | 轮数 | 报告平均秒/轮 | allocated峰MiB | reserved峰MiB | 5秒整卡样本峰MiB | 评分失败事件 | 恢复事件 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|smoke|46.808767|39.188983|2|19.594491|16719.296|17816.000|18756.000|0|0|
|train|7214.216865|7206.727936|56|128.691570|16720.623|17818.000|18756.000|0|0|

已有SQ1冒烟报告SHA256 `645a4766428b2eeed06fd9b3f6a63c72a31f65464527a811c23db2115ddbd451`：allocated峰16726.5712890625MiB，reserved峰17874.0MiB，报告耗时41.303759426024044秒；只读复用，没有重跑。

冒烟2轮、每轮40训练批/20验证图；subset/CLASS_REPEAT/COCO fresh键核验通过，smoke原始输出不归档。秒/轮为真实报告总耗时除完成轮数，含报告统计范围内验证和存盘，不是独立逐轮计时。整卡5秒采样可能漏峰，与allocator/reserved分列。

正式best评估：`{"returncode": 0, "elapsed_seconds": 31.697341462000622, "scorer_failure_events": 0, "scorer_recovered_events": 0}`。
正式last评估：`{"returncode": 0, "elapsed_seconds": 31.704212163997, "scorer_failure_events": 0, "scorer_recovered_events": 0}`。

## 固定0.5工作点的GT误差分解

| 运行 | 类别 | GT | 检对 % | 低分 % | 框不准 % | 完全没框 % | grouped % | 其他 % |
|---|---|---:|---:|---:|---:|---:|---:|---:|
|A6|spatter|130|38.46153846|54.61538462|1.53846154|3.07692308|2.30769231|0.00000000|
|A6|porosity|1636|48.65525672|26.28361858|11.49144254|11.55256724|2.01711491|0.00000000|
|A6|slag|453|64.23841060|29.80132450|3.53200883|1.76600442|0.66225166|0.00000000|
|SQ1|spatter|130|35.38461538|53.07692308|3.07692308|6.92307692|1.53846154|0.00000000|
|SQ1|porosity|1636|45.72127139|28.97310513|11.36919315|11.43031785|2.50611247|0.00000000|
|SQ1|slag|453|60.48565121|34.65783664|2.64900662|2.20750552|0.00000000|0.00000000|
|SQ1-RFS2|spatter|130|41.53846154|48.46153846|2.30769231|4.61538462|3.07692308|0.00000000|
|SQ1-RFS2|porosity|1636|42.48166259|31.78484108|9.96332518|13.69193154|2.07823961|0.00000000|
|SQ1-RFS2|slag|453|62.91390728|31.56732892|2.86975717|2.42825607|0.22075055|0.00000000|

表中四种原因沿用原生tp/low_score/loc/missed定义；grouped及其他单列，避免重新分配原始归类。

| 飞溅det，conf≥0.5 | TP | 重复dup | 框不准loc | 背景bg | grouped | 其他 |
|---|---:|---:|---:|---:|---:|---:|
|A6|50|1|43|49|5|0|
|SQ1|46|2|28|35|4|0|
|SQ1-RFS2|54|3|38|35|2|0|

## 原生oracle-ap的飞溅上限与关联分数

| 运行 | 原始飞溅AP % | 只修分数增益pp | 只修框增益pp | 关联框分数中位 | official_check | max_abs_diff |
|---|---:|---:|---:|---:|---|---:|
|SQ1|16.10866527|+27.848159719|+5.717790407|0.246687621|ok|0|
|SQ1-RFS2|13.80614237|+28.414946425|+6.391755920|0.199437439|ok|0|

只修分数采用正文与#131相同的score_cls；只修框采用box。它们是对既有框的oracle上限，不是实际可部署收益；完整表见oracle_ap/oracle_ap.md。

## 输入保护、CPU与单次内核查询

实际CPUS=`0,1,2,3,4,5,6,7,8,9,10,11,12,13,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31`；原生taskset -pc输出：

```text
pid <controller> 的当前亲和力列表：0-13,16-31
```

本队列仅执行一次只读内核查询，公开摘要剔除机器名、PID和连接信息：`{"query_count": 1, "returncode": 0, "matched_lines": 0, "events": [], "returned_no_entries": true}`。
查询返回No entries，未取得本时段日志条目；这不构成已证明没有内核错误。
原有12380个outputs/weights/data/split/Git元数据文件的身份stat与已记录SHA核对通过；未在原训练目录执行Git，未覆盖既有A6/SQ1或其他模型权重、预测与结果。执行源码保持冻结、干净。
旧检查失败及修复过程见issue #137评论6941107103和6941242427；旧证据只读保留，不屏蔽失败测试。

## 归档核验与实际命令

正式run已正常推送并canonical读回：`da4191b10686b21e1f2f2c7222dd7e8d886f23a7`；`research_index/records/SQ1-RFS2_s42.json`的inspect状态complete，catalog已更新。执行代码SOURCE与发布commit分别记录。
原生autogit不提交检查点、原始预测、数据、环境或凭据；冒烟目录不归档。训练后诊断的最终提交由发布回执记录。

`checks`：

```text
["taskset", "-c", "0,1,2,3,4,5,6,7,8,9,10,11,12,13,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31", "bash", "-c", "set -euo pipefail; source \"$1\"; shift; export CUDA_VISIBLE_DEVICES=\"\" OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2; export SKIP_ENV=1; exec \"$@\"", "issue137_env", "/home/seu/Desktop/detr/benchmarks/weld_only/env.sh", "bash", "/tmp/detr1_issue137_source_20261117_v3/rtdetr_vs_yolo26/run.sh", "checks"]
```

`class_repeat_tests`：

```text
["taskset", "-c", "0,1,2,3,4,5,6,7,8,9,10,11,12,13,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31", "bash", "-c", "set -euo pipefail; source \"$1\"; shift; export CUDA_VISIBLE_DEVICES=\"\" OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2; export SKIP_ENV=1; exec \"$@\"", "issue137_env", "/home/seu/Desktop/detr/benchmarks/weld_only/env.sh", "/home/seu/Desktop/detr/benchmarks/.venv/bin/python", "-m", "unittest", "-v", "rtdetr_vs_yolo26.tests.test_class_repeat"]
```

`SQ1-RFS2_smoke`：

```text
["taskset", "-c", "0,1,2,3,4,5,6,7,8,9,10,11,12,13,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31", "bash", "-c", "set -euo pipefail; source \"$1\"; shift; unset CUDA_VISIBLE_DEVICES OMP_NUM_THREADS MKL_NUM_THREADS OPENBLAS_NUM_THREADS NUMEXPR_NUM_THREADS VECLIB_MAXIMUM_THREADS; export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4; export SKIP_ENV=1; exec \"$@\"", "issue137_env", "/home/seu/Desktop/detr/benchmarks/weld_only/env.sh", "bash", "/tmp/detr1_issue137_source_20261117_v3/rtdetr_vs_yolo26/run.sh", "train", "SQ1-RFS2", "--seed", "42", "--epochs", "2", "--lr-drop", "1", "--max-train-batches", "40", "--max-val-images", "20", "--output", "/home/seu/Desktop/detr/outputs/rtdetr_vs_yolo26/smoke/sq1_rfs2_20261117_151027/SQ1-RFS2_s42"]
```

`SQ1-RFS2_train`：

```text
["taskset", "-c", "0,1,2,3,4,5,6,7,8,9,10,11,12,13,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31", "bash", "-c", "set -euo pipefail; source \"$1\"; shift; unset CUDA_VISIBLE_DEVICES OMP_NUM_THREADS MKL_NUM_THREADS OPENBLAS_NUM_THREADS NUMEXPR_NUM_THREADS VECLIB_MAXIMUM_THREADS; export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4; export SKIP_ENV=1; exec \"$@\"", "issue137_env", "/home/seu/Desktop/detr/benchmarks/weld_only/env.sh", "bash", "/tmp/detr1_issue137_source_20261117_v3/rtdetr_vs_yolo26/run.sh", "train", "SQ1-RFS2", "--seed", "42"]
```

`SQ1-RFS2_best`：

```text
["taskset", "-c", "0,1,2,3,4,5,6,7,8,9,10,11,12,13,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31", "bash", "-c", "set -euo pipefail; source \"$1\"; shift; unset CUDA_VISIBLE_DEVICES OMP_NUM_THREADS MKL_NUM_THREADS OPENBLAS_NUM_THREADS NUMEXPR_NUM_THREADS VECLIB_MAXIMUM_THREADS; export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4; export SKIP_ENV=1; exec \"$@\"", "issue137_env", "/home/seu/Desktop/detr/benchmarks/weld_only/env.sh", "bash", "/tmp/detr1_issue137_source_20261117_v3/rtdetr_vs_yolo26/run.sh", "evaluate", "SQ1-RFS2", "--seed", "42", "--weights", "best"]
```

`SQ1-RFS2_last`：

```text
["taskset", "-c", "0,1,2,3,4,5,6,7,8,9,10,11,12,13,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31", "bash", "-c", "set -euo pipefail; source \"$1\"; shift; unset CUDA_VISIBLE_DEVICES OMP_NUM_THREADS MKL_NUM_THREADS OPENBLAS_NUM_THREADS NUMEXPR_NUM_THREADS VECLIB_MAXIMUM_THREADS; export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4; export SKIP_ENV=1; exec \"$@\"", "issue137_env", "/home/seu/Desktop/detr/benchmarks/weld_only/env.sh", "bash", "/tmp/detr1_issue137_source_20261117_v3/rtdetr_vs_yolo26/run.sh", "evaluate", "SQ1-RFS2", "--seed", "42", "--weights", "last"]
```

`followup_errors`：

```text
["taskset", "-c", "0,1,2,3,4,5,6,7,8,9,10,11,12,13,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31", "bash", "-c", "set -euo pipefail; source \"$1\"; shift; export CUDA_VISIBLE_DEVICES=\"\" OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2; export SKIP_ENV=1; exec \"$@\"", "issue137_env", "/home/seu/Desktop/detr/benchmarks/weld_only/env.sh", "bash", "/tmp/detr1_issue137_source_20261117_v3/rtdetr_vs_yolo26/run.sh", "error-breakdown", "--output", "/home/seu/Desktop/detr/outputs/rtdetr_vs_yolo26/sq1_rfs2_followup_20261117_151027/error_breakdown", "--conf", "0.5", "--pred", "A6/s42=/home/seu/Desktop/detr/outputs/rtdetr_vs_yolo26/A6_s42/eval/best_predictions.json", "--pred", "SQ1/s42=/home/seu/Desktop/detr/outputs/rtdetr_vs_yolo26/SQ1_s42/eval/best_predictions.json", "--pred", "SQ1-RFS2/s42=/home/seu/Desktop/detr/outputs/rtdetr_vs_yolo26/SQ1-RFS2_s42/eval/best_predictions.json"]
```

`followup_oracle`：

```text
["taskset", "-c", "0,1,2,3,4,5,6,7,8,9,10,11,12,13,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31", "bash", "-c", "set -euo pipefail; source \"$1\"; shift; export CUDA_VISIBLE_DEVICES=\"\" OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2; export SKIP_ENV=1; exec \"$@\"", "issue137_env", "/home/seu/Desktop/detr/benchmarks/weld_only/env.sh", "bash", "-c", "export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1; exec \"$@\"", "issue137_oracle", "/usr/bin/time", "-v", "nice", "-n", "19", "bash", "/tmp/detr1_issue137_source_20261117_v3/rtdetr_vs_yolo26/run.sh", "oracle-ap", "--output", "/home/seu/Desktop/detr/outputs/rtdetr_vs_yolo26/sq1_rfs2_followup_20261117_151027/oracle_ap", "--pred", "SQ1=SQ1:42", "--pred", "SQ1-RFS2=SQ1-RFS2:42", "--weights", "best"]
```


原生诊断归档：`results/rtdetr_vs_yolo26_sq1_rfs2_followup_2026-11-17`；结果提交：`bcf4fa08b8f2779ea28d36c789f0cc4484c82c7c`。
正式运行与recorder已发布：`da4191b10686b21e1f2f2c7222dd7e8d886f23a7`，record状态complete。

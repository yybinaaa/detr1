# issue #7 v6 执行交接

日期：2026-10-08（北京时间）。评估结论：任务合理，已执行；14/14 个 TensorRT 后端评估及七运行量化表均 RC=0。
执行完成不代表 INT8 精度全部可接受：部分 YOLO INT8 的 AP 明显下降。以下为实测结果，不将 ONNX FP32 gate passed 解释为 INT8 精度验收。

## 代码、环境与执行范围

代码提交：fadc30135df2b569cc6cdf0b84644e5049e07d90（PR #12 已合并）。临时克隆：/tmp/detr1_issue7_v6_20261007.
原训练目录 git pull --ff-only origin main 因分叉不能快进，RC=128；原 HEAD daf048026372dd27d89f7eb9204411ed501c3ba7、工作区、索引与文件均保持。没有删除、reset、rebase 或推送原仓库提交。
临时克隆的 benchmarks/.venv、benchmarks/weld_only/.venv_yolo、benchmarks/weld_only/.venv_quant、rtdetr_vs_yolo26/split 为指向原目录同名位置的软链接，仅通过 .git/info/exclude 排除，未提交。
DETR_ROOT=/home/seu/Desktop/detr；AUTOGIT=0、AUTOGIT_PUSH=0，避免整目录自动归档旧训练日志。完成后仅按本文文件清单归档并正常推送临时克隆 main。
复用全部14个现有引擎，没有重新构建、校准、导出或修改训练参数。三个环境 freeze、276项文件 SHA、14个 best/参考指标、14个引擎、7个 ONNX、split/calibration 及原待推送文件全部保持。99项代码检查通过。
原量化环境已在 v5 仅升级三个 TensorRT 包至10.13.3.9；v6没有安装或升级依赖。两个训练环境未变。
同一冻结训练集500张校准图、同一349张验证集和同一标注 SHA；逐类六类指标在对应 metrics JSON 中。
ONNX FP32 gate：仅 A2 AP 容差0.002（0.2百分点），其余0.001；AR0.002、单类0.01。v6没有放宽门槛，该协议独立于原多seed的0.0001协议。

## 各后端实测结果

AP以百分比表示，差值为相对各 run 原 best PyTorch FP32 的百分点差。RTX 4090 的实测结果不能当作 Jetson 的性能。纯执行延迟采用50次预热、300次同步测量、batch1；不包含 transfer/E2E。完整转移与端到端延迟分别在 latency JSON 的 transfer_inclusive_ms / end_to_end_ms 中。

|运行|精度|AP50-95 %|AP50 %|ΔAP50-95 pp|ΔAP50 pp|纯执行均值 ms|P95 ms|engine MiB|非INT8/总层|纯执行NVML峰值 MiB|
|---|---|---:|---:|---:|---:|---:|---:|---:|---|---:|
|A6_s42|fp16|49.401463|70.806356|-0.312114|-0.299993|3.674147|3.725466|89.0015|不适用|814.0|
|A6_s42|int8|49.639383|70.910924|-0.074194|-0.195425|2.499382|2.506837|58.3628|181/286|724.0|
|A2_s42|fp16|45.941255|64.698739|-0.272314|-0.222052|1.880741|2.021732|46.0586|不适用|724.0|
|A2_s42|int8|46.364829|65.271214|+0.151260|+0.350423|1.444699|1.537055|32.6436|156/231|658.0|
|diagnostics/A4_b6_e300_s42|fp16|45.362469|68.921076|-0.014478|+0.071491|3.352412|3.582086|53.1704|不适用|684.0|
|diagnostics/A4_b6_e300_s42|int8|41.789372|63.691287|-3.587575|-5.158297|2.229825|2.236571|32.6863|46/270|560.0|
|diagnostics/A3_b6_e300_s42|fp16|45.680689|69.764813|-0.107494|-0.022027|0.966557|1.018039|8.9106|不适用|542.0|
|diagnostics/A3_b6_e300_s42|int8|40.112899|59.110333|-5.675284|-10.676507|0.850124|0.878035|8.5538|60/206|468.0|
|A3_s42|fp16|43.877420|68.835644|-0.050388|-0.085101|1.264257|1.303412|8.8961|不适用|540.0|
|A3_s42|int8|36.517296|56.031747|-7.410511|-12.888997|0.801412|0.808296|8.9949|46/197|468.0|
|A4_s42|fp16|43.096299|67.690765|+0.029717|+0.083285|3.341301|3.378460|53.6007|不适用|684.0|
|A4_s42|int8|39.228383|62.451168|-3.838199|-5.156313|2.218758|2.231517|33.1690|46/269|566.0|
|A5_s42|fp16|41.171554|64.248790|+0.003441|+0.189781|6.079554|6.162245|112.3315|不适用|816.0|
|A5_s42|int8|27.773870|42.091568|-13.394244|-21.967441|3.637659|3.812743|62.2117|44/273|630.0|

非INT8层计数为 TensorRT Inspector 中未被统计为 INT8 的全部层，包含形状运算与精度回退；不是仅有浮点计算层，也不是完整模型量化覆盖率。
NVML每5ms采样当前PID在物理GPU上的进程显存，表中是纯执行阶段采样峰值下界，可能漏掉短瞬态；不等于引擎加载增量。PyTorch allocator只统计TRT I/O buffer，不包含engine/context。
没有测量完整模型GFLOPs，不使用局部算子FLOPs冒充完整GFLOPs。验证集也用于原best选择，结果不等于独立测试集泛化性能。

## 实际命令、退出码与耗时

后台总耗时：13.1054分钟。所有v6阶段无失败，失败末30行：无；每阶段原始日志仅本地交付，不上传GitHub。

### A6_s42_fp16_eval

RC=0；耗时=68.674秒。

环境覆盖：DETR_ROOT=/home/seu/Desktop/detr AUTOGIT=0 AUTOGIT_PUSH=0

~~~bash
bash rtdetr_vs_yolo26/run.sh quant-eval A6 --run outputs/rtdetr_vs_yolo26/A6_s42 --backend tensorrt --precision fp16
~~~
日志路径：/home/seu/Desktop/detr/logs/rtdetr_vs_yolo26/quant_v6_20261007/A6_s42_fp16_eval.log

### A6_s42_int8_eval

RC=0；耗时=66.343秒。

环境覆盖：DETR_ROOT=/home/seu/Desktop/detr AUTOGIT=0 AUTOGIT_PUSH=0

~~~bash
bash rtdetr_vs_yolo26/run.sh quant-eval A6 --run outputs/rtdetr_vs_yolo26/A6_s42 --backend tensorrt --precision int8
~~~
日志路径：/home/seu/Desktop/detr/logs/rtdetr_vs_yolo26/quant_v6_20261007/A6_s42_int8_eval.log

### A2_s42_fp16_eval

RC=0；耗时=65.668秒。

环境覆盖：DETR_ROOT=/home/seu/Desktop/detr AUTOGIT=0 AUTOGIT_PUSH=0

~~~bash
bash rtdetr_vs_yolo26/run.sh quant-eval A2 --run outputs/rtdetr_vs_yolo26/A2_s42 --backend tensorrt --precision fp16
~~~
日志路径：/home/seu/Desktop/detr/logs/rtdetr_vs_yolo26/quant_v6_20261007/A2_s42_fp16_eval.log

### A2_s42_int8_eval

RC=0；耗时=65.689秒。

环境覆盖：DETR_ROOT=/home/seu/Desktop/detr AUTOGIT=0 AUTOGIT_PUSH=0

~~~bash
bash rtdetr_vs_yolo26/run.sh quant-eval A2 --run outputs/rtdetr_vs_yolo26/A2_s42 --backend tensorrt --precision int8
~~~
日志路径：/home/seu/Desktop/detr/logs/rtdetr_vs_yolo26/quant_v6_20261007/A2_s42_int8_eval.log

### diagnostics_A4_b6_e300_s42_fp16_eval

RC=0；耗时=48.625秒。

环境覆盖：DETR_ROOT=/home/seu/Desktop/detr AUTOGIT=0 AUTOGIT_PUSH=0

~~~bash
bash rtdetr_vs_yolo26/run.sh quant-eval A4 --run outputs/rtdetr_vs_yolo26/diagnostics/A4_b6_e300_s42 --backend tensorrt --precision fp16
~~~
日志路径：/home/seu/Desktop/detr/logs/rtdetr_vs_yolo26/quant_v6_20261007/diagnostics_A4_b6_e300_s42_fp16_eval.log

### diagnostics_A4_b6_e300_s42_int8_eval

RC=0；耗时=47.764秒。

环境覆盖：DETR_ROOT=/home/seu/Desktop/detr AUTOGIT=0 AUTOGIT_PUSH=0

~~~bash
bash rtdetr_vs_yolo26/run.sh quant-eval A4 --run outputs/rtdetr_vs_yolo26/diagnostics/A4_b6_e300_s42 --backend tensorrt --precision int8
~~~
日志路径：/home/seu/Desktop/detr/logs/rtdetr_vs_yolo26/quant_v6_20261007/diagnostics_A4_b6_e300_s42_int8_eval.log

### diagnostics_A3_b6_e300_s42_fp16_eval

RC=0；耗时=46.145秒。

环境覆盖：DETR_ROOT=/home/seu/Desktop/detr AUTOGIT=0 AUTOGIT_PUSH=0

~~~bash
bash rtdetr_vs_yolo26/run.sh quant-eval A3 --run outputs/rtdetr_vs_yolo26/diagnostics/A3_b6_e300_s42 --backend tensorrt --precision fp16
~~~
日志路径：/home/seu/Desktop/detr/logs/rtdetr_vs_yolo26/quant_v6_20261007/diagnostics_A3_b6_e300_s42_fp16_eval.log

### diagnostics_A3_b6_e300_s42_int8_eval

RC=0；耗时=43.999秒。

环境覆盖：DETR_ROOT=/home/seu/Desktop/detr AUTOGIT=0 AUTOGIT_PUSH=0

~~~bash
bash rtdetr_vs_yolo26/run.sh quant-eval A3 --run outputs/rtdetr_vs_yolo26/diagnostics/A3_b6_e300_s42 --backend tensorrt --precision int8
~~~
日志路径：/home/seu/Desktop/detr/logs/rtdetr_vs_yolo26/quant_v6_20261007/diagnostics_A3_b6_e300_s42_int8_eval.log

### A3_s42_fp16_eval

RC=0；耗时=46.619秒。

环境覆盖：DETR_ROOT=/home/seu/Desktop/detr AUTOGIT=0 AUTOGIT_PUSH=0

~~~bash
bash rtdetr_vs_yolo26/run.sh quant-eval A3 --run outputs/rtdetr_vs_yolo26/A3_s42 --backend tensorrt --precision fp16
~~~
日志路径：/home/seu/Desktop/detr/logs/rtdetr_vs_yolo26/quant_v6_20261007/A3_s42_fp16_eval.log

### A3_s42_int8_eval

RC=0；耗时=44.826秒。

环境覆盖：DETR_ROOT=/home/seu/Desktop/detr AUTOGIT=0 AUTOGIT_PUSH=0

~~~bash
bash rtdetr_vs_yolo26/run.sh quant-eval A3 --run outputs/rtdetr_vs_yolo26/A3_s42 --backend tensorrt --precision int8
~~~
日志路径：/home/seu/Desktop/detr/logs/rtdetr_vs_yolo26/quant_v6_20261007/A3_s42_int8_eval.log

### A4_s42_fp16_eval

RC=0；耗时=48.501秒。

环境覆盖：DETR_ROOT=/home/seu/Desktop/detr AUTOGIT=0 AUTOGIT_PUSH=0

~~~bash
bash rtdetr_vs_yolo26/run.sh quant-eval A4 --run outputs/rtdetr_vs_yolo26/A4_s42 --backend tensorrt --precision fp16
~~~
日志路径：/home/seu/Desktop/detr/logs/rtdetr_vs_yolo26/quant_v6_20261007/A4_s42_fp16_eval.log

### A4_s42_int8_eval

RC=0；耗时=46.483秒。

环境覆盖：DETR_ROOT=/home/seu/Desktop/detr AUTOGIT=0 AUTOGIT_PUSH=0

~~~bash
bash rtdetr_vs_yolo26/run.sh quant-eval A4 --run outputs/rtdetr_vs_yolo26/A4_s42 --backend tensorrt --precision int8
~~~
日志路径：/home/seu/Desktop/detr/logs/rtdetr_vs_yolo26/quant_v6_20261007/A4_s42_int8_eval.log

### A5_s42_fp16_eval

RC=0；耗时=51.013秒。

环境覆盖：DETR_ROOT=/home/seu/Desktop/detr AUTOGIT=0 AUTOGIT_PUSH=0

~~~bash
bash rtdetr_vs_yolo26/run.sh quant-eval A5 --run outputs/rtdetr_vs_yolo26/A5_s42 --backend tensorrt --precision fp16
~~~
日志路径：/home/seu/Desktop/detr/logs/rtdetr_vs_yolo26/quant_v6_20261007/A5_s42_fp16_eval.log

### A5_s42_int8_eval

RC=0；耗时=46.372秒。

环境覆盖：DETR_ROOT=/home/seu/Desktop/detr AUTOGIT=0 AUTOGIT_PUSH=0

~~~bash
bash rtdetr_vs_yolo26/run.sh quant-eval A5 --run outputs/rtdetr_vs_yolo26/A5_s42 --backend tensorrt --precision int8
~~~
日志路径：/home/seu/Desktop/detr/logs/rtdetr_vs_yolo26/quant_v6_20261007/A5_s42_int8_eval.log

### quant_table

RC=0；耗时=0.138秒。

环境覆盖：DETR_ROOT=/home/seu/Desktop/detr AUTOGIT=0 AUTOGIT_PUSH=0

~~~bash
bash rtdetr_vs_yolo26/run.sh quant-table A6_s42 A2_s42 diagnostics/A4_b6_e300_s42 diagnostics/A3_b6_e300_s42 A3_s42 A4_s42 A5_s42
~~~
日志路径：/home/seu/Desktop/detr/logs/rtdetr_vs_yolo26/quant_v6_20261007/quant_table.log

## 原训练仓库保留的3个本地提交及全部携带文件

以下文件仅列出路径供审计，原提交不推送，原文件不删除或改写。

### daf048026372dd27d89f7eb9204411ed501c3ba7 docs(quant): 回报v5引擎成功及评估失败

~~~text
M	CHANGELOG.md
A	results/rtdetr_vs_yolo26_quant_2026-10-07_v5/handoff.md
A	results/rtdetr_vs_yolo26_quant_2026-10-07_v5/quant_table.json
A	results/rtdetr_vs_yolo26_quant_2026-10-07_v5/quant_table.md
A	results/rtdetr_vs_yolo26_quant_2026-10-07_v5/run_records/A2_s42/export.json
A	results/rtdetr_vs_yolo26_quant_2026-10-07_v5/run_records/A2_s42/fp16_build.json
A	results/rtdetr_vs_yolo26_quant_2026-10-07_v5/run_records/A2_s42/fp16_layers.json
A	results/rtdetr_vs_yolo26_quant_2026-10-07_v5/run_records/A2_s42/fp32_verification.json
A	results/rtdetr_vs_yolo26_quant_2026-10-07_v5/run_records/A2_s42/int8_build.json
A	results/rtdetr_vs_yolo26_quant_2026-10-07_v5/run_records/A2_s42/int8_layers.json
A	results/rtdetr_vs_yolo26_quant_2026-10-07_v5/run_records/A2_s42/onnxruntime_fp32_latency.json
A	results/rtdetr_vs_yolo26_quant_2026-10-07_v5/run_records/A2_s42/onnxruntime_fp32_metrics.json
A	results/rtdetr_vs_yolo26_quant_2026-10-07_v5/run_records/A3_b6_e300_s42/export.json
A	results/rtdetr_vs_yolo26_quant_2026-10-07_v5/run_records/A3_b6_e300_s42/fp16_build.json
A	results/rtdetr_vs_yolo26_quant_2026-10-07_v5/run_records/A3_b6_e300_s42/fp16_layers.json
A	results/rtdetr_vs_yolo26_quant_2026-10-07_v5/run_records/A3_b6_e300_s42/fp32_verification.json
A	results/rtdetr_vs_yolo26_quant_2026-10-07_v5/run_records/A3_b6_e300_s42/int8_build.json
A	results/rtdetr_vs_yolo26_quant_2026-10-07_v5/run_records/A3_b6_e300_s42/int8_layers.json
A	results/rtdetr_vs_yolo26_quant_2026-10-07_v5/run_records/A3_b6_e300_s42/onnxruntime_fp32_latency.json
A	results/rtdetr_vs_yolo26_quant_2026-10-07_v5/run_records/A3_b6_e300_s42/onnxruntime_fp32_metrics.json
A	results/rtdetr_vs_yolo26_quant_2026-10-07_v5/run_records/A3_s42/export.json
A	results/rtdetr_vs_yolo26_quant_2026-10-07_v5/run_records/A3_s42/fp16_build.json
A	results/rtdetr_vs_yolo26_quant_2026-10-07_v5/run_records/A3_s42/fp16_layers.json
A	results/rtdetr_vs_yolo26_quant_2026-10-07_v5/run_records/A3_s42/fp32_verification.json
A	results/rtdetr_vs_yolo26_quant_2026-10-07_v5/run_records/A3_s42/int8_build.json
A	results/rtdetr_vs_yolo26_quant_2026-10-07_v5/run_records/A3_s42/int8_layers.json
A	results/rtdetr_vs_yolo26_quant_2026-10-07_v5/run_records/A3_s42/onnxruntime_fp32_latency.json
A	results/rtdetr_vs_yolo26_quant_2026-10-07_v5/run_records/A3_s42/onnxruntime_fp32_metrics.json
A	results/rtdetr_vs_yolo26_quant_2026-10-07_v5/run_records/A4_b6_e300_s42/export.json
A	results/rtdetr_vs_yolo26_quant_2026-10-07_v5/run_records/A4_b6_e300_s42/fp16_build.json
A	results/rtdetr_vs_yolo26_quant_2026-10-07_v5/run_records/A4_b6_e300_s42/fp16_layers.json
A	results/rtdetr_vs_yolo26_quant_2026-10-07_v5/run_records/A4_b6_e300_s42/fp32_verification.json
A	results/rtdetr_vs_yolo26_quant_2026-10-07_v5/run_records/A4_b6_e300_s42/int8_build.json
A	results/rtdetr_vs_yolo26_quant_2026-10-07_v5/run_records/A4_b6_e300_s42/int8_layers.json
A	results/rtdetr_vs_yolo26_quant_2026-10-07_v5/run_records/A4_b6_e300_s42/onnxruntime_fp32_latency.json
A	results/rtdetr_vs_yolo26_quant_2026-10-07_v5/run_records/A4_b6_e300_s42/onnxruntime_fp32_metrics.json
A	results/rtdetr_vs_yolo26_quant_2026-10-07_v5/run_records/A4_s42/export.json
A	results/rtdetr_vs_yolo26_quant_2026-10-07_v5/run_records/A4_s42/fp16_build.json
A	results/rtdetr_vs_yolo26_quant_2026-10-07_v5/run_records/A4_s42/fp16_layers.json
A	results/rtdetr_vs_yolo26_quant_2026-10-07_v5/run_records/A4_s42/fp32_verification.json
A	results/rtdetr_vs_yolo26_quant_2026-10-07_v5/run_records/A4_s42/int8_build.json
A	results/rtdetr_vs_yolo26_quant_2026-10-07_v5/run_records/A4_s42/int8_layers.json
A	results/rtdetr_vs_yolo26_quant_2026-10-07_v5/run_records/A4_s42/onnxruntime_fp32_latency.json
A	results/rtdetr_vs_yolo26_quant_2026-10-07_v5/run_records/A4_s42/onnxruntime_fp32_metrics.json
A	results/rtdetr_vs_yolo26_quant_2026-10-07_v5/run_records/A5_s42/export.json
A	results/rtdetr_vs_yolo26_quant_2026-10-07_v5/run_records/A5_s42/fp16_build.json
A	results/rtdetr_vs_yolo26_quant_2026-10-07_v5/run_records/A5_s42/fp16_layers.json
A	results/rtdetr_vs_yolo26_quant_2026-10-07_v5/run_records/A5_s42/fp32_verification.json
A	results/rtdetr_vs_yolo26_quant_2026-10-07_v5/run_records/A5_s42/int8_build.json
A	results/rtdetr_vs_yolo26_quant_2026-10-07_v5/run_records/A5_s42/int8_layers.json
A	results/rtdetr_vs_yolo26_quant_2026-10-07_v5/run_records/A5_s42/onnxruntime_fp32_latency.json
A	results/rtdetr_vs_yolo26_quant_2026-10-07_v5/run_records/A5_s42/onnxruntime_fp32_metrics.json
A	results/rtdetr_vs_yolo26_quant_2026-10-07_v5/run_records/A6_s42/export.json
A	results/rtdetr_vs_yolo26_quant_2026-10-07_v5/run_records/A6_s42/fp16_build.json
A	results/rtdetr_vs_yolo26_quant_2026-10-07_v5/run_records/A6_s42/fp16_layers.json
A	results/rtdetr_vs_yolo26_quant_2026-10-07_v5/run_records/A6_s42/fp32_verification.json
A	results/rtdetr_vs_yolo26_quant_2026-10-07_v5/run_records/A6_s42/int8_build.json
A	results/rtdetr_vs_yolo26_quant_2026-10-07_v5/run_records/A6_s42/int8_layers.json
A	results/rtdetr_vs_yolo26_quant_2026-10-07_v5/run_records/A6_s42/onnxruntime_fp32_latency.json
A	results/rtdetr_vs_yolo26_quant_2026-10-07_v5/run_records/A6_s42/onnxruntime_fp32_metrics.json
A	results/rtdetr_vs_yolo26_quant_2026-10-07_v5/summary.json
A	results/rtdetr_vs_yolo26_quant_2026-10-07_v5/v4_quant_table.json
A	results/rtdetr_vs_yolo26_quant_2026-10-07_v5/v4_quant_table.md

~~~

### 3c633e4e8b100bae97cd038649f5d131dd2c3f85 exp(quant): 归档量化汇总表

~~~text
M	results/rtdetr_vs_yolo26_quant_2026-10-07/autogit_manifest.json
M	results/rtdetr_vs_yolo26_quant_2026-10-07/quant_table.json
M	results/rtdetr_vs_yolo26_quant_2026-10-07/quant_table.md

~~~

### cb2e883595a4e260f8267b387399499e1e98e5ee exp(quant): 归档 A2_s42 onnxruntime fp32 量化评估结果

~~~text
A	results/runs/rtdetr_vs_yolo26/A2_s42/autogit_manifest.json
A	results/runs/rtdetr_vs_yolo26/A2_s42/best_validation_metrics.json
A	results/runs/rtdetr_vs_yolo26/A2_s42/best_validation_provenance.json
A	results/runs/rtdetr_vs_yolo26/A2_s42/coco_eval_20261003_054108_714602_attempt1.log
A	results/runs/rtdetr_vs_yolo26/A2_s42/coco_eval_20261003_054215_023177_attempt1.log
A	results/runs/rtdetr_vs_yolo26/A2_s42/coco_eval_20261003_054321_319902_attempt1.log
A	results/runs/rtdetr_vs_yolo26/A2_s42/coco_eval_20261003_054427_668752_attempt1.log
A	results/runs/rtdetr_vs_yolo26/A2_s42/coco_eval_20261003_054533_431497_attempt1.log
A	results/runs/rtdetr_vs_yolo26/A2_s42/coco_eval_20261003_054639_589891_attempt1.log
A	results/runs/rtdetr_vs_yolo26/A2_s42/coco_eval_20261003_054746_190957_attempt1.log
A	results/runs/rtdetr_vs_yolo26/A2_s42/coco_eval_20261003_054852_529265_attempt1.log
A	results/runs/rtdetr_vs_yolo26/A2_s42/coco_eval_20261003_054959_554918_attempt1.log
A	results/runs/rtdetr_vs_yolo26/A2_s42/coco_eval_20261003_055105_545765_attempt1.log
A	results/runs/rtdetr_vs_yolo26/A2_s42/coco_eval_20261003_055212_511022_attempt1.log
A	results/runs/rtdetr_vs_yolo26/A2_s42/coco_eval_20261003_055318_631087_attempt1.log
A	results/runs/rtdetr_vs_yolo26/A2_s42/coco_eval_20261003_055424_695113_attempt1.log
A	results/runs/rtdetr_vs_yolo26/A2_s42/coco_eval_20261003_055530_888102_attempt1.log
A	results/runs/rtdetr_vs_yolo26/A2_s42/coco_eval_20261003_055637_190363_attempt1.log
A	results/runs/rtdetr_vs_yolo26/A2_s42/coco_eval_20261003_055743_621025_attempt1.log
A	results/runs/rtdetr_vs_yolo26/A2_s42/coco_eval_20261003_055849_444920_attempt1.log
A	results/runs/rtdetr_vs_yolo26/A2_s42/coco_eval_20261003_055956_060259_attempt1.log
A	results/runs/rtdetr_vs_yolo26/A2_s42/coco_eval_20261003_060102_684562_attempt1.log
A	results/runs/rtdetr_vs_yolo26/A2_s42/coco_eval_20261003_060208_595450_attempt1.log
A	results/runs/rtdetr_vs_yolo26/A2_s42/coco_eval_20261003_060315_083158_attempt1.log
A	results/runs/rtdetr_vs_yolo26/A2_s42/coco_eval_20261003_060421_216816_attempt1.log
A	results/runs/rtdetr_vs_yolo26/A2_s42/coco_eval_20261003_060527_630540_attempt1.log
A	results/runs/rtdetr_vs_yolo26/A2_s42/coco_eval_20261003_060633_393239_attempt1.log
A	results/runs/rtdetr_vs_yolo26/A2_s42/coco_eval_20261003_060739_470209_attempt1.log
A	results/runs/rtdetr_vs_yolo26/A2_s42/coco_eval_20261003_060845_313606_attempt1.log
A	results/runs/rtdetr_vs_yolo26/A2_s42/coco_eval_20261003_060951_752864_attempt1.log
A	results/runs/rtdetr_vs_yolo26/A2_s42/coco_eval_20261003_061057_841207_attempt1.log
A	results/runs/rtdetr_vs_yolo26/A2_s42/coco_eval_20261003_061203_946304_attempt1.log
A	results/runs/rtdetr_vs_yolo26/A2_s42/coco_eval_20261003_061309_248490_attempt1.log
A	results/runs/rtdetr_vs_yolo26/A2_s42/coco_eval_20261003_061415_756638_attempt1.log
A	results/runs/rtdetr_vs_yolo26/A2_s42/coco_eval_20261003_061521_530861_attempt1.log
A	results/runs/rtdetr_vs_yolo26/A2_s42/coco_eval_20261003_061628_211102_attempt1.log
A	results/runs/rtdetr_vs_yolo26/A2_s42/coco_eval_20261003_061734_034616_attempt1.log
A	results/runs/rtdetr_vs_yolo26/A2_s42/coco_eval_20261003_061839_963979_attempt1.log
A	results/runs/rtdetr_vs_yolo26/A2_s42/coco_eval_20261003_061946_476539_attempt1.log
A	results/runs/rtdetr_vs_yolo26/A2_s42/coco_eval_20261003_062052_963669_attempt1.log
A	results/runs/rtdetr_vs_yolo26/A2_s42/coco_eval_20261003_062159_373649_attempt1.log
A	results/runs/rtdetr_vs_yolo26/A2_s42/coco_eval_20261003_062305_345740_attempt1.log
A	results/runs/rtdetr_vs_yolo26/A2_s42/coco_eval_20261003_062410_815000_attempt1.log
A	results/runs/rtdetr_vs_yolo26/A2_s42/coco_eval_20261003_062517_501823_attempt1.log
A	results/runs/rtdetr_vs_yolo26/A2_s42/coco_eval_20261003_062623_362241_attempt1.log
A	results/runs/rtdetr_vs_yolo26/A2_s42/coco_eval_20261003_062729_876500_attempt1.log
A	results/runs/rtdetr_vs_yolo26/A2_s42/coco_eval_20261003_062836_226231_attempt1.log
A	results/runs/rtdetr_vs_yolo26/A2_s42/coco_eval_20261003_062942_627813_attempt1.log
A	results/runs/rtdetr_vs_yolo26/A2_s42/coco_eval_20261003_063048_796106_attempt1.log
A	results/runs/rtdetr_vs_yolo26/A2_s42/coco_eval_20261003_063154_056213_attempt1.log
A	results/runs/rtdetr_vs_yolo26/A2_s42/coco_eval_20261003_063300_281626_attempt1.log
A	results/runs/rtdetr_vs_yolo26/A2_s42/coco_eval_20261003_063405_971522_attempt1.log
A	results/runs/rtdetr_vs_yolo26/A2_s42/coco_eval_20261003_063512_176907_attempt1.log
A	results/runs/rtdetr_vs_yolo26/A2_s42/coco_eval_20261003_063618_293390_attempt1.log
A	results/runs/rtdetr_vs_yolo26/A2_s42/coco_eval_20261003_063724_251512_attempt1.log
A	results/runs/rtdetr_vs_yolo26/A2_s42/coco_eval_20261003_063830_327287_attempt1.log
A	results/runs/rtdetr_vs_yolo26/A2_s42/coco_eval_20261003_063936_387692_attempt1.log
A	results/runs/rtdetr_vs_yolo26/A2_s42/coco_eval_20261003_064042_107647_attempt1.log
A	results/runs/rtdetr_vs_yolo26/A2_s42/coco_eval_20261003_064147_703962_attempt1.log
A	results/runs/rtdetr_vs_yolo26/A2_s42/coco_eval_20261003_064253_626252_attempt1.log
A	results/runs/rtdetr_vs_yolo26/A2_s42/coco_eval_20261003_064400_075558_attempt1.log
A	results/runs/rtdetr_vs_yolo26/A2_s42/coco_eval_20261003_064506_334055_attempt1.log
A	results/runs/rtdetr_vs_yolo26/A2_s42/coco_eval_20261003_064613_329347_attempt1.log
A	results/runs/rtdetr_vs_yolo26/A2_s42/coco_eval_20261003_064719_715499_attempt1.log
A	results/runs/rtdetr_vs_yolo26/A2_s42/coco_eval_20261003_064825_623875_attempt1.log
A	results/runs/rtdetr_vs_yolo26/A2_s42/coco_eval_20261003_064932_149329_attempt1.log
A	results/runs/rtdetr_vs_yolo26/A2_s42/coco_eval_20261003_065037_990295_attempt1.log
A	results/runs/rtdetr_vs_yolo26/A2_s42/coco_eval_20261003_065143_861729_attempt1.log
A	results/runs/rtdetr_vs_yolo26/A2_s42/coco_eval_20261003_065250_210442_attempt1.log
A	results/runs/rtdetr_vs_yolo26/A2_s42/coco_eval_20261003_065356_398658_attempt1.log
A	results/runs/rtdetr_vs_yolo26/A2_s42/coco_eval_20261003_065502_369368_attempt1.log
A	results/runs/rtdetr_vs_yolo26/A2_s42/coco_eval_20261003_065608_224249_attempt1.log
A	results/runs/rtdetr_vs_yolo26/A2_s42/coco_eval_20261003_065714_221998_attempt1.log
A	results/runs/rtdetr_vs_yolo26/A2_s42/coco_eval_20261003_065820_555535_attempt1.log
A	results/runs/rtdetr_vs_yolo26/A2_s42/coco_eval_20261003_065926_675496_attempt1.log
A	results/runs/rtdetr_vs_yolo26/A2_s42/coco_eval_20261003_065926_675496_attempt2.log
A	results/runs/rtdetr_vs_yolo26/A2_s42/coco_eval_20261003_070033_186242_attempt1.log
A	results/runs/rtdetr_vs_yolo26/A2_s42/coco_eval_20261003_070138_841445_attempt1.log
A	results/runs/rtdetr_vs_yolo26/A2_s42/coco_eval_20261003_070244_579113_attempt1.log
A	results/runs/rtdetr_vs_yolo26/A2_s42/coco_eval_20261003_070350_747806_attempt1.log
A	results/runs/rtdetr_vs_yolo26/A2_s42/coco_eval_20261003_070456_954663_attempt1.log
A	results/runs/rtdetr_vs_yolo26/A2_s42/coco_eval_20261003_070602_609654_attempt1.log
A	results/runs/rtdetr_vs_yolo26/A2_s42/coco_eval_20261003_070708_643551_attempt1.log
A	results/runs/rtdetr_vs_yolo26/A2_s42/coco_eval_20261003_070814_951609_attempt1.log
A	results/runs/rtdetr_vs_yolo26/A2_s42/coco_eval_20261003_070921_102888_attempt1.log
A	results/runs/rtdetr_vs_yolo26/A2_s42/coco_eval_20261003_070921_102888_attempt2.log
A	results/runs/rtdetr_vs_yolo26/A2_s42/coco_eval_20261003_071028_786350_attempt1.log
A	results/runs/rtdetr_vs_yolo26/A2_s42/coco_eval_20261003_071134_591955_attempt1.log
A	results/runs/rtdetr_vs_yolo26/A2_s42/coco_eval_20261003_071240_497151_attempt1.log
A	results/runs/rtdetr_vs_yolo26/A2_s42/coco_eval_20261003_071346_556752_attempt1.log
A	results/runs/rtdetr_vs_yolo26/A2_s42/coco_eval_20261003_071452_548971_attempt1.log
A	results/runs/rtdetr_vs_yolo26/A2_s42/coco_eval_20261003_071559_178279_attempt1.log
A	results/runs/rtdetr_vs_yolo26/A2_s42/coco_eval_20261003_071705_291716_attempt1.log
A	results/runs/rtdetr_vs_yolo26/A2_s42/coco_eval_20261003_071810_751309_attempt1.log
A	results/runs/rtdetr_vs_yolo26/A2_s42/coco_eval_20261003_071916_572760_attempt1.log
A	results/runs/rtdetr_vs_yolo26/A2_s42/coco_eval_20261003_072022_420031_attempt1.log
A	results/runs/rtdetr_vs_yolo26/A2_s42/coco_eval_20261003_072128_766595_attempt1.log
A	results/runs/rtdetr_vs_yolo26/A2_s42/coco_eval_20261003_072234_369088_attempt1.log
A	results/runs/rtdetr_vs_yolo26/A2_s42/coco_eval_20261003_072340_347793_attempt1.log
A	results/runs/rtdetr_vs_yolo26/A2_s42/coco_eval_20261003_072446_591871_attempt1.log
A	results/runs/rtdetr_vs_yolo26/A2_s42/coco_eval_20261003_072552_544324_attempt1.log
A	results/runs/rtdetr_vs_yolo26/A2_s42/coco_eval_20261003_072658_744083_attempt1.log
A	results/runs/rtdetr_vs_yolo26/A2_s42/coco_eval_20261003_072804_336186_attempt1.log
A	results/runs/rtdetr_vs_yolo26/A2_s42/coco_eval_20261003_072909_983107_attempt1.log
A	results/runs/rtdetr_vs_yolo26/A2_s42/coco_eval_20261003_073015_981318_attempt1.log
A	results/runs/rtdetr_vs_yolo26/A2_s42/coco_eval_20261003_073121_911699_attempt1.log
A	results/runs/rtdetr_vs_yolo26/A2_s42/coco_eval_20261003_073228_216243_attempt1.log
A	results/runs/rtdetr_vs_yolo26/A2_s42/coco_eval_20261003_073334_402642_attempt1.log
A	results/runs/rtdetr_vs_yolo26/A2_s42/coco_eval_20261003_073440_621253_attempt1.log
A	results/runs/rtdetr_vs_yolo26/A2_s42/coco_eval_20261003_073546_922039_attempt1.log
A	results/runs/rtdetr_vs_yolo26/A2_s42/coco_eval_20261003_073652_725639_attempt1.log
A	results/runs/rtdetr_vs_yolo26/A2_s42/coco_eval_20261003_073759_096986_attempt1.log
A	results/runs/rtdetr_vs_yolo26/A2_s42/coco_eval_20261003_073904_757187_attempt1.log
A	results/runs/rtdetr_vs_yolo26/A2_s42/coco_eval_20261003_074010_787922_attempt1.log
A	results/runs/rtdetr_vs_yolo26/A2_s42/coco_eval_20261003_074117_267515_attempt1.log
A	results/runs/rtdetr_vs_yolo26/A2_s42/coco_eval_20261003_074223_353271_attempt1.log
A	results/runs/rtdetr_vs_yolo26/A2_s42/coco_eval_20261003_074329_739089_attempt1.log
A	results/runs/rtdetr_vs_yolo26/A2_s42/coco_eval_20261003_074435_990346_attempt1.log
A	results/runs/rtdetr_vs_yolo26/A2_s42/coco_eval_20261003_074542_201966_attempt1.log
A	results/runs/rtdetr_vs_yolo26/A2_s42/coco_eval_20261003_074647_925503_attempt1.log
A	results/runs/rtdetr_vs_yolo26/A2_s42/coco_eval_20261003_074753_668631_attempt1.log
A	results/runs/rtdetr_vs_yolo26/A2_s42/coco_eval_20261003_074859_585346_attempt1.log
A	results/runs/rtdetr_vs_yolo26/A2_s42/coco_eval_20261003_075005_229725_attempt1.log
A	results/runs/rtdetr_vs_yolo26/A2_s42/coco_eval_20261003_075111_207535_attempt1.log
A	results/runs/rtdetr_vs_yolo26/A2_s42/coco_eval_20261003_075217_648463_attempt1.log
A	results/runs/rtdetr_vs_yolo26/A2_s42/comparison_run.json
A	results/runs/rtdetr_vs_yolo26/A2_s42/config.json
A	results/runs/rtdetr_vs_yolo26/A2_s42/eval/best_metrics.json
A	results/runs/rtdetr_vs_yolo26/A2_s42/eval/best_queue_receipt.json
A	results/runs/rtdetr_vs_yolo26/A2_s42/eval/last_metrics.json
A	results/runs/rtdetr_vs_yolo26/A2_s42/eval/last_queue_receipt.json
A	results/runs/rtdetr_vs_yolo26/A2_s42/experiment_config/configs/rtdetr.json
A	results/runs/rtdetr_vs_yolo26/A2_s42/experiment_config/configs/rtdetr_native.yml
A	results/runs/rtdetr_vs_yolo26/A2_s42/metrics.jsonl
A	results/runs/rtdetr_vs_yolo26/A2_s42/performance/last_fp32.json
A	results/runs/rtdetr_vs_yolo26/A2_s42/performance/last_fp32_queue_receipt.json
A	results/runs/rtdetr_vs_yolo26/A2_s42/quant/export.json
A	results/runs/rtdetr_vs_yolo26/A2_s42/quant/fp32_verification.json
A	results/runs/rtdetr_vs_yolo26/A2_s42/quant/onnxruntime_fp32_latency.json
A	results/runs/rtdetr_vs_yolo26/A2_s42/quant/onnxruntime_fp32_metrics.json
A	results/runs/rtdetr_vs_yolo26/A2_s42/resources.json
A	results/runs/rtdetr_vs_yolo26/A2_s42/run_report.json
A	results/runs/rtdetr_vs_yolo26/A2_s42/upstream_args.json
A	results/runs/rtdetr_vs_yolo26/A2_s42/validation_metrics.json

~~~

## 122份旧训练日志完整相对路径

~~~text
results/runs/rtdetr_vs_yolo26/A2_s42/coco_eval_20261003_054108_714602_attempt1.log
results/runs/rtdetr_vs_yolo26/A2_s42/coco_eval_20261003_054215_023177_attempt1.log
results/runs/rtdetr_vs_yolo26/A2_s42/coco_eval_20261003_054321_319902_attempt1.log
results/runs/rtdetr_vs_yolo26/A2_s42/coco_eval_20261003_054427_668752_attempt1.log
results/runs/rtdetr_vs_yolo26/A2_s42/coco_eval_20261003_054533_431497_attempt1.log
results/runs/rtdetr_vs_yolo26/A2_s42/coco_eval_20261003_054639_589891_attempt1.log
results/runs/rtdetr_vs_yolo26/A2_s42/coco_eval_20261003_054746_190957_attempt1.log
results/runs/rtdetr_vs_yolo26/A2_s42/coco_eval_20261003_054852_529265_attempt1.log
results/runs/rtdetr_vs_yolo26/A2_s42/coco_eval_20261003_054959_554918_attempt1.log
results/runs/rtdetr_vs_yolo26/A2_s42/coco_eval_20261003_055105_545765_attempt1.log
results/runs/rtdetr_vs_yolo26/A2_s42/coco_eval_20261003_055212_511022_attempt1.log
results/runs/rtdetr_vs_yolo26/A2_s42/coco_eval_20261003_055318_631087_attempt1.log
results/runs/rtdetr_vs_yolo26/A2_s42/coco_eval_20261003_055424_695113_attempt1.log
results/runs/rtdetr_vs_yolo26/A2_s42/coco_eval_20261003_055530_888102_attempt1.log
results/runs/rtdetr_vs_yolo26/A2_s42/coco_eval_20261003_055637_190363_attempt1.log
results/runs/rtdetr_vs_yolo26/A2_s42/coco_eval_20261003_055743_621025_attempt1.log
results/runs/rtdetr_vs_yolo26/A2_s42/coco_eval_20261003_055849_444920_attempt1.log
results/runs/rtdetr_vs_yolo26/A2_s42/coco_eval_20261003_055956_060259_attempt1.log
results/runs/rtdetr_vs_yolo26/A2_s42/coco_eval_20261003_060102_684562_attempt1.log
results/runs/rtdetr_vs_yolo26/A2_s42/coco_eval_20261003_060208_595450_attempt1.log
results/runs/rtdetr_vs_yolo26/A2_s42/coco_eval_20261003_060315_083158_attempt1.log
results/runs/rtdetr_vs_yolo26/A2_s42/coco_eval_20261003_060421_216816_attempt1.log
results/runs/rtdetr_vs_yolo26/A2_s42/coco_eval_20261003_060527_630540_attempt1.log
results/runs/rtdetr_vs_yolo26/A2_s42/coco_eval_20261003_060633_393239_attempt1.log
results/runs/rtdetr_vs_yolo26/A2_s42/coco_eval_20261003_060739_470209_attempt1.log
results/runs/rtdetr_vs_yolo26/A2_s42/coco_eval_20261003_060845_313606_attempt1.log
results/runs/rtdetr_vs_yolo26/A2_s42/coco_eval_20261003_060951_752864_attempt1.log
results/runs/rtdetr_vs_yolo26/A2_s42/coco_eval_20261003_061057_841207_attempt1.log
results/runs/rtdetr_vs_yolo26/A2_s42/coco_eval_20261003_061203_946304_attempt1.log
results/runs/rtdetr_vs_yolo26/A2_s42/coco_eval_20261003_061309_248490_attempt1.log
results/runs/rtdetr_vs_yolo26/A2_s42/coco_eval_20261003_061415_756638_attempt1.log
results/runs/rtdetr_vs_yolo26/A2_s42/coco_eval_20261003_061521_530861_attempt1.log
results/runs/rtdetr_vs_yolo26/A2_s42/coco_eval_20261003_061628_211102_attempt1.log
results/runs/rtdetr_vs_yolo26/A2_s42/coco_eval_20261003_061734_034616_attempt1.log
results/runs/rtdetr_vs_yolo26/A2_s42/coco_eval_20261003_061839_963979_attempt1.log
results/runs/rtdetr_vs_yolo26/A2_s42/coco_eval_20261003_061946_476539_attempt1.log
results/runs/rtdetr_vs_yolo26/A2_s42/coco_eval_20261003_062052_963669_attempt1.log
results/runs/rtdetr_vs_yolo26/A2_s42/coco_eval_20261003_062159_373649_attempt1.log
results/runs/rtdetr_vs_yolo26/A2_s42/coco_eval_20261003_062305_345740_attempt1.log
results/runs/rtdetr_vs_yolo26/A2_s42/coco_eval_20261003_062410_815000_attempt1.log
results/runs/rtdetr_vs_yolo26/A2_s42/coco_eval_20261003_062517_501823_attempt1.log
results/runs/rtdetr_vs_yolo26/A2_s42/coco_eval_20261003_062623_362241_attempt1.log
results/runs/rtdetr_vs_yolo26/A2_s42/coco_eval_20261003_062729_876500_attempt1.log
results/runs/rtdetr_vs_yolo26/A2_s42/coco_eval_20261003_062836_226231_attempt1.log
results/runs/rtdetr_vs_yolo26/A2_s42/coco_eval_20261003_062942_627813_attempt1.log
results/runs/rtdetr_vs_yolo26/A2_s42/coco_eval_20261003_063048_796106_attempt1.log
results/runs/rtdetr_vs_yolo26/A2_s42/coco_eval_20261003_063154_056213_attempt1.log
results/runs/rtdetr_vs_yolo26/A2_s42/coco_eval_20261003_063300_281626_attempt1.log
results/runs/rtdetr_vs_yolo26/A2_s42/coco_eval_20261003_063405_971522_attempt1.log
results/runs/rtdetr_vs_yolo26/A2_s42/coco_eval_20261003_063512_176907_attempt1.log
results/runs/rtdetr_vs_yolo26/A2_s42/coco_eval_20261003_063618_293390_attempt1.log
results/runs/rtdetr_vs_yolo26/A2_s42/coco_eval_20261003_063724_251512_attempt1.log
results/runs/rtdetr_vs_yolo26/A2_s42/coco_eval_20261003_063830_327287_attempt1.log
results/runs/rtdetr_vs_yolo26/A2_s42/coco_eval_20261003_063936_387692_attempt1.log
results/runs/rtdetr_vs_yolo26/A2_s42/coco_eval_20261003_064042_107647_attempt1.log
results/runs/rtdetr_vs_yolo26/A2_s42/coco_eval_20261003_064147_703962_attempt1.log
results/runs/rtdetr_vs_yolo26/A2_s42/coco_eval_20261003_064253_626252_attempt1.log
results/runs/rtdetr_vs_yolo26/A2_s42/coco_eval_20261003_064400_075558_attempt1.log
results/runs/rtdetr_vs_yolo26/A2_s42/coco_eval_20261003_064506_334055_attempt1.log
results/runs/rtdetr_vs_yolo26/A2_s42/coco_eval_20261003_064613_329347_attempt1.log
results/runs/rtdetr_vs_yolo26/A2_s42/coco_eval_20261003_064719_715499_attempt1.log
results/runs/rtdetr_vs_yolo26/A2_s42/coco_eval_20261003_064825_623875_attempt1.log
results/runs/rtdetr_vs_yolo26/A2_s42/coco_eval_20261003_064932_149329_attempt1.log
results/runs/rtdetr_vs_yolo26/A2_s42/coco_eval_20261003_065037_990295_attempt1.log
results/runs/rtdetr_vs_yolo26/A2_s42/coco_eval_20261003_065143_861729_attempt1.log
results/runs/rtdetr_vs_yolo26/A2_s42/coco_eval_20261003_065250_210442_attempt1.log
results/runs/rtdetr_vs_yolo26/A2_s42/coco_eval_20261003_065356_398658_attempt1.log
results/runs/rtdetr_vs_yolo26/A2_s42/coco_eval_20261003_065502_369368_attempt1.log
results/runs/rtdetr_vs_yolo26/A2_s42/coco_eval_20261003_065608_224249_attempt1.log
results/runs/rtdetr_vs_yolo26/A2_s42/coco_eval_20261003_065714_221998_attempt1.log
results/runs/rtdetr_vs_yolo26/A2_s42/coco_eval_20261003_065820_555535_attempt1.log
results/runs/rtdetr_vs_yolo26/A2_s42/coco_eval_20261003_065926_675496_attempt1.log
results/runs/rtdetr_vs_yolo26/A2_s42/coco_eval_20261003_065926_675496_attempt2.log
results/runs/rtdetr_vs_yolo26/A2_s42/coco_eval_20261003_070033_186242_attempt1.log
results/runs/rtdetr_vs_yolo26/A2_s42/coco_eval_20261003_070138_841445_attempt1.log
results/runs/rtdetr_vs_yolo26/A2_s42/coco_eval_20261003_070244_579113_attempt1.log
results/runs/rtdetr_vs_yolo26/A2_s42/coco_eval_20261003_070350_747806_attempt1.log
results/runs/rtdetr_vs_yolo26/A2_s42/coco_eval_20261003_070456_954663_attempt1.log
results/runs/rtdetr_vs_yolo26/A2_s42/coco_eval_20261003_070602_609654_attempt1.log
results/runs/rtdetr_vs_yolo26/A2_s42/coco_eval_20261003_070708_643551_attempt1.log
results/runs/rtdetr_vs_yolo26/A2_s42/coco_eval_20261003_070814_951609_attempt1.log
results/runs/rtdetr_vs_yolo26/A2_s42/coco_eval_20261003_070921_102888_attempt1.log
results/runs/rtdetr_vs_yolo26/A2_s42/coco_eval_20261003_070921_102888_attempt2.log
results/runs/rtdetr_vs_yolo26/A2_s42/coco_eval_20261003_071028_786350_attempt1.log
results/runs/rtdetr_vs_yolo26/A2_s42/coco_eval_20261003_071134_591955_attempt1.log
results/runs/rtdetr_vs_yolo26/A2_s42/coco_eval_20261003_071240_497151_attempt1.log
results/runs/rtdetr_vs_yolo26/A2_s42/coco_eval_20261003_071346_556752_attempt1.log
results/runs/rtdetr_vs_yolo26/A2_s42/coco_eval_20261003_071452_548971_attempt1.log
results/runs/rtdetr_vs_yolo26/A2_s42/coco_eval_20261003_071559_178279_attempt1.log
results/runs/rtdetr_vs_yolo26/A2_s42/coco_eval_20261003_071705_291716_attempt1.log
results/runs/rtdetr_vs_yolo26/A2_s42/coco_eval_20261003_071810_751309_attempt1.log
results/runs/rtdetr_vs_yolo26/A2_s42/coco_eval_20261003_071916_572760_attempt1.log
results/runs/rtdetr_vs_yolo26/A2_s42/coco_eval_20261003_072022_420031_attempt1.log
results/runs/rtdetr_vs_yolo26/A2_s42/coco_eval_20261003_072128_766595_attempt1.log
results/runs/rtdetr_vs_yolo26/A2_s42/coco_eval_20261003_072234_369088_attempt1.log
results/runs/rtdetr_vs_yolo26/A2_s42/coco_eval_20261003_072340_347793_attempt1.log
results/runs/rtdetr_vs_yolo26/A2_s42/coco_eval_20261003_072446_591871_attempt1.log
results/runs/rtdetr_vs_yolo26/A2_s42/coco_eval_20261003_072552_544324_attempt1.log
results/runs/rtdetr_vs_yolo26/A2_s42/coco_eval_20261003_072658_744083_attempt1.log
results/runs/rtdetr_vs_yolo26/A2_s42/coco_eval_20261003_072804_336186_attempt1.log
results/runs/rtdetr_vs_yolo26/A2_s42/coco_eval_20261003_072909_983107_attempt1.log
results/runs/rtdetr_vs_yolo26/A2_s42/coco_eval_20261003_073015_981318_attempt1.log
results/runs/rtdetr_vs_yolo26/A2_s42/coco_eval_20261003_073121_911699_attempt1.log
results/runs/rtdetr_vs_yolo26/A2_s42/coco_eval_20261003_073228_216243_attempt1.log
results/runs/rtdetr_vs_yolo26/A2_s42/coco_eval_20261003_073334_402642_attempt1.log
results/runs/rtdetr_vs_yolo26/A2_s42/coco_eval_20261003_073440_621253_attempt1.log
results/runs/rtdetr_vs_yolo26/A2_s42/coco_eval_20261003_073546_922039_attempt1.log
results/runs/rtdetr_vs_yolo26/A2_s42/coco_eval_20261003_073652_725639_attempt1.log
results/runs/rtdetr_vs_yolo26/A2_s42/coco_eval_20261003_073759_096986_attempt1.log
results/runs/rtdetr_vs_yolo26/A2_s42/coco_eval_20261003_073904_757187_attempt1.log
results/runs/rtdetr_vs_yolo26/A2_s42/coco_eval_20261003_074010_787922_attempt1.log
results/runs/rtdetr_vs_yolo26/A2_s42/coco_eval_20261003_074117_267515_attempt1.log
results/runs/rtdetr_vs_yolo26/A2_s42/coco_eval_20261003_074223_353271_attempt1.log
results/runs/rtdetr_vs_yolo26/A2_s42/coco_eval_20261003_074329_739089_attempt1.log
results/runs/rtdetr_vs_yolo26/A2_s42/coco_eval_20261003_074435_990346_attempt1.log
results/runs/rtdetr_vs_yolo26/A2_s42/coco_eval_20261003_074542_201966_attempt1.log
results/runs/rtdetr_vs_yolo26/A2_s42/coco_eval_20261003_074647_925503_attempt1.log
results/runs/rtdetr_vs_yolo26/A2_s42/coco_eval_20261003_074753_668631_attempt1.log
results/runs/rtdetr_vs_yolo26/A2_s42/coco_eval_20261003_074859_585346_attempt1.log
results/runs/rtdetr_vs_yolo26/A2_s42/coco_eval_20261003_075005_229725_attempt1.log
results/runs/rtdetr_vs_yolo26/A2_s42/coco_eval_20261003_075111_207535_attempt1.log
results/runs/rtdetr_vs_yolo26/A2_s42/coco_eval_20261003_075217_648463_attempt1.log
~~~

## 本轮归档清单（包含字节未变化文件）

只发布下面的量化JSON、表、交接、归档清单及CHANGELOG。不含旧训练日志、权重、ONNX、engine、原始预测、环境或凭据。日志、audit与SHA明细仅作本地交付。
旧2026-10-07表原字节另存pre_v6_quant_table；v4/v5本地包保留。
实际归档提交与issue留言链接在发布完成后的issue回报中记录。

~~~text
CHANGELOG.md
results/handoff/issue-7-v6.md
results/rtdetr_vs_yolo26_quant_2026-10-08/autogit_manifest.json
results/rtdetr_vs_yolo26_quant_2026-10-08/pre_v6_quant_table.json
results/rtdetr_vs_yolo26_quant_2026-10-08/pre_v6_quant_table.md
results/rtdetr_vs_yolo26_quant_2026-10-08/quant_table.json
results/rtdetr_vs_yolo26_quant_2026-10-08/quant_table.md
results/runs/rtdetr_vs_yolo26/A2_s42/quant/export.json
results/runs/rtdetr_vs_yolo26/A2_s42/quant/fp16_build.json
results/runs/rtdetr_vs_yolo26/A2_s42/quant/fp16_layers.json
results/runs/rtdetr_vs_yolo26/A2_s42/quant/fp32_verification.json
results/runs/rtdetr_vs_yolo26/A2_s42/quant/int8_build.json
results/runs/rtdetr_vs_yolo26/A2_s42/quant/int8_layers.json
results/runs/rtdetr_vs_yolo26/A2_s42/quant/onnxruntime_fp32_latency.json
results/runs/rtdetr_vs_yolo26/A2_s42/quant/onnxruntime_fp32_metrics.json
results/runs/rtdetr_vs_yolo26/A2_s42/quant/tensorrt_fp16_latency.json
results/runs/rtdetr_vs_yolo26/A2_s42/quant/tensorrt_fp16_metrics.json
results/runs/rtdetr_vs_yolo26/A2_s42/quant/tensorrt_int8_latency.json
results/runs/rtdetr_vs_yolo26/A2_s42/quant/tensorrt_int8_metrics.json
results/runs/rtdetr_vs_yolo26/A3_b6_e300_s42/quant/export.json
results/runs/rtdetr_vs_yolo26/A3_b6_e300_s42/quant/fp16_build.json
results/runs/rtdetr_vs_yolo26/A3_b6_e300_s42/quant/fp16_layers.json
results/runs/rtdetr_vs_yolo26/A3_b6_e300_s42/quant/fp32_verification.json
results/runs/rtdetr_vs_yolo26/A3_b6_e300_s42/quant/int8_build.json
results/runs/rtdetr_vs_yolo26/A3_b6_e300_s42/quant/int8_layers.json
results/runs/rtdetr_vs_yolo26/A3_b6_e300_s42/quant/onnxruntime_fp32_latency.json
results/runs/rtdetr_vs_yolo26/A3_b6_e300_s42/quant/onnxruntime_fp32_metrics.json
results/runs/rtdetr_vs_yolo26/A3_b6_e300_s42/quant/tensorrt_fp16_latency.json
results/runs/rtdetr_vs_yolo26/A3_b6_e300_s42/quant/tensorrt_fp16_metrics.json
results/runs/rtdetr_vs_yolo26/A3_b6_e300_s42/quant/tensorrt_int8_latency.json
results/runs/rtdetr_vs_yolo26/A3_b6_e300_s42/quant/tensorrt_int8_metrics.json
results/runs/rtdetr_vs_yolo26/A3_s42/quant/export.json
results/runs/rtdetr_vs_yolo26/A3_s42/quant/fp16_build.json
results/runs/rtdetr_vs_yolo26/A3_s42/quant/fp16_layers.json
results/runs/rtdetr_vs_yolo26/A3_s42/quant/fp32_verification.json
results/runs/rtdetr_vs_yolo26/A3_s42/quant/int8_build.json
results/runs/rtdetr_vs_yolo26/A3_s42/quant/int8_layers.json
results/runs/rtdetr_vs_yolo26/A3_s42/quant/onnxruntime_fp32_latency.json
results/runs/rtdetr_vs_yolo26/A3_s42/quant/onnxruntime_fp32_metrics.json
results/runs/rtdetr_vs_yolo26/A3_s42/quant/tensorrt_fp16_latency.json
results/runs/rtdetr_vs_yolo26/A3_s42/quant/tensorrt_fp16_metrics.json
results/runs/rtdetr_vs_yolo26/A3_s42/quant/tensorrt_int8_latency.json
results/runs/rtdetr_vs_yolo26/A3_s42/quant/tensorrt_int8_metrics.json
results/runs/rtdetr_vs_yolo26/A4_b6_e300_s42/quant/export.json
results/runs/rtdetr_vs_yolo26/A4_b6_e300_s42/quant/fp16_build.json
results/runs/rtdetr_vs_yolo26/A4_b6_e300_s42/quant/fp16_layers.json
results/runs/rtdetr_vs_yolo26/A4_b6_e300_s42/quant/fp32_verification.json
results/runs/rtdetr_vs_yolo26/A4_b6_e300_s42/quant/int8_build.json
results/runs/rtdetr_vs_yolo26/A4_b6_e300_s42/quant/int8_layers.json
results/runs/rtdetr_vs_yolo26/A4_b6_e300_s42/quant/onnxruntime_fp32_latency.json
results/runs/rtdetr_vs_yolo26/A4_b6_e300_s42/quant/onnxruntime_fp32_metrics.json
results/runs/rtdetr_vs_yolo26/A4_b6_e300_s42/quant/tensorrt_fp16_latency.json
results/runs/rtdetr_vs_yolo26/A4_b6_e300_s42/quant/tensorrt_fp16_metrics.json
results/runs/rtdetr_vs_yolo26/A4_b6_e300_s42/quant/tensorrt_int8_latency.json
results/runs/rtdetr_vs_yolo26/A4_b6_e300_s42/quant/tensorrt_int8_metrics.json
results/runs/rtdetr_vs_yolo26/A4_s42/quant/export.json
results/runs/rtdetr_vs_yolo26/A4_s42/quant/fp16_build.json
results/runs/rtdetr_vs_yolo26/A4_s42/quant/fp16_layers.json
results/runs/rtdetr_vs_yolo26/A4_s42/quant/fp32_verification.json
results/runs/rtdetr_vs_yolo26/A4_s42/quant/int8_build.json
results/runs/rtdetr_vs_yolo26/A4_s42/quant/int8_layers.json
results/runs/rtdetr_vs_yolo26/A4_s42/quant/onnxruntime_fp32_latency.json
results/runs/rtdetr_vs_yolo26/A4_s42/quant/onnxruntime_fp32_metrics.json
results/runs/rtdetr_vs_yolo26/A4_s42/quant/tensorrt_fp16_latency.json
results/runs/rtdetr_vs_yolo26/A4_s42/quant/tensorrt_fp16_metrics.json
results/runs/rtdetr_vs_yolo26/A4_s42/quant/tensorrt_int8_latency.json
results/runs/rtdetr_vs_yolo26/A4_s42/quant/tensorrt_int8_metrics.json
results/runs/rtdetr_vs_yolo26/A5_s42/quant/export.json
results/runs/rtdetr_vs_yolo26/A5_s42/quant/fp16_build.json
results/runs/rtdetr_vs_yolo26/A5_s42/quant/fp16_layers.json
results/runs/rtdetr_vs_yolo26/A5_s42/quant/fp32_verification.json
results/runs/rtdetr_vs_yolo26/A5_s42/quant/int8_build.json
results/runs/rtdetr_vs_yolo26/A5_s42/quant/int8_layers.json
results/runs/rtdetr_vs_yolo26/A5_s42/quant/onnxruntime_fp32_latency.json
results/runs/rtdetr_vs_yolo26/A5_s42/quant/onnxruntime_fp32_metrics.json
results/runs/rtdetr_vs_yolo26/A5_s42/quant/tensorrt_fp16_latency.json
results/runs/rtdetr_vs_yolo26/A5_s42/quant/tensorrt_fp16_metrics.json
results/runs/rtdetr_vs_yolo26/A5_s42/quant/tensorrt_int8_latency.json
results/runs/rtdetr_vs_yolo26/A5_s42/quant/tensorrt_int8_metrics.json
results/runs/rtdetr_vs_yolo26/A6_s42/quant/export.json
results/runs/rtdetr_vs_yolo26/A6_s42/quant/fp16_build.json
results/runs/rtdetr_vs_yolo26/A6_s42/quant/fp16_layers.json
results/runs/rtdetr_vs_yolo26/A6_s42/quant/fp32_verification.json
results/runs/rtdetr_vs_yolo26/A6_s42/quant/int8_build.json
results/runs/rtdetr_vs_yolo26/A6_s42/quant/int8_layers.json
results/runs/rtdetr_vs_yolo26/A6_s42/quant/onnxruntime_fp32_latency.json
results/runs/rtdetr_vs_yolo26/A6_s42/quant/onnxruntime_fp32_metrics.json
results/runs/rtdetr_vs_yolo26/A6_s42/quant/tensorrt_fp16_latency.json
results/runs/rtdetr_vs_yolo26/A6_s42/quant/tensorrt_fp16_metrics.json
results/runs/rtdetr_vs_yolo26/A6_s42/quant/tensorrt_int8_latency.json
results/runs/rtdetr_vs_yolo26/A6_s42/quant/tensorrt_int8_metrics.json
~~~

## 本轮实际提交变更文件清单

~~~text
CHANGELOG.md
results/handoff/issue-7-v6.md
results/rtdetr_vs_yolo26_quant_2026-10-08/autogit_manifest.json
results/rtdetr_vs_yolo26_quant_2026-10-08/pre_v6_quant_table.json
results/rtdetr_vs_yolo26_quant_2026-10-08/pre_v6_quant_table.md
results/rtdetr_vs_yolo26_quant_2026-10-08/quant_table.json
results/rtdetr_vs_yolo26_quant_2026-10-08/quant_table.md
results/runs/rtdetr_vs_yolo26/A2_s42/quant/export.json
results/runs/rtdetr_vs_yolo26/A2_s42/quant/fp16_build.json
results/runs/rtdetr_vs_yolo26/A2_s42/quant/fp16_layers.json
results/runs/rtdetr_vs_yolo26/A2_s42/quant/fp32_verification.json
results/runs/rtdetr_vs_yolo26/A2_s42/quant/int8_build.json
results/runs/rtdetr_vs_yolo26/A2_s42/quant/int8_layers.json
results/runs/rtdetr_vs_yolo26/A2_s42/quant/onnxruntime_fp32_latency.json
results/runs/rtdetr_vs_yolo26/A2_s42/quant/onnxruntime_fp32_metrics.json
results/runs/rtdetr_vs_yolo26/A2_s42/quant/tensorrt_fp16_latency.json
results/runs/rtdetr_vs_yolo26/A2_s42/quant/tensorrt_fp16_metrics.json
results/runs/rtdetr_vs_yolo26/A2_s42/quant/tensorrt_int8_latency.json
results/runs/rtdetr_vs_yolo26/A2_s42/quant/tensorrt_int8_metrics.json
results/runs/rtdetr_vs_yolo26/A3_b6_e300_s42/quant/fp16_build.json
results/runs/rtdetr_vs_yolo26/A3_b6_e300_s42/quant/fp16_layers.json
results/runs/rtdetr_vs_yolo26/A3_b6_e300_s42/quant/int8_build.json
results/runs/rtdetr_vs_yolo26/A3_b6_e300_s42/quant/int8_layers.json
results/runs/rtdetr_vs_yolo26/A3_b6_e300_s42/quant/tensorrt_fp16_latency.json
results/runs/rtdetr_vs_yolo26/A3_b6_e300_s42/quant/tensorrt_fp16_metrics.json
results/runs/rtdetr_vs_yolo26/A3_b6_e300_s42/quant/tensorrt_int8_latency.json
results/runs/rtdetr_vs_yolo26/A3_b6_e300_s42/quant/tensorrt_int8_metrics.json
results/runs/rtdetr_vs_yolo26/A3_s42/quant/fp16_build.json
results/runs/rtdetr_vs_yolo26/A3_s42/quant/fp16_layers.json
results/runs/rtdetr_vs_yolo26/A3_s42/quant/int8_build.json
results/runs/rtdetr_vs_yolo26/A3_s42/quant/int8_layers.json
results/runs/rtdetr_vs_yolo26/A3_s42/quant/tensorrt_fp16_latency.json
results/runs/rtdetr_vs_yolo26/A3_s42/quant/tensorrt_fp16_metrics.json
results/runs/rtdetr_vs_yolo26/A3_s42/quant/tensorrt_int8_latency.json
results/runs/rtdetr_vs_yolo26/A3_s42/quant/tensorrt_int8_metrics.json
results/runs/rtdetr_vs_yolo26/A4_b6_e300_s42/quant/fp16_build.json
results/runs/rtdetr_vs_yolo26/A4_b6_e300_s42/quant/fp16_layers.json
results/runs/rtdetr_vs_yolo26/A4_b6_e300_s42/quant/int8_build.json
results/runs/rtdetr_vs_yolo26/A4_b6_e300_s42/quant/int8_layers.json
results/runs/rtdetr_vs_yolo26/A4_b6_e300_s42/quant/tensorrt_fp16_latency.json
results/runs/rtdetr_vs_yolo26/A4_b6_e300_s42/quant/tensorrt_fp16_metrics.json
results/runs/rtdetr_vs_yolo26/A4_b6_e300_s42/quant/tensorrt_int8_latency.json
results/runs/rtdetr_vs_yolo26/A4_b6_e300_s42/quant/tensorrt_int8_metrics.json
results/runs/rtdetr_vs_yolo26/A4_s42/quant/fp16_build.json
results/runs/rtdetr_vs_yolo26/A4_s42/quant/fp16_layers.json
results/runs/rtdetr_vs_yolo26/A4_s42/quant/int8_build.json
results/runs/rtdetr_vs_yolo26/A4_s42/quant/int8_layers.json
results/runs/rtdetr_vs_yolo26/A4_s42/quant/tensorrt_fp16_latency.json
results/runs/rtdetr_vs_yolo26/A4_s42/quant/tensorrt_fp16_metrics.json
results/runs/rtdetr_vs_yolo26/A4_s42/quant/tensorrt_int8_latency.json
results/runs/rtdetr_vs_yolo26/A4_s42/quant/tensorrt_int8_metrics.json
results/runs/rtdetr_vs_yolo26/A5_s42/quant/fp16_build.json
results/runs/rtdetr_vs_yolo26/A5_s42/quant/fp16_layers.json
results/runs/rtdetr_vs_yolo26/A5_s42/quant/int8_build.json
results/runs/rtdetr_vs_yolo26/A5_s42/quant/int8_layers.json
results/runs/rtdetr_vs_yolo26/A5_s42/quant/tensorrt_fp16_latency.json
results/runs/rtdetr_vs_yolo26/A5_s42/quant/tensorrt_fp16_metrics.json
results/runs/rtdetr_vs_yolo26/A5_s42/quant/tensorrt_int8_latency.json
results/runs/rtdetr_vs_yolo26/A5_s42/quant/tensorrt_int8_metrics.json
results/runs/rtdetr_vs_yolo26/A6_s42/quant/fp16_build.json
results/runs/rtdetr_vs_yolo26/A6_s42/quant/fp16_layers.json
results/runs/rtdetr_vs_yolo26/A6_s42/quant/int8_build.json
results/runs/rtdetr_vs_yolo26/A6_s42/quant/int8_layers.json
results/runs/rtdetr_vs_yolo26/A6_s42/quant/tensorrt_fp16_latency.json
results/runs/rtdetr_vs_yolo26/A6_s42/quant/tensorrt_fp16_metrics.json
results/runs/rtdetr_vs_yolo26/A6_s42/quant/tensorrt_int8_latency.json
results/runs/rtdetr_vs_yolo26/A6_s42/quant/tensorrt_int8_metrics.json
~~~

# #165 QAT 模拟量化免训练诊断

按 [诊断任务](https://github.com/yybinaaa/detr1/issues/165#issuecomment-7231926404) 和 [目录修复及新前缀](https://github.com/yybinaaa/detr1/issues/165#issuecomment-7233372392) 执行。运行源码 537c437d5675c45ec50523feef6ccdb5b8b12ef6；KDG18 s42 best EMA SHA256 4e0328ccf5e5f21bf935ebbcdf6de50de39046ea5d23c02a7b8e551ac3af80b1。原生RC0，阶段耗时 206.663 秒（probe自报 205.0 秒）；5秒采样GPU总占用最高 2674 MiB，不是模型独占峰值。0训练、0正式QAT运行、0新引擎。

实际命令：

~~~bash
bash rtdetr_vs_yolo26/run.sh qat-probe --run outputs/rtdetr_vs_yolo26/KDG18_s42 --output outputs/rtdetr_vs_yolo26/qat_probe_r2/KDG18_s42
~~~

11设置均为同一349图验证集，COCO指标来自原始validation_metrics.json，与probe汇总逐项核对。原文件AP采用0–1比例；下表乘100。

| 设置 | AP50:95 (%) | AP50 (%) | 图数 |
|---|---:|---:|---:|
| fp32_unfused | 50.971289 | 71.609415 | 349 |
| fp32_fused | 50.973232 | 71.609209 | 349 |
| int8_entropy | 16.624292 | 19.119809 | 349 |
| int8_entropy_smoke12 | 11.103466 | 13.908006 | 349 |
| int8_tensorrt_scales | 50.724985 | 71.439909 | 349 |
| weights_only | 50.975365 | 71.830618 | 349 |
| inputs_only | 16.474034 | 18.899419 | 349 |
| int8_entropy_backbone | 17.270878 | 20.207712 | 349 |
| int8_entropy_encoder | 48.880324 | 68.315020 | 349 |
| int8_entropy_decoder | 50.926368 | 71.516308 | 349 |
| int8_entropy_no_tf32 | 16.514241 | 19.003503 | 349 |

TRT校准尺度 matched=57，missing=[]，unavailable=None。500图与12图校准使用同一原始列表，SHA256 815b333621611519a157d5ac4e6ec47c00c5c561a878b42247fd52cea0183f39。57行ranges.csv均有尺度比值。

## entropy_over_tensorrt 最小5行

| module | max | amax_entropy | clipped_share | amax_entropy_smoke | amax_tensorrt | entropy_over_tensorrt |
|---|---|---|---|---|---|---|
| backbone.res_layers.1.blocks.1.branch2b.conv | 5.835244655609131 | 0.3647027909755707 | 0.03763960754394531 | 0.3123495280742645 | 2.862964555621147 | 0.12738641498705 |
| backbone.res_layers.0.blocks.1.branch2b.conv | 6.557602882385254 | 0.40985018014907837 | 0.045905951447040544 | 0.28195324540138245 | 3.103365706279874 | 0.1320663495506567 |
| backbone.res_layers.3.blocks.0.branch2b.conv | 5.658542633056641 | 0.35365891456604004 | 0.010328349609375 | 0.2174244225025177 | 2.6592255532741547 | 0.1329931995165283 |
| backbone.res_layers.2.blocks.0.branch2a.conv | 13.038141250610352 | 0.814883828163147 | 0.07514961364746094 | 1.0438899993896484 | 5.648161347955465 | 0.1442741766677966 |
| encoder.input_proj.0.0 | 13.038141250610352 | 0.814883828163147 | 0.07514961364746094 | 1.0438899993896484 | 5.648161347955465 | 0.1442741766677966 |

## entropy_over_tensorrt 最大5行

| module | max | amax_entropy | clipped_share | amax_entropy_smoke | amax_tensorrt | entropy_over_tensorrt |
|---|---|---|---|---|---|---|
| encoder.fpn_blocks.0.bottlenecks.2.conv | 87.15739440917969 | 7.617760546505451 | 0.00037143798828125 | 7.284151501953602 | 7.2277271673083305 | 1.0539634895131733 |
| encoder.pan_blocks.1.conv3.conv | 36.66335678100586 | 11.528907112777233 | 0.000162724609375 | 11.703658726066351 | 10.299821361899376 | 1.1193307832914885 |
| decoder.input_proj.2.conv | 26.937925338745117 | 5.1429339880123734 | 0.0001652392578125 | 5.243920888751745 | 4.392972379922867 | 1.170718489266412 |
| encoder.pan_blocks.1.bottlenecks.2.conv | 42.716217041015625 | 7.466994971036911 | 0.000244560546875 | 7.492868531495333 | 6.066080458462238 | 1.2309422900285445 |
| encoder.pan_blocks.1.bottlenecks.0.conv | 34.542572021484375 | 6.07193648815155 | 0.000206298828125 | 6.08322462067008 | 4.494872633367777 | 1.3508584076613002 |

## 首次冒烟console原文（8图）

### QAT18-K

~~~text
QAT_EVAL 0 int8 0.45
QAT_EVAL 0 fp32 59.10
QAT_EVAL 4 int8 0.63
QAT_EVAL 4 fp32 59.10
~~~

### QAT18-KS

~~~text
QAT_EVAL 0 int8 0.53
QAT_EVAL 0 fp32 59.10
QAT_EVAL 4 int8 0.46
QAT_EVAL 4 fp32 59.10
~~~

### QAT18-RT

~~~text
QAT_EVAL 0 int8 13.16
QAT_EVAL 0 fp32 60.01
QAT_EVAL 4 int8 12.90
QAT_EVAL 4 fp32 60.01
~~~

## 验证与交接

新15项实机QAT回归0跳过/0错误/0失败，重新编译2个改动文件；经原封存SHA复用已通过的数据字节指纹、起点/输入SHA、Bash和CLI凭证。首次源准备器路径保护RC2和首次GPU目录错误RC1均保留；首次smoke_qat、空probe输出、原控制和三份全局console保持。新输出24个原生文件全SHA/状态保护，归档选择probe.json、ranges.csv及11个validation_metrics.json，共13原件；未提交数据、权重、引擎或原始预测。

检查点、校准、ONNX/cache来源见probe.json。environment.integration反映早期集成清单的历史差异；当前HEAD固定且repo_dirty=false，保留原files_match_current_code=false。checks/integrity.json给出实际验证与首次失败。

recorder不解析此诊断布局，unsupported字段见checks/recorder_scope.json；未构造训练元数据、best/last或训练索引，未运行inspect/catalog。诊断机械核对complete，整单#165及九个正式运行尚未完成，等待Claude判读；本报告不作科研根因判断。

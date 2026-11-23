# #155 KDG18 INT8 量化诊断与校准对照

固定执行源码 2607649f85e00cf72f01c580931315c304727591；#154 squash 合并版本。原 #151 best 权重、ONNX 与冻结 349 张验证图；输入1280、batch 1、default预处理、TensorRT 10.13.3.9。本轮未训练。

50项规定CPU测试全部通过，0skip；六个原模型recorder检查均complete，解析后的JSON结构与现有记录一致，原记录文件保留。

## 重放失败与执行范围

实验2原生RC1：60张探针的TRT FP16、INT8均与历史输出逐框完全一致；ORT FP32为0/60通过，计数均为300。ORT最大分数绝对差0.009919822216033936，按历史顺序最大框坐标绝对差4328.510877227784原图像素；该按序差不等于已证实的物理位移。原因尚未确定，原比较顺序、1e-5分数和0.001像素坐标容差均未修改，首次失败JSON、NPZ及完整日志留服务器。

已核查原图、冻结预处理源码、ONNX、引擎、预测哈希及版本；使用冻结#151预处理重建的当前张量与本次重放一致。#151没有保留输入张量dump，故不能声称直接比较过历史张量。身份核查后独立完成四组TRT测速。此次适用执行范围已完成，但全部验证通过为false。证据见 [replay.json](native/replay_s43/replay.json) 与 [身份核查范围](checks/replay_identity_scope.json)。

## 实验状态

| 实验 | 状态 | 内容 |
| --- | --- | --- |
| 1 | 完成 | 8份历史预测逐GT诊断，48个类/IoU单元 |
| 2 | 失败 | 60图：TRT FP16/INT8逐框完全一致；ORT FP32 0/60通过，原生RC1，原因未确定 |
| 3 | 完成 | s43原配方、独立重复及三个候选五臂 |
| 4 | 测速完成；跨种子未触发 | 4组P95；跨种子方法 [] |
| 5 | 完成 | 12个归档单元，3个模型种子 |
| 6 | 完成 | 4份五控制COCO评估与逐类覆盖 |
| 7 | 完成 | 4运行、2折、3预算，72个类/预算单元 |
| 8 | 完成 | 2x2总体和六类AP交互 |
| 9 | 完成 | baseline Δ 0.021645pp；repeat Δ -0.034868pp |
| 10 | 未触发 | 重抽样方法 []；父门见对应JSON |

## 预设门槛与候选

s43：相对同次baseline，AP提升至少0.10pp，overlap/porosity/slag/spatter四类在固定0.5分数阈值下的召回下降分别不超过1pp。所有过线方法均确认42、44；主要候选仅用于预先排序。

| 方法 | s43 ΔAP / pp | 四类固定阈值召回差 / pp | s43过线 |
| --- | --- | --- | --- |
| MinMax | -29.168518 | {"overlap": -48.214285714285715, "porosity": -12.713936430317851, "slag": -33.33333333333333, "spatter": -38.46153846153847} | False |
| Entropy2＋分层 | -0.077052 | {"overlap": 0.0, "porosity": 0.12224938875305402, "slag": -1.103752759381893, "spatter": -0.769230769230772} | False |
| MinMax＋分层 | -30.409026 | {"overlap": -48.214285714285715, "porosity": -11.430317848410759, "slag": -32.450331125827816, "spatter": -38.46153846153847} | False |

PASS43=[]；主要候选=None；PASS_DRAW=[]。

跨种子和重抽样父门实测值见 [cross_seed155.json](checks/cross_seed155.json)、[selection_draw155.json](checks/selection_draw155.json) 与 [resampling.csv](resampling.csv)。未触发的从属作业在表内保留父门数值。

## AP与召回对照

AP使用0–100百分数，差值为百分点；固定阈值召回与COCO AP、AR分别记账。raw AP、逐类数值与未触发原因见 [accuracy_recall.csv](accuracy_recall.csv)。

| 作业 | seed | 方法 | 状态 | AP / % | 同次baseline Δ / pp | 同权重TRT FP16 AP / % | PyTorch FP32 AP / % | 关键类固定召回差 / pp |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| s43 | 43 | 原配方重建 | 完成 | 49.7919 | 0.0000 | 50.1001 | 50.2388 | overlap: 0.0000 / porosity: 0.0000 / slag: 0.0000 / spatter: 0.0000 |
| s43 | 43 | 原配方独立重复 | 完成 | 49.7570 | -0.0349 | 50.1001 | 50.2388 | overlap: 0.0000 / porosity: 0.1222 / slag: 0.0000 / spatter: 0.0000 |
| s43 | 43 | MinMax | 完成 | 20.6234 | -29.1685 | 50.1001 | 50.2388 | overlap: -48.2143 / porosity: -12.7139 / slag: -33.3333 / spatter: -38.4615 |
| s43 | 43 | Entropy2＋分层 | 完成 | 49.7149 | -0.0771 | 50.1001 | 50.2388 | overlap: 0.0000 / porosity: 0.1222 / slag: -1.1038 / spatter: -0.7692 |
| s43 | 43 | MinMax＋分层 | 完成 | 19.3829 | -30.4090 | 50.1001 | 50.2388 | overlap: -48.2143 / porosity: -11.4303 / slag: -32.4503 / spatter: -38.4615 |
| s42 | 42 | MinMax | 未触发 | — | — | — | — | overlap: -48.2143 / porosity: -12.7139 / slag: -33.3333 / spatter: -38.4615 |
| s42 | 42 | Entropy2＋分层 | 未触发 | — | — | — | — | overlap: 0.0000 / porosity: 0.1222 / slag: -1.1038 / spatter: -0.7692 |
| s42 | 42 | MinMax＋分层 | 未触发 | — | — | — | — | overlap: -48.2143 / porosity: -11.4303 / slag: -32.4503 / spatter: -38.4615 |
| s44 | 44 | MinMax | 未触发 | — | — | — | — | overlap: -48.2143 / porosity: -12.7139 / slag: -33.3333 / spatter: -38.4615 |
| s44 | 44 | Entropy2＋分层 | 未触发 | — | — | — | — | overlap: 0.0000 / porosity: 0.1222 / slag: -1.1038 / spatter: -0.7692 |
| s44 | 44 | MinMax＋分层 | 未触发 | — | — | — | — | overlap: -48.2143 / porosity: -11.4303 / slag: -32.4503 / spatter: -38.4615 |

## 独占配对P95

同卡、相同功率上限与应用时钟设置。每组4轮FP16→INT8 / INT8→FP16交替，warmup50；每引擎4000次纯执行样本、1396帧端到端样本。原生逐轮样本保留在native/timing_s43_*/paired_timing.json。构建后全量评估的附带时延只作日志，正式速度表使用本节独占测量。

| 方法 | FP16纯P95 / ms | INT8纯P50 / ms | INT8纯P95 / ms | FP16端到端P95 / ms | INT8端到端P50 / ms | INT8端到端P95 / ms | 相对新INT8 baseline端到端P95变化 / % |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 原配方重建 | 2.0037 | 1.4278 | 1.5511 | 149.1010 | 84.5906 | 147.6596 | 0.0000 |
| MinMax | 2.0046 | 1.4233 | 1.5457 | 149.4939 | 84.5780 | 149.1490 | 1.0087 |
| Entropy2＋分层 | 2.0060 | 1.4244 | 1.5472 | 149.7544 | 84.7317 | 147.3623 | -0.2014 |
| MinMax＋分层 | 2.0032 | 1.4200 | 1.5455 | 149.9717 | 84.2742 | 148.3601 | 0.4744 |

纯执行P95相对FP16、端到端P95相对同次INT8 baseline的5%门及逐轮值见 [paired_p95.csv](paired_p95.csv)。

## 独立诊断与交互

逐目标诊断8份、48个类/IoU单元；分数/框交换4份，每份5个COCO控制及逐类覆盖率；两折阈值迁移4份、72个类/预算单元。GT、lost/gained、TP/FN/FP和全部349张图的分母已独立核对；阈值迁移按留出计数汇总，实际FP/image可超过拟合预算。

蒸馏×精度：12个归档单元、3个种子；六类总体交互 -0.044175pp。总体与六类交互、分数/框覆盖及阈值明细见 [cpu_tables.json](cpu_tables.json) 和native中的原生summary。

s43校准2×2交互、独立重建漂移见 [原生矩阵summary](native/s43/summary.json)、[baseline_check](native/s43/baseline_check.json)、[repeat_baseline_check](native/s43/repeat_baseline_check.json)。三份500图清单的SHA、独立图像哈希数和重叠见 [cohorts.json](cohorts.json)。

## 运行与归档

新INT8构建 5 次；CPU批量作业最多2个，单4090 GPU串行，CPU排除14/15、线程上限1。正式P95未与已记录的批量CPU或GPU作业重叠。构建耗时/大小见 [builds.csv](builds.csv)；命令、起止、RC与日志SHA见 [native_commands.json](native_commands.json)。

GPU显存为全卡已用显存的采样最大值，非连续硬件峰值；首构建未独立保留完整显存峰值序列。资源记录见 [resources.json](resources.json)。引擎、cache、权重、完整逐框预测、NPZ和完整日志保留服务器，未纳入Git。

当前结果覆盖同一冻结验证集；独立工件验收尚未进行。预设门判断和原生负结果均如实保留，科研判读由Claude跟进。

# #161 部分执行：A/C 与区间已完成，B 待修复

运行源码 d807dfe5fc2d453e0a193d29f7dad641f6e4b3f9（PR #162）；[任务 #161](https://github.com/yybinaaa/detr1/issues/161)。本单整体未完成。

实际通过108项CPU回归（0跳过）、14项原生早停检查、14组CLI、22份Python编译和2份Bash语法；首次执行层加载错误及B失败保留。24图面板和seed161的2000次抽样在本轮结果前封存。

## A：两折阈值与两种 JPEG 路由

5条流共15个策略均未通过完整离线质量门，其中4条快速流的12个组合无一入围。A0复现历史飞溅default 80/387、pil_draft 78/376、cv2_reduced2 77/373。AP使用工作阈值过滤前完整预测，同一流各策略共用同一个AP。

主策略A2的TP/FP（分母：overlap112、porosity1636、slag453、spatter130；349图）：

| 流 | AP50:95 (%) | overlap | porosity | slag | spatter | 通过 |
|---|---:|---:|---:|---:|---:|---|
| default | 50.661532 | 108/306 | 521/306 | 317/328 | 76/356 | 否 |
| cv2_reduced2 | 50.746631 | 110/300 | 533/312 | 312/313 | 76/357 | 否 |
| pil_draft | 50.826542 | 110/306 | 531/312 | 321/327 | 75/349 | 否 |
| B1 | 50.693024 | 108/309 | 525/298 | 316/330 | 75/344 | 否 |
| B2 | 50.742843 | 108/309 | 530/314 | 319/329 | 75/342 | 否 |

全策略、未舍入计数与阈值见[operating_points.csv](tables/operating_points.csv)和[thresholds.csv](tables/thresholds.csv)。B1/B2分别按JPEG短边路由129/286图，路由清单冻结。

## B：实现运行错误

online RC1；kdg161_deploy.py:357将JSON字符串root传入要求Path的old.lock_images，报str无resolve。没有完整B摘要，不补造线上结果或D判定。原始失败日志及退出码在native/logs，完整命令文本及原件SHA见checks/runtime.json（原件仍留服务器）；已[同单请求修复](https://github.com/yybinaaa/detr1/issues/161#issuecomment-7196501199)。成功A/C不重跑。

## C：原 ORT 1.18.0 的全量复验

PA18-B0 s42原ONNX，与A/B的原KDG18 INT8分别比较。T0/T1同一CUDA session，T2独立进程，各349图；关键GT翻转触发两组各两进程的24图机制对照。实际1143图次：1095 CUDA、48 CPU。原生科学RC1、完整性true，外层阶段RC0；保留原1e-5分数/0.001原图像素容差。

| 比较 | 图数 | 严格通过 | GT集合变化图数 | 总AP差(pp) |
|---|---:|---:|---:|---:|
| T0_vs_historical | 349 | 53/349 | 1 | +0.000959500 |
| T1_vs_T0 | 349 | 75/349 | 3 | -0.002634129 |
| T2_vs_T0 | 349 | 0/349 | 2 | -0.000555279 |
| no_tf32_2_vs_no_tf32_1 | 24 | 4/24 | 0 | +0.000000000 |
| cpu_2_vs_cpu_1 | 24 | 24/24 | 0 | +0.000000000 |

T1气孔丢失GT2184、找回1219/1690；T2气孔找回1690、飞溅丢失2797。逐GT集合另列，不能只用净TP差。24图中TF32=0与CPU相对各自同图T0均丢失气孔GT2202；小面板仅用于机制诊断，不外推全验证集或确定算子原因。历史只有3图有原始输入/图输出可比，其余346图只比较原有序预测；本轮T0/T1/T2保存同一份逐图输入及原始输出，并核验raw重现后处理。

六类、逐图GT得失和匹配后数值差见[ort_class_counts.csv](tables/ort_class_counts.csv)、[ort_image_class_changes.csv](tables/ort_image_class_changes.csv)和[native/C/summary.json](native/C/summary.json)。

## 区间、资源与范围

固定种子/索引的2000次配对重抽样完成；点门槛不受区间改变。各指标有效次数及描述性95%区间见[paired_intervals.csv](tables/paired_intervals.csv)。以模型、阈值和已重复使用的349图开发验证集固定为条件，无可信独立工件验收数据。

A/B阶段27.628s（含B失败），C阶段123.969s，CPU区间238.939s。这些是阶段耗时。C五秒采样整卡已用显存峰17921MiB，含桌面。首20图实测/投影及输入磁盘字节见checks/runtime.json。

## D 与后续

因缺有效B回执，D仍NOT_EVALUATED，未执行D门、训练、J臂评估或新引擎。0次训练，无recorder新run可inspect/catalog。等待Claude修复B路径与非破坏恢复入口；原成功阶段、首次失败、输入和未舍入阈值保留。#123不在本轮范围。

原图、权重、完整预测、大数组和逐帧记录留服务器，逐文件SHA/大小见[server_output_manifest.json](checks/server_output_manifest.json)。本目录只归档轻量原生回执、清单及小表；科研判读和台账由Claude接续。

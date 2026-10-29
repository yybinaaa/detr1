# Issue82：V4独立副本恢复与评分探针

执行源固定 08b22e8068d560db2b6d56b98f3a191b9756f942；新运行V4_resume82_s42从#80原件的epoch24 pending复制恢复；原V4_s42/console及旧partial档案只读。原1–23轮字节保持，首次最大best100，最终120轮，early_stopped=false，配方1280/物理有效6/seed42/120计划/100降LR/patience20。COCO原初始化721/736、15类别头，恢复段未重新fresh初始化；不能称worker RNG与不中断过程bitwise相同。

## 正式指标（百分数；同验证集的独立权重重载评估）

| 口径 | epoch | AP50:95 | AP50 | AP75 | overlap | porosity | slag | spatter | undercut | weld |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| best | 100 | 50.187552 | 71.142302 | 48.823125 | 54.598040 | 14.067158 | 27.217599 | 15.801015 | 95.141513 | 94.299987 |
| last | 120 | 49.468563 | 70.265721 | 47.928393 | 53.462055 | 13.862096 | 26.829172 | 14.830049 | 94.314716 | 93.513290 |

weld为合格焊缝；六类宏均值已核。训练期best仅用于选轮，不代替上述正式AP。

## 实际执行与耗时

- train：native RC0 / 12368.634998887079秒；独立CPU校验RC0 / 8.00810420094058秒，proof/seal通过。
- best：native RC0 / 32.642620434984565秒；独立CPU校验RC0 / 8.509831823874265秒，proof/seal通过。
- last：native RC0 / 32.297257856000215秒；独立CPU校验RC0 / 8.508090111194178秒，proof/seal通过。

新native累计 12433.574877178064秒 <18000；原失败 3171.6088373379316秒单列，含原失败合计 15605.183714515995秒。run_report内部 12359.967230374925秒仅续训段；CPU探针/审计/guard不计native限时。
allocated峰值 16720.85595703125 MiB、reserved 17434.0 MiB；整卡原生/外部采样最大分别 18529.0 / 18529.0 MiB，为采样观测。latency/FPS/FLOPs/统计显著性均null（本任务未测）。

## 评分探针、内部重试与硬件记录

100个fresh独立CPU unified_eval --fast恰好执行各一次：RC0=100，失败0，成功的12项数值向量1种；349 unique IDs和预测/标注/split前后SHA/bytes一致，继续门槛passed。只说明本批条件可重复，不能排除所有静默错误。

- train完整console：内部失败 10 次，最长连续失败 2 次，RC分布 {'-11': 10}，失败种类 {'SIGSEGV': 10}；恢复成功所在attempt [3, 2, 2, 2, 2, 2, 2, 2, 2]。PR81内部max_attempts=8，控制器没有独立retry/resume。
- best完整console：内部失败 0 次，最长连续失败 0 次，RC分布 {}，失败种类 {}；恢复成功所在attempt []。PR81内部max_attempts=8，控制器没有独立retry/resume。
- last完整console：内部失败 0 次，最长连续失败 0 次，RC分布 {}，失败种类 {}；恢复成功所在attempt []。PR81内部max_attempts=8，控制器没有独立retry/resume。

journalctl只读RC0：5条MCE和108条Python segfault，原文在evidence；dmesg RC1无权限错误保留，未sudo或改硬件。根因null；科学解释与台账由Claude处理。

## 归档核对与保护

- 新档案 results/runs/rtdetr_vs_yolo26/V4_resume82_s42；探针 results/rtdetr_vs_yolo26_eval_crash_probe_2026-10-30。原autogit只对这两项执行，AUTOGIT=1/PUSH=0；无权重/rawpred/data/env/凭据，非log源字节与head200/tail5000日志变换逐项核验。
- inspect真实complete、errors空；目录名与矩阵实验V4差异为issue明确预期warning：["矩阵实验 V4 与运行目录 V4_resume82 不同，可能为衍生控制实验"]
- catalog旧68条与duplicates逐条不变，新增V4_resume82_s42一条为69；旧V4_s42仍partial。P基线08与执行源相同；探针autogit_manifest.code_commit是归档时P的HEAD，不能冒充评分执行源。
- 首次pre_probe缺少ignored split manifest的RC1和归档前C82缺作者的RC1均保留：原清单复制、不重split；作者仅在新P82沿用已验证P80已有身份。所有独立修正有新源/新输出/实际RC及原失败绑定；成功native、100探针未重跑。
- post_native完整保护RC0；R禁止所有Git，R元文件/旧源/环境/数据/权重/旧预测、原V4及旧归档在保护范围内。C82冻结08，旧C/C80不更新；完整console/权重/rawpred服务器保留，Git只收合同小文件。
- 本文件记录机械归档事实；正常push/官方父图treeblob、本地完整原件、issue强ACK及原controller最后guard/退出八锁/closure还需各自真实回执，不能以native complete冒称最终交付。#84等待这些适用门槛。

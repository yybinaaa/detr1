# Issue #55：M1 seed42 执行回报

评估结论：有执行路径隔离建议并已执行。按人类指定顺序，在H1完整回报后执行M1；使用全新执行/发布克隆，保留示例中的旧diag3和全部历史结果。M1从独立完整COCO权重开始，原训练/正式best/last三命令均实际RC0，独立CPU校验通过。

## 配方与原生命令

- 固定执行代码：efdff8e45fd86f6a313024169b4d6b64dd8e90b6；1280 stretch、physical batch6、seed42、AMP/EMA/AdamW、120轮上限/第100轮学习率×0.1、全程强增强；M1相对D2仅use_go_indices由True变False，并开patience20；loss_ddf保持0、温度5。
- CPU：8项早停测试实际OK，配置输出 M1 120 [100] 0.0 5 False 20 100000000 100000000；独立D2/M1完整COCO模型/criterion/EMA初始化与完整数据/历史保护核验通过。
- bash dfine_weld/run.sh train M1 --seed 42
- bash dfine_weld/run.sh evaluate M1 --seed 42 --weights best
- bash dfine_weld/run.sh evaluate M1 --seed 42 --weights last
- 不在原R目录执行Git；执行C55固定不更新，归档在独立P55。没有重训/续训/调batch/调尺寸/补种子，未调用旧实验评估。

## 训练与正式评估

M1在第62轮合法早停，首次训练期全局最佳为第42轮；early_stop原5字段、连续0..N-1、全部loss及12个COCO指标、best/last model与EMA/1280 buffer/权重SHA、原349唯一ID/annotation/split及六类宏平均均实际核对。best/last采用原独立正式评估，未用训练期AP替代。

AP为百分数；best为主，last仅作本次停止轮对照，不与满120轮历史last比较。

|模型|权重|AP50:95|AP50|AP75|overlap|porosity|slag|spatter|undercut|weld|首次best轮|所选轮|实际N|
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|M1|best|50.165096|70.009775|49.308127|56.123103|14.291406|29.046028|12.877606|93.989938|94.662496|42|42|62|
|M1|last|49.209619|68.994042|48.146448|52.593040|14.227888|28.801352|11.201469|93.771902|94.662064|42|62|62|
|D2|best|49.976531|70.138834|47.733293|53.062699|14.304573|30.185113|12.216015|94.815237|95.275547|40|40|120|
|D1|best|49.574493|69.629282|48.105356|51.889649|13.798786|29.496160|12.018217|94.626697|95.617447|32|32|120|
|A6|best|49.713577|71.106349|47.155754|51.223310|14.779020|28.316434|13.350316|94.634433|95.977948|59|59|120|

M1−A6 best AP50:95：+0.451519319 pp；M1−D2：+0.188565549 pp。机械差值未达issue规定的0.8 pp线；科研解释和台账留给Claude。

## 第10、20、30、40与停止轮训练期验证AP

|epoch（one-based）|训练期AP50:95 %|
|---:|---:|
|10|42.699120|
|20|48.861243|
|30|49.603805|
|40|49.466072|
|62|49.209635|

## 实际资源

|模型|实际N|原生训练秒|整条train命令秒|allocated MiB|reserved MiB|整卡采样峰值下界 MiB|
|---|---:|---:|---:|---:|---:|---:|
|M1|62|7153|7158.10025268211|15461|null|19213|
|D2|120|13738|null|15344|null|null|
|D1|120|8519|null|15344|null|null|
|A6|120|15974.054736803984|null|16718.8837890625|17854.0|null|

D-FINE日志max mem是torch.cuda.max_memory_allocated()/1024²的整数MiB；与独立nvidia-smi整卡采样下界分列。D2/D1的原生训练时间、max mem来自各自原console；未记录的整条命令/整卡采样/reserved为null。A6来自原run_report；原max_gpu_used_mb保留原值，未确证单位，MiB列留null。各字段源路径/SHA见issue55_summary/source_manifest.json，未套用#59或其他运行值。

## 归档核对

- [M1原生归档及完整CSV/来源](../runs/dfine_weld/M1_s42/)：issue55_summary包含5行整体、30行逐类与62行真实曲线；issue55_evidence保存原命令、真实RC、独立CPU校验与保护回执。
- [M1索引](../../research_index/records/M1_s42.json)：实际inspect complete/errors []/warnings []；catalog全部旧记录保持，仅新增M1。
- 原生归档提交：0b453be2602025c10c01c05df1835dafbe3ee78a
- 正常push、官方commit/tree/blob逐原bytes核验、唯一issue评论正文回读及全新本地交付包/最后fullguard，以后续真实交付回执为准。
- 历史A6按原config、split_manifest和原正式queue receipt绑定同一annotation/预测/权重，不要求旧预测补新D-FINE字段；所有历史只读原bytes，未补训或重评。
- 未测速度/FPS/FLOPs与统计显著性；同一验证集选best，未声称独立测试集。

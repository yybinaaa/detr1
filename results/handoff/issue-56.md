# Issue #56：M2 seed42 执行回报

评估结论：有执行路径隔离建议并已执行。按人类指定顺序，在H1、G6、M1均完整回报与验收后执行M2；使用全新执行/发布克隆，保留示例中的旧diag3和全部历史结果。M2从独立完整COCO权重开始，原训练/正式best/last三命令均实际RC0，独立CPU校验通过。

## 配方与原生命令

- 固定执行代码：6b1398bfc0eb241f6774ab8c64b4b486909070d3；1280 stretch、physical batch6、seed42、AMP/EMA/AdamW、120轮上限/第100轮学习率×0.1、全程强增强；M2相对D1仅use_go_indices由True变False，并开patience20；loss_ddf保持1.5、温度5。
- CPU：8项早停测试实际OK，配置输出 M2 120 [100] 1.5 5 False 20 100000000 100000000；独立D1/M2完整COCO模型/criterion/EMA初始化与完整数据/历史保护核验通过。
- bash dfine_weld/run.sh train M2 --seed 42
- bash dfine_weld/run.sh evaluate M2 --seed 42 --weights best
- bash dfine_weld/run.sh evaluate M2 --seed 42 --weights last
- 不在原R目录执行Git；执行C56固定不更新，归档在独立P56。没有重训/续训/调batch/调尺寸/补种子，未调用旧实验评估。

## 训练与正式评估

M2在第63轮合法早停，首次训练期全局最佳为第43轮；early_stop原5字段、连续0..N-1、全部loss及12个COCO指标、best/last model与EMA/1280 buffer/权重SHA、原349唯一ID/annotation/split及六类宏平均均实际核对。best/last采用原独立正式评估，未用训练期AP替代。

AP为百分数；best为主，last仅作本次停止轮对照，不与满120轮历史last比较。

|模型|权重|AP50:95|AP50|AP75|overlap|porosity|slag|spatter|undercut|weld|首次best轮|所选轮|实际N|
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|M2|best|49.726621|70.531979|47.889765|51.474112|14.679676|30.255873|12.669511|94.169167|95.111388|43|43|63|
|M2|last|49.180219|70.316300|47.362891|49.824801|14.257824|28.940832|12.415496|94.640157|95.002203|43|63|63|
|M1|best|50.165096|70.009775|49.308127|56.123103|14.291406|29.046028|12.877606|93.989938|94.662496|42|42|62|
|D1|best|49.574493|69.629282|48.105356|51.889649|13.798786|29.496160|12.018217|94.626697|95.617447|32|32|120|
|D2|best|49.976531|70.138834|47.733293|53.062699|14.304573|30.185113|12.216015|94.815237|95.275547|40|40|120|
|A6|best|49.713577|71.106349|47.155754|51.223310|14.779020|28.316434|13.350316|94.634433|95.977948|59|59|120|

M2−A6 best AP50:95：+0.013044353 pp；M2−D1：+0.152128253 pp。与issue规定0.8 pp阈值的机械对照：未达；科研解释和台账留给Claude。

## 第10、20、30、40与停止轮训练期验证AP

|epoch（one-based）|训练期AP50:95 %|
|---:|---:|
|10|43.153589|
|20|48.099473|
|30|49.037600|
|40|49.397229|
|63|49.180244|

## 实际资源

|模型|实际N|原生训练秒|整条train命令秒|allocated MiB|reserved MiB|整卡采样峰值下界 MiB|
|---|---:|---:|---:|---:|---:|---:|
|M2|63|7274|7276.754359378945|15461|null|19224|
|M1|62|7153|7158.10025268211|15461|null|19213|
|D1|120|8519|null|15344|null|null|
|D2|120|13738|null|15344|null|null|
|A6|120|15974.054736803984|null|16718.8837890625|17854.0|null|

D-FINE日志max mem是torch.cuda.max_memory_allocated()/1024²的整数MiB；与独立nvidia-smi整卡采样下界分列。M1来自已封存原生训练验证与实际命令/整卡采样回执；D1/D2的原生训练时间、max mem来自各自原console，未记录的整条命令/整卡采样/reserved为null。A6来自原run_report；原max_gpu_used_mb保留原值，未确证单位，MiB列留null。各字段源路径/SHA见issue56_summary/source_manifest.json，未套用#59或其他运行值。

## 归档核对

- [M2原生归档及完整CSV/来源](../runs/dfine_weld/M2_s42/)：issue56_summary包含6行整体、36行逐类与63行真实曲线；issue56_evidence保存原命令、真实RC、独立CPU校验与保护回执。
- [M2索引](../../research_index/records/M2_s42.json)：实际inspect complete/errors []/warnings []；catalog全部旧记录保持，仅新增M2。
- 原生归档提交：57fa6f90dbac948b9f972e83e1d17f29f71b6fd9
- 正常push、官方commit/tree/blob逐原bytes核验、唯一issue评论正文回读及全新本地交付包/最后fullguard，以后续真实交付回执为准。
- 历史A6按原config、split_manifest和原正式queue receipt绑定同一annotation/预测/权重，不要求旧预测补新D-FINE字段；所有历史只读原bytes，未补训或重评。
- 未测速度/FPS/FLOPs与统计显著性；同一验证集选best，未声称独立测试集。

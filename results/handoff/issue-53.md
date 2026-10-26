# Issue #53：G6 seed42 执行回报

评估结论：有执行路径隔离建议并已执行。按人类指定顺序，在H1完整回报后执行G6；使用全新执行/发布克隆，保留示例中的旧diag3和全部历史结果。G6从独立完整COCO权重开始，原训练/正式best/last三命令均实际RC0，独立CPU校验通过。

## 配方与原生命令

- 固定执行代码：99d57649a00f3606e9c9633232877757623314fe；1280 stretch、physical batch6、seed42、AMP/EMA/AdamW、120轮上限/第100轮学习率×0.1、全程强增强；G6相对D1仅loss_ddf由1.5变3.0，并开patience20。
- CPU：8项早停测试实际OK，配置输出 G6 120 [100] 3.0 5 True 20 100000000 100000000；独立D1/G6完整COCO模型/criterion/EMA初始化与完整数据/历史保护核验通过。
- bash dfine_weld/run.sh train G6 --seed 42
- bash dfine_weld/run.sh evaluate G6 --seed 42 --weights best
- bash dfine_weld/run.sh evaluate G6 --seed 42 --weights last
- 不在原R目录执行Git；执行C53固定不更新，归档在独立P53。没有重训/续训/调batch/调尺寸/补种子，未调用旧实验评估。

## 训练与正式评估

G6在第61轮合法早停，首次训练期全局最佳为第41轮；early_stop原5字段、连续0..N-1、全部loss及12个COCO指标、best/last model与EMA/1280 buffer/权重SHA、原349唯一ID/annotation/split及六类宏平均均实际核对。best/last采用原独立正式评估，未用训练期AP替代。

AP为百分数；best为主，last仅作本次停止轮对照，不与满120轮历史last比较。

|模型|权重|AP50:95|AP50|AP75|overlap|porosity|slag|spatter|undercut|weld|首次best轮|所选轮|实际N|
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|G6|best|49.387290|69.243214|47.336166|52.017655|14.519258|28.552232|11.017410|95.282082|94.935103|41|41|61|
|G6|last|48.509039|68.457449|47.212647|49.186849|14.473331|27.993304|11.312257|94.028146|94.060345|41|61|61|
|D1|best|49.574493|69.629282|48.105356|51.889649|13.798786|29.496160|12.018217|94.626697|95.617447|32|32|120|
|G2|best|49.714431|69.961415|47.830203|54.650999|14.136923|28.780225|11.829933|94.146559|94.741948|33|33|60|
|A6|best|49.713577|71.106349|47.155754|51.223310|14.779020|28.316434|13.350316|94.634433|95.977948|59|59|120|

G6−A6 best AP50:95：-0.326286853 pp；G6−D1：-0.187202953 pp。机械差值未达issue规定的0.8 pp线；科研解释和台账留给Claude。

## 第10、20、30、40与停止轮训练期验证AP

|epoch（one-based）|训练期AP50:95 %|
|---:|---:|
|10|44.615192|
|20|48.207745|
|30|48.445450|
|40|48.985200|
|61|48.509209|

## 实际资源

|模型|实际N|原生训练秒|整条train命令秒|allocated MiB|reserved MiB|整卡采样峰值下界 MiB|
|---|---:|---:|---:|---:|---:|---:|
|G6|61|6964|6967.394281117944|15461|null|19213|
|D1|120|8519|null|15344|null|null|
|G2|60|6822|null|15344|null|null|
|A6|120|15974.054736803984|null|16718.8837890625|17854.0|null|

D-FINE日志max mem是torch.cuda.max_memory_allocated()/1024²的整数MiB；与独立nvidia-smi整卡采样下界分列。D1/G2的原生训练时间、max mem来自各自原console；未记录的整条命令/整卡采样/reserved为null。A6来自原run_report；原max_gpu_used_mb保留原值，未确证单位，MiB列留null。各字段源路径/SHA见issue53_summary/source_manifest.json，未套用#59或其他运行值。

## 归档核对

- [G6原生归档及完整CSV/来源](../runs/dfine_weld/G6_s42/)：issue53_summary包含5行整体、30行逐类与61行真实曲线；issue53_evidence保存原命令、真实RC、独立CPU校验与保护回执。
- [G6索引](../../research_index/records/G6_s42.json)：实际inspect complete/errors []/warnings []；catalog全部旧记录保持，仅新增G6。
- 原生归档提交：fa5d8d5f95dd7f34470be6df62b535519ca8f349
- 正常push、官方commit/tree/blob逐原bytes核验、唯一issue评论正文回读及全新本地交付包/最后fullguard，以后续真实交付回执为准。
- 首次出版辅助采集器要求旧A6预测具有D-FINE新annotation_sha256字段，在归档/提交前RC1退出；旧源/RC/log与空summary原件保留。新v2按A6原config、split_manifest和原正式queue receipt绑定同一annotation/预测/权重，独立新路径重新采集通过；未重评任何历史运行。
- 未测速度/FPS/FLOPs与统计显著性；同一验证集选best，未声称独立测试集。

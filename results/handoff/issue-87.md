<!-- issue87_KQ2_phase_result -->
# Issue87：KQ2 阶段结果（五款原生已完成，最终保护/CPU诊断/整项交付尚待）

KQ2 以120轮上限和20轮早停在第 104 轮结束，first global best 为第 84 轮；实际训练跨过计划第100轮降LR节点；原调度及配方保持。seed42、1280 stretch、physical/effective batch6、grad1、weight_decay0.0001、完整1865train/349val六类、fresh完整COCO且无resume。每epoch原drop_last实际310批/1860样本，不将其称为每epoch全部1865样本。实际721/736权重键匹配，15个类别头参数键初始化，类别数仍六。固定执行源码 4f11ed56a50bec1e2a02b9c8d59b51a0bd30d655。

本项基于V3K只将decoder num_queries从300改为200，postprocessor top queries仍300且learnt_init_query=false；matcher分类代价1/GIoU代价2、criterion GIoU权重2及VFL权重3/alpha0.75/gamma2、DN100及其余配方保持。未从V3K/KC5/KG4/KD2/KL3 best或smoke权重初始化。

|正式口径|epoch|AP50:95 (%)|AP50 (%)|AP75 (%)|
|---|---:|---:|---:|---:|
|best|84|50.144567|70.549559|49.999410|
|last|104|50.128700|70.960580|49.656620|

|类别|best AP50:95 (%)|last AP50:95 (%)|
|---|---:|---:|
|overlap|55.726573|54.578661|
|porosity|14.916075|14.995640|
|slag|28.000771|27.885253|
|spatter|13.612279|14.441025|
|undercut|94.814772|94.970335|
|weld（合格焊缝）|93.796933|93.901286|

原train/best/last及各独立CPU validator均实际RC0；checkpoint/model/EMA/实际1280缓冲、1..104逐轮连续有限指标、firstbest/last/早停、349unique IDs/12finite COCO及六类宏均值通过。训练期AP不替代上表独立正式重载评估。

正式train/best/last命令秒：13296.757272646995, 31.888892324874178, 32.36093675903976；原smoke 49.133920434862375 秒已计入累计 13410.141022165772 秒，小于21600秒。CPU审计/guard/归档/等待另计。run_report内部耗时、allocated峰值与各阶段整卡采样峰值分别见evidence JSON，不混同口径。

原COCO内部max_attempts3保持；完整console失败事件/真实RC/最长连续失败/recovered与attempt2+日志文件数量分别见evidence，不把内部尝试当外层独立重跑。只修改本项进程CPU允许集0..13,16..31，排除同核14/15，GPU OMP/MKL4；原logger与全局CPU配置不改。无证据不确定CPU硬件因果。

归档 results/runs/rtdetr_vs_yolo26/KQ2_s42；inspect complete，errors/warnings空，catalog旧78条和duplicates不变新增一条为79。console仅head200/tail5000进入Git，完整原件、权重/原预测保留服务器，后两者不称已下载或提交。科学解释与台账由Claude维护。KC5/KG4/KD2/KL3既有阶段已完成交付且保持原件；本项原生训练/正式best-last已通过。五款native均已完成，但本款正常push/官方原父图treeblob/本地原件/同一issue回报/四receipt强ACK、随后原全native保护及最终CPU v3k_variants_errors与整项交付仍待。


## 既往阶段记录（旧待办以本节为准）

<!-- issue87_KL3_phase_result -->
# Issue87：KL3 阶段结果（KC5/KG4/KD2保持已完成，其余一项尚待）

KL3 以120轮上限和20轮早停在第 67 轮结束，first global best 为第 47 轮；实际未达到计划第100轮降LR节点。seed42、1280 stretch、physical/effective batch6、grad1、weight_decay0.0001、完整1865train/349val六类、fresh完整COCO且无resume。每epoch原drop_last实际310批/1860样本，不将其称为每epoch全部1865样本。实际721/736权重键匹配，15个类别头参数键初始化，类别数仍六。固定执行源码 4f11ed56a50bec1e2a02b9c8d59b51a0bd30d655。

本项基于V3K只将criterion loss GIoU权重改为3；matcher分类代价1/GIoU代价2、criterion VFL权重3/alpha0.75/gamma2、DN100、decoder/postprocessor queries300及其余配方保持。未从V3K/KC5/KG4/KD2 best或smoke权重初始化。

|正式口径|epoch|AP50:95 (%)|AP50 (%)|AP75 (%)|
|---|---:|---:|---:|---:|
|best|47|49.646343|70.224976|48.634465|
|last|67|49.105159|69.457754|47.102106|

|类别|best AP50:95 (%)|last AP50:95 (%)|
|---|---:|---:|
|overlap|55.431221|53.480605|
|porosity|13.946034|14.275478|
|slag|28.291730|28.288122|
|spatter|13.644314|11.839346|
|undercut|93.449041|93.150355|
|weld（合格焊缝）|93.115718|93.597048|

原train/best/last及各独立CPU validator均实际RC0；checkpoint/model/EMA/实际1280缓冲、1..67逐轮连续有限指标、firstbest/last/早停、349unique IDs/12finite COCO及六类宏均值通过。训练期AP不替代上表独立正式重载评估。

正式train/best/last命令秒：8653.110011555022, 33.37849367293529, 32.90039798687212；原smoke 47.12247215490788 秒已计入累计 8766.511375369737 秒，小于21600秒。CPU审计/guard/归档/等待另计。run_report内部耗时、allocated峰值与各阶段整卡采样峰值分别见evidence JSON，不混同口径。

原COCO内部max_attempts3保持；完整console失败事件/真实RC/最长连续失败/recovered与attempt2+日志文件数量分别见evidence，不把内部尝试当外层独立重跑。只修改本项进程CPU允许集0..13,16..31，排除同核14/15，GPU OMP/MKL4；原logger与全局CPU配置不改。无证据不确定CPU硬件因果。

归档 results/runs/rtdetr_vs_yolo26/KL3_s42；inspect complete，errors/warnings空，catalog旧77条和duplicates不变新增一条为78。console仅head200/tail5000进入Git，完整原件、权重/原预测保留服务器，后两者不称已下载或提交。科学解释与台账由Claude维护。KC5/KG4/KD2既有阶段已完成并保持原件；其余KQ2仅smoke已通过，尚未正式训练；最终CPU v3k_variants_errors与整个issue交付仍待。每款须正常push、官方原父图/tree/blob、本地原件及同一issue回报的四receipt强ACK后才下一款。


## 既往阶段记录（旧待办以本节为准）

<!-- issue87_KD2_phase_result -->
# Issue87：KD2 阶段结果（KC5/KG4保持已完成，其余两项尚待）

KD2 以120轮上限和20轮早停在第 107 轮结束，first global best 为第 87 轮；训练实际达到107轮，计划降LR节点为100轮。seed42、1280 stretch、physical/effective batch6、grad1、weight_decay0.0001、完整1865train/349val六类、fresh完整COCO且无resume。每epoch原drop_last实际310批/1860样本，不将其称为每epoch全部1865样本。实际721/736权重键匹配，15个类别头参数键初始化，类别数仍六。固定执行源码 4f11ed56a50bec1e2a02b9c8d59b51a0bd30d655。

本项基于V3K只将DN去噪查询改为200；matcher分类代价1/GIoU代价2、criterion VFL权重3/alpha0.75/gamma2及loss GIoU2、decoder/postprocessor queries300及其余配方保持。未从V3K/KC5/KG4 best或smoke权重初始化。

|正式口径|epoch|AP50:95 (%)|AP50 (%)|AP75 (%)|
|---|---:|---:|---:|---:|
|best|87|49.846977|69.949559|48.001727|
|last|107|49.260513|69.143316|47.641359|

|类别|best AP50:95 (%)|last AP50:95 (%)|
|---|---:|---:|
|overlap|54.858373|54.718259|
|porosity|14.242168|13.909727|
|slag|27.550790|26.895506|
|spatter|12.018296|11.542124|
|undercut|95.329660|95.120234|
|weld（合格焊缝）|95.082574|93.377230|

原train/best/last及各独立CPU validator均实际RC0；checkpoint/model/EMA/实际1280缓冲、1..107逐轮连续有限指标、firstbest/last/早停、349unique IDs/12finite COCO及六类宏均值通过。训练期AP不替代上表独立正式重载评估。

正式train/best/last命令秒：13994.271829736885, 32.86202451703139, 33.380179796833545；原smoke 49.161887059919536 秒已计入累计 14109.67592111067 秒，小于21600秒。CPU审计/guard/归档/等待另计。run_report内部耗时、allocated峰值与各阶段整卡采样峰值分别见evidence JSON，不混同口径。

原COCO内部max_attempts3保持；完整console失败事件/真实RC/最长连续失败/recovered与attempt2+日志文件数量分别见evidence，不把内部尝试当外层独立重跑。只修改本项进程CPU允许集0..13,16..31，排除同核14/15，GPU OMP/MKL4；原logger与全局CPU配置不改。无证据不确定CPU硬件因果。

归档 results/runs/rtdetr_vs_yolo26/KD2_s42；inspect complete，errors/warnings空，catalog旧76条和duplicates不变新增一条为77。console仅head200/tail5000进入Git，完整原件、权重/原预测保留服务器，后两者不称已下载或提交。科学解释与台账由Claude维护。KC5/KG4既有阶段已完成并保持原件；其余KL3/KQ2仅smoke已通过，尚未正式训练；最终CPU v3k_variants_errors与整个issue交付仍待。每款须正常push、官方原父图/tree/blob、本地原件及同一issue回报的四receipt强ACK后才下一款。


## 既往阶段记录（旧待办以本节为准）

<!-- issue87_KG4_phase_result -->
# Issue87：KG4 阶段结果（KC5保持已完成，其余三项尚待）

KG4 以120轮上限和20轮早停在第 94 轮结束，first global best 为第 74 轮；实际未到第100轮降LR节点。seed42、1280 stretch、physical/effective batch6、grad1、weight_decay0.0001、完整1865train/349val六类、fresh完整COCO且无resume。每epoch原drop_last实际310批/1860样本，不将其称为每epoch全部1865样本。实际721/736权重键匹配，15个类别头参数键初始化，类别数仍六。固定执行源码 4f11ed56a50bec1e2a02b9c8d59b51a0bd30d655。

本项基于V3K只将Hungarian matcher GIoU代价改为4；matcher分类代价1、criterion VFL权重3/alpha0.75/gamma2、DN100、decoder/postprocessor queries300及其余配方保持。未从V3K best或smoke权重初始化。

|正式口径|epoch|AP50:95 (%)|AP50 (%)|AP75 (%)|
|---|---:|---:|---:|---:|
|best|74|49.322599|68.528246|48.856753|
|last|94|49.045556|68.463072|48.373533|

|类别|best AP50:95 (%)|last AP50:95 (%)|
|---|---:|---:|
|overlap|54.318056|53.939297|
|porosity|13.002840|13.295762|
|slag|26.963918|27.069620|
|spatter|12.744136|12.035861|
|undercut|94.885506|94.521389|
|weld（合格焊缝）|94.021139|93.411405|

原train/best/last及各独立CPU validator均实际RC0；checkpoint/model/EMA/实际1280缓冲、1..94逐轮连续有限指标、firstbest/last/早停、349unique IDs/12finite COCO及六类宏均值通过。训练期AP不替代上表独立正式重载评估。

正式train/best/last命令秒：12162.134914577007, 33.336646558949724, 33.37603806494735；原smoke 49.08918076986447 秒已计入累计 12277.936779970769 秒，小于21600秒。CPU审计/guard/归档/等待另计。run_report内部耗时、allocated峰值与各阶段整卡采样峰值分别见evidence JSON，不混同口径。

原COCO内部max_attempts3保持；完整console失败事件/真实RC/最长连续失败/recovered与attempt2+日志文件数量分别见evidence，不把内部尝试当外层独立重跑。只修改本项进程CPU允许集0..13,16..31，排除同核14/15，GPU OMP/MKL4；原logger与全局CPU配置不改。无证据不确定CPU硬件因果。

归档 results/runs/rtdetr_vs_yolo26/KG4_s42；inspect complete，errors/warnings空，catalog旧75条和duplicates不变新增一条为76。console仅head200/tail5000进入Git，完整原件、权重/原预测保留服务器，后两者不称已下载或提交。科学解释与台账由Claude维护。KC5既有阶段已完成并保持原件；其余KD2/KL3/KQ2仅smoke已通过，尚未正式训练；最终CPU v3k_variants_errors与整个issue交付仍待。每款须正常push、官方原父图/tree/blob、本地原件及同一issue回报的四receipt强ACK后才下一款。


## 既往阶段记录（旧待办以本节为准）

# Issue87：KC5 阶段结果（其余四项尚待）

KC5 以120轮上限和20轮早停在第 81 轮结束，first global best 为第 61 轮；实际未到第100轮降LR节点。seed42、1280 stretch、physical/effective batch6、grad1、weight_decay0.0001、完整1865train/349val六类、fresh完整COCO且无resume。每epoch原drop_last实际310批/1860样本，不将其称为每epoch全部1865样本。实际721/736权重键匹配，15个类别头参数键初始化，类别数仍六。固定执行源码 4f11ed56a50bec1e2a02b9c8d59b51a0bd30d655。

本项基于V3K只将Hungarian matcher cost_class从1改为0.5；criterion VFL权重3/alpha0.75/gamma2、DN100、decoder/postprocessor queries300及其余配方保持。未从V3K best或smoke权重初始化。

|正式口径|epoch|AP50:95 (%)|AP50 (%)|AP75 (%)|
|---|---:|---:|---:|---:|
|best|61|49.175040|67.308159|48.742258|
|last|81|48.941148|67.277119|48.611993|

|类别|best AP50:95 (%)|last AP50:95 (%)|
|---|---:|---:|
|overlap|52.547913|52.607644|
|porosity|12.515664|12.468371|
|slag|28.140614|28.051302|
|spatter|12.567866|11.927286|
|undercut|94.693107|94.954195|
|weld（合格焊缝）|94.585072|93.638092|

原train/best/last及各独立CPU validator均实际RC0；checkpoint/model/EMA/实际1280缓冲、1..81逐轮连续有限指标、firstbest/last/早停、349unique IDs/12finite COCO及六类宏均值通过。训练期AP不替代上表独立正式重载评估。

正式train/best/last命令秒：10487.79002568894, 33.35909861396067, 32.92407779209316；原smoke 49.607470261864364 秒已计入累计 10603.680672356859 秒，小于21600秒。CPU审计/guard/归档/等待另计。run_report内部耗时、allocated峰值与各阶段整卡采样峰值分别见evidence JSON，不混同口径。

原COCO内部max_attempts3保持；完整console失败事件/真实RC/最长连续失败/recovered与attempt2+日志文件数量分别见evidence，不把内部尝试当外层独立重跑。只修改本项进程CPU允许集0..13,16..31，排除同核14/15，GPU OMP/MKL4；原logger与全局CPU配置不改。无证据不确定CPU硬件因果。

归档 results/runs/rtdetr_vs_yolo26/KC5_s42；inspect complete，errors/warnings空，catalog旧74条和duplicates不变新增一条为75。console仅head200/tail5000进入Git，完整原件、权重/原预测保留服务器，后两者不称已下载或提交。科学解释与台账由Claude维护。其余KG4/KD2/KL3/KQ2仅smoke已通过，尚未正式训练；最终CPU v3k_variants_errors与整个issue交付仍待。每款须正常push、官方原父图/tree/blob、本地原件及同一issue回报的四receipt强ACK后才下一款。

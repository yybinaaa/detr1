# Issue84：V3G / V3A / V3D / V3K / V3W 阶段结果（全部原生阶段完成，最终交付尚待）

当前G/A/D/K/W原生阶段完成，W新增正式结果见后段，最终诊断与完整交付仍待；此前文字保留为阶段历史。

## 已发布G/A/D/K原阶段文字（历史）

# Issue84：V3G / V3A / V3D / V3K 阶段结果（最后一项尚待）

当前G/A/D/K原生阶段完成，K新增正式结果见后段，W和最终交付仍待；此前文字保留为阶段历史。

## 已发布G/A/D原阶段文字（历史）

# Issue84：V3G / V3A / V3D 阶段结果（其余两项尚待）

当前G/A/D原生阶段完成，D新增正式结果见后段，K/W和最终交付仍待；此前文字保留为阶段历史。

## 已发布G/A原阶段文字（历史）

# Issue84：V3G / V3A 阶段结果（其余三项尚待）

当前已完成G/A原生阶段。下列G原阶段文字保留为当时历史快照，新增A结果见后段；整个issue尚未交付。

## V3G已发布阶段原文（历史）

# Issue84：V3G 阶段结果（其余四项尚待）

V3G 已按既定 120 轮上限/20 轮早停配方在第 101 轮结束，best 为第 81 轮。单 seed42、1280 stretch、physical/effective batch6、完整1865train/349val六类、fresh fullCOCO；实际721/736权重键匹配，15类别头初始化。只改变 VFL gamma 为1.5（VFL权重3），其余按 V3。固定执行源码 07d99f78b05eef35e65f6acef9fd931815adf6d8。

|口径|epoch|AP50:95 (%)|AP50 (%)|AP75 (%)|
|---|---:|---:|---:|---:|
|best|81|49.908229|70.883233|48.611265|
|last|101|49.716991|70.699068|47.745051|

|类别|best AP50:95 (%)|last AP50:95 (%)|
|---|---:|---:|
|overlap|54.386385|53.085586|
|porosity|13.994632|13.873286|
|slag|28.471895|28.472017|
|spatter|15.238508|15.048289|
|undercut|94.473425|94.309108|
|weld（合格焊缝）|92.884528|93.513660|

原 train/best/last 及各独立 CPU validator 均 RC0，349 unique IDs、12 finite COCO、六类宏均值、checkpoint/model/EMA、连续逐轮指标和早停状态均通过。训练期 AP 不替代上表独立正式重载评估。

正式 train/best/last 命令秒：13043.879950961098, 32.850822017062455, 32.34732816694304；加该项 smoke 后累计 13158.1743978241 秒，小于21600秒。CPU审计/guard/等待另计。run_report 显存与整卡采样为不同口径，实测原字段和各阶段整卡峰值见 evidence JSON；不从它们推断推理时间/FPS/FLOPs。

本项主进程、fork/subprocess 和已观测后代 CPU 允许集0..13,16..31，排除同核14/15；GPU OMP/MKL4。硬件因果未定，不能由重试减少认定CPU根因或科学提升。原COCO max_attempts8不改，失败事件/真实RC/最长连续、recovered及attempt2+日志数量分别见evidence，不混为同一计数。

归档 results/runs/rtdetr_vs_yolo26/V3G_s42；inspect complete，errors/warnings均空，catalog旧69行及duplicates保持新增1为70。console按head200/tail5000归档，完整原件与权重/原预测保留服务器；未将权重/原预测提交Git。科学解释/台账由Claude维护。尚无其余四项正式结果或本issue最终诊断/全部交付结论；原controller须本项正常push和官方父图/tree/blob、原comment回读强绑定后才继续V3A。


## V3A新增阶段事实

# Issue84：V3A 阶段结果（其余三项尚待）

V3A 已按既定 120 轮上限/20 轮早停配方在第 74 轮结束，best 为第 54 轮。单 seed42、1280 stretch、physical/effective batch6、完整1865train/349val六类、fresh fullCOCO；实际721/736权重键匹配，15类别头初始化。只改变 VFL alpha 为0.5（VFL权重3、gamma2.0），其余按 V3。固定执行源码 07d99f78b05eef35e65f6acef9fd931815adf6d8。

|口径|epoch|AP50:95 (%)|AP50 (%)|AP75 (%)|
|---|---:|---:|---:|---:|
|best|54|49.950667|69.890528|50.330354|
|last|74|49.780940|69.386824|49.796904|

|类别|best AP50:95 (%)|last AP50:95 (%)|
|---|---:|---:|
|overlap|56.864248|56.597437|
|porosity|13.073390|13.407001|
|slag|28.664707|28.168653|
|spatter|12.915561|11.890397|
|undercut|94.616190|94.681686|
|weld（合格焊缝）|93.569905|93.940464|

原 train/best/last 及各独立 CPU validator 均 RC0，349 unique IDs、12 finite COCO、六类宏均值、checkpoint/model/EMA、连续逐轮指标和早停状态均通过。训练期 AP 不替代上表独立正式重载评估。

正式 train/best/last 命令秒：9565.251303122845, 32.84681813092902, 32.850830337964；加该项 smoke 后累计 9677.618248475716 秒，小于21600秒。CPU审计/guard/等待另计。run_report 显存与整卡采样为不同口径，实测原字段和各阶段整卡峰值见 evidence JSON；不从它们推断推理时间/FPS/FLOPs。

本项主进程、fork/subprocess 和已观测后代 CPU 允许集0..13,16..31，排除同核14/15；GPU OMP/MKL4。硬件因果未定，不能由重试减少认定CPU根因或科学提升。原COCO max_attempts8不改，失败事件/真实RC/最长连续、recovered及attempt2+日志数量分别见evidence，不混为同一计数。

归档 results/runs/rtdetr_vs_yolo26/V3A_s42；inspect complete，errors/warnings均空，catalog旧70行及duplicates保持新增1为71。console按head200/tail5000归档，完整原件与权重/原预测保留服务器；未将权重/原预测提交Git。科学解释/台账由Claude维护。尚无其余三项正式结果或本issue最终诊断/全部交付结论；原controller须本项正常push和官方父图/tree/blob、原comment回读强绑定后才继续V3D。


## V3D新增阶段事实

# Issue84：V3D 阶段结果（其余两项尚待）

V3D 已按既定 120 轮上限/20 轮早停配方在第 63 轮结束，best 为第 43 轮。单 seed42、1280 stretch、physical/effective batch6、完整1865train/349val六类、fresh fullCOCO；实际721/736权重键匹配，15类别头初始化。只改变去噪查询数 num_denoising 为200（VFL权重3、alpha0.75、gamma2.0），其余按 V3。固定执行源码 07d99f78b05eef35e65f6acef9fd931815adf6d8。

|口径|epoch|AP50:95 (%)|AP50 (%)|AP75 (%)|
|---|---:|---:|---:|---:|
|best|43|50.287772|70.543922|50.610041|
|last|63|50.118259|71.122269|49.961240|

|类别|best AP50:95 (%)|last AP50:95 (%)|
|---|---:|---:|
|overlap|57.582220|55.983153|
|porosity|13.245243|13.701962|
|slag|28.324227|28.343054|
|spatter|14.677979|15.154519|
|undercut|93.624406|93.184552|
|weld（合格焊缝）|94.272559|94.342314|

原 train/best/last 及各独立 CPU validator 均 RC0，349 unique IDs、12 finite COCO、六类宏均值、checkpoint/model/EMA、连续逐轮指标和早停状态均通过。训练期 AP 不替代上表独立正式重载评估。

正式 train/best/last 命令秒：8256.200252374867, 33.00143591291271, 33.342527847969905；加该项 smoke 后累计 8371.260570597602 秒，小于21600秒。CPU审计/guard/等待另计。run_report 显存与整卡采样为不同口径，实测原字段和各阶段整卡峰值见 evidence JSON；不从它们推断推理时间/FPS/FLOPs。

本项主进程、fork/subprocess 和已观测后代 CPU 允许集0..13,16..31，排除同核14/15；GPU OMP/MKL4。硬件因果未定，不能由重试减少认定CPU根因或科学提升。原COCO max_attempts8不改，失败事件/真实RC/最长连续、recovered及attempt2+日志数量分别见evidence，不混为同一计数。

归档 results/runs/rtdetr_vs_yolo26/V3D_s42；inspect complete，errors/warnings均空，catalog旧71行及duplicates保持新增1为72。console按head200/tail5000归档，完整原件与权重/原预测保留服务器；未将权重/原预测提交Git。科学解释/台账由Claude维护。尚无其余两项正式结果或本issue最终诊断/全部交付结论；原controller须本项正常push和官方父图/tree/blob、原comment回读强绑定后才继续V3K。


## V3K新增阶段事实

# Issue84：V3K 阶段结果（最后一项尚待）

V3K 已按既定 120 轮上限/20 轮早停配方在第 83 轮结束，best 为第 63 轮。单 seed42、1280 stretch、physical/effective batch6、完整1865train/349val六类、fresh fullCOCO；实际721/736权重键匹配，15类别头初始化。只改变匈牙利匹配分类代价 cost_class 从2改为1（num_denoising100、VFL权重3、alpha0.75、gamma2.0），其余按 V3。固定执行源码 07d99f78b05eef35e65f6acef9fd931815adf6d8。

|口径|epoch|AP50:95 (%)|AP50 (%)|AP75 (%)|
|---|---:|---:|---:|---:|
|best|63|50.628773|70.255434|50.123241|
|last|83|50.391038|70.109282|49.943102|

|类别|best AP50:95 (%)|last AP50:95 (%)|
|---|---:|---:|
|overlap|57.543429|56.557074|
|porosity|14.499378|14.372845|
|slag|28.766634|28.289981|
|spatter|14.333537|14.667203|
|undercut|94.250360|94.392915|
|weld（合格焊缝）|94.379299|94.066212|

原 train/best/last 及各独立 CPU validator 均 RC0，349 unique IDs、12 finite COCO、六类宏均值、checkpoint/model/EMA、连续逐轮指标和早停状态均通过。训练期 AP 不替代上表独立正式重载评估。

正式 train/best/last 命令秒：10699.543085401878, 33.35486509394832, 32.90301167895086；加该项 smoke 后累计 10814.494825943606 秒，小于21600秒。CPU审计/guard/等待另计。run_report 显存与整卡采样为不同口径，实测原字段和各阶段整卡峰值见 evidence JSON；不从它们推断推理时间/FPS/FLOPs。

本项主进程、fork/subprocess 和已观测后代 CPU 允许集0..13,16..31，排除同核14/15；GPU OMP/MKL4。硬件因果未定，不能由重试减少认定CPU根因或科学提升。原COCO max_attempts8不改，失败事件/真实RC/最长连续、recovered及attempt2+日志数量分别见evidence，不混为同一计数。

归档 results/runs/rtdetr_vs_yolo26/V3K_s42；inspect complete，errors/warnings均空，catalog旧72行及duplicates保持新增1为73。console按head200/tail5000归档，完整原件与权重/原预测保留服务器；未将权重/原预测提交Git。科学解释/台账由Claude维护。尚无最后一项正式结果或本issue最终诊断/全部交付结论；原controller须本项正常push和官方父图/tree/blob、原comment回读强绑定后才继续V3W。


## V3W新增阶段事实

# Issue84：V3W 阶段结果（全部原生阶段完成，最终交付尚待）

V3W 已按既定 120 轮上限/20 轮早停配方在第 85 轮结束，best 为第 65 轮。单 seed42、1280 stretch、physical/effective batch6、完整1865train/349val六类、fresh fullCOCO；实际721/736权重键匹配，15类别头初始化。只改变AdamW weight_decay从0.0001到0.0005（cost_class2、num_denoising100、VFL权重3、alpha0.75、gamma2.0），其余按 V3。固定执行源码 07d99f78b05eef35e65f6acef9fd931815adf6d8。

|口径|epoch|AP50:95 (%)|AP50 (%)|AP75 (%)|
|---|---:|---:|---:|---:|
|best|65|50.124852|70.970758|48.487265|
|last|85|50.109827|70.729104|49.749115|

|类别|best AP50:95 (%)|last AP50:95 (%)|
|---|---:|---:|
|overlap|54.589983|54.071238|
|porosity|13.787574|14.055400|
|slag|28.839183|28.161568|
|spatter|14.959605|14.975613|
|undercut|94.215419|94.655299|
|weld（合格焊缝）|94.357350|94.739842|

原 train/best/last 及各独立 CPU validator 均 RC0，349 unique IDs、12 finite COCO、六类宏均值、checkpoint/model/EMA、连续逐轮指标和早停状态均通过。训练期 AP 不替代上表独立正式重载评估。

正式 train/best/last 命令秒：10969.14502567402, 32.88214456685819, 32.86838557315059；加该项 smoke 后累计 11083.964915402 秒，小于21600秒。CPU审计/guard/等待另计。run_report 显存与整卡采样为不同口径，实测原字段和各阶段整卡峰值见 evidence JSON；不从它们推断推理时间/FPS/FLOPs。

本项主进程、fork/subprocess 和已观测后代 CPU 允许集0..13,16..31，排除同核14/15；GPU OMP/MKL4。硬件因果未定，不能由重试减少认定CPU根因或科学提升。原COCO max_attempts8不改，失败事件/真实RC/最长连续、recovered及attempt2+日志数量分别见evidence，不混为同一计数。

归档 results/runs/rtdetr_vs_yolo26/V3W_s42；inspect complete，errors/warnings均空，catalog旧73行及duplicates保持新增1为74。console按head200/tail5000归档，完整原件与权重/原预测保留服务器；未将权重/原预测提交Git。科学解释/台账由Claude维护。本issue最终诊断/全部交付仍待；原controller须本项正常push和官方父图/tree/blob、本地原件与原comment回读强绑定后才进入post_all_native完整保护及最终交付等待。

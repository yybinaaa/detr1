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

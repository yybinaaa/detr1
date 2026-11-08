# #106：文献蒸馏实验事实交接

## 2026-11-08：DW18阶段结果

执行源 `84748b14e475c651d0b50500f5dc03627703a34c`，发布基线 `722fe801c6c436071b65e2e518aabe867101a762`。原R无Git操作，原HEAD/index及数据/4环境保持；最新main已含FGD后续修订和Claude台账，本次只在独立发布克隆保留它们，不将新代码用于106。DW按原完整COCO R18、strict A6 EMA、seed42/1280stretch/official/physical6-effective6-accum1/120max-lr100-pat20 fresh执行。96轮正常早停，firstglobalbest76，last96，train/best/last与三独立CPU validator全部RC0。

|正式权重|epoch|AP50:95 %|AP50 %|AP75 %|
|---|---:|---:|---:|---:|
|best|76|50.770374|71.617302|49.643853|
|last|96|50.752651|71.696651|49.343297|

|六类|best AP50:95 %|last AP50:95 %|
|---|---:|---:|
|overlap|56.182918|55.344733|
|porosity|13.108544|13.144812|
|slag|29.062200|29.257598|
|spatter|16.027777|15.862925|
|undercut|95.332248|95.603501|
|weld|94.908556|95.302340|

weld=合格焊缝，undercut=咬边。正式AP来自独立best/last重载评估，训练AP只核选优；同349 IDs/104700 detections/六类有限COCO、完整model/EMA/optimizer/scheduler/scaler/RNG、无pending、metrics1..96连续且每轮310batch/1860训练图/349验证图通过。best和F1在同验证集选取，seed42单种子，不作独立测试或显著性结论；AR100非固定阈值Recall。

原命令计时秒 {"train": 11311.371370021996, "best": 30.301294861987117, "last": 30.270041023002705}；含成功smoke 42.50042931400094 秒共 11414.443135220987<25200。CPU审核/归档/等待不计native。run_report原allocated/reserved/内部秒 {"elapsed_seconds": 11303.610516125998, "peak_allocated_mib": 10588.54052734375, "peak_reserved_mib": 12058.0}，训练命令均秒/轮 117.8267851043958（含每轮验证和启动），整卡5秒采样峰值MiB {"train": 13207.0, "best": 2881.0, "last": 2881.0}，非连续峰值。scorer真实失败/恢复事件 {"train": {"configured_max_attempts_not_actual": 8, "failed_attempt_events": [], "failed_event_count": 0, "recovered_events": [], "external_native_attempts": 1}, "best": {"configured_max_attempts_not_actual": 8, "failed_attempt_events": [], "failed_event_count": 0, "recovered_events": [], "external_native_attempts": 1}, "last": {"configured_max_attempts_not_actual": 8, "failed_attempt_events": [], "failed_event_count": 0, "recovered_events": [], "external_native_attempts": 1}}；8只是默认上限。

DISTILL原日志采集（首末/末轮打印样本）：`{"effective_spec": {"teacher": "A6", "teacher_native_config": "benchmarks/weld_only/configs/rtdetr_native.yml", "teacher_weights": "outputs/rtdetr_vs_yolo26/A6_s42/best.pth", "teacher_weights_sha256": "48ae4d391d07ddeb10473d606b721481ddab917df4c8894975e9a29eb7308c28", "feature_weight": 0, "feature_tau": 1.0, "logit_weight": 1, "general_points": 300, "point_weight": "difference"}, "teacher_startup": {"teacher": "A6", "path": "/home/seu/Desktop/detr/outputs/rtdetr_vs_yolo26/A6_s42/best.pth", "sha256": "48ae4d391d07ddeb10473d606b721481ddab917df4c8894975e9a29eb7308c28", "epoch": 58, "best_ap": 0.49711823378768444, "parameters": 42739302, "feature_weight": 0.0, "feature_tau": 1.0, "logit_weight": 1.0, "general_points": 300, "point_weight": "difference"}, "actual_distill_first": {"loss_kd_cls": 2.6735, "loss_kd_box": 12.12411, "logged_step": 1}, "actual_distill_last": {"loss_kd_cls": 0.2838, "loss_kd_box": 2.17029, "logged_step": 29751}, "all_smoke_distill_rows": null, "last_actual_epoch": 96, "last_epoch_logged_step_count": 7, "last_epoch_logged_steps": [29451, 29501, 29551, 29601, 29651, 29701, 29751], "last_epoch_logged_step_means": {}, "sample_scope": "Arithmetic means of actual printed LOG_EVERY50 steps, not full 310 batches", "baseline_architecture_and_COCO_protocol_reference": "Successful104 TQI18 CPU protocol (same R18/config/COCO/teacher architecture; new106 source independently frozen)", "no_new_teacher_load_forward_or_scorer_here": true}`。DW没有feature蒸馏，FGD正式都skip，不能伪造其末轮均值。四smoke和FGD停止条件证据如下：

```text
FGD18
DISTILL 1 {"loss_kd_feat": 4385.10693, "loss_kd_cls": 3.01545, "loss_kd_box": 8.69365, "fgd_fg": 0.01219, "fgd_bg": 5444544.0, "fgd_att": 36839.42188}
DISTILL 51 {"loss_kd_feat": 1890.07837, "loss_kd_cls": 3.17139, "loss_kd_box": 6.71582, "fgd_fg": 141.46814, "fgd_bg": 2361820.0, "fgd_att": 495.08041}
FGDS18
DISTILL 1 {"loss_kd_feat": 2217.61792, "loss_kd_cls": 3.01604, "loss_kd_box": 8.68803, "fgd_fg": 0.0, "fgd_bg": 2741674.5, "fgd_att": 30347.76953}
DISTILL 51 {"loss_kd_feat": 847.41425, "loss_kd_cls": 3.11667, "loss_kd_box": 6.54225, "fgd_fg": 0.01906, "fgd_bg": 1059170.875, "fgd_att": 96.99673}
```

四smoke原生/CPU检查通过，但FGD18和FGDS18任一特征损失超过230触发两正式都skip，不改参数、不独立重试；DW与DWC继续，smoke结果不当正式AP、不归档smoke目录。

当前inspect complete、errors/warnings空；catalog旧98项和duplicates保持，新增至99。只定向归档 results/runs/rtdetr_vs_yolo26/DW18_s42，日志head200/tail5000，原完整console/权重/rawpred留服务器，未Git数据/env/凭据。真实normal push、官方逐blob原bytes与本地/server包SHA、issue回读完成后才写四证ACK并由唯一原队列继续DWC。当前106尚未完整交付，后续为DWC及适用六模型12行CPU诊断；科学台账解释留Claude。


# #106：文献蒸馏实验事实交接

## 2026-11-08：DWC18阶段结果

执行源 `84748b14e475c651d0b50500f5dc03627703a34c`，发布基线 `ae81272d489f4ecb0845723a019dddaeba330677`。原R无Git操作，原HEAD/index及数据/4环境保持；最新main已含FGD后续修订和Claude台账，本次只在独立发布克隆保留它们，不将新代码用于106。DW按原完整COCO R18、strict A6 EMA、seed42/1280stretch/official/physical6-effective6-accum1/120max-lr100-pat20 fresh执行。103轮正常早停，firstglobalbest83，last103，train/best/last与三独立CPU validator全部RC0。

|正式权重|epoch|AP50:95 %|AP50 %|AP75 %|
|---|---:|---:|---:|---:|
|best|83|50.780069|70.734085|49.503649|
|last|103|50.644800|71.069736|48.837222|

|六类|best AP50:95 %|last AP50:95 %|
|---|---:|---:|
|overlap|56.040894|54.621261|
|porosity|12.968489|13.384734|
|slag|28.959736|28.850950|
|spatter|15.417252|15.856289|
|undercut|95.654413|95.431698|
|weld|95.639632|95.723866|

weld=合格焊缝，undercut=咬边。正式AP来自独立best/last重载评估，训练AP只核选优；同349 IDs/104700 detections/六类有限COCO、完整model/EMA/optimizer/scheduler/scaler/RNG、无pending、metrics1..103连续且每轮310batch/1860训练图/349验证图通过。best和F1在同验证集选取，seed42单种子，不作独立测试或显著性结论；AR100非固定阈值Recall。

原命令计时秒 {"train": 12133.589215650994, "best": 31.30800829301006, "last": 30.286085169995204}；含成功smoke 42.48028200100089 秒共 12237.663591115<25200。CPU审核/归档/等待不计native。run_report原allocated/reserved/内部秒 {"elapsed_seconds": 12125.88485758401, "peak_allocated_mib": 10588.54052734375, "peak_reserved_mib": 12058.0}，训练命令均秒/轮 117.80183704515528（含每轮验证和启动），整卡5秒采样峰值MiB {"train": 13218.0, "best": 2881.0, "last": 2881.0}，非连续峰值。scorer真实失败/恢复事件 {"train": {"configured_max_attempts_not_actual": 8, "failed_attempt_events": [], "failed_event_count": 0, "recovered_events": [], "external_native_attempts": 1}, "best": {"configured_max_attempts_not_actual": 8, "failed_attempt_events": [], "failed_event_count": 0, "recovered_events": [], "external_native_attempts": 1}, "last": {"configured_max_attempts_not_actual": 8, "failed_attempt_events": [], "failed_event_count": 0, "recovered_events": [], "external_native_attempts": 1}}；8只是默认上限。

DISTILL原日志采集（首末/末轮打印样本）：`{"effective_spec": {"teacher": "A6", "teacher_native_config": "benchmarks/weld_only/configs/rtdetr_native.yml", "teacher_weights": "outputs/rtdetr_vs_yolo26/A6_s42/best.pth", "teacher_weights_sha256": "48ae4d391d07ddeb10473d606b721481ddab917df4c8894975e9a29eb7308c28", "feature_weight": 0, "feature_tau": 1.0, "logit_weight": 1, "general_points": 300, "point_weight": "difference_cls"}, "teacher_startup": {"teacher": "A6", "path": "/home/seu/Desktop/detr/outputs/rtdetr_vs_yolo26/A6_s42/best.pth", "sha256": "48ae4d391d07ddeb10473d606b721481ddab917df4c8894975e9a29eb7308c28", "epoch": 58, "best_ap": 0.49711823378768444, "parameters": 42739302, "feature_weight": 0.0, "feature_tau": 1.0, "logit_weight": 1.0, "general_points": 300, "point_weight": "difference_cls"}, "actual_distill_first": {"loss_kd_cls": 2.67534, "loss_kd_box": 10.71897, "logged_step": 1}, "actual_distill_last": {"loss_kd_cls": 0.21897, "loss_kd_box": 3.12986, "logged_step": 31901}, "all_smoke_distill_rows": null, "last_actual_epoch": 103, "last_epoch_logged_step_count": 6, "last_epoch_logged_steps": [31651, 31701, 31751, 31801, 31851, 31901], "last_epoch_logged_step_means": {}, "sample_scope": "Arithmetic means of actual printed LOG_EVERY50 steps, not full 310 batches", "baseline_architecture_and_COCO_protocol_reference": "Successful104 TQI18 CPU protocol (same R18/config/COCO/teacher architecture; new106 source independently frozen)", "no_new_teacher_load_forward_or_scorer_here": true}`。DWC没有feature蒸馏，FGD正式都skip，不能伪造其末轮均值。四smoke和FGD停止条件证据如下：

```text
FGD18
DISTILL 1 {"loss_kd_feat": 4385.10693, "loss_kd_cls": 3.01545, "loss_kd_box": 8.69365, "fgd_fg": 0.01219, "fgd_bg": 5444544.0, "fgd_att": 36839.42188}
DISTILL 51 {"loss_kd_feat": 1890.07837, "loss_kd_cls": 3.17139, "loss_kd_box": 6.71582, "fgd_fg": 141.46814, "fgd_bg": 2361820.0, "fgd_att": 495.08041}
FGDS18
DISTILL 1 {"loss_kd_feat": 2217.61792, "loss_kd_cls": 3.01604, "loss_kd_box": 8.68803, "fgd_fg": 0.0, "fgd_bg": 2741674.5, "fgd_att": 30347.76953}
DISTILL 51 {"loss_kd_feat": 847.41425, "loss_kd_cls": 3.11667, "loss_kd_box": 6.54225, "fgd_fg": 0.01906, "fgd_bg": 1059170.875, "fgd_att": 96.99673}
```

四smoke原生/CPU检查通过，但FGD18和FGDS18任一特征损失超过230触发两正式都skip，不改参数、不独立重试；DW与DWC均已完成正式训练评估，smoke结果不当正式AP、不归档smoke目录。

当前inspect complete、errors/warnings空；catalog旧99项和duplicates保持，新增至100。只定向归档 results/runs/rtdetr_vs_yolo26/DWC18_s42，日志head200/tail5000，原完整console/权重/rawpred留服务器，未Git数据/env/凭据。真实normal push、官方逐blob原bytes与本地/server包SHA、issue回读完成后才写四证ACK并由唯一原队列进入最终交付等待。当前106尚未完整交付，后续为适用六模型12行CPU诊断；科学台账解释留Claude。


# 2026-11-08：#106最终事实交付

执行评估结论：原配方执行。217checks/1skip及四smoke通过；FGD18和FGDS18因事前量级门槛跳过，全部原始DISTILL行保留在前文，未改变参数或用新main修订重跑。DW18为96轮早停/best76，DWC18为103轮早停/best83；两组train/best/last和独立CPU核验全部RC0，正式指标取独立重载评估。执行源84748b14e475c651d0b50500f5dc03627703a34c保持，原R无Git，数据/权重/环境与原元文件受保护。

## 六模型12行正式best/last

|实验|权重|AP50:95|AP50|AP75|overlap|porosity|slag|spatter|undercut|weld|best轮|停止轮|停止原因|
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
|A6|best|49.713577|71.106349|47.155754|51.223310|14.779020|28.316434|13.350316|94.634433|95.977948|59|120|max_epochs|
|A6|last|48.721040|70.436593|45.001460|46.609820|14.533662|26.589730|14.136022|95.093352|95.363655|59|120|max_epochs|
|R18A|best|49.640455|69.278022|48.816514|54.614628|12.999012|28.457259|12.040922|95.238705|94.492204|110|120|max_epochs|
|R18A|last|49.511639|69.588934|48.527980|53.989959|13.006939|28.153941|12.502371|95.214931|94.201691|110|120|max_epochs|
|KDG18|best|50.971005|71.610187|49.708260|56.282033|13.366050|29.668915|15.611866|95.988939|94.908223|116|120|max_epochs|
|KDG18|last|50.916932|71.553255|49.293850|56.282364|13.343252|29.513457|15.538261|96.033884|94.790373|116|120|max_epochs|
|KDGF18|best|51.000977|71.647187|50.342816|55.824417|13.424481|28.656265|16.768079|95.939637|95.392985|104|120|max_epochs|
|KDGF18|last|50.905360|71.686335|50.361337|54.605396|13.538543|28.707398|17.620657|95.487156|95.473012|104|120|max_epochs|
|DW18|best|50.770374|71.617302|49.643853|56.182918|13.108544|29.062200|16.027777|95.332248|94.908556|76|96|early_stopping|
|DW18|last|50.752651|71.696651|49.343297|55.344733|13.144812|29.257598|15.862925|95.603501|95.302340|76|96|early_stopping|
|DWC18|best|50.780069|70.734085|49.503649|56.040894|12.968489|28.959736|15.417252|95.654413|95.639632|83|103|early_stopping|
|DWC18|last|50.644800|71.069736|48.837222|54.621261|13.384734|28.850950|15.856289|95.431698|95.723866|83|103|early_stopping|


## 气孔六种去向与尺寸召回

|运行|F1阈值|检对%|低分%|合并%|框不准%|错类%|完全没框%|<8px召回%|8–16px召回%|16–32px召回%|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|A6/s42|0.50|48.655257|26.283619|2.017115|11.491443|0.000000|11.552567|32.391304|55.948553|50.847458|
|R18A/s42|0.50|43.520782|32.640587|2.261614|9.535452|0.000000|12.041565|25.000000|51.661308|46.610169|
|KDG18/s42|0.50|43.215159|30.990220|3.056235|11.246944|0.000000|11.491443|26.521739|50.589496|46.610169|
|KDGF18/s42|0.50|42.603912|32.151589|2.811736|10.024450|0.000000|12.408313|22.391304|51.446945|46.610169|
|DW18/s42|0.50|41.992665|33.435208|3.178484|9.963325|0.000000|11.430318|23.043478|50.267953|45.338983|
|DWC18/s42|0.50|41.687042|33.068460|2.689487|9.474328|0.000000|13.080685|23.043478|49.624866|46.186441|

分母均为1636；<8/8–16/16–32/32–96/>=96px分别460/933/236/7/0。六种去向完整分列，不把四项强凑100%。每组F1阈值实际扫描0.05..0.95，本次六组均为0.50。best和F1都用同验证集，seed42单种子，不能作独立测试或显著性结论；AR@100不是固定置信度Recall。weld=合格焊缝，undercut=咬边。

## 两组新实验真实资源

|实验|轮数|训练命令秒|均秒/轮|allocated MiB|reserved MiB|train/best/last真实评分失败数|
|---|---:|---:|---:|---:|---:|---|
|DW18|96|11311.371370|117.826785|10588.540527|12058.000000|0/0/0|
|DWC18|103|12133.589216|117.801837|10588.540527|12058.000000|0/0/0|

训练命令包含启动与每轮验证，CPU审计/发布/等待另列。原allocated/reserved与5秒整卡采样分列，非连续整卡峰值。原生评分8次只是默认上限；真实失败/恢复事件在结构化表。四smoke显存和两FGD全部DISTILL行保留在阶段证据，正式FGD末轮均值因skip不可用。FPS/延迟/FLOPs未测。

### DW18 DISTILL首末与末轮打印采样

`{"effective_spec": {"teacher": "A6", "teacher_native_config": "benchmarks/weld_only/configs/rtdetr_native.yml", "teacher_weights": "outputs/rtdetr_vs_yolo26/A6_s42/best.pth", "teacher_weights_sha256": "48ae4d391d07ddeb10473d606b721481ddab917df4c8894975e9a29eb7308c28", "feature_weight": 0, "feature_tau": 1.0, "logit_weight": 1, "general_points": 300, "point_weight": "difference"}, "teacher_startup": {"teacher": "A6", "path": "/home/seu/Desktop/detr/outputs/rtdetr_vs_yolo26/A6_s42/best.pth", "sha256": "48ae4d391d07ddeb10473d606b721481ddab917df4c8894975e9a29eb7308c28", "epoch": 58, "best_ap": 0.49711823378768444, "parameters": 42739302, "feature_weight": 0.0, "feature_tau": 1.0, "logit_weight": 1.0, "general_points": 300, "point_weight": "difference"}, "actual_distill_first": {"loss_kd_cls": 2.6735, "loss_kd_box": 12.12411, "logged_step": 1}, "actual_distill_last": {"loss_kd_cls": 0.2838, "loss_kd_box": 2.17029, "logged_step": 29751}, "all_smoke_distill_rows": null, "last_actual_epoch": 96, "last_epoch_logged_step_count": 7, "last_epoch_logged_steps": [29451, 29501, 29551, 29601, 29651, 29701, 29751], "last_epoch_logged_step_means": {}, "sample_scope": "Arithmetic means of actual printed LOG_EVERY50 steps, not full 310 batches", "baseline_architecture_and_COCO_protocol_reference": "Successful104 TQI18 CPU protocol (same R18/config/COCO/teacher architecture; new106 source independently frozen)", "no_new_teacher_load_forward_or_scorer_here": true}`

### DWC18 DISTILL首末与末轮打印采样

`{"effective_spec": {"teacher": "A6", "teacher_native_config": "benchmarks/weld_only/configs/rtdetr_native.yml", "teacher_weights": "outputs/rtdetr_vs_yolo26/A6_s42/best.pth", "teacher_weights_sha256": "48ae4d391d07ddeb10473d606b721481ddab917df4c8894975e9a29eb7308c28", "feature_weight": 0, "feature_tau": 1.0, "logit_weight": 1, "general_points": 300, "point_weight": "difference_cls"}, "teacher_startup": {"teacher": "A6", "path": "/home/seu/Desktop/detr/outputs/rtdetr_vs_yolo26/A6_s42/best.pth", "sha256": "48ae4d391d07ddeb10473d606b721481ddab917df4c8894975e9a29eb7308c28", "epoch": 58, "best_ap": 0.49711823378768444, "parameters": 42739302, "feature_weight": 0.0, "feature_tau": 1.0, "logit_weight": 1.0, "general_points": 300, "point_weight": "difference_cls"}, "actual_distill_first": {"loss_kd_cls": 2.67534, "loss_kd_box": 10.71897, "logged_step": 1}, "actual_distill_last": {"loss_kd_cls": 0.21897, "loss_kd_box": 3.12986, "logged_step": 31901}, "all_smoke_distill_rows": null, "last_actual_epoch": 103, "last_epoch_logged_step_count": 6, "last_epoch_logged_steps": [31651, 31701, 31751, 31801, 31851, 31901], "last_epoch_logged_step_means": {}, "sample_scope": "Arithmetic means of actual printed LOG_EVERY50 steps, not full 310 batches", "baseline_architecture_and_COCO_protocol_reference": "Successful104 TQI18 CPU protocol (same R18/config/COCO/teacher architecture; new106 source independently frozen)", "no_new_teacher_load_forward_or_scorer_here": true}`

末轮采样均值只覆盖实际打印step，保留count/steps，不冒称全部310batch平均。

## CPU诊断、辅助修复及内核观察

error-breakdown以六组原best预测运行一次、RC0，原预测与checkpoint/349IDs/104700detections绑定且前后SHA不变，不重评旧模型。36张气孔/飞溅/夹渣漏检与检对参照拼图来自原生工具。第一次辅助汇总检查遗漏>=96px的零GT档导致断言失败，原辅助源码、日志与失败摘要保留；新独立aux v2仅修该断言并读取已成功的CPU回执与输出，没有重跑诊断或训练。

![DWC18 porosity漏检](../../results/rtdetr_vs_yolo26_distill_literature_errors_2026-11-08/error_breakdown/tiles/DWC18/porosity_missed.png)

![DW18 spatter漏检](../../results/rtdetr_vs_yolo26_distill_literature_errors_2026-11-08/error_breakdown/tiles/DW18/spatter_missed.png)

![A6 slag漏检](../../results/rtdetr_vs_yolo26_distill_literature_errors_2026-11-08/error_breakdown/tiles/A6/slag_missed.png)

实际CPUS `0,1,2,3,4,5,6,7,8,9,10,11,12,13,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31`，排除14/15；最终CPU placement原stdout：

```text
pid 748687 的当前亲和力列表：0-13,16-31
```

原native placement由原argv与owned-PG亲见记录证明，不补造退出进程输出。队列末仅一次journalctl只读查询：`{"passed": true, "receipt": {"sha256": "68d0203904fcf337343fe6cb63d37e925c0f832039060256778a37b21f677d0e", "bytes": 847}, "since_UTC": "2026-11-07 23:35:56 UTC", "matching_raw_lines": [], "segfault_CPU_counts": {}, "unavailable_reason": null, "causal_root_cause": null, "pre_reboot_coverage": "No claim current-boot journal covers old boot; original historical evidence preserved"}`。本次未发现新segfault/machine-check，不能据此推断旧故障根因或旧boot覆盖。

## 交付核验

两个正式inspect均complete、errors/warnings空，catalog100项和duplicates保持，所有DW/DWC历史阶段交接与Claude台账完整保留。只定向归档新CPU目录及事实交接，权重/原预测/数据/env/凭据留服务器，日志按head200/tail5000。正常push、官方commit/tree/blob原bytes、本地逐文件/确定性包SHA、issue全文回读与原文件保护完成后才写最终四证ACK；原controller消费退出、锁释放/GPU空后再审核后续合理issue。此文不是已消费ACK的证明，实际以四证与释放回执为准；科研解释与台账由Claude负责。

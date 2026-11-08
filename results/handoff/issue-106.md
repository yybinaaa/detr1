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

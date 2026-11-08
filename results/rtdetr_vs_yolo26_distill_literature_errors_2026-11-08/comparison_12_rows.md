# 文献蒸馏：六模型12行正式评估

AP均为百分数；weld为合格焊缝，undercut为咬边。best与last独立重载同验证集，非独立测试集。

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

## 气孔去向（全部1636框、六项完整划分）

|运行|F1最优阈值|检对%|低分%|合并%|框不准%|错类%|完全没框%|
|---|---:|---:|---:|---:|---:|---:|---:|
|A6/s42|0.50|48.655257|26.283619|2.017115|11.491443|0.000000|11.552567|
|R18A/s42|0.50|43.520782|32.640587|2.261614|9.535452|0.000000|12.041565|
|KDG18/s42|0.50|43.215159|30.990220|3.056235|11.246944|0.000000|11.491443|
|KDGF18/s42|0.50|42.603912|32.151589|2.811736|10.024450|0.000000|12.408313|
|DW18/s42|0.50|41.992665|33.435208|3.178484|9.963325|0.000000|11.430318|
|DWC18/s42|0.50|41.687042|33.068460|2.689487|9.474328|0.000000|13.080685|

FGD18/FGDS18按事前smoke门槛跳过，正式末轮FGD均值不可用；全部smoke原始DISTILL行保留在阶段交接和smoke_completion。尺寸<8/8–16/16–32及完整去向见error_breakdown与结构化表；不把四项强凑100%。每组F1阈值按0.05..0.95扫描，同验证集选阈值。

## 两个新实验训练资源与日志

### DW18

训练/每轮/allocated-reserved资源：`{"train_native_seconds": 11311.371370021996, "actual_epochs": 96, "native_mean_seconds_per_epoch_including_validation_and_startup": 117.8267851043958, "run_report_original": {"elapsed_seconds": 11303.610516125998, "peak_allocated_mib": 10588.54052734375, "peak_reserved_mib": 12058.0}, "actual_failed_scorer_attempts": 0, "failed_RC_counts": {}, "raw_failed_events": [], "configured_max_attempts_not_actual_count": 8, "native_receipt": {"sha256": "c7780da7cca7be898b7dc8eedce50bb86114b0db58776bab900b63c993acdba9", "bytes": 891}, "whole_card_scope": "5s whole-GPU samples retained in phase facts; not continuous allocator peak", "all_native_stages": {"train": {"native_seconds": 11311.371370021996, "native_receipt": {"sha256": "c7780da7cca7be898b7dc8eedce50bb86114b0db58776bab900b63c993acdba9", "bytes": 891}, "actual_failed_scorer_events": [], "actual_recovered_events": [], "whole_card_sample_max_MiB": 13207.0, "sampling_interval_seconds": 5, "not_continuous_peak": true}, "best": {"native_seconds": 30.301294861987117, "native_receipt": {"sha256": "67d5d2f83426f396057f7a145da56f70d4224ddf0e47fe4808af6edf2b328e8c", "bytes": 916}, "actual_failed_scorer_events": [], "actual_recovered_events": [], "whole_card_sample_max_MiB": 2881.0, "sampling_interval_seconds": 5, "not_continuous_peak": true}, "last": {"native_seconds": 30.270041023002705, "native_receipt": {"sha256": "bc477b9aaa3bc5fae160256f37ba7bbe5e8dcedc1191408b5a4b62838c1bbcdc", "bytes": 919}, "actual_failed_scorer_events": [], "actual_recovered_events": [], "whole_card_sample_max_MiB": 2881.0, "sampling_interval_seconds": 5, "not_continuous_peak": true}}}`

DISTILL首末及末轮打印样本：`{"effective_spec": {"teacher": "A6", "teacher_native_config": "benchmarks/weld_only/configs/rtdetr_native.yml", "teacher_weights": "outputs/rtdetr_vs_yolo26/A6_s42/best.pth", "teacher_weights_sha256": "48ae4d391d07ddeb10473d606b721481ddab917df4c8894975e9a29eb7308c28", "feature_weight": 0, "feature_tau": 1.0, "logit_weight": 1, "general_points": 300, "point_weight": "difference"}, "teacher_startup": {"teacher": "A6", "path": "/home/seu/Desktop/detr/outputs/rtdetr_vs_yolo26/A6_s42/best.pth", "sha256": "48ae4d391d07ddeb10473d606b721481ddab917df4c8894975e9a29eb7308c28", "epoch": 58, "best_ap": 0.49711823378768444, "parameters": 42739302, "feature_weight": 0.0, "feature_tau": 1.0, "logit_weight": 1.0, "general_points": 300, "point_weight": "difference"}, "actual_distill_first": {"loss_kd_cls": 2.6735, "loss_kd_box": 12.12411, "logged_step": 1}, "actual_distill_last": {"loss_kd_cls": 0.2838, "loss_kd_box": 2.17029, "logged_step": 29751}, "all_smoke_distill_rows": null, "last_actual_epoch": 96, "last_epoch_logged_step_count": 7, "last_epoch_logged_steps": [29451, 29501, 29551, 29601, 29651, 29701, 29751], "last_epoch_logged_step_means": {}, "sample_scope": "Arithmetic means of actual printed LOG_EVERY50 steps, not full 310 batches", "baseline_architecture_and_COCO_protocol_reference": "Successful104 TQI18 CPU protocol (same R18/config/COCO/teacher architecture; new106 source independently frozen)", "no_new_teacher_load_forward_or_scorer_here": true}`

### DWC18

训练/每轮/allocated-reserved资源：`{"train_native_seconds": 12133.589215650994, "actual_epochs": 103, "native_mean_seconds_per_epoch_including_validation_and_startup": 117.80183704515528, "run_report_original": {"elapsed_seconds": 12125.88485758401, "peak_allocated_mib": 10588.54052734375, "peak_reserved_mib": 12058.0}, "actual_failed_scorer_attempts": 0, "failed_RC_counts": {}, "raw_failed_events": [], "configured_max_attempts_not_actual_count": 8, "native_receipt": {"sha256": "86ff63baa9a21bc8217b200ff1f5c38501eae0111f225109e63dc4000c0f7190", "bytes": 893}, "whole_card_scope": "5s whole-GPU samples retained in phase facts; not continuous allocator peak", "all_native_stages": {"train": {"native_seconds": 12133.589215650994, "native_receipt": {"sha256": "86ff63baa9a21bc8217b200ff1f5c38501eae0111f225109e63dc4000c0f7190", "bytes": 893}, "actual_failed_scorer_events": [], "actual_recovered_events": [], "whole_card_sample_max_MiB": 13218.0, "sampling_interval_seconds": 5, "not_continuous_peak": true}, "best": {"native_seconds": 31.30800829301006, "native_receipt": {"sha256": "cb36a131813ec63d6b76bee20dbb2863b12d0770f6829b56df47a75454cda21a", "bytes": 919}, "actual_failed_scorer_events": [], "actual_recovered_events": [], "whole_card_sample_max_MiB": 2881.0, "sampling_interval_seconds": 5, "not_continuous_peak": true}, "last": {"native_seconds": 30.286085169995204, "native_receipt": {"sha256": "25ad99e5852e663656420d7662c194b49d5c0164bf67dd0e0e6a0d7f7ac22bdb", "bytes": 920}, "actual_failed_scorer_events": [], "actual_recovered_events": [], "whole_card_sample_max_MiB": 2881.0, "sampling_interval_seconds": 5, "not_continuous_peak": true}}}`

DISTILL首末及末轮打印样本：`{"effective_spec": {"teacher": "A6", "teacher_native_config": "benchmarks/weld_only/configs/rtdetr_native.yml", "teacher_weights": "outputs/rtdetr_vs_yolo26/A6_s42/best.pth", "teacher_weights_sha256": "48ae4d391d07ddeb10473d606b721481ddab917df4c8894975e9a29eb7308c28", "feature_weight": 0, "feature_tau": 1.0, "logit_weight": 1, "general_points": 300, "point_weight": "difference_cls"}, "teacher_startup": {"teacher": "A6", "path": "/home/seu/Desktop/detr/outputs/rtdetr_vs_yolo26/A6_s42/best.pth", "sha256": "48ae4d391d07ddeb10473d606b721481ddab917df4c8894975e9a29eb7308c28", "epoch": 58, "best_ap": 0.49711823378768444, "parameters": 42739302, "feature_weight": 0.0, "feature_tau": 1.0, "logit_weight": 1.0, "general_points": 300, "point_weight": "difference_cls"}, "actual_distill_first": {"loss_kd_cls": 2.67534, "loss_kd_box": 10.71897, "logged_step": 1}, "actual_distill_last": {"loss_kd_cls": 0.21897, "loss_kd_box": 3.12986, "logged_step": 31901}, "all_smoke_distill_rows": null, "last_actual_epoch": 103, "last_epoch_logged_step_count": 6, "last_epoch_logged_steps": [31651, 31701, 31751, 31801, 31851, 31901], "last_epoch_logged_step_means": {}, "sample_scope": "Arithmetic means of actual printed LOG_EVERY50 steps, not full 310 batches", "baseline_architecture_and_COCO_protocol_reference": "Successful104 TQI18 CPU protocol (same R18/config/COCO/teacher architecture; new106 source independently frozen)", "no_new_teacher_load_forward_or_scorer_here": true}`

## 当前boot队列内核日志

`{"passed": true, "receipt": {"sha256": "68d0203904fcf337343fe6cb63d37e925c0f832039060256778a37b21f677d0e", "bytes": 847}, "since_UTC": "2026-11-07 23:35:56 UTC", "matching_raw_lines": [], "segfault_CPU_counts": {}, "unavailable_reason": null, "causal_root_cause": null, "pre_reboot_coverage": "No claim current-boot journal covers old boot; original historical evidence preserved"}`

台账和科研解释由Claude负责；AR@100是COCO跨IoU召回，不是固定阈值Recall。

# 文献蒸馏：五模型10行正式评估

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
|PKD18|best|50.575772|70.876591|49.133631|54.339276|13.296445|29.279191|15.537242|95.574676|95.427800|101|120|max_epochs|
|PKD18|last|50.316008|70.680420|49.553105|53.429831|13.285450|29.089652|15.500516|95.313167|95.277432|101|120|max_epochs|

## porosity六种去向与尺寸召回

|运行|GT|F1最优阈值|检对%|低分%|合并%|框不准%|错类%|完全没框%|<8px召回%|8-16px召回%|16-32px召回%|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|A6/s42|1636|0.50|48.655257|26.283619|2.017115|11.491443|0.000000|11.552567|32.391304|55.948553|50.847458|
|R18A/s42|1636|0.50|43.520782|32.640587|2.261614|9.535452|0.000000|12.041565|25.000000|51.661308|46.610169|
|KDG18/s42|1636|0.50|43.215159|30.990220|3.056235|11.246944|0.000000|11.491443|26.521739|50.589496|46.610169|
|KDGF18/s42|1636|0.50|42.603912|32.151589|2.811736|10.024450|0.000000|12.408313|22.391304|51.446945|46.610169|
|PKD18/s42|1636|0.50|42.665037|31.479218|2.811736|9.963325|0.000000|13.080685|24.347826|51.232583|44.491525|

尺寸档全部GT和召回（含零GT档）：`{"A6/s42": {"<8": {"GT": 460, "tp": 149, "recall": 0.3239130434782609}, "8-16": {"GT": 933, "tp": 522, "recall": 0.5594855305466238}, "16-32": {"GT": 236, "tp": 120, "recall": 0.5084745762711864}, "32-96": {"GT": 7, "tp": 5, "recall": 0.7142857142857143}, ">=96": {"GT": 0, "tp": 0, "recall": null}}, "R18A/s42": {"<8": {"GT": 460, "tp": 115, "recall": 0.25}, "8-16": {"GT": 933, "tp": 482, "recall": 0.5166130760986066}, "16-32": {"GT": 236, "tp": 110, "recall": 0.4661016949152542}, "32-96": {"GT": 7, "tp": 5, "recall": 0.7142857142857143}, ">=96": {"GT": 0, "tp": 0, "recall": null}}, "KDG18/s42": {"<8": {"GT": 460, "tp": 122, "recall": 0.26521739130434785}, "8-16": {"GT": 933, "tp": 472, "recall": 0.5058949624866024}, "16-32": {"GT": 236, "tp": 110, "recall": 0.4661016949152542}, "32-96": {"GT": 7, "tp": 3, "recall": 0.42857142857142855}, ">=96": {"GT": 0, "tp": 0, "recall": null}}, "KDGF18/s42": {"<8": {"GT": 460, "tp": 103, "recall": 0.22391304347826088}, "8-16": {"GT": 933, "tp": 480, "recall": 0.5144694533762058}, "16-32": {"GT": 236, "tp": 110, "recall": 0.4661016949152542}, "32-96": {"GT": 7, "tp": 4, "recall": 0.5714285714285714}, ">=96": {"GT": 0, "tp": 0, "recall": null}}, "PKD18/s42": {"<8": {"GT": 460, "tp": 112, "recall": 0.24347826086956523}, "8-16": {"GT": 933, "tp": 478, "recall": 0.5123258306538049}, "16-32": {"GT": 236, "tp": 105, "recall": 0.4449152542372881}, "32-96": {"GT": 7, "tp": 3, "recall": 0.42857142857142855}, ">=96": {"GT": 0, "tp": 0, "recall": null}}}`


## spatter六种去向与尺寸召回

|运行|GT|F1最优阈值|检对%|低分%|合并%|框不准%|错类%|完全没框%|<8px召回%|8-16px召回%|16-32px召回%|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|A6/s42|130|0.50|38.461538|54.615385|2.307692|1.538462|0.000000|3.076923|不可用（零GT）|不可用（零GT）|不可用（零GT）|
|R18A/s42|130|0.50|31.538462|60.000000|1.538462|2.307692|0.000000|4.615385|不可用（零GT）|不可用（零GT）|不可用（零GT）|
|KDG18/s42|130|0.50|38.461538|55.384615|2.307692|0.769231|0.000000|3.076923|不可用（零GT）|不可用（零GT）|不可用（零GT）|
|KDGF18/s42|130|0.50|42.307692|51.538462|2.307692|0.769231|0.000000|3.076923|不可用（零GT）|不可用（零GT）|不可用（零GT）|
|PKD18/s42|130|0.50|39.230769|53.076923|1.538462|1.538462|0.000000|4.615385|不可用（零GT）|不可用（零GT）|不可用（零GT）|

尺寸档全部GT和召回（含零GT档）：`{"A6/s42": {"<8": {"GT": 0, "tp": 0, "recall": null}, "8-16": {"GT": 0, "tp": 0, "recall": null}, "16-32": {"GT": 0, "tp": 0, "recall": null}, "32-96": {"GT": 51, "tp": 21, "recall": 0.4117647058823529}, ">=96": {"GT": 79, "tp": 29, "recall": 0.3670886075949367}}, "R18A/s42": {"<8": {"GT": 0, "tp": 0, "recall": null}, "8-16": {"GT": 0, "tp": 0, "recall": null}, "16-32": {"GT": 0, "tp": 0, "recall": null}, "32-96": {"GT": 51, "tp": 18, "recall": 0.35294117647058826}, ">=96": {"GT": 79, "tp": 23, "recall": 0.2911392405063291}}, "KDG18/s42": {"<8": {"GT": 0, "tp": 0, "recall": null}, "8-16": {"GT": 0, "tp": 0, "recall": null}, "16-32": {"GT": 0, "tp": 0, "recall": null}, "32-96": {"GT": 51, "tp": 21, "recall": 0.4117647058823529}, ">=96": {"GT": 79, "tp": 29, "recall": 0.3670886075949367}}, "KDGF18/s42": {"<8": {"GT": 0, "tp": 0, "recall": null}, "8-16": {"GT": 0, "tp": 0, "recall": null}, "16-32": {"GT": 0, "tp": 0, "recall": null}, "32-96": {"GT": 51, "tp": 21, "recall": 0.4117647058823529}, ">=96": {"GT": 79, "tp": 34, "recall": 0.43037974683544306}}, "PKD18/s42": {"<8": {"GT": 0, "tp": 0, "recall": null}, "8-16": {"GT": 0, "tp": 0, "recall": null}, "16-32": {"GT": 0, "tp": 0, "recall": null}, "32-96": {"GT": 51, "tp": 23, "recall": 0.45098039215686275}, ">=96": {"GT": 79, "tp": 28, "recall": 0.35443037974683544}}}`


## slag六种去向与尺寸召回

|运行|GT|F1最优阈值|检对%|低分%|合并%|框不准%|错类%|完全没框%|<8px召回%|8-16px召回%|16-32px召回%|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|A6/s42|453|0.50|64.238411|29.801325|0.662252|3.532009|0.000000|1.766004|不可用（零GT）|83.333333|62.831858|
|R18A/s42|453|0.50|62.913907|31.788079|0.441501|2.649007|0.000000|2.207506|不可用（零GT）|66.666667|58.849558|
|KDG18/s42|453|0.50|66.445916|29.139073|0.441501|2.207506|0.000000|1.766004|不可用（零GT）|66.666667|63.716814|
|KDGF18/s42|453|0.50|61.589404|35.320088|0.441501|1.324503|0.000000|1.324503|不可用（零GT）|66.666667|57.522124|
|PKD18/s42|453|0.50|62.693157|33.554084|0.000000|1.545254|0.000000|2.207506|不可用（零GT）|66.666667|58.849558|

尺寸档全部GT和召回（含零GT档）：`{"A6/s42": {"<8": {"GT": 0, "tp": 0, "recall": null}, "8-16": {"GT": 6, "tp": 5, "recall": 0.8333333333333334}, "16-32": {"GT": 226, "tp": 142, "recall": 0.6283185840707964}, "32-96": {"GT": 220, "tp": 144, "recall": 0.6545454545454545}, ">=96": {"GT": 1, "tp": 0, "recall": 0.0}}, "R18A/s42": {"<8": {"GT": 0, "tp": 0, "recall": null}, "8-16": {"GT": 6, "tp": 4, "recall": 0.6666666666666666}, "16-32": {"GT": 226, "tp": 133, "recall": 0.588495575221239}, "32-96": {"GT": 220, "tp": 148, "recall": 0.6727272727272727}, ">=96": {"GT": 1, "tp": 0, "recall": 0.0}}, "KDG18/s42": {"<8": {"GT": 0, "tp": 0, "recall": null}, "8-16": {"GT": 6, "tp": 4, "recall": 0.6666666666666666}, "16-32": {"GT": 226, "tp": 144, "recall": 0.6371681415929203}, "32-96": {"GT": 220, "tp": 153, "recall": 0.6954545454545454}, ">=96": {"GT": 1, "tp": 0, "recall": 0.0}}, "KDGF18/s42": {"<8": {"GT": 0, "tp": 0, "recall": null}, "8-16": {"GT": 6, "tp": 4, "recall": 0.6666666666666666}, "16-32": {"GT": 226, "tp": 130, "recall": 0.5752212389380531}, "32-96": {"GT": 220, "tp": 145, "recall": 0.6590909090909091}, ">=96": {"GT": 1, "tp": 0, "recall": 0.0}}, "PKD18/s42": {"<8": {"GT": 0, "tp": 0, "recall": null}, "8-16": {"GT": 6, "tp": 4, "recall": 0.6666666666666666}, "16-32": {"GT": 226, "tp": 133, "recall": 0.588495575221239}, "32-96": {"GT": 220, "tp": 147, "recall": 0.6681818181818182}, ">=96": {"GT": 1, "tp": 0, "recall": 0.0}}}`


FGDN18按事前独立smoke门槛跳过，FGD18仅新目录观察冒烟，两者无正式结果，不能提供正式末轮均值。三smoke全部原始DISTILL行保留，不重跑成功任务。三类各六项完整分列，不把四项强凑100%。每组F1阈值按0.05..0.95扫描，同验证集选阈值。

## PKD18训练资源与日志

### PKD18

训练/每轮/allocated-reserved资源：`{"train_native_seconds": 14486.853746959998, "actual_epochs": 120, "native_mean_seconds_per_epoch_including_validation_and_startup": 120.72378122466665, "run_report_original": {"elapsed_seconds": 14479.452756339, "peak_allocated_mib": 10588.541015625, "peak_reserved_mib": 12058.0}, "actual_failed_scorer_attempts": 0, "failed_RC_counts": {}, "raw_failed_events": [], "configured_max_attempts_not_actual_count": 8, "native_receipt": {"sha256": "1f90a715b23c39013c791253626ca33e5e9c932db8a59b48288737e51a1238db", "bytes": 893}, "whole_card_scope": "5s whole-GPU samples retained in phase facts; not continuous allocator peak", "all_native_stages": {"train": {"native_seconds": 14486.853746959998, "native_receipt": {"sha256": "1f90a715b23c39013c791253626ca33e5e9c932db8a59b48288737e51a1238db", "bytes": 893}, "actual_failed_scorer_events": [], "actual_recovered_events": [], "whole_card_sample_max_MiB": 13208.0, "sampling_interval_seconds": 5, "not_continuous_peak": true}, "best": {"native_seconds": 30.305138272990007, "native_receipt": {"sha256": "60bb60043ccd7a876e11e79e127616556e34ad21e4509ab7e3be92ae5006e71f", "bytes": 920}, "actual_failed_scorer_events": [], "actual_recovered_events": [], "whole_card_sample_max_MiB": 2881.0, "sampling_interval_seconds": 5, "not_continuous_peak": true}, "last": {"native_seconds": 30.261074607013143, "native_receipt": {"sha256": "5bed1acbd2675b74c8c712e5442339b3d58c2ad558fe810a31ff32b2be39ea9a", "bytes": 920}, "actual_failed_scorer_events": [], "actual_recovered_events": [], "whole_card_sample_max_MiB": 2881.0, "sampling_interval_seconds": 5, "not_continuous_peak": true}}}`

DISTILL首末及末轮打印样本：`{"effective_spec": {"teacher": "A6", "teacher_native_config": "benchmarks/weld_only/configs/rtdetr_native.yml", "teacher_weights": "outputs/rtdetr_vs_yolo26/A6_s42/best.pth", "teacher_weights_sha256": "48ae4d391d07ddeb10473d606b721481ddab917df4c8894975e9a29eb7308c28", "feature_weight": 10, "feature_tau": 1.0, "logit_weight": 1, "general_points": 300, "feature_loss": "pkd"}, "teacher_startup": {"teacher": "A6", "path": "/home/seu/Desktop/detr/outputs/rtdetr_vs_yolo26/A6_s42/best.pth", "sha256": "48ae4d391d07ddeb10473d606b721481ddab917df4c8894975e9a29eb7308c28", "epoch": 58, "best_ap": 0.49711823378768444, "parameters": 42739302, "feature_weight": 10.0, "feature_tau": 1.0, "logit_weight": 1.0, "general_points": 300, "feature_loss": "pkd"}, "actual_distill_first": {"loss_kd_feat": 27.46956, "loss_kd_cls": 2.86357, "loss_kd_box": 10.72037, "logged_step": 1}, "actual_distill_last": {"loss_kd_feat": 3.21133, "loss_kd_cls": 0.1929, "loss_kd_box": 2.83593, "logged_step": 37151}, "all_smoke_distill_rows": null, "last_actual_epoch": 120, "last_epoch_logged_step_count": 6, "last_epoch_logged_steps": [36901, 36951, 37001, 37051, 37101, 37151], "last_epoch_logged_step_means": {"loss_kd_feat": 3.2350483333333333}, "sample_scope": "Arithmetic means of actual printed LOG_EVERY50 steps, not full 310 batches", "baseline_architecture_and_COCO_protocol_reference": "Successful104 TQI18 CPU protocol (same R18/config/COCO/teacher architecture; new108 source independently frozen)", "no_new_teacher_load_forward_or_scorer_here": true}`

## 当前boot队列内核日志

`{"passed": true, "receipt": {"sha256": "a0df179d368d56a316196ca707b2b87070a9d9842579d0c79060911688737a70", "bytes": 847}, "since_UTC": "2026-11-08 07:47:28 UTC", "matching_raw_lines": [], "segfault_CPU_counts": {}, "unavailable_reason": null, "causal_root_cause": null, "pre_reboot_coverage": "No claim current-boot journal covers old boot; original historical evidence preserved"}`

台账和科研解释由Claude负责；AR@100是COCO跨IoU召回，不是固定阈值Recall。

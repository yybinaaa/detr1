# Issue101：KDP18阶段结果（其余三项与最终交付尚待）

KDP18为fresh完整COCO R18学生与A6 best严格EMA教师查询蒸馏：feature_weight0、feature_tau1、logit_weight1、general_points300、gt_points10、small_boost默认1，matched_iou_weight/target均false，无VFM/DSI/GAM。GT仅训练使用，正式evaluate为裸模型。seed42、1280stretch、physical/effective batch6、grad1、官方增强、完整1865train/349val六类、无resume；drop_last每轮310批/1860训练样本。120max/100降LR/patience20，实际第119轮正常早停，首次全局best99、last119。

冻结运行源与发布基线均为 5d316e21bcde73daa34e95a857e6543fc66eed1c，结果归档提交另列。学生R18COCO SHA3ba8b5c909c9a1c4f21e96d0a7251ab1a485093955ca327d0061fef8d33c66f0，实际455/source464/model533、9类别头初始化；A6 teacher SHA48ae4d391d07ddeb10473d606b721481ddab917df4c8894975e9a29eb7308c28。严格CPU模型协议、criterion与optimizer不变、model/EMA及1280buffer/原权重来源均有proof；科学解释与台账留Claude。

|正式口径|epoch|AP50:95 (%)|AP50 (%)|AP75 (%)|
|---|---:|---:|---:|---:|
|best|99|50.994241|71.401958|49.426172|
|last|119|50.592146|71.141578|48.990522|

|类别|best AP50:95 (%)|last AP50:95 (%)|
|---|---:|---:|
|overlap|57.224299|55.686089|
|porosity|13.248924|13.349610|
|slag|29.106547|29.215325|
|spatter|15.675642|15.212106|
|undercut|95.985500|95.579560|
|weld（合格焊缝）|94.724535|94.510186|

原train/best/last与三独立CPU validator实际RC0；metrics1..119连续有限、checkpoint0..118、firstbest99、last119、patience20、严格EMA/model/实际1280buffer与正式349uniqueIDs/104700detections/non_finite0/12COCO有限/六类宏均值通过。这是同验证集独立重载best/last，不是独立测试集；训练AP不替代正式AP。

原native train/best/last秒：15039.511430259096, 31.320666065905243, 31.33947840007022；本项smoke 47.30156780499965秒计入总 15149.47314253007秒<25200。CPU审计、保护、归档、等待不计native。原run_report内部训练秒 15031.470841857139；allocated/reserved MiB 10589.84130859375/12116.0；整卡nvidia-smi采样最大MiB按train/best/last为 13331.0, 2949.0, 2949.0，各口径分列。未测推理延迟/FPS/FLOPs，null并给原因，不推测统计显著性或硬件因果。

DISTILL共738条，首尾原值 {"loss_kd_cls": 3.65718, "loss_kd_box": 10.73468, "logged_step": 1} / {"loss_kd_cls": 0.26934, "loss_kd_box": 2.70458, "logged_step": 36851}。KDP只有gt_points10实际打印，false/0默认字段按冻结logger省略；KDP无IoU matcher，matched计数不适用，不伪造0。COCO内部冻结默认max_attempts8，原生外层每stage仅一次；实际内部失败/恢复事件 {"train": {"failed_attempt_events": 0, "failed_RC_counts": {}, "recovered_events": 0, "recovered_attempt_numbers": []}, "best": {"failed_attempt_events": 0, "failed_RC_counts": {}, "recovered_events": 0, "recovered_attempt_numbers": []}, "last": {"failed_attempt_events": 0, "failed_RC_counts": {}, "recovered_events": 0, "recovered_attempt_numbers": []}}，完整事件见evidence。

机械归档 results/runs/rtdetr_vs_yolo26/KDP18_s42；inspect complete/errors-warnings空，catalog旧88条与duplicates不变，新增为89。Git日志head200/tail5000，完整console保留服务器；不提交权重/原预测/数据/env/凭据。其余KDM18→KDR18→KDA18仅在本项正常push、官方父链/tree/blob原bytes、本地原件与同一issue正文/四强receipt验收后由唯一原core继续。最终新CPU诊断distill_gt_aware_errors、整项比较/最后保护/退出锁释放待续，不能称101全交付；旧#74具名补包不含本次传输。


# Issue101：KDM18阶段结果（后续两项与最终交付尚待）

KDM18为fresh完整COCO R18学生与A6 best严格EMA教师匹配IoU加权查询蒸馏：feature_weight0、feature_tau1、logit_weight1、general_points300、gt_points0、small_boost默认1，matched_iou_weight=true、matched_iou_target=false，无VFM/DSI/GAM。GT仅训练使用，正式evaluate为裸模型。seed42、1280stretch、physical/effective batch6、grad1、官方增强、完整1865train/349val六类、无resume；drop_last每轮310批/1860训练样本。120max/100降LR/patience20，实际完成120轮，early_stopped=false、首次全局best120、last120。

冻结运行源为 5d316e21bcde73daa34e95a857e6543fc66eed1c，独立发布基线为 a98fbfdc0f11725aff0b07b0ce9a247c58d70b86；仅在既有P fast-forward一个外部Claude七台账文件提交，运行源不更新，KDP18旧归档保持原bytes。学生R18COCO SHA3ba8b5c909c9a1c4f21e96d0a7251ab1a485093955ca327d0061fef8d33c66f0，实际455/source464/model533、9类别头初始化；A6 teacher SHA48ae4d391d07ddeb10473d606b721481ddab917df4c8894975e9a29eb7308c28。严格CPU模型协议、criterion与optimizer不变、model/EMA及1280buffer/原权重来源均有proof；科学解释与台账留Claude。

|正式口径|epoch|AP50:95 (%)|AP50 (%)|AP75 (%)|
|---|---:|---:|---:|---:|
|best|120|50.254572|70.623590|49.448179|
|last|120|50.252043|70.622415|49.445837|

|类别|best AP50:95 (%)|last AP50:95 (%)|
|---|---:|---:|
|overlap|55.169120|55.169152|
|porosity|13.254607|13.249462|
|slag|28.140130|28.140434|
|spatter|14.582753|14.577556|
|undercut|95.957861|95.957938|
|weld（合格焊缝）|94.422962|94.417715|

原train/best/last与三独立CPU validator实际RC0；metrics1..120连续有限、checkpoint0..119、firstbest120、last120、patience20、严格EMA/model/实际1280buffer与正式349uniqueIDs/104700detections/non_finite0/12COCO有限/六类宏均值通过。这是同验证集独立重载best/last，不是独立测试集；训练AP不替代正式AP。

原native train/best/last秒：14269.341540541034, 31.891389815835282, 31.354272194905207；本项smoke 45.08445514086634秒计入总 14377.671657692641秒<25200。CPU审计、保护、归档、等待不计native。原run_report内部训练秒 14260.929200243205；allocated/reserved MiB 10588.54052734375/12066.0；整卡nvidia-smi采样最大MiB按train/best/last为 13284.0, 2950.0, 2950.0，各口径分列。未测推理延迟/FPS/FLOPs，null并给原因，不推测统计显著性或硬件因果。

DISTILL共744条，首尾原值 {"loss_kd_cls": 2.93819, "loss_kd_box": 10.74475, "matched": 10, "matched_iou": 0.88834, "matched_score": 0.83458, "logged_step": 1} / {"loss_kd_cls": 0.18731, "loss_kd_box": 2.81345, "matched": 23, "matched_iou": 0.78231, "matched_score": 0.60291, "logged_step": 37151}。KDM按冻结logger实际打印matched_iou_weight=true，gt_points0/target=false默认省略。首末匹配计数、IoU/score与有效flags见专项proof；matched为实际匹配点数，不断言等于GT总量。COCO内部冻结默认max_attempts8，原生外层每stage仅一次；实际内部失败/恢复事件 {"train": {"failed_attempt_events": 0, "failed_RC_counts": {}, "recovered_events": 0, "recovered_attempt_numbers": []}, "best": {"failed_attempt_events": 0, "failed_RC_counts": {}, "recovered_events": 0, "recovered_attempt_numbers": []}, "last": {"failed_attempt_events": 0, "failed_RC_counts": {}, "recovered_events": 0, "recovered_attempt_numbers": []}}，完整事件见evidence。

机械归档 results/runs/rtdetr_vs_yolo26/KDM18_s42；inspect complete/errors-warnings空，catalog旧89条与duplicates不变，新增为90。Git日志head200/tail5000，完整console保留服务器；不提交权重/原预测/数据/env/凭据。后续KDR18→KDA18仅在本项正常push、官方父链/tree/blob原bytes、本地原件与同一issue正文/四强receipt验收后由唯一原core继续。最终新CPU诊断distill_gt_aware_errors、整项比较/最后保护/退出锁释放待续，不能称101全交付；旧#74具名补包不含本次传输。


# Issue101：KDR18阶段结果（后续KDA18一项与最终交付尚待）

KDR18为fresh完整COCO R18学生与A6 best严格EMA教师匹配IoU软目标查询蒸馏：feature_weight0、feature_tau1、logit_weight1、general_points300、gt_points0、small_boost默认1，matched_iou_weight=false、matched_iou_target=true，无VFM/DSI/GAM。GT仅训练使用，正式evaluate为裸模型。seed42、1280stretch、physical/effective batch6、grad1、官方增强、完整1865train/349val六类、无resume；drop_last每轮310批/1860训练样本。120max/100降LR/patience20，实际按patience20在100轮正常早停，early_stopped=true、首次全局best80、last100。

冻结运行源为 5d316e21bcde73daa34e95a857e6543fc66eed1c，独立发布基线为 3ab996f76b572f67db826adf3e0999dc8d4307cb；仅在既有P fast-forward一个外部Claude七台账文件提交，运行源不更新，KDP18与KDM18旧归档保持原bytes。学生R18COCO SHA3ba8b5c909c9a1c4f21e96d0a7251ab1a485093955ca327d0061fef8d33c66f0，实际455/source464/model533、9类别头初始化；A6 teacher SHA48ae4d391d07ddeb10473d606b721481ddab917df4c8894975e9a29eb7308c28。严格CPU模型协议、criterion与optimizer不变、model/EMA及1280buffer/原权重来源均有proof；科学解释与台账留Claude。

|正式口径|epoch|AP50:95 (%)|AP50 (%)|AP75 (%)|
|---|---:|---:|---:|---:|
|best|80|50.821139|71.395845|49.668931|
|last|100|50.746679|71.614203|49.590794|

|类别|best AP50:95 (%)|last AP50:95 (%)|
|---|---:|---:|
|overlap|57.231867|56.122814|
|porosity|13.417429|13.644605|
|slag|29.711949|29.653081|
|spatter|14.246536|14.506737|
|undercut|95.331997|95.884962|
|weld（合格焊缝）|94.987054|94.667878|

原train/best/last与三独立CPU validator实际RC0；metrics1..100连续有限、checkpoint0..99、firstbest80、last100、patience20、严格EMA/model/实际1280buffer与正式349uniqueIDs/104700detections/non_finite0/12COCO有限/六类宏均值通过。这是同验证集独立重载best/last，不是独立测试集；训练AP不替代正式AP。

原native train/best/last秒：11895.03977957787, 31.317754537798464, 31.362407113891095；本项smoke 43.0396571229212秒计入总 12000.75959835248秒<25200。CPU审计、保护、归档、等待不计native。原run_report内部训练秒 11886.949757684022；allocated/reserved MiB 10588.54052734375/12066.0；整卡nvidia-smi采样最大MiB按train/best/last为 13280.0, 2943.0, 2943.0，各口径分列。未测推理延迟/FPS/FLOPs，null并给原因，不推测统计显著性或硬件因果。

DISTILL共620条，首尾原值 {"loss_kd_cls": 3.05295, "loss_kd_box": 10.72224, "matched": 10, "matched_iou": 0.8883, "matched_score": 0.83461, "logged_step": 1} / {"loss_kd_cls": 0.25088, "loss_kd_box": 2.59306, "matched": 31, "matched_iou": 0.8099, "matched_score": 0.69789, "logged_step": 30951}。KDR按冻结logger实际打印matched_iou_target=true，gt_points0/weight=false默认省略。首末匹配计数、IoU/score与有效flags见专项proof；matched为实际匹配点数，不断言等于GT总量。COCO内部冻结默认max_attempts8，原生外层每stage仅一次；实际内部失败/恢复事件 {"train": {"failed_attempt_events": 0, "failed_RC_counts": {}, "recovered_events": 0, "recovered_attempt_numbers": []}, "best": {"failed_attempt_events": 0, "failed_RC_counts": {}, "recovered_events": 0, "recovered_attempt_numbers": []}, "last": {"failed_attempt_events": 0, "failed_RC_counts": {}, "recovered_events": 0, "recovered_attempt_numbers": []}}，完整事件见evidence。

机械归档 results/runs/rtdetr_vs_yolo26/KDR18_s42；inspect complete/errors-warnings空，catalog旧90条与duplicates不变，新增为91。Git日志head200/tail5000，完整console保留服务器；不提交权重/原预测/数据/env/凭据。后续KDA18仅在本项正常push、官方父链/tree/blob原bytes、本地原件与同一issue正文/四强receipt验收后由唯一原core继续。最终新CPU诊断distill_gt_aware_errors、整项比较/最后保护/退出锁释放待续，不能称101全交付；旧#74具名补包不含本次传输。


# Issue101：KDA18阶段结果（四项原生已完成，最终诊断与交付尚待）

KDA18为fresh完整COCO R18学生与A6 best严格EMA教师匹配IoU软目标查询蒸馏：feature_weight0、feature_tau1、logit_weight1、general_points300、gt_points10、small_boost默认1，matched_iou_weight=true、matched_iou_target=true，无VFM/DSI/GAM。GT仅训练使用，正式evaluate为裸模型。seed42、1280stretch、physical/effective batch6、grad1、官方增强、完整1865train/349val六类、无resume；drop_last每轮310批/1860训练样本。120max/100降LR/patience20，实际按patience20在118轮正常早停，early_stopped=true、首次全局best98、last118。

冻结运行源为 5d316e21bcde73daa34e95a857e6543fc66eed1c，独立发布基线为 32ed235a55783f97ac9b19b5a513032f547cfa99；仅在既有P fast-forward一个外部Claude七台账文件提交，运行源不更新，KDP18、KDM18与KDR18旧归档保持原bytes。学生R18COCO SHA3ba8b5c909c9a1c4f21e96d0a7251ab1a485093955ca327d0061fef8d33c66f0，实际455/source464/model533、9类别头初始化；A6 teacher SHA48ae4d391d07ddeb10473d606b721481ddab917df4c8894975e9a29eb7308c28。严格CPU模型协议、criterion与optimizer不变、model/EMA及1280buffer/原权重来源均有proof；科学解释与台账留Claude。

|正式口径|epoch|AP50:95 (%)|AP50 (%)|AP75 (%)|
|---|---:|---:|---:|---:|
|best|98|50.712656|71.317990|49.315459|
|last|118|50.416575|70.957290|49.248344|

|类别|best AP50:95 (%)|last AP50:95 (%)|
|---|---:|---:|
|overlap|56.198270|54.394789|
|porosity|13.506449|13.628915|
|slag|29.234822|28.959703|
|spatter|14.428504|14.726929|
|undercut|95.757042|95.767077|
|weld（合格焊缝）|95.150847|95.022040|

原train/best/last与三独立CPU validator实际RC0；metrics1..118连续有限、checkpoint0..117、firstbest98、last118、patience20、严格EMA/model/实际1280buffer与正式349uniqueIDs/104700detections/non_finite0/12COCO有限/六类宏均值通过。这是同验证集独立重载best/last，不是独立测试集；训练AP不替代正式AP。

原native train/best/last秒：14996.236136293039, 31.903323276899755, 31.859669874887913；本项smoke 47.06640015216544秒计入总 15107.065529596992秒<25200。CPU审计、保护、归档、等待不计native。原run_report内部训练秒 14988.233650041278；allocated/reserved MiB 10589.84130859375/12116.0；整卡nvidia-smi采样最大MiB按train/best/last为 13325.0, 2943.0, 2943.0，各口径分列。未测推理延迟/FPS/FLOPs，null并给原因，不推测统计显著性或硬件因果。

DISTILL共732条，首尾原值 {"loss_kd_cls": 3.92445, "loss_kd_box": 10.75609, "matched": 10, "matched_iou": 0.88835, "matched_score": 0.83461, "logged_step": 1} / {"loss_kd_cls": 0.216, "loss_kd_box": 2.55047, "matched": 25, "matched_iou": 0.76714, "matched_score": 0.64838, "logged_step": 36551}。KDA按冻结logger实际打印gt_points10、matched_iou_weight=true与matched_iou_target=true。首末匹配计数、IoU/score与有效flags见专项proof；matched为实际匹配点数，不断言等于GT总量。COCO内部冻结默认max_attempts8，原生外层每stage仅一次；实际内部失败/恢复事件 {"train": {"failed_attempt_events": 0, "failed_RC_counts": {}, "recovered_events": 0, "recovered_attempt_numbers": []}, "best": {"failed_attempt_events": 0, "failed_RC_counts": {}, "recovered_events": 0, "recovered_attempt_numbers": []}, "last": {"failed_attempt_events": 0, "failed_RC_counts": {}, "recovered_events": 0, "recovered_attempt_numbers": []}}，完整事件见evidence。

机械归档 results/runs/rtdetr_vs_yolo26/KDA18_s42；inspect complete/errors-warnings空，catalog旧91条与duplicates不变，新增为92。Git日志head200/tail5000，完整console保留服务器；不提交权重/原预测/数据/env/凭据。四项成功native不重跑；本项正常push、官方父链/tree/blob原bytes、本地原件与同一issue正文/四强receipt验收后，由唯一原core继续post_all_native_full_guard与全队列结束一次kerneljournal。最终新CPU诊断distill_gt_aware_errors、整项比较/最后保护/退出锁释放待续，不能称101全交付；旧#74具名补包不含本次传输。


# Issue101：四组GT感知查询蒸馏、五历史基线与首次九组气孔CPU诊断

四新实验seed42/1280stretch/physical-effective batch6/grad1/官方增强/完整1865train349val六类，drop_last每轮310批取1860，fresh完整COCO，无resume或外层独立重试。120max/100降LR/patience20；实际完成轮数/best/early-stop按下表与各原proof，不把正常早停当失败。学生R18实际455/source464/model533，9类别头初始化，原COCO SHA3ba8b5c909c9a1c4f21e96d0a7251ab1a485093955ca327d0061fef8d33c66f0；A6 best严格EMA SHA48ae4d391d07ddeb10473d606b721481ddab917df4c8894975e9a29eb7308c28。KDP GT10双flag false；KDM GT0/weight true/target false；KDR GT0/weight false/target true；KDA GT10双flag true。feature0/tau1/logit1/general300/small_boost默认1，无VFM/DSI/GAM，GT仅训练，evaluate裸学生。执行源冻结 5d316e21bcde73daa34e95a857e6543fc66eed1c，科学解释/台账Claude。

## 正式best/last（349图同验证集，AP为%）

|运行|口径|epoch|停止轮|AP50:95|AP50|AP75|overlap|porosity|slag|spatter|undercut|weld 合格焊缝|
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|A6|best|59|120|49.713577|71.106349|47.155754|51.223310|14.779020|28.316434|13.350316|94.634433|95.977948|
|A6|last|120|120|48.721040|70.436593|45.001460|46.609820|14.533662|26.589730|14.136022|95.093352|95.363655|
|R18A|best|110|120|49.640455|69.278022|48.816514|54.614628|12.999012|28.457259|12.040922|95.238705|94.492204|
|R18A|last|120|120|49.511639|69.588934|48.527980|53.989959|13.006939|28.153941|12.502371|95.214931|94.201691|
|KDG18|best|116|120|50.971005|71.610187|49.708260|56.282033|13.366050|29.668915|15.611866|95.988939|94.908223|
|KDG18|last|120|120|50.916932|71.553255|49.293850|56.282364|13.343252|29.513457|15.538261|96.033884|94.790373|
|KDS18|best|72|92|50.530116|70.381485|49.342073|56.027457|12.847454|28.982229|14.453002|96.046276|94.824279|
|KDS18|last|92|92|50.460988|70.668813|49.672457|56.030257|13.157539|28.827161|14.567271|95.664412|94.519291|
|KDGF18|best|104|120|51.000977|71.647187|50.342816|55.824417|13.424481|28.656265|16.768079|95.939637|95.392985|
|KDGF18|last|120|120|50.905360|71.686335|50.361337|54.605396|13.538543|28.707398|17.620657|95.487156|95.473012|
|KDP18|best|99|119|50.994241|71.401958|49.426172|57.224299|13.248924|29.106547|15.675642|95.985500|94.724535|
|KDP18|last|119|119|50.592146|71.141578|48.990522|55.686089|13.349610|29.215325|15.212106|95.579560|94.510186|
|KDM18|best|120|120|50.254572|70.623590|49.448179|55.169120|13.254607|28.140130|14.582753|95.957861|94.422962|
|KDM18|last|120|120|50.252043|70.622415|49.445837|55.169152|13.249462|28.140434|14.577556|95.957938|94.417715|
|KDR18|best|80|100|50.821139|71.395845|49.668931|57.231867|13.417429|29.711949|14.246536|95.331997|94.987054|
|KDR18|last|100|100|50.746679|71.614203|49.590794|56.122814|13.644605|29.653081|14.506737|95.884962|94.667878|
|KDA18|best|98|118|50.712656|71.317990|49.315459|56.198270|13.506449|29.234822|14.428504|95.757042|95.150847|
|KDA18|last|118|118|50.416575|70.957290|49.248344|54.394789|13.628915|28.959703|14.726929|95.767077|95.022040|

五历史基线只读原正式best/last/report/config/curve并与既有seal/保护引用核对，未重训、重评或重归档；各原训练配方和停止条件单列evidence，固定120与pat20不混淆。正式AP取eval，训练AP仅选best epoch；不称独立测试集或显著性。

## 时间、资源与实际评分事件

|运行|原report训练秒|report轮均秒（含验证）|本项native含smoke秒|allocated MiB|reserved MiB|原report整卡采样峰MiB|本队列train/best/last内部失败数|
|---|---:|---:|---:|---:|---:|---:|---|
|A6|15974.054736803984|133.11712280669988|null|16718.8837890625|17854.0|18866.0|历史基线，未重新统计|
|R18A|8043.168091409141|67.02640076174285|null|7295.9228515625|8416.0|9629.0|历史基线，未重新统计|
|KDG18|14145.536487972131|117.87947073310109|null|10588.54052734375|12058.0|13273.0|历史基线，未重新统计|
|KDS18|10875.10894126189|118.2077058832814|null|10588.54052734375|12058.0|13273.0|历史基线，未重新统计|
|KDGF18|14352.700709477067|119.60583924564223|null|10588.541015625|12058.0|13276.0|历史基线，未重新统计|
|KDP18|15031.470841857139|126.31488102400957|15149.47314253007|10589.84130859375|12116.0|13331.0|0/0/0|
|KDM18|14260.929200243205|118.84107666869338|14377.671657692641|10588.54052734375|12066.0|13284.0|0/0/0|
|KDR18|11886.949757684022|118.86949757684022|12000.75959835248|10588.54052734375|12066.0|13280.0|0/0/0|
|KDA18|14988.233650041278|127.01892923763795|15107.065529596992|10589.84130859375|12116.0|13325.0|0/0/0|

轮均秒=原report elapsed/实际完成轮数（含验证），无逐轮计时原序列则null+原因；不据此造逐轮耗时。各新native train/best/last真实command秒、smoke秒和各stage整卡采样分列evidence，每项累计<25200，CPU审计/保护/诊断/归档/等待不计native。allocated/reserved/整卡采样口径分开、缺字段null+原因，不代表零显存或无蒸馏。冻结COCO内部max_attempts8，实际失败/RC/恢复事件与原日志保留，默认8不冒充实际8次，外层各stage仅一次。未测推理延迟/FPS/FLOPs/显著性，不推断硬件因果。

## 四个smoke与正式DISTILL首末

- KDP18 smoke：{"actual_RC": 0, "elapsed_seconds": 47.30156780499965, "peak_allocated_MiB": 10589.833984375, "peak_reserved_MiB": 12110.0, "DISTILL_VFM_count": 0, "DISTILL_GAM_count": 0, "first_DISTILL": "DISTILL 1 {\"loss_kd_cls\": 3.65674, \"loss_kd_box\": 8.57243}", "last_DISTILL": "DISTILL 51 {\"loss_kd_cls\": 3.51794, \"loss_kd_box\": 5.78474}", "formal_performance": false, "whole_card_sample_peak_MiB": 13327.0, "missing_allocated_reserved_reason": "Null means absent at original report top, not zero; whole-card sample peak separately measured"}
- KDM18 smoke：{"actual_RC": 0, "elapsed_seconds": 45.08445514086634, "peak_allocated_MiB": 10587.24267578125, "peak_reserved_MiB": 12058.0, "DISTILL_VFM_count": 0, "DISTILL_GAM_count": 0, "first_DISTILL": "DISTILL 1 {\"loss_kd_cls\": 2.9863, \"loss_kd_box\": 8.73903, \"matched\": 33, \"matched_iou\": 0.37324, \"matched_score\": 0.45218}", "last_DISTILL": "DISTILL 51 {\"loss_kd_cls\": 2.92209, \"loss_kd_box\": 6.22452, \"matched\": 32, \"matched_iou\": 0.74501, \"matched_score\": 0.70429}", "formal_performance": false, "whole_card_sample_peak_MiB": 13273.0, "missing_allocated_reserved_reason": "Null means absent at original report top, not zero; whole-card sample peak separately measured"}
- KDR18 smoke：{"actual_RC": 0, "elapsed_seconds": 43.0396571229212, "peak_allocated_MiB": 10587.24267578125, "peak_reserved_MiB": 12058.0, "DISTILL_VFM_count": 0, "DISTILL_GAM_count": 0, "first_DISTILL": "DISTILL 1 {\"loss_kd_cls\": 3.12346, \"loss_kd_box\": 8.68981, \"matched\": 33, \"matched_iou\": 0.37323, \"matched_score\": 0.45216}", "last_DISTILL": "DISTILL 51 {\"loss_kd_cls\": 3.16805, \"loss_kd_box\": 6.24926, \"matched\": 32, \"matched_iou\": 0.745, \"matched_score\": 0.70428}", "formal_performance": false, "whole_card_sample_peak_MiB": 13273.0, "missing_allocated_reserved_reason": "Null means absent at original report top, not zero; whole-card sample peak separately measured"}
- KDA18 smoke：{"actual_RC": 0, "elapsed_seconds": 47.06640015216544, "peak_allocated_MiB": 10589.833984375, "peak_reserved_MiB": 12110.0, "DISTILL_VFM_count": 0, "DISTILL_GAM_count": 0, "first_DISTILL": "DISTILL 1 {\"loss_kd_cls\": 3.76108, \"loss_kd_box\": 8.60796, \"matched\": 33, \"matched_iou\": 0.38502, \"matched_score\": 0.45889}", "last_DISTILL": "DISTILL 51 {\"loss_kd_cls\": 3.68987, \"loss_kd_box\": 5.84477, \"matched\": 32, \"matched_iou\": 0.73067, \"matched_score\": 0.71764}", "formal_performance": false, "whole_card_sample_peak_MiB": 13325.0, "missing_allocated_reserved_reason": "Null means absent at original report top, not zero; whole-card sample peak separately measured"}

smoke仅2epochs/lr1/40批/20val，未重复归档或当正式性能。

- KDP18 正式首末原行：{"first": "DISTILL 1 {\"loss_kd_cls\": 3.65718, \"loss_kd_box\": 10.73468}", "last": "DISTILL 36851 {\"loss_kd_cls\": 0.26934, \"loss_kd_box\": 2.70458}", "event_count": 738, "original_log": {"sha256": "c30557663d8bb840d8150cb1e58f7bb38cefd3d8c4eff7acac8106fae7d1c555", "bytes": 414734}}
- KDP18 原teacher/专项DISTILL证据：{"original_log": {"sha256": "c30557663d8bb840d8150cb1e58f7bb38cefd3d8c4eff7acac8106fae7d1c555", "bytes": 414734}, "teacher_count": 1, "VFM_count": 0, "GAM_count": 0, "DISTILL_count": 738, "DISTILL_first": {"loss_kd_cls": 3.65718, "loss_kd_box": 10.73468, "logged_step": 1}, "DISTILL_last": {"loss_kd_cls": 0.26934, "loss_kd_box": 2.70458, "logged_step": 36851}, "teacher": {"teacher": "A6", "path": "/home/seu/Desktop/detr/outputs/rtdetr_vs_yolo26/A6_s42/best.pth", "sha256": "48ae4d391d07ddeb10473d606b721481ddab917df4c8894975e9a29eb7308c28", "epoch": 58, "best_ap": 0.49711823378768444, "parameters": 42739302, "feature_weight": 0.0, "feature_tau": 1.0, "logit_weight": 1.0, "general_points": 300, "gt_points": 10}, "no_teacher_model_load_or_forward_in_this_validator": true}
- KDM18 正式首末原行：{"first": "DISTILL 1 {\"loss_kd_cls\": 2.93819, \"loss_kd_box\": 10.74475, \"matched\": 10, \"matched_iou\": 0.88834, \"matched_score\": 0.83458}", "last": "DISTILL 37151 {\"loss_kd_cls\": 0.18731, \"loss_kd_box\": 2.81345, \"matched\": 23, \"matched_iou\": 0.78231, \"matched_score\": 0.60291}", "event_count": 744, "original_log": {"sha256": "7a06930a11d5304a30a92105006679a5584783f87dc50440906b6fa941007f31", "bytes": 466323}}
- KDM18 原teacher/专项DISTILL证据：{"original_log": {"sha256": "7a06930a11d5304a30a92105006679a5584783f87dc50440906b6fa941007f31", "bytes": 466323}, "teacher_count": 1, "VFM_count": 0, "GAM_count": 0, "DISTILL_count": 744, "DISTILL_first": {"loss_kd_cls": 2.93819, "loss_kd_box": 10.74475, "matched": 10, "matched_iou": 0.88834, "matched_score": 0.83458, "logged_step": 1}, "DISTILL_last": {"loss_kd_cls": 0.18731, "loss_kd_box": 2.81345, "matched": 23, "matched_iou": 0.78231, "matched_score": 0.60291, "logged_step": 37151}, "teacher": {"teacher": "A6", "path": "/home/seu/Desktop/detr/outputs/rtdetr_vs_yolo26/A6_s42/best.pth", "sha256": "48ae4d391d07ddeb10473d606b721481ddab917df4c8894975e9a29eb7308c28", "epoch": 58, "best_ap": 0.49711823378768444, "parameters": 42739302, "feature_weight": 0.0, "feature_tau": 1.0, "logit_weight": 1.0, "general_points": 300, "matched_iou_weight": true}, "no_teacher_model_load_or_forward_in_this_validator": true}
- KDR18 正式首末原行：{"first": "DISTILL 1 {\"loss_kd_cls\": 3.05295, \"loss_kd_box\": 10.72224, \"matched\": 10, \"matched_iou\": 0.8883, \"matched_score\": 0.83461}", "last": "DISTILL 30951 {\"loss_kd_cls\": 0.25088, \"loss_kd_box\": 2.59306, \"matched\": 31, \"matched_iou\": 0.8099, \"matched_score\": 0.69789}", "event_count": 620, "original_log": {"sha256": "ad539b0af20b63eb4232fa0329c2a89b07cdb84302643bd30a690306398b7bbc", "bytes": 388733}}
- KDR18 原teacher/专项DISTILL证据：{"original_log": {"sha256": "ad539b0af20b63eb4232fa0329c2a89b07cdb84302643bd30a690306398b7bbc", "bytes": 388733}, "teacher_count": 1, "VFM_count": 0, "GAM_count": 0, "DISTILL_count": 620, "DISTILL_first": {"loss_kd_cls": 3.05295, "loss_kd_box": 10.72224, "matched": 10, "matched_iou": 0.8883, "matched_score": 0.83461, "logged_step": 1}, "DISTILL_last": {"loss_kd_cls": 0.25088, "loss_kd_box": 2.59306, "matched": 31, "matched_iou": 0.8099, "matched_score": 0.69789, "logged_step": 30951}, "teacher": {"teacher": "A6", "path": "/home/seu/Desktop/detr/outputs/rtdetr_vs_yolo26/A6_s42/best.pth", "sha256": "48ae4d391d07ddeb10473d606b721481ddab917df4c8894975e9a29eb7308c28", "epoch": 58, "best_ap": 0.49711823378768444, "parameters": 42739302, "feature_weight": 0.0, "feature_tau": 1.0, "logit_weight": 1.0, "general_points": 300, "matched_iou_target": true}, "no_teacher_model_load_or_forward_in_this_validator": true}
- KDA18 正式首末原行：{"first": "DISTILL 1 {\"loss_kd_cls\": 3.92445, \"loss_kd_box\": 10.75609, \"matched\": 10, \"matched_iou\": 0.88835, \"matched_score\": 0.83461}", "last": "DISTILL 36551 {\"loss_kd_cls\": 0.216, \"loss_kd_box\": 2.55047, \"matched\": 25, \"matched_iou\": 0.76714, \"matched_score\": 0.64838}", "event_count": 732, "original_log": {"sha256": "65cb52b94e083d86e17577252e6ee965980fee2f0e5e9b9ead55d88bdbb16bc4", "bytes": 458717}}
- KDA18 原teacher/专项DISTILL证据：{"original_log": {"sha256": "65cb52b94e083d86e17577252e6ee965980fee2f0e5e9b9ead55d88bdbb16bc4", "bytes": 458717}, "teacher_count": 1, "VFM_count": 0, "GAM_count": 0, "DISTILL_count": 732, "DISTILL_first": {"loss_kd_cls": 3.92445, "loss_kd_box": 10.75609, "matched": 10, "matched_iou": 0.88835, "matched_score": 0.83461, "logged_step": 1}, "DISTILL_last": {"loss_kd_cls": 0.216, "loss_kd_box": 2.55047, "matched": 25, "matched_iou": 0.76714, "matched_score": 0.64838, "logged_step": 36551}, "teacher": {"teacher": "A6", "path": "/home/seu/Desktop/detr/outputs/rtdetr_vs_yolo26/A6_s42/best.pth", "sha256": "48ae4d391d07ddeb10473d606b721481ddab917df4c8894975e9a29eb7308c28", "epoch": 58, "best_ap": 0.49711823378768444, "parameters": 42739302, "feature_weight": 0.0, "feature_tau": 1.0, "logit_weight": 1.0, "general_points": 300, "gt_points": 10, "matched_iou_weight": true, "matched_iou_target": true}, "no_teacher_model_load_or_forward_in_this_validator": true}

## 首次九组CPU气孔诊断

读取各组正式best原预测，执行前后逐原SHA/bytes/349uniqueIDs/104700 finite detections与annotation核。默认每运行F1最优阈值搜索0.05..0.95，实际阈值分列；tp/low_score/grouped/loc/cls/missed六互斥保留，所请求四项都用全部1636porosityGT分母，不强凑100%。尺寸按1280长边换算，每bin召回=tp/binGT。

|运行|阈值|气孔GT|检对%|低分%|框不准%|完全没框%|<8召回%|8–16召回%|16–32召回%|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|A6|0.5|1636|48.655257|26.283619|11.491443|11.552567|32.391304|55.948553|50.847458|
|R18A|0.5|1636|43.520782|32.640587|9.535452|12.041565|25.000000|51.661308|46.610169|
|KDG18|0.5|1636|43.215159|30.990220|11.246944|11.491443|26.521739|50.589496|46.610169|
|KDS18|0.5|1636|41.259169|32.029340|10.146699|14.119804|22.391304|49.732047|44.491525|
|KDGF18|0.5|1636|42.603912|32.151589|10.024450|12.408313|22.391304|51.446945|46.610169|
|KDP18|0.5|1636|43.337408|32.212714|9.963325|11.919315|24.782609|51.018221|48.728814|
|KDM18|0.5|1636|42.726161|32.885086|10.757946|10.941320|25.434783|49.839228|47.881356|
|KDR18|0.5|1636|43.398533|31.907090|8.496333|13.569682|23.478261|51.982851|47.457627|
|KDA18|0.5|1636|43.643032|31.356968|9.413203|12.836186|24.565217|51.875670|47.881356|

新诊断58项原autogit逐源bytes归档 results/rtdetr_vs_yolo26_distill_gt_aware_errors_2026-11-06。CPU CUDA空/线程2/排除14-15，不运行GPU/正式重评，旧预测bytes保持。

## 亲和性与唯一kernel观察

CPUS=0,1,2,3,4,5,6,7,8,9,10,11,12,13,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31；原taskset命令/后代亲和性与logger亲和性保持，排除14及同核15。原core结束时仅一次journalctl，自 2026-11-04 05:32:25 UTC：segfault_CPU_counts={}，machine-check匹配行=0，不可用原因=None。完整原行/真实命令RC保留evidence，只描述本队列期间可读事实，不重复kernel审查或作硬件因果判断。

## 归档及最终交付边界

四运行complete/errors-warnings空、catalog92与四record原bytes保持；原helper/maps/失败/log/proof/closed包保留。各phase已正常push/官方原bytes/本地原件/同一48911正文/四strong ACK验收；全队列原postnative fullguard实际RC0/616.9952740329318秒且proof passed，一次kernel实际RC0，四native_completion passed。旧结果/源/env/data/权重/预测保护；R无Git，C101冻结5d，P仅精确新诊断/本项中文CH/handoff/evidence正常提交push，未force/改remote-known_hosts。权重/rawpred/data/env/凭据不Git且server-only；Gitconsole仅head200/tail5000，完整原件按契约保存。原publisher builder-v1断言真实1→独立v2 AST/RC0，tailpacker-v1 import真实1→独立新源新输出v2强绑RC0，成功native/CPU/归档/push/accept/guard不重跑。旧74具名包完全不包含/重试。当前最终push、官方原blob、本地全包、最新同一正文与四strong finalACK、原core after-publication fullguard/delivered/实际退出锁释放尚待真实验收，不能称整个101已交付，长期monitor继续ACTIVE。

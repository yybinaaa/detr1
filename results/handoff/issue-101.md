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

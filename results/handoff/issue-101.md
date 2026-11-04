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

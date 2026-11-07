# Issue104：TQI18阶段结果（其余四项与最终交付尚待）

TQI18为fresh完整COCO R18学生与A6 best严格EMA教师：feature_weight0、feature_tau1、logit_weight1、general_points300、score_floor=teacher_iou，small_boost默认1，GT points/匹配IoU蒸馏加权与target flags关闭，无VFM/DSI/GAM。教师300最终查询与增强训练GT按冻结A6 matcher契约配对，VFL target不低于教师对应IoU下限；box损失未改，正式evaluate不调用训练教师。seed42、1280stretch、物理6/有效6/grad1、官方增强、完整1865train/349val六类，无resume；每轮drop_last310batch/1860图。120最大/100降LR/patience20，实际第61轮正常早停，首次全局best41、last61。

运行源冻结 13364bdc53ee4bcea484161f1c82c322966e0f92；发布父 c10c86b71354b35b0b08269310819ef342d75854 为其直接子提交，五路径为下一任务新增point_weight/FGD实现；运行中C104未更新。发布只追加本TQI结果及核对文档，不改该外部父提交的代码；归档脚本/AGENTS/recorder合同与冻结C逐bytes相同。学生完整R18COCO SHA3ba8b5c909c9a1c4f21e96d0a7251ab1a485093955ca327d0061fef8d33c66f0；A6 teacher SHA48ae4d391d07ddeb10473d606b721481ddab917df4c8894975e9a29eb7308c28。运行代码与结果提交口径分开；科学解释/改进台账Claude。

|正式口径|epoch|AP50:95 (%)|AP50 (%)|AP75 (%)|
|---|---:|---:|---:|---:|
|best|41|49.884639|70.581272|49.371669|
|last|61|49.687250|70.823428|48.985862|

|类别|best AP50:95 (%)|last AP50:95 (%)|
|---|---:|---:|
|overlap|55.831010|53.616637|
|porosity|12.487880|13.144349|
|slag|27.563087|28.426933|
|spatter|13.707184|13.667263|
|undercut|95.115412|94.426884|
|weld（合格焊缝）|94.603261|94.841433|

原native train/best/last与三独立CPU validator均实际RC0；metrics1..61连续有限、checkpoint0..60、firstbest41/last61/patience20、model/EMA/1280缓冲与正式349uniqueIDs/104700detections/non_finite0/12COCO有限/六类宏均值均通过。这是同验证集独立重载best/last评估，不是独立测试集，训练AP不替代正式AP。

原train/best/last命令秒 {"train": 7258.2172411070205, "best": 31.431856290902942, "last": 31.82398581923917}；smoke 53.64150988869369秒已计总 7375.114593105856<25200。CPU审计/保护/归档/等待不计native。run_report内部训练秒 7249.80593445478，命令平均秒/轮（含验证和命令启动开销）118.98716788700034，run_report内部平均秒/轮 118.84927761401279。allocated/reserved MiB 10588.54052734375/12058.0；整卡采样最大MiB按stage {"train": 13272.0, "best": 2943.0, "last": 2943.0}，与PyTorch峰值分列。推理延迟/FPS/FLOPs未测，null+原因，不推测显著性或硬件因果。

DISTILL共379条，首/末原值 {"loss_kd_cls": 2.86395, "loss_kd_box": 10.72135, "floor_boxes": 10, "floor_mean": 0.8884, "vfl_iou": 0.29748, "vfl_target": 0.8884, "vfl_raised": 1.0, "logged_step": 1} / {"loss_kd_cls": 0.18824, "loss_kd_box": 2.77189, "floor_boxes": 66, "floor_mean": 0.62601, "vfl_iou": 0.61911, "vfl_target": 0.65627, "vfl_raised": 0.54545, "logged_step": 18901}。最后实际第61轮记录 7个打印step [18601, 18651, 18701, 18751, 18801, 18851, 18901]，四字段采样均值 {"floor_mean": 0.6649971428571428, "vfl_iou": 0.6365685714285715, "vfl_target": 0.6877271428571429, "vfl_raised": 0.6311685714285714}，缺值原因 {"floor_mean": null, "vfl_iou": null, "vfl_target": null, "vfl_raised": null}；这是原LOG_EVERY50采样行算术平均，不是全310batch平均，不强凑预期0.8–0.9。

原冻结COCO内部默认max_attempts8，外部每stage仅1次；实际内部失败/恢复事件 {"train": {"failed_attempt_events": 0, "failed_RC_counts": {}, "recovered_events": 0, "recovered_attempt_numbers": []}, "best": {"failed_attempt_events": 0, "failed_RC_counts": {}, "recovered_events": 0, "recovered_attempt_numbers": []}, "last": {"failed_attempt_events": 0, "failed_RC_counts": {}, "recovered_events": 0, "recovered_attempt_numbers": []}}，完整事件保留evidence和原console，不把内部上限当实际尝试次数。

机械归档 results/runs/rtdetr_vs_yolo26/TQI18_s42；inspect complete/errors-warnings空，catalog旧92条与duplicates逐条保持，新增到93。Git仅合约head200/tail5000完整console服务器留，不提交权重/原预测/数据/env/凭据。其余TQS18→TQIF18→FLI18→FLS18须本项正常push、官方父链/tree/blob原bytes、本地原件、同一issue及四强receipt验收后才由原唯一core继续。最后新CPU distill_teacher_floor_errors/九模型18行表/整项最后保护及退出锁释放尚待，不称104全交付，旧74具名补包不含本项传输。


## 2026-11-07：TQS18阶段正式结果（尚余三项与最终诊断交付）

TQS18按冻结源码 13364bdc53ee4bcea484161f1c82c322966e0f92 fresh完整COCO R18学生与严格A6 best EMA教师运行；feature_weight0、feature_tau1、logit_weight1、general_points300、score_floor=teacher_score，small_boost默认1；GT points/匹配IoU蒸馏加权/target flags关闭，无VFM/DSI/GAM，box损失不改。教师300查询与增强训练GT按冻结matcher契约配对，VFL target下限来自对应教师分数；正式evaluate不做训练教师forward。seed42、1280stretch、物理6/有效6/grad1、官方增强、1865train/349val六类、drop_last每轮310batch/1860图，无resume；120最大轮/100降LR/patience20，实际120轮完成未早停，首次全局best117、last120。

发布父 f50665145e209072d64b017abc1235bc147f4aa7 的直接父为上一TQI结果提交685f7286a058ab0aa20a57d30da268a963cccce5；期间外部Claude只改七项results/improvements台账/看板文件，官方原父图/diff逐项核验并在既有P104中正常ff保留，C104未更新。运行与发布代码身份分列；归档脚本/AGENTS/recorder合同仍与冻结C逐bytes相同。完整R18COCO SHA3ba8b5c909c9a1c4f21e96d0a7251ab1a485093955ca327d0061fef8d33c66f0；A6 teacher SHA48ae4d391d07ddeb10473d606b721481ddab917df4c8894975e9a29eb7308c28。前一TQI阶段文本完整保留，科研解释和台账由Claude负责。

|正式口径|epoch|AP50:95 (%)|AP50 (%)|AP75 (%)|
|---|---:|---:|---:|---:|
|best|117|50.808175|71.075822|49.654529|
|last|120|50.729995|70.936150|49.176546|

|类别|best AP50:95 (%)|last AP50:95 (%)|
|---|---:|---:|
|overlap|57.378994|57.124926|
|porosity|13.560146|13.567439|
|slag|28.430708|28.306489|
|spatter|14.324201|14.337769|
|undercut|95.720051|95.737965|
|weld（合格焊缝）|95.434951|95.305385|

原native train/best/last与三独立CPU validator均实际RC0；metrics1..120连续有限、checkpoint0..119、firstbest117/last120、model/EMA/1280buffer与正式349uniqueIDs/104700detections/non_finite0/12COCO有限及六类宏均值通过。这是同验证集独立重载best/last评估，训练AP未冒充正式AP。

原train/best/last命令秒 {"train": 14236.265126992017, "best": 31.305124941747636, "last": 31.848741494119167}；本项smoke 45.13114320905879秒，累计 14344.550136636943<25200。CPU审计/保护/归档/等待不计native。run_report内部训练秒 14228.161761184223，原train命令平均秒/轮（含验证和启动开销）118.63554272493347，run_report内部平均秒/轮 118.56801467653519。allocated/reserved MiB 10588.54052734375/12058.0；整卡采样最大MiB分stage {"train": 13267.0, "best": 2943.0, "last": 2943.0}，非连续峰值，和PyTorch指标分列。推理延迟/FPS/FLOPs未测，null+原因。

DISTILL共744条，首/末原值 {"loss_kd_cls": 2.86477, "loss_kd_box": 10.71995, "floor_boxes": 10, "floor_mean": 0.83457, "vfl_iou": 0.30121, "vfl_target": 0.83457, "vfl_raised": 1.0, "logged_step": 1} / {"loss_kd_cls": 0.19406, "loss_kd_box": 2.88463, "floor_boxes": 23, "floor_mean": 0.60288, "vfl_iou": 0.75222, "vfl_target": 0.76582, "vfl_raised": 0.21739, "logged_step": 37151}。最后实际120轮记录 6个打印step [36901, 36951, 37001, 37051, 37101, 37151]，四字段采样均值 {"floor_mean": 0.66158, "vfl_iou": 0.723105, "vfl_target": 0.7500249999999999, "vfl_raised": 0.29948}，缺值原因 {"floor_mean": null, "vfl_iou": null, "vfl_target": null, "vfl_raised": null}；这些是LOG_EVERY50实际采样行均值，不是全310batch平均，不强凑预测的floor范围。

冻结COCO内部默认max_attempts8，外部各stage仅一次，实际内部失败/恢复事件 {"train": {"failed_attempt_events": 0, "failed_RC_counts": {}, "recovered_events": 0, "recovered_attempt_numbers": []}, "best": {"failed_attempt_events": 0, "failed_RC_counts": {}, "recovered_events": 0, "recovered_attempt_numbers": []}, "last": {"failed_attempt_events": 0, "failed_RC_counts": {}, "recovered_events": 0, "recovered_attempt_numbers": []}}；上限不冒充实际尝试次数，完整console服务器保留。

机械归档 results/runs/rtdetr_vs_yolo26/TQS18_s42，inspect complete/errors-warnings空，catalog旧93条和duplicates逐条保持，新增到94条；Git仅head200/tail5000，不提交权重/原预测/数据/env/凭据。TQS正常push/官方父链tree原blob/本地原件/同一issue正文和四强receipt验收后，原唯一core才继续fresh TQIF18→FLI18→FLS18。最终新CPU distill_teacher_floor_errors、九模型18行表、整项最后guard/退出锁释放尚待，当前不称104全交付；旧74拒绝补包单列且不含本项传输。


## 2026-11-07：TQIF18阶段正式结果（尚余两项与最终诊断交付）

TQIF18按冻结源码 13364bdc53ee4bcea484161f1c82c322966e0f92 fresh完整COCO R18学生与严格A6 best EMA教师运行；feature_weight5、feature_tau1、logit_weight1、general_points300、score_floor=teacher_iou，small_boost默认1；GT points/匹配IoU蒸馏加权/target flags关闭，无VFM/DSI/GAM，box损失不改。教师300查询与增强训练GT按冻结matcher契约配对，VFL target下限来自教师查询与训练GT匹配IoU；正式evaluate不做训练教师forward。seed42、1280stretch、物理6/有效6/grad1、官方增强、1865train/349val六类、drop_last每轮310batch/1860图，无resume；120最大轮/100降LR/patience20，按patience20实际115轮正常早停，首次全局best95、last115。

发布父 4ce9d7883446f3b01d8b65bd677e2c3bc3b27619；上一已验TQS发布HEAD为2c38e2bbf0c43f0eafd79c4cd73113a7376e2bb4，本次官方核验的外部变更路径 ["results/improvements/README.md", "results/improvements/board.html", "results/improvements/board.svg", "results/improvements/curves.svg", "results/improvements/ledger.yaml", "results/improvements/per_class.svg", "results/improvements/summary.json"]，现有P104按实际祖先关系保留；C104未更新。运行与发布代码身份分列；归档脚本/AGENTS/recorder合同仍与冻结C逐bytes相同。完整R18COCO SHA3ba8b5c909c9a1c4f21e96d0a7251ab1a485093955ca327d0061fef8d33c66f0；A6 teacher SHA48ae4d391d07ddeb10473d606b721481ddab917df4c8894975e9a29eb7308c28。既有TQI/TQS两阶段文本与结构化原证据完整保留，科研解释和台账由Claude负责。

|正式口径|epoch|AP50:95 (%)|AP50 (%)|AP75 (%)|
|---|---:|---:|---:|---:|
|best|95|50.911543|71.178164|50.662612|
|last|115|50.481478|71.182128|49.843809|

|类别|best AP50:95 (%)|last AP50:95 (%)|
|---|---:|---:|
|overlap|57.930090|56.082879|
|porosity|13.008399|13.190652|
|slag|29.329411|28.859728|
|spatter|14.940506|15.021908|
|undercut|95.031699|94.640943|
|weld（合格焊缝）|95.229155|95.092760|

原native train/best/last与三独立CPU validator均实际RC0；metrics1..115连续有限、checkpoint0..114、firstbest95/last115、model/EMA/1280buffer与正式349uniqueIDs/104700detections/non_finite0/12COCO有限及六类宏均值通过。这是同验证集独立重载best/last评估，训练AP未冒充正式AP。

原train/best/last命令秒 {"train": 13885.30567266699, "best": 31.842965493910015, "last": 31.80926752090454}；本项smoke 44.530158773995936秒，累计 13993.4880644558<25200。CPU审计/保护/归档/等待不计native。run_report内部训练秒 13877.146538344212，原train命令平均秒/轮（含验证和启动开销）120.74178845797383，run_report内部平均秒/轮 120.6708394638627。allocated/reserved MiB 10588.541015625/12058.0；整卡采样最大MiB分stage {"train": 13267.0, "best": 2943.0, "last": 2943.0}，非连续峰值，和PyTorch指标分列。推理延迟/FPS/FLOPs未测，null+原因。

DISTILL共713条，首/末原值 {"loss_kd_feat": 112.69318, "loss_kd_cls": 2.86401, "loss_kd_box": 10.71757, "floor_boxes": 10, "floor_mean": 0.88839, "vfl_iou": 0.29954, "vfl_target": 0.88839, "vfl_raised": 1.0, "logged_step": 1} / {"loss_kd_feat": 28.64759, "loss_kd_cls": 0.18443, "loss_kd_box": 2.74744, "floor_boxes": 45, "floor_mean": 0.68253, "vfl_iou": 0.64669, "vfl_target": 0.69961, "vfl_raised": 0.55556, "logged_step": 35601}。最后实际115轮记录 6个打印step [35351, 35401, 35451, 35501, 35551, 35601]，四字段采样均值 {"floor_mean": 0.6491133333333333, "vfl_iou": 0.6278166666666667, "vfl_target": 0.67067, "vfl_raised": 0.5563000000000001}，缺值原因 {"floor_mean": null, "vfl_iou": null, "vfl_target": null, "vfl_raised": null}；这些是LOG_EVERY50实际采样行均值，不是全310batch平均，不强凑预测的floor范围。

冻结COCO内部默认max_attempts8，外部各stage仅一次，实际内部失败/恢复事件 {"train": {"failed_attempt_events": 0, "failed_RC_counts": {}, "recovered_events": 0, "recovered_attempt_numbers": []}, "best": {"failed_attempt_events": 0, "failed_RC_counts": {}, "recovered_events": 0, "recovered_attempt_numbers": []}, "last": {"failed_attempt_events": 0, "failed_RC_counts": {}, "recovered_events": 0, "recovered_attempt_numbers": []}}；上限不冒充实际尝试次数，完整console服务器保留。

机械归档 results/runs/rtdetr_vs_yolo26/TQIF18_s42，inspect complete/errors-warnings空，catalog旧94条和duplicates逐条保持，新增到95条；Git仅head200/tail5000，不提交权重/原预测/数据/env/凭据。TQIF18正常push/官方父链tree原blob/本地原件/同一issue正文和四强receipt验收后，原唯一core才继续fresh FLI18→FLS18。最终新CPU distill_teacher_floor_errors、九模型18行表、整项最后guard/退出锁释放尚待，当前不称104全交付；旧74拒绝补包单列且不含本项传输。


## 2026-11-08：新boot授权后FLI18 fresh正式结果（后续FLS18与最终诊断待完成）

用户授权boot `296714ce-d80a-430f-95b5-7915d16779ca` 后先只读核查通过：GPU/驱动、四Python环境freeze、原R Git元文件、数据/标签/标注/COCO-A6权重SHA、旧intent/receipt/log/checkpoint和锁。原FLI18实际已成功118轮best98，因用户本次明确fresh要求，整体保留到 `.aborted_1/FLI18_s42`，原console同container/logs、inode与全部SHA相同；原成功回执不改记失败。TQI/TQS/TQIF与五smoke复用。新FLI无resume、25200秒预算从零计。

执行commit `13364bdc53ee4bcea484161f1c82c322966e0f92`，归档基线 `0ba27123a0fe66247a4e94cb88017bd4c7688bd5`，两者分列；本阶段没有更新训练源码或配置。完整R18 COCO SHA3ba8b5c909c9a1c4f21e96d0a7251ab1a485093955ca327d0061fef8d33c66f0；strict A6 EMA SHA48ae4d391d07ddeb10473d606b721481ddab917df4c8894975e9a29eb7308c28，teacher epoch58，42739302参数。FLI仅teacher_iou质量下限，feature/logit/general=0/0/0；seed42、1280stretch、官方增强、batch6/effective6/accum1、120max/lr_drop100/patience20保持。实际117轮正常早停，firstglobalbest97/last117。每轮310batch/1860实际训练图/349验证图，metrics连续有限，完整model/EMA/optimizer/scheduler/scaler/RNG、无pending；best/last正式349唯一ID、104700检测、12项COCO与六类宏平均全部独立CPU核验通过。

|正式评估|epoch|AP50:95 (%)|AP50 (%)|AP75 (%)|
|---|---:|---:|---:|---:|
|best|97|49.906906|70.169414|49.484534|
|last|117|49.578961|69.756404|48.939391|

|类别|best AP50:95 (%)|last AP50:95 (%)|
|---|---:|---:|
|overlap|55.712925|54.040971|
|porosity|12.703538|12.650436|
|slag|28.729154|28.599853|
|spatter|12.768029|12.047434|
|undercut（咬边）|94.870406|95.112152|
|weld（合格焊缝）|94.657383|95.022921|

原命令train/best/last秒 {"train": 12121.570790995997, "best": 29.769541359994037, "last": 30.27796248600498}，合计 12181.618294841996<25200；原命令训练均秒/轮 103.60316915381193（含启动和验证）。run_report内部资源 {"elapsed_seconds": 12113.531920449, "peak_allocated_mib": 10590.61376953125, "peak_reserved_mib": 11984.0}，wholeGPU分stage采样最大MiB {"train": 13131.0, "best": 2881.0, "last": 2881.0}，非连续峰值，与allocated/reserved分列。CPU审计/归档/等待不计GPU native；FPS/延迟/FLOPs未测。

DISTILL首/末 {"floor_boxes": 10, "floor_mean": 0.88832, "vfl_iou": 0.29958, "vfl_target": 0.88832, "vfl_raised": 1.0, "logged_step": 1} / {"floor_boxes": 26, "floor_mean": 0.81591, "vfl_iou": 0.77396, "vfl_target": 0.82666, "vfl_raised": 0.69231, "logged_step": 36251}；最后实际117轮打印step [36001, 36051, 36101, 36151, 36201, 36251]，样本数6，四字段均值 {"floor_mean": 0.770905, "vfl_iou": 0.7475299999999999, "vfl_target": 0.7934183333333333, "vfl_raised": 0.555475}，是LOG_EVERY50打印样本均值而非全310batch均值。内部scorer实际事件 {"train": {"frozen_default_max_attempts": 8, "failed_attempt_events": 0, "failed_RC_counts": {}, "recovered_events": 0, "recovered_attempt_numbers": [], "raw_failed_events": [], "external_native_attempts": 1}, "best": {"frozen_default_max_attempts": 8, "failed_attempt_events": 0, "failed_RC_counts": {}, "recovered_events": 0, "recovered_attempt_numbers": [], "raw_failed_events": [], "external_native_attempts": 1}, "last": {"frozen_default_max_attempts": 8, "failed_attempt_events": 0, "failed_RC_counts": {}, "recovered_events": 0, "recovered_attempt_numbers": [], "raw_failed_events": [], "external_native_attempts": 1}}；默认8次仅为上限，不冒充实际次数。

native train/best/last与CPU validators实际RC0；inspect complete、errors/warnings空，catalog旧95条及duplicates保持，新增到96。原完整console与权重/原预测留服务器，Git只原有autogit规则的head200/tail5000及小文件。旧三个阶段handoff正文/结构化证据保持。FLS18与九模型18行/新CPU诊断/最终交付未完成；当前仅阶段归档，不作科学效果判断，不称#104全部完成。


## 2026-11-08：FLS18正式结果（五组正式训练全部完成，最终诊断待交付）

执行commit `13364bdc53ee4bcea484161f1c82c322966e0f92`，归档基线 `f29d649ad54ef8a8b7fb5b4560a51394d2e4e464`，执行源未更新。FLS18仅teacher_score质量下限，feature/logit/general=0/0/0；完整COCO R18 + strict A6 EMA SHA与前阶段相同，seed42、1280stretch、official增强、batch6/effective6/accum1、120max/lr_drop100/pat20不变。新fresh无resume，五个已成功smoke不重跑。实际跑满120轮（未触发早停），firstglobalbest103、last120。原三组与FLI18已交付结果不改写，旧FLI18成功输出仍在.aborted_1。

|正式评估|epoch|AP50:95 (%)|AP50 (%)|AP75 (%)|
|---|---:|---:|---:|---:|
|best|103|49.720184|69.631585|48.226662|
|last|120|49.399892|69.816850|48.269773|

|类别|best AP50:95 (%)|last AP50:95 (%)|
|---|---:|---:|
|overlap|53.694916|51.429641|
|porosity|13.341834|13.338519|
|slag|27.669818|27.230140|
|spatter|14.280040|14.709939|
|undercut（咬边）|95.141759|95.297611|
|weld（合格焊缝）|94.192738|94.393504|

原native train/best/last及三个独立CPU validator均RC0。metrics1..120连续有限，每轮310batch/1860实际训练图/349验证图；完整model/EMA/optimizer/scheduler/scaler/RNG、无pending，正式best/last独立加载同349uniqueIDs/104700detections/12COCO有限及六类宏平均全部通过。不是独立测试集，训练AP不冒充正式AP。

原三命令秒 {"train": 12473.540378635, "best": 29.770165559006273, "last": 30.804950345998805}；计入原成功smoke 41.52138791792095秒，累计 12575.636882457926<25200。run_report内部资源 {"elapsed_seconds": 12465.445501162001, "peak_allocated_mib": 10590.61376953125, "peak_reserved_mib": 11984.0}，原训练命令均秒/轮 103.94616982195834（含验证与启动）。整卡分stage采样最大MiB {"train": 13131.0, "best": 2881.0, "last": 2881.0}，与allocated/reserved分列，非连续峰值。CPU审计/归档/等待不计native，FPS/延迟/FLOPs未测。

DISTILL首末 {"floor_boxes": 10, "floor_mean": 0.8346, "vfl_iou": 0.29769, "vfl_target": 0.8346, "vfl_raised": 1.0, "logged_step": 1} / {"floor_boxes": 23, "floor_mean": 0.60284, "vfl_iou": 0.72154, "vfl_target": 0.74447, "vfl_raised": 0.3913, "logged_step": 37151}；最后120轮实际打印step [36901, 36951, 37001, 37051, 37101, 37151]，样本数 6，floor_mean/vfl_iou/vfl_target/vfl_raised采样均值 {"floor_mean": 0.6615633333333333, "vfl_iou": 0.72682, "vfl_target": 0.7542333333333332, "vfl_raised": 0.3659866666666667}，不是全310batch平均。scorer真实事件 {"train": {"frozen_default_max_attempts": 8, "failed_attempt_events": 0, "failed_RC_counts": {}, "recovered_events": 0, "recovered_attempt_numbers": [], "raw_failed_events": [], "external_native_attempts": 1}, "best": {"frozen_default_max_attempts": 8, "failed_attempt_events": 0, "failed_RC_counts": {}, "recovered_events": 0, "recovered_attempt_numbers": [], "raw_failed_events": [], "external_native_attempts": 1}, "last": {"frozen_default_max_attempts": 8, "failed_attempt_events": 0, "failed_RC_counts": {}, "recovered_events": 0, "recovered_attempt_numbers": [], "raw_failed_events": [], "external_native_attempts": 1}}，默认8只是上限。

机械归档 results/runs/rtdetr_vs_yolo26/FLS18_s42，inspect complete、errors/warnings空；catalog旧96条和duplicates全部保持，新增至97。正常提交只新增本组档案并更新派生索引/本期回报/中文Unreleased，保留刚拉取的Claude台账变更。权重、原预测、数据/env/凭据不上传；日志遵照head200/tail5000。五组正式native至此全部完成，但CPU新诊断、九模型18行汇总与最终交付待完成，当前不称104全部交付、不启动106。


# 2026-11-08：#104最终事实交付

评估结论：按原配方和当前用户新boot授权执行。TQI18/TQS18/TQIF18与五smoke只读复用；FLI18原成功118轮因用户明确要求保留后fresh至117轮best97；FLS18跑满120轮best103。全部五组正式train/best/last及独立CPU核验通过，五个正式inspect均complete、errors/warnings空。冻结执行源13364保持，原R无Git命令、原Git元文件SHA不变；未修改batch/模型/配置/数据，未恢复螺栓。

## 正式best/last十八行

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
|TQI18|best|49.884639|70.581272|49.371669|55.831010|12.487880|27.563087|13.707184|95.115412|94.603261|41|61|early_stopping|
|TQI18|last|49.687250|70.823428|48.985862|53.616637|13.144349|28.426933|13.667263|94.426884|94.841433|41|61|early_stopping|
|TQS18|best|50.808175|71.075822|49.654529|57.378994|13.560146|28.430708|14.324201|95.720051|95.434951|117|120|max_epochs|
|TQS18|last|50.729995|70.936150|49.176546|57.124926|13.567439|28.306489|14.337769|95.737965|95.305385|117|120|max_epochs|
|TQIF18|best|50.911543|71.178164|50.662612|57.930090|13.008399|29.329411|14.940506|95.031699|95.229155|95|115|early_stopping|
|TQIF18|last|50.481478|71.182128|49.843809|56.082879|13.190652|28.859728|15.021908|94.640943|95.092760|95|115|early_stopping|
|FLI18|best|49.906906|70.169414|49.484534|55.712925|12.703538|28.729154|12.768029|94.870406|94.657383|97|117|early_stopping|
|FLI18|last|49.578961|69.756404|48.939391|54.040971|12.650436|28.599853|12.047434|95.112152|95.022921|97|117|early_stopping|
|FLS18|best|49.720184|69.631585|48.226662|53.694916|13.341834|27.669818|14.280040|95.141759|94.192738|103|120|max_epochs|
|FLS18|last|49.399892|69.816850|48.269773|51.429641|13.338519|27.230140|14.709939|95.297611|94.393504|103|120|max_epochs|


## 气孔完整六类去向（各组F1最优阈值）

|运行|阈值|检对%|低分%|合并%|框不准%|错类%|完全没框%|<8px召回%|8–16px召回%|16–32px召回%|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|A6/s42|0.50|48.655257|26.283619|2.017115|11.491443|0.000000|11.552567|32.391304|55.948553|50.847458|
|R18A/s42|0.50|43.520782|32.640587|2.261614|9.535452|0.000000|12.041565|25.000000|51.661308|46.610169|
|KDG18/s42|0.50|43.215159|30.990220|3.056235|11.246944|0.000000|11.491443|26.521739|50.589496|46.610169|
|KDGF18/s42|0.50|42.603912|32.151589|2.811736|10.024450|0.000000|12.408313|22.391304|51.446945|46.610169|
|TQI18/s42|0.50|46.454768|27.078240|3.056235|11.552567|0.000000|11.858191|26.521739|55.841372|47.881356|
|TQS18/s42|0.55|39.608802|35.635697|2.567237|8.801956|0.000000|13.386308|21.086957|47.802787|42.796610|
|TQIF18/s42|0.55|40.220049|33.740831|2.872861|9.779951|0.000000|13.386308|22.173913|47.159700|47.881356|
|FLI18/s42|0.55|42.237164|32.334963|2.995110|9.596577|0.000000|12.836186|25.869565|49.732047|44.067797|
|FLS18/s42|0.55|40.097800|34.902200|2.750611|8.740831|0.000000|13.508557|22.826087|47.481243|44.067797|

每组分母均1636；尺寸三个分母分别460、933、236，另有7个32–96px框。六种去向构成完整划分，不将四种强凑100%；每组阈值是在同验证集0.05..0.95扫描的各自F1最优值（A6/R18A/KDG18/KDGF18/TQI18为0.50，其余0.55）。不把不同阈值计数伪装固定0.5对比，COCO AR@100不是固定阈值Recall。原预测全程只读并逐SHA核对，未重评旧模型。

## 五个新实验资源与日志

|实验|实际轮数|train命令秒|平均秒/轮|allocated MiB|reserved MiB|train/best/last真实scorer失败次数|
|---|---:|---:|---:|---:|---:|---|
|TQI18|61|7258.217241|118.987168|10588.540527|12058.000000|0/0/0|
|TQS18|120|14236.265127|118.635543|10588.540527|12058.000000|0/0/0|
|TQIF18|115|13885.305673|120.741788|10588.541016|12058.000000|0/0/0|
|FLI18|117|12121.570791|103.603169|10590.613770|11984.000000|0/0/0|
|FLS18|120|12473.540379|103.946170|10590.613770|11984.000000|0/0/0|

命令计时含启动及每轮验证；allocated/reserved为原run_report实测。整卡每5秒采样峰值、各stage实际失败/恢复原行和RC在结构化表，不冒充连续峰值或把默认8次上限当实测次数。五smoke仅复用，实际显存峰值：`{"TQI18": {"reused_not_rerun": true, "proof": {"sha256": "69d96e1c2280bb53104651e97e2465f4d0608217caafe977c99882c3281fadbc", "bytes": 8676}, "peak_allocated_mib": 10587.24267578125, "peak_reserved_mib": 12058.0}, "TQS18": {"reused_not_rerun": true, "proof": {"sha256": "9ccc9e34ac84d68930a231625db1c0ac4e4df3e8e8b0963eed84296b71e720f7", "bytes": 8697}, "peak_allocated_mib": 10587.24267578125, "peak_reserved_mib": 12058.0}, "TQIF18": {"reused_not_rerun": true, "proof": {"sha256": "44ba281416583eb8faedc50ab915f4935f0f65a1f83d16b96a7949655f3b3d26", "bytes": 8832}, "peak_allocated_mib": 10587.2431640625, "peak_reserved_mib": 12058.0}, "FLI18": {"reused_not_rerun": true, "proof": {"sha256": "b9b42206e08da0d1665397342d0f86809cbb29495e893ebb7480ddc801e4c33c", "bytes": 8415}, "peak_allocated_mib": 10585.8916015625, "peak_reserved_mib": 11984.0}, "FLS18": {"reused_not_rerun": true, "proof": {"sha256": "142fd3f7a1b6b958ede8db566230cf11e0ee8afa7800336b3c671180a435ed06", "bytes": 8448}, "peak_allocated_mib": 10585.8916015625, "peak_reserved_mib": 11984.0}}`。

### TQI18：DISTILL首末/末轮打印采样

`{"effective_spec": {"feature_weight": 0, "logit_weight": 1, "general_points": 300, "score_floor": "teacher_iou"}, "teacher_startup": {"teacher": "A6", "path": "/home/seu/Desktop/detr/outputs/rtdetr_vs_yolo26/A6_s42/best.pth", "sha256": "48ae4d391d07ddeb10473d606b721481ddab917df4c8894975e9a29eb7308c28", "epoch": 58, "best_ap": 0.49711823378768444, "parameters": 42739302, "feature_weight": 0.0, "feature_tau": 1.0, "logit_weight": 1.0, "general_points": 300, "score_floor": "teacher_iou"}, "actual_distill_first": {"loss_kd_cls": 2.86395, "loss_kd_box": 10.72135, "floor_boxes": 10, "floor_mean": 0.8884, "vfl_iou": 0.29748, "vfl_target": 0.8884, "vfl_raised": 1.0, "logged_step": 1}, "actual_distill_last": {"loss_kd_cls": 0.18824, "loss_kd_box": 2.77189, "floor_boxes": 66, "floor_mean": 0.62601, "vfl_iou": 0.61911, "vfl_target": 0.65627, "vfl_raised": 0.54545, "logged_step": 18901}, "last_actual_epoch": 61, "last_epoch_logged_step_count": 7, "last_epoch_logged_steps": [18601, 18651, 18701, 18751, 18801, 18851, 18901], "last_epoch_logged_step_means": {"floor_mean": 0.6649971428571428, "vfl_iou": 0.6365685714285715, "vfl_target": 0.6877271428571429, "vfl_raised": 0.6311685714285714}, "last_epoch_null_reasons": {"floor_mean": null, "vfl_iou": null, "vfl_target": null, "vfl_raised": null}, "sample_scope": "Arithmetic mean of actual logged steps at frozen LOG_EVERY=50 in last actual training epoch; not all 310 batches", "no_GT_point_or_matched_IoU_distillation_flags": true, "box_floor_count_not_forced_to_teacher_confidence_forecast": true, "no_new_teacher_load_forward_or_scorer_here": true}`

### TQS18：DISTILL首末/末轮打印采样

`{"effective_spec": {"feature_weight": 0, "logit_weight": 1, "general_points": 300, "score_floor": "teacher_score"}, "teacher_startup": {"teacher": "A6", "path": "/home/seu/Desktop/detr/outputs/rtdetr_vs_yolo26/A6_s42/best.pth", "sha256": "48ae4d391d07ddeb10473d606b721481ddab917df4c8894975e9a29eb7308c28", "epoch": 58, "best_ap": 0.49711823378768444, "parameters": 42739302, "feature_weight": 0.0, "feature_tau": 1.0, "logit_weight": 1.0, "general_points": 300, "score_floor": "teacher_score"}, "actual_distill_first": {"loss_kd_cls": 2.86477, "loss_kd_box": 10.71995, "floor_boxes": 10, "floor_mean": 0.83457, "vfl_iou": 0.30121, "vfl_target": 0.83457, "vfl_raised": 1.0, "logged_step": 1}, "actual_distill_last": {"loss_kd_cls": 0.19406, "loss_kd_box": 2.88463, "floor_boxes": 23, "floor_mean": 0.60288, "vfl_iou": 0.75222, "vfl_target": 0.76582, "vfl_raised": 0.21739, "logged_step": 37151}, "last_actual_epoch": 120, "last_epoch_logged_step_count": 6, "last_epoch_logged_steps": [36901, 36951, 37001, 37051, 37101, 37151], "last_epoch_logged_step_means": {"floor_mean": 0.66158, "vfl_iou": 0.723105, "vfl_target": 0.7500249999999999, "vfl_raised": 0.29948}, "last_epoch_null_reasons": {"floor_mean": null, "vfl_iou": null, "vfl_target": null, "vfl_raised": null}, "sample_scope": "Arithmetic mean of actual logged steps at frozen LOG_EVERY=50 in last actual training epoch; not all 310 batches", "no_GT_point_or_matched_IoU_distillation_flags": true, "box_floor_count_not_forced_to_teacher_confidence_forecast": true, "no_new_teacher_load_forward_or_scorer_here": true}`

### TQIF18：DISTILL首末/末轮打印采样

`{"effective_spec": {"feature_weight": 5, "logit_weight": 1, "general_points": 300, "score_floor": "teacher_iou"}, "teacher_startup": {"teacher": "A6", "path": "/home/seu/Desktop/detr/outputs/rtdetr_vs_yolo26/A6_s42/best.pth", "sha256": "48ae4d391d07ddeb10473d606b721481ddab917df4c8894975e9a29eb7308c28", "epoch": 58, "best_ap": 0.49711823378768444, "parameters": 42739302, "feature_weight": 5.0, "feature_tau": 1.0, "logit_weight": 1.0, "general_points": 300, "score_floor": "teacher_iou"}, "actual_distill_first": {"loss_kd_feat": 112.69318, "loss_kd_cls": 2.86401, "loss_kd_box": 10.71757, "floor_boxes": 10, "floor_mean": 0.88839, "vfl_iou": 0.29954, "vfl_target": 0.88839, "vfl_raised": 1.0, "logged_step": 1}, "actual_distill_last": {"loss_kd_feat": 28.64759, "loss_kd_cls": 0.18443, "loss_kd_box": 2.74744, "floor_boxes": 45, "floor_mean": 0.68253, "vfl_iou": 0.64669, "vfl_target": 0.69961, "vfl_raised": 0.55556, "logged_step": 35601}, "last_actual_epoch": 115, "last_epoch_logged_step_count": 6, "last_epoch_logged_steps": [35351, 35401, 35451, 35501, 35551, 35601], "last_epoch_logged_step_means": {"floor_mean": 0.6491133333333333, "vfl_iou": 0.6278166666666667, "vfl_target": 0.67067, "vfl_raised": 0.5563000000000001}, "last_epoch_null_reasons": {"floor_mean": null, "vfl_iou": null, "vfl_target": null, "vfl_raised": null}, "sample_scope": "Arithmetic mean of actual logged steps at frozen LOG_EVERY=50 in last actual training epoch; not all 310 batches", "no_GT_point_or_matched_IoU_distillation_flags": true, "box_floor_count_not_forced_to_teacher_confidence_forecast": true, "no_new_teacher_load_forward_or_scorer_here": true}`

### FLI18：DISTILL首末/末轮打印采样

`{"effective_spec": {"feature_weight": 0, "logit_weight": 0, "general_points": 0, "score_floor": "teacher_iou"}, "teacher_startup": {"teacher": "A6", "path": "/home/seu/Desktop/detr/outputs/rtdetr_vs_yolo26/A6_s42/best.pth", "sha256": "48ae4d391d07ddeb10473d606b721481ddab917df4c8894975e9a29eb7308c28", "epoch": 58, "best_ap": 0.49711823378768444, "parameters": 42739302, "feature_weight": 0.0, "feature_tau": 1.0, "logit_weight": 0.0, "general_points": 0, "score_floor": "teacher_iou"}, "actual_distill_first": {"floor_boxes": 10, "floor_mean": 0.88832, "vfl_iou": 0.29958, "vfl_target": 0.88832, "vfl_raised": 1.0, "logged_step": 1}, "actual_distill_last": {"floor_boxes": 26, "floor_mean": 0.81591, "vfl_iou": 0.77396, "vfl_target": 0.82666, "vfl_raised": 0.69231, "logged_step": 36251}, "last_actual_epoch": 117, "last_epoch_logged_step_count": 6, "last_epoch_logged_steps": [36001, 36051, 36101, 36151, 36201, 36251], "last_epoch_logged_step_means": {"floor_mean": 0.770905, "vfl_iou": 0.7475299999999999, "vfl_target": 0.7934183333333333, "vfl_raised": 0.555475}, "last_epoch_null_reasons": {"floor_mean": null, "vfl_iou": null, "vfl_target": null, "vfl_raised": null}, "sample_scope": "Arithmetic mean of actual logged steps at frozen LOG_EVERY=50 in last actual training epoch; not all 310 batches", "no_GT_point_or_matched_IoU_distillation_flags": true, "box_floor_count_not_forced_to_teacher_confidence_forecast": true, "no_new_teacher_load_forward_or_scorer_here": true}`

### FLS18：DISTILL首末/末轮打印采样

`{"effective_spec": {"feature_weight": 0, "logit_weight": 0, "general_points": 0, "score_floor": "teacher_score"}, "teacher_startup": {"teacher": "A6", "path": "/home/seu/Desktop/detr/outputs/rtdetr_vs_yolo26/A6_s42/best.pth", "sha256": "48ae4d391d07ddeb10473d606b721481ddab917df4c8894975e9a29eb7308c28", "epoch": 58, "best_ap": 0.49711823378768444, "parameters": 42739302, "feature_weight": 0.0, "feature_tau": 1.0, "logit_weight": 0.0, "general_points": 0, "score_floor": "teacher_score"}, "actual_distill_first": {"floor_boxes": 10, "floor_mean": 0.8346, "vfl_iou": 0.29769, "vfl_target": 0.8346, "vfl_raised": 1.0, "logged_step": 1}, "actual_distill_last": {"floor_boxes": 23, "floor_mean": 0.60284, "vfl_iou": 0.72154, "vfl_target": 0.74447, "vfl_raised": 0.3913, "logged_step": 37151}, "last_actual_epoch": 120, "last_epoch_logged_step_count": 6, "last_epoch_logged_steps": [36901, 36951, 37001, 37051, 37101, 37151], "last_epoch_logged_step_means": {"floor_mean": 0.6615633333333333, "vfl_iou": 0.72682, "vfl_target": 0.7542333333333332, "vfl_raised": 0.3659866666666667}, "last_epoch_null_reasons": {"floor_mean": null, "vfl_iou": null, "vfl_target": null, "vfl_raised": null}, "sample_scope": "Arithmetic mean of actual logged steps at frozen LOG_EVERY=50 in last actual training epoch; not all 310 batches", "no_GT_point_or_matched_IoU_distillation_flags": true, "box_floor_count_not_forced_to_teacher_confidence_forecast": true, "no_new_teacher_load_forward_or_scorer_here": true}`

以上末轮均值只来自LOG_EVERY50实际打印step，保留样本数和steps，不称全310batch平均。

## CPU诊断与内核观察

新CPU原命令error-breakdown使用九组best、各自F1阈值，输出results/rtdetr_vs_yolo26_distill_teacher_floor_errors_2026-11-08；共54张porosity/spatter/slag漏检与检对参照拼图，原生CPU命令RC0。冻结大尺寸原图触发Pillow DecompressionBombWarning（最大约1.58亿像素），命令成功，未调整图像上限或数据。

![FLI18 porosity漏检](../../results/rtdetr_vs_yolo26_distill_teacher_floor_errors_2026-11-08/error_breakdown/tiles/FLI18/porosity_missed.png)

![FLS18 spatter漏检](../../results/rtdetr_vs_yolo26_distill_teacher_floor_errors_2026-11-08/error_breakdown/tiles/FLS18/spatter_missed.png)

![A6 slag漏检](../../results/rtdetr_vs_yolo26_distill_teacher_floor_errors_2026-11-08/error_breakdown/tiles/A6/slag_missed.png)

实际CPUS `0,1,2,3,4,5,6,7,8,9,10,11,12,13,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31`，避开CPU14/15。最终CPU placement probe原stdout：

```text
pid 471673 的当前亲和力列表：0-13,16-31
```

历史native的placement由原生taskset argv与owned-PG亲见affinity记录证明，native进程已退出，不补造历史taskset输出。新boot队列期间只读内核查询一次：`{"passed": true, "receipt": {"sha256": "930e526def6ef91b18617d7f26e458156a4772636eba68e13fd7f69000182f48", "bytes": 855}, "since_UTC": "2026-11-07 15:06:35 UTC", "matching_raw_lines": [], "segfault_CPU_counts": {}, "unavailable_reason": null, "causal_root_cause": null, "pre_reboot_coverage": "No claim current-boot journal covers old boot; original historical evidence preserved"}`；未发现新segfault/machine check，不能据此推断先前重启原因或覆盖旧boot。

## 重启前FLI18同种子重复

按Claude comment6711798346追加 `results/runs/rtdetr_vs_yolo26/FLI18pre_s42`，原服务器目录不移动、不删、不重训不重评、不改experiments.yaml。这是同一seed42的重复，不是独立种子或新优化实验。配方字段一致，唯一config字符串差异是native_config临时克隆绝对路径，原归档native YAML逐bytes一致。旧best AP95=0.4968736941741063、best98/stop118；fresh best AP95=0.4990690577472214、best97/stop117；仅列事实，不据两次重复估计总体噪声或混选最佳权重。inspect complete，告警如实保留：`["矩阵实验 FLI18 与运行目录 FLI18pre 不同，可能为衍生控制实验"]`。alias catalog另列run_id，旧全部记录和duplicates保持；科学台账留Claude。

## 交付范围与后续

正式五组、旧成功重复、新九组CPU诊断/十八行表和核对索引全部定向归档；原始结果与完整console留服务器，不上传权重、原预测、数据/env/凭据，日志按head200/tail5000。最终push与独立官方tree/blob原bytes、本地逐文件/确定性包SHA、issue回读完成后才写最终四证ACK、退出唯一controller并核锁释放，再按用户授权审核执行#106。本文本本身不是“ACK已完成”的证明，实际交付以最终远端/本地/issue/完成四证为准。

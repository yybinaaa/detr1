# Issue96：KDS18/KDGF18与三组历史基线、首次五组气孔诊断

两新实验的正式train/best/last与六独立CPU validator均实际RC0。KDS18按pat20在92轮正常早停、best72/last92，未到100轮降LR；KDGF18完成120轮、best104/last120，未触发早停。seed42、1280stretch、物理/有效batch6、grad1、官方增强、完整1865train/349val六类，drop_last每轮310批实际取1860，fresh完整COCO、无resume、无外层独立重试。冻结执行源 d6f30f8b359cc819859d5ef1e752a6ed63996b2a，发布仅独立P，R所有Git禁止；两R18学生COCO455/464、模型533含默认buffer、9类头初始化，原pin不变。A6老师为已pin正式best EMA；KDS18 feature0/logit1/general300/small_boost4；KDGF18 feature5/tau1/logit1/general300/small_boost默认1、原teacher日志无该字段，无VFM/DSI/GAM，推理结构不变。科学解释与台账留Claude。

## 正式best/last（同一349图验证集，AP为%）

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

A6/R18A/KDG18均只读已有正式best/last、原report和曲线，未重训重评或重复归档。各原训练配置与停止条件保留于evidence，旧固定120与早停条件不混淆。正式AP取eval，训练AP只用于选best epoch；不称独立测试集或统计显著性。

## 时间与资源

|运行|原报告训练秒|报告平均轮秒（含验证）|含smoke原命令累计秒|allocated MiB|reserved MiB|报告整卡采样峰MiB|本队列train/best/last内部失败数|
|---|---:|---:|---:|---:|---:|---:|---|
|A6|15974.054736803984|133.11712280669988|null|16718.8837890625|17854.0|18866.0|历史基线，未重跑|
|R18A|8043.168091409141|67.02640076174285|null|7295.9228515625|8416.0|9629.0|历史基线，未重跑|
|KDG18|14145.536487972131|117.87947073310109|null|10588.54052734375|12058.0|13273.0|历史基线，未重跑|
|KDS18|10875.10894126189|118.2077058832814|10991.25712315389|10588.54052734375|12058.0|13273.0|0/0/0|
|KDGF18|14352.700709477067|119.60583924564223|14468.463344759773|10588.541015625|12058.0|13276.0|0/0/0|

报告平均轮秒=原report elapsed/实际完成轮数（含验证），不是原日志没有的逐轮计时序列。原train/best/last各command秒、整卡采样按stage列于evidence；allocated/reserved与整卡采样分开，缺字段null+原因不代表零显存或没蒸馏。每项25200秒包含本项smoke+train+best+last，CPU审计/保护/诊断/归档/等待不计native。冻结COCO默认max_attempts8，实际失败、RC、恢复与完整事件保留，不把默认8称实际尝试8次；外层每stage一次。无FPS/FLOPs/推理延迟或显著性测量，不推断硬件因果。

## 两smoke与正式DISTILL

- KDS18 smoke：{"actual_RC": 0, "elapsed_seconds": 45.02723814104684, "peak_allocated_MiB": 10587.24267578125, "peak_reserved_MiB": 12058.0, "DISTILL_VFM_count": 0, "DISTILL_GAM_count": 0, "first_DISTILL": "DISTILL 1 {\"loss_kd_cls\": 2.79472, \"loss_kd_box\": 8.02587}", "last_DISTILL": "DISTILL 51 {\"loss_kd_cls\": 2.62528, \"loss_kd_box\": 5.51021}", "formal_performance": false, "whole_card_sample_peak_MiB": 13273.0, "missing_allocated_reserved_reason": "Null means absent at original report top, not zero; whole-card sample peak separately measured"}
- KDGF18 smoke：{"actual_RC": 0, "elapsed_seconds": 45.01307500596158, "peak_allocated_MiB": 10587.2431640625, "peak_reserved_MiB": 12058.0, "DISTILL_VFM_count": 0, "DISTILL_GAM_count": 0, "first_DISTILL": "DISTILL 1 {\"loss_kd_feat\": 115.75174, \"loss_kd_cls\": 3.01481, \"loss_kd_box\": 8.69314}", "last_DISTILL": "DISTILL 51 {\"loss_kd_feat\": 56.8376, \"loss_kd_cls\": 3.02857, \"loss_kd_box\": 6.5144}", "formal_performance": false, "whole_card_sample_peak_MiB": 13273.0, "missing_allocated_reserved_reason": "Null means absent at original report top, not zero; whole-card sample peak separately measured"}

smoke仅2epochs/lr_drop1/40train批/20val，未Git归档或用作正式AP。整卡为实际采样峰，allocated/reserved缺失写null。

- KDS18 正式首次/末次DISTILL：{"first": "DISTILL 1 {\"loss_kd_cls\": 2.8085, \"loss_kd_box\": 10.83206}", "last": "DISTILL 28501 {\"loss_kd_cls\": 0.18396, \"loss_kd_box\": 2.43811}", "event_count": 571, "original_log": {"sha256": "d50c225ed3b90130075a9f2e611966ee9561ac2fce6ca41a424c64030006c077", "bytes": 321017}}
- KDS18 原teacher与DISTILL专项证据：{"original_log": {"sha256": "d50c225ed3b90130075a9f2e611966ee9561ac2fce6ca41a424c64030006c077", "bytes": 321017}, "teacher_count": 1, "VFM_count": 0, "GAM_count": 0, "DISTILL_count": 571, "DISTILL_first": {"loss_kd_cls": 2.8085, "loss_kd_box": 10.83206, "logged_step": 1}, "DISTILL_last": {"loss_kd_cls": 0.18396, "loss_kd_box": 2.43811, "logged_step": 28501}, "teacher": {"teacher": "A6", "path": "/home/seu/Desktop/detr/outputs/rtdetr_vs_yolo26/A6_s42/best.pth", "sha256": "48ae4d391d07ddeb10473d606b721481ddab917df4c8894975e9a29eb7308c28", "epoch": 58, "best_ap": 0.49711823378768444, "parameters": 42739302, "feature_weight": 0.0, "feature_tau": 1.0, "logit_weight": 1.0, "general_points": 300, "small_boost": 4.0}, "no_teacher_model_load_or_forward_in_this_validator": true}
- KDGF18 正式首次/末次DISTILL：{"first": "DISTILL 1 {\"loss_kd_feat\": 112.69352, \"loss_kd_cls\": 2.86507, \"loss_kd_box\": 10.71937}", "last": "DISTILL 37151 {\"loss_kd_feat\": 31.59334, \"loss_kd_cls\": 0.20127, \"loss_kd_box\": 2.93177}", "event_count": 744, "original_log": {"sha256": "70d074c2b5634f35f9ef5f3193ddfa41bde07a6a6c0d9423d51efba8db1fccac", "bytes": 428150}}
- KDGF18 原teacher与DISTILL专项证据：{"original_log": {"sha256": "70d074c2b5634f35f9ef5f3193ddfa41bde07a6a6c0d9423d51efba8db1fccac", "bytes": 428150}, "teacher_count": 1, "VFM_count": 0, "GAM_count": 0, "DISTILL_count": 744, "DISTILL_first": {"loss_kd_feat": 112.69352, "loss_kd_cls": 2.86507, "loss_kd_box": 10.71937, "logged_step": 1}, "DISTILL_last": {"loss_kd_feat": 31.59334, "loss_kd_cls": 0.20127, "loss_kd_box": 2.93177, "logged_step": 37151}, "teacher": {"teacher": "A6", "path": "/home/seu/Desktop/detr/outputs/rtdetr_vs_yolo26/A6_s42/best.pth", "sha256": "48ae4d391d07ddeb10473d606b721481ddab917df4c8894975e9a29eb7308c28", "epoch": 58, "best_ap": 0.49711823378768444, "parameters": 42739302, "feature_weight": 5.0, "feature_tau": 1.0, "logit_weight": 1.0, "general_points": 300}, "no_teacher_model_load_or_forward_in_this_validator": true}

## 新CPU气孔诊断

仅首次error-breakdown，读取五组已验证正式best原预测；执行前后逐SHA/bytes/349uniqueIDs/finite detections/annotation核。每运行F1最优阈值搜索0.05..0.95，各自实际阈值列下表。tp/low_score/grouped/loc/cls/missed六互斥保留；所请求四项都用全部气孔GT为分母，不强行加到100%。尺寸按1280长边换算，各bin召回tp/GT。

|运行|实际阈值|气孔GT|检对%|低分%|框不准%|完全没框%|<8召回%|8–16召回%|16–32召回%|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|A6|0.5|1636|48.655257|26.283619|11.491443|11.552567|32.391304|55.948553|50.847458|
|R18A|0.5|1636|43.520782|32.640587|9.535452|12.041565|25.000000|51.661308|46.610169|
|KDG18|0.5|1636|43.215159|30.990220|11.246944|11.491443|26.521739|50.589496|46.610169|
|KDS18|0.5|1636|41.259169|32.029340|10.146699|14.119804|22.391304|49.732047|44.491525|
|KDGF18|0.5|1636|42.603912|32.151589|10.024450|12.408313|22.391304|51.446945|46.610169|

原诊断34项按原autogit逐bytes归档至 results/rtdetr_vs_yolo26_distill_kd_porosity_errors_2026-11-04。CPU CUDA空/线程2/排除14-15，不运行GPU或正式重评，旧原预测只读。

## 亲和性与唯一kernel观察

CPUS=0,1,2,3,4,5,6,7,8,9,10,11,12,13,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31；原taskset/后代亲和性记录和logger亲和性保持，排除CPU14及同核15。原core末尾仅一次journalctl，从 2026-11-03 17:26:46 UTC 起：segfault CPU计数={}；machine-check匹配行=0；不可用原因=None。完整匹配行、命令与真实RC保留evidence，仅描述原可读事实，不进行第二次kernel审查或因果推断。

## 归档与待收尾交付

两运行complete记录/errors-warnings空、catalog88原bytes保持；所有旧档案/原helper/maps/失败RC/proof/log/closed包保留，R不执行任何Git，C96冻结d6f，Git仅独立P精确本项路径和正常SSH443非force推送。权重/rawpred/data/env/凭据不Git、仍server-only；console Git仅head200/tail5000，完整原件在服务器与阶段本地包。原publisher收尾FileExistsError实际1与独立新源repair-v3实际0/强绑定均保存，成功native/CPU/归档不重跑；未执行诊断v1候选在实查EMA字段后由v2首次执行，不称v1失败。旧74具名补包不包含或重试。最终push/官方原blob/本地完整原件/真实issue正文与四强ACK、原core最后guard/delivered/实际退出锁释放仍待真实验收；本提交不等于全部交付，101仍排后未派发，102仅研究方向。

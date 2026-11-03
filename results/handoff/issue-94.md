# Issue94：KDG50/KDGK18、四组历史基线与首次六组气孔诊断

两新实验的正式train/best/last及六独立CPU validators均实际RC0。KDG50正常早停58/best38，KDGK18正常早停96/best76，均未到100轮降LR；120是计划上限。seed42、1280stretch、物理/有效batch6、grad1、官方增强、完整1865train/349val六类，drop_last每轮310批实际取1860，fresh完整COCO、无resume/独立重试。冻结执行源码 15d8f2abb3edaf38ca6edba1c43fb39f1a2b17ce，仅P发布克隆快进保留Claude七台账，未更新CN。R50学生COCO721/736、15类头初始化；R18学生455/464、模型533含默认buffer、9类头初始化，原pin不变。A6/V3K老师均为已pin正式best EMA，feature0/logit1/general300，无DSI/GAM。科学解释与台账留Claude。

## 正式best/last（同一349图验证集，AP为%）

|运行|口径|epoch|停止轮|AP50:95|AP50|AP75|overlap|porosity|slag|spatter|undercut|weld 合格焊缝|
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|A6|best|59|120|49.713577|71.106349|47.155754|51.223310|14.779020|28.316434|13.350316|94.634433|95.977948|
|A6|last|120|120|48.721040|70.436593|45.001460|46.609820|14.533662|26.589730|14.136022|95.093352|95.363655|
|V3K|best|63|83|50.628773|70.255434|50.123241|57.543429|14.499378|28.766634|14.333537|94.250360|94.379299|
|V3K|last|83|83|50.391038|70.109282|49.943102|56.557074|14.372845|28.289981|14.667203|94.392915|94.066212|
|R18A|best|110|120|49.640455|69.278022|48.816514|54.614628|12.999012|28.457259|12.040922|95.238705|94.492204|
|R18A|last|120|120|49.511639|69.588934|48.527980|53.989959|13.006939|28.153941|12.502371|95.214931|94.201691|
|KDG18|best|116|120|50.971005|71.610187|49.708260|56.282033|13.366050|29.668915|15.611866|95.988939|94.908223|
|KDG18|last|120|120|50.916932|71.553255|49.293850|56.282364|13.343252|29.513457|15.538261|96.033884|94.790373|
|KDG50|best|38|58|50.465492|71.418748|49.724602|56.470248|14.286888|26.986846|15.574056|94.518536|94.956378|
|KDG50|last|58|58|50.105813|70.384611|48.212278|54.749968|14.169754|27.039272|14.643086|95.588981|94.443819|
|KDGK18|best|76|96|50.915799|71.540014|49.444191|57.749161|13.219358|29.531728|15.346339|95.253726|94.394479|
|KDGK18|last|96|96|50.849083|72.084373|48.973125|56.249120|13.269071|29.790868|15.867481|95.182090|94.735871|

A6/V3K/R18A/KDG18均只读已有正式best/last、原report和曲线，未重训重评或重复归档。各原训练配置与停止条件保留于evidence，旧固定120与早停条件不混淆。正式AP取eval，训练AP只用于选best epoch；不称独立测试集或统计显著性。

## 时间与资源

|运行|原报告训练秒|报告平均轮秒（含验证）|含smoke原命令累计秒|allocated MiB|reserved MiB|报告整卡采样峰MiB|本队列train/best/last内部失败数|
|---|---:|---:|---:|---:|---:|---:|---|
|A6|15974.054736803984|133.11712280669988|null|16718.8837890625|17854.0|18866.0|历史基线，未重跑|
|V3K|10691.751560649835|128.81628386325102|null|16718.8837890625|17854.0|18947.0|历史基线，未重跑|
|R18A|8043.168091409141|67.02640076174285|null|7295.9228515625|8416.0|9629.0|历史基线，未重跑|
|KDG18|14145.536487972131|117.87947073310109|null|10588.54052734375|12058.0|13273.0|历史基线，未重跑|
|KDG50|11217.171269041952|193.39950463865435|11358.645335911773|20353.65625|21474.0|22687.0|0/0/0|
|KDGK18|11331.155166277895|118.03286631539474|11447.94189678412|10588.54052734375|12058.0|13273.0|0/0/0|

报告平均轮秒=原report elapsed/实际完成轮数（含验证），不是原日志没有的逐轮计时序列。原train/best/last各command秒、整卡采样按stage列于evidence；allocated/reserved与整卡采样分开，缺字段null+原因不代表零显存或没蒸馏。每项25200秒包含本项smoke+train+best+last，CPU审计/保护/诊断/归档/等待不计native。冻结COCO默认max_attempts8，实际失败、RC、恢复与完整事件保留，不把默认8称实际尝试8次；外层每stage一次。无FPS/FLOPs/推理延迟或显著性测量，不推断硬件因果。

## 两smoke与正式DISTILL

- KDG50 smoke：{"actual_RC": 0, "elapsed_seconds": 67.77972193108872, "peak_allocated_MiB": 20359.54150390625, "peak_reserved_MiB": 21352.0, "DISTILL_VFM_count": 0, "DISTILL_GAM_count": 0, "first_DISTILL": "DISTILL 1 {\"loss_kd_cls\": 6.84158, \"loss_kd_box\": 14.53345}", "last_DISTILL": "DISTILL 51 {\"loss_kd_cls\": 3.62853, \"loss_kd_box\": 9.08383}", "formal_performance": false, "whole_card_sample_peak_MiB": 22567.0, "missing_allocated_reserved_reason": "Null means absent at original report top, not zero; whole-card sample peak separately measured"}
- KDGK18 smoke：{"actual_RC": 0, "elapsed_seconds": 45.01580439391546, "peak_allocated_MiB": 10587.24267578125, "peak_reserved_MiB": 12058.0, "DISTILL_VFM_count": 0, "DISTILL_GAM_count": 0, "first_DISTILL": "DISTILL 1 {\"loss_kd_cls\": 2.78708, \"loss_kd_box\": 9.63161}", "last_DISTILL": "DISTILL 51 {\"loss_kd_cls\": 2.38254, \"loss_kd_box\": 6.71263}", "formal_performance": false, "whole_card_sample_peak_MiB": 13273.0, "missing_allocated_reserved_reason": "Null means absent at original report top, not zero; whole-card sample peak separately measured"}

smoke仅2epochs/lr_drop1/40train批/20val，未Git归档或用作正式AP。整卡为实际采样峰，allocated/reserved缺失写null。

- KDG50 正式首次/末次DISTILL：{"first": "DISTILL 1 {\"loss_kd_cls\": 6.20326, \"loss_kd_box\": 15.33677}", "last": "DISTILL 17951 {\"loss_kd_cls\": 0.17612, \"loss_kd_box\": 3.2899}", "event_count": 360, "original_log": {"sha256": "d911d9d78c25278082f068548d2efd7c63cc99fd8f9395569e7b2592c022687f", "bytes": 194073}}
- KDG50 原teacher与DISTILL专项证据：{"original_log": {"sha256": "d911d9d78c25278082f068548d2efd7c63cc99fd8f9395569e7b2592c022687f", "bytes": 194073}, "teacher_count": 1, "VFM_count": 0, "GAM_count": 0, "DISTILL_count": 360, "DISTILL_first": {"loss_kd_cls": 6.20326, "loss_kd_box": 15.33677, "logged_step": 1}, "DISTILL_last": {"loss_kd_cls": 0.17612, "loss_kd_box": 3.2899, "logged_step": 17951}, "teacher": {"teacher": "A6", "path": "/home/seu/Desktop/detr/outputs/rtdetr_vs_yolo26/A6_s42/best.pth", "sha256": "48ae4d391d07ddeb10473d606b721481ddab917df4c8894975e9a29eb7308c28", "epoch": 58, "best_ap": 0.49711823378768444, "parameters": 42739302, "feature_weight": 0.0, "feature_tau": 1.0, "logit_weight": 1.0, "general_points": 300}, "no_teacher_model_load_or_forward_in_this_validator": true}
- KDGK18 正式首次/末次DISTILL：{"first": "DISTILL 1 {\"loss_kd_cls\": 2.68027, \"loss_kd_box\": 11.4478}", "last": "DISTILL 29751 {\"loss_kd_cls\": 0.23969, \"loss_kd_box\": 2.96901}", "event_count": 596, "original_log": {"sha256": "9ac4871a4818cf54840d7d17f0c7897ad8bd628b5a46f8552c2f52e462162aa8", "bytes": 334907}}
- KDGK18 原teacher与DISTILL专项证据：{"original_log": {"sha256": "9ac4871a4818cf54840d7d17f0c7897ad8bd628b5a46f8552c2f52e462162aa8", "bytes": 334907}, "teacher_count": 1, "VFM_count": 0, "GAM_count": 0, "DISTILL_count": 596, "DISTILL_first": {"loss_kd_cls": 2.68027, "loss_kd_box": 11.4478, "logged_step": 1}, "DISTILL_last": {"loss_kd_cls": 0.23969, "loss_kd_box": 2.96901, "logged_step": 29751}, "teacher": {"teacher": "V3K", "path": "/home/seu/Desktop/detr/outputs/rtdetr_vs_yolo26/V3K_s42/best.pth", "sha256": "6d57a7284acb5e9b5dd7edde92c00fa7f880103cedf19e97c3741aa4eadf8873", "epoch": 62, "best_ap": 0.5063244540655292, "parameters": 42739302, "feature_weight": 0.0, "feature_tau": 1.0, "logit_weight": 1.0, "general_points": 300}, "no_teacher_model_load_or_forward_in_this_validator": true}

## 新CPU气孔诊断

仅首次error-breakdown，读取六组已验证正式best原预测；执行前后逐SHA/bytes/349uniqueIDs/finite detections/annotation核。每运行F1最优阈值搜索0.05..0.95，各自实际阈值列下表。tp/low_score/grouped/loc/cls/missed六互斥保留；所请求四项都用全部气孔GT为分母，不强行加到100%。尺寸按1280长边换算，各bin召回tp/GT。

|运行|实际阈值|气孔GT|检对%|低分%|框不准%|完全没框%|<8召回%|8–16召回%|16–32召回%|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|A6/s42|0.5|1636|48.655257|26.283619|11.491443|11.552567|32.391304|55.948553|50.847458|
|V3K/s42|0.5|1636|45.721271|34.046455|7.090465|10.819071|26.956522|53.590568|50.847458|
|R18A/s42|0.5|1636|43.520782|32.640587|9.535452|12.041565|25.000000|51.661308|46.610169|
|KDG18/s42|0.5|1636|43.215159|30.990220|11.246944|11.491443|26.521739|50.589496|46.610169|
|KDG50/s42|0.5|1636|45.476773|29.339853|9.779951|12.530562|27.173913|53.804930|47.881356|
|KDGK18/s42|0.5|1636|41.442543|36.674817|6.784841|12.469438|23.695652|49.088960|45.338983|

原诊断40项按原autogit逐bytes归档至 results/rtdetr_vs_yolo26_distill_kd_followup_errors_2026-11-03。CPU CUDA空/线程2/排除14-15，不运行GPU或正式重评，旧原预测只读。

## 亲和性与唯一kernel观察

CPUS=0,1,2,3,4,5,6,7,8,9,10,11,12,13,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31；原taskset/后代亲和性记录和logger亲和性保持，排除CPU14及同核15。原core末尾仅一次journalctl，从 2026-11-03 04:38:22 UTC 起：segfault CPU计数={}；machine-check匹配行=0；不可用原因=None。完整匹配行、命令与真实RC保留evidence，仅描述原可读事实，不进行第二次kernel审查或因果推断。

## 归档与待收尾交付

两运行complete记录/errors-warnings空、catalog86原bytes保持；所有旧档案/原helper/maps/失败RC/proof/log/closed包保留，R不执行任何Git，CN冻结15d8，Git仅独立P精确本项路径和正常SSH443非force推送。权重/rawpred/data/env/凭据不Git、仍server-only；console Git仅head200/tail5000，完整原件在服务器与阶段本地包。旧74具名补包不包含或重试。最终push/官方原blob/本地完整原件/真实issue正文与四强ACK、原core最后guard/delivered/实际退出锁释放仍待真实验收；本提交不等于全部交付，96等待。

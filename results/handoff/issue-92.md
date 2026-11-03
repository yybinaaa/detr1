# Issue92：VD18/VDA6与两基线正式结果及气孔诊断

VD18、VDA6正式train/best/last与六专项CPU validators均真实RC0。VD18正常早停116轮、best96；VDA6正常早停93轮、best73，后者未到100降LR。seed42/1280stretch/物理有效batch6/grad1/官方增强/完整1865train349val六类，drop_last每轮310批实际消费1860，不把上限120或计划100降LR当全部实际发生。冻结源码 a78d964d9e3eeefce9228b8bf6541da4758d3e0d；P发布版本另记。VD18 R18 COCO455/464、模型535含69默认BN计数buffer及2DSI学习参数；VDA6 R50 COCO721/736、模型738含2DSI学习参数；原分类头新初始化，来源不变。

DINO官方commit7764ea0f912e53c92e82eb78a2a1631e92725fc8源码0a首次成功、0b/0c未运行；构建source_digest与严格CPU320→1×768×10×10 finite通过，官方权重346378731B SHA0b8b82f85de91b424aded121c7e1dcc2b7bc6d0adeea651bf73a13307fad8c73外部先pin后strict加载。冻结YAML null如实保持，Claude后续PR97钉SHA仅由P保留，不更新C92。初始VFM/DSI权重VD18=5、rho3.5%、delta0.25pp；VDA6=15、rho2%、delta0.1pp。科学解释与科研台账由Claude处理。

## 正式best/last（同一349图验证集，AP为%）

|运行|口径|epoch|停止轮|AP50:95|AP50|AP75|overlap|porosity|slag|spatter|undercut|weld 合格焊缝|
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|A6|best|59|120|49.713577|71.106349|47.155754|51.223310|14.779020|28.316434|13.350316|94.634433|95.977948|
|A6|last|120|120|48.721040|70.436593|45.001460|46.609820|14.533662|26.589730|14.136022|95.093352|95.363655|
|R18A|best|110|120|49.640455|69.278022|48.816514|54.614628|12.999012|28.457259|12.040922|95.238705|94.492204|
|R18A|last|120|120|49.511639|69.588934|48.527980|53.989959|13.006939|28.153941|12.502371|95.214931|94.201691|
|VD18|best|96|116|49.535273|68.759420|47.776185|55.297120|13.142406|27.803035|11.358459|94.588540|95.022081|
|VD18|last|116|116|48.920636|68.534501|47.043668|52.688109|13.373752|27.254329|11.678670|94.073213|94.455744|
|VDA6|best|73|93|50.477112|70.613933|50.721226|56.867414|13.863882|27.732888|14.562606|95.035268|94.800614|
|VDA6|last|93|93|50.004830|70.425592|49.042095|54.860582|13.970630|27.497165|13.772040|94.898048|95.030511|

A6、R18A为历史成功正式评估只读，未重训、重评或重复归档。历史A6固定120轮与新patience20条件按各原config分别披露；每项重载best/last为正式口径，不用训练AP，不称独立测试集。

## 时间与资源（分开记录）

|运行|原报告训练秒|报告平均轮秒（含验证）|含smoke原命令累计秒|allocated MiB|reserved MiB|报告整卡采样峰MiB|本队列train/best/last内部失败数|
|---|---:|---:|---:|---:|---:|---:|---|
|A6|15974.054736803984|133.11712280669988|null|16718.8837890625|17854.0|18866.0|历史基线，未在本队列重跑|
|R18A|8043.168091409141|67.02640076174285|null|7295.9228515625|8416.0|9629.0|历史基线，未在本队列重跑|
|VD18|8643.91257013916|74.51648767361345|8758.238265654072|7692.36083984375|8974.0|10189.0|0/0/0|
|VDA6|12833.581594182877|137.9955010127191|12958.104145392077|17165.79931640625|18930.0|20144.0|0/0/0|

平均轮秒=原报告elapsed/完成轮数，含验证，是平均值而非原日志没有的逐轮计时序列。train/best/last各原命令秒、各阶段整卡采样峰另列evidence；allocated、reserved与整卡采样不混用。单项25200秒包含本身smoke+train+best+last，CPU/下载/guard/等待不计native。冻结COCO默认max_attempts8，实际事件/RC/恢复/最长连续失败按完整console保留；两新项实际train/best/last均0失败事件，不把配置8当实际尝试8次。无独立外层重试，无FPS/FLOPs/推理时延或显著性测量，缺项null+原因。

## 冒烟与正式DISTILL/GAM

- VD18 冒烟：{"actual_RC": 0, "elapsed_seconds": 43.535184636944905, "peak_allocated_MiB": 7696.03076171875, "peak_reserved_MiB": 8978.0, "DISTILL_VFM_count": 1, "DISTILL_GAM_count": 2, "first_DISTILL": "DISTILL 1 {\"loss_kd_dsi\": 4.9851, \"dsi_weight\": 5.0}", "last_DISTILL": "DISTILL 51 {\"loss_kd_dsi\": 6.13148, \"dsi_weight\": 7.76675}", "formal_performance": false}
- VDA6 冒烟：{"actual_RC": 0, "elapsed_seconds": 51.272897887043655, "peak_allocated_MiB": 17119.30224609375, "peak_reserved_MiB": 18586.0, "DISTILL_VFM_count": 1, "DISTILL_GAM_count": 2, "first_DISTILL": "DISTILL 1 {\"loss_kd_dsi\": 15.0558, \"dsi_weight\": 15.0}", "last_DISTILL": "DISTILL 51 {\"loss_kd_dsi\": 26.19109, \"dsi_weight\": 33.99506}", "formal_performance": false}

冒烟仅2轮/lr_drop1/40train批/20val验证协议，未Git归档或作为正式性能。

- VD18 正式首次/末次DISTILL：{"first": "DISTILL 1 {\"loss_kd_dsi\": 4.96, \"dsi_weight\": 5.0}", "last": "DISTILL 35951 {\"loss_kd_dsi\": 2.59922, \"dsi_weight\": 12.94691}", "event_count": 720, "original_log": {"sha256": "53dd02c79592104dcadcf76907a71bda16e5c7360666ff2d294ed5fd1aa48fef", "bytes": 419205}}
- VD18 GAM首轮、末轮及aifi_grad_percent/weight_after最大值：{"identity": {"sha256": "a3b0a33316f63358226e8afcb155fef2f8c2900ed3bf93769380f10d1f3a11f4", "bytes": 24526}, "epochs": 116, "GAM_first": {"epoch": 1, "steps": 303, "aifi_grad_percent": 2.449714466451084, "weight_before": 5.0, "weight_after": 7.757354025098105, "reason": "towards_3.75%"}, "GAM_last": {"epoch": 116, "steps": 309, "aifi_grad_percent": 3.7165220398544547, "weight_before": 12.946912827301844, "weight_after": 12.946912827301844, "reason": "in_range"}, "aifi_grad_percent_max": 3.8151642542599085, "weight_after_max": 28.280440780736516}
- VDA6 正式首次/末次DISTILL：{"first": "DISTILL 1 {\"loss_kd_dsi\": 15.03293, \"dsi_weight\": 15.0}", "last": "DISTILL 28801 {\"loss_kd_dsi\": 4.28634, \"dsi_weight\": 37.7305}", "event_count": 577, "original_log": {"sha256": "9837225e058f26ca0677c1916e6c8803104e919b708f7b79828923d741cb6c63", "bytes": 341376}}
- VDA6 GAM首轮、末轮及aifi_grad_percent/weight_after最大值：{"identity": {"sha256": "2912b46eb09e20531cf24107cd33d243cb4bb289027f143191ee552431178d5c", "bytes": 19623}, "epochs": 93, "GAM_first": {"epoch": 1, "steps": 302, "aifi_grad_percent": 1.1318571242421622, "weight_before": 15.0, "weight_after": 28.105585028425708, "reason": "towards_2.1%"}, "GAM_last": {"epoch": 93, "steps": 310, "aifi_grad_percent": 1.9599788372448206, "weight_before": 37.73050048915703, "weight_after": 37.73050048915703, "reason": "in_range"}, "aifi_grad_percent_max": 2.139484587222521, "weight_after_max": 47.66840997655817}

## 气孔CPU诊断

只一次原error-breakdown，输入A6/R18A/VD18/VDA6已验证正式best原预测，前后SHA/bytes/349uniqueIDs与annotation核验。每运行F1最优阈值搜索0.05..0.95，六互斥tp/low_score/grouped/loc/cls/missed保留；四项以全部气孔GT为分母，不强行加到100%。尺寸按1280长边换算，各bin召回tp/GT。

|运行|实际阈值|气孔GT|检对%|低分%|框不准%|完全没框%|<8召回%|8–16召回%|16–32召回%|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|A6/s42|0.5|1636|48.655257|26.283619|11.491443|11.552567|32.391304|55.948553|50.847458|
|R18A/s42|0.5|1636|43.520782|32.640587|9.535452|12.041565|25.000000|51.661308|46.610169|
|VD18/s42|0.5|1636|42.787286|32.334963|8.374083|13.264059|24.565217|50.482315|47.457627|
|VDA6/s42|0.5|1636|48.960880|26.589242|12.163814|9.596577|33.913043|56.162915|49.152542|

原诊断28项文件逐bytes机械归档至 results/rtdetr_vs_yolo26_distill_vfm_errors_2026-11-03，CPU CUDA空/线程2/排除14-15，没有GPU或正式重评。

## 亲和性与唯一kernel观察

CPUS=0,1,2,3,4,5,6,7,8,9,10,11,12,13,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31；原taskset/后代观测与logger亲和性不变，CPU14及同核15排除。原core在队列末仅一次journalctl，自 2026-11-02 15:44:31 UTC 起：segfault CPU计数={}，machine-check匹配行=0，不可用原因=None。原命令与完整匹配行见evidence，只记录可读事实，不推断硬件因果，不重查第二次。

## 归档和交付

两新运行complete记录/errors-warnings空与catalog84原bytes保持，旧VD18/VDA6 phase档案和旧89两skip保持。原所有helper/maps/失败RC/log/proof/closed包不改，无历史重跑。R禁止所有Git，原Git元bytes/源码/环境/数据/权重/旧产物保护，C92固定a78；Git只P精确本任务路径、正常非force推送，不改remote/known_hosts/全局环境/logger。权重、原预测、DINO实体均server-only不Git、不称已下载；完整console服务器与阶段本地原件保留，Git仅head200/tail5000。旧74具名补包未获对应新批准，不包含、不传输。

最终结果push、官方父链/tree/blob、本地完整原件与实际issue正文强绑定/最终四ACK、原core最后guard/delivered/实际退出与相关锁释放仍须后续真实回执；不把本提交当全部交付，完成后才可实际执行94/96。

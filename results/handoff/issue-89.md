# Issue89：蒸馏队列最终事实与四组气孔诊断

R18A、KDG18、DQ18三项正式train及独立best/last均RC0，选定CPU validator/proof/seal通过；原DISTILL解析失败与独立新CPU修正/强ACK保留，没有native重跑。VD18/VDA6因原官方DINO源码下载RC16按issue例外真实skip；没有DINO权重、forward或GAM结果，不称五项全成功。三项fresh完整COCO R18匹配455/464、533模型state/9分类头初始化，seed42、1280stretch、物理/有效batch6、120轮上限/100降LR/patience20。R18A120/best110、KDG18120/best116、DQ18早停62/best42，DQ18未到100降LR。源码冻结 0aea250a1d8f1f22b51caebaeac16b427d6a6aa2，P发布版本另记；科学解释与台账Claude。

## 正式best/last（同一349图验证集，AP为%）

|运行|口径|epoch|停止轮|AP50:95|AP50|AP75|overlap|porosity|slag|spatter|undercut|weld 合格焊缝|
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|A6|best|59|120|49.713577|71.106349|47.155754|51.223310|14.779020|28.316434|13.350316|94.634433|95.977948|
|A6|last|120|120|48.721040|70.436593|45.001460|46.609820|14.533662|26.589730|14.136022|95.093352|95.363655|
|A2|best|65|120|46.213569|64.920791|44.516845|49.144867|11.592779|21.870517|10.097586|91.977055|92.598612|
|A2|last|120|120|45.583034|63.463732|44.457256|48.355415|10.284251|22.386239|9.402179|91.026906|92.043213|
|R18A|best|110|120|49.640455|69.278022|48.816514|54.614628|12.999012|28.457259|12.040922|95.238705|94.492204|
|R18A|last|120|120|49.511639|69.588934|48.527980|53.989959|13.006939|28.153941|12.502371|95.214931|94.201691|
|KDG18|best|116|120|50.971005|71.610187|49.708260|56.282033|13.366050|29.668915|15.611866|95.988939|94.908223|
|KDG18|last|120|120|50.916932|71.553255|49.293850|56.282364|13.343252|29.513457|15.538261|96.033884|94.790373|
|VD18|best|null|null|null|null|null|null|null|null|null|null|null|
|VD18|last|null|null|null|null|null|null|null|null|null|null|null|
|VDA6|best|null|null|null|null|null|null|null|null|null|null|null|
|VDA6|last|null|null|null|null|null|null|null|null|null|null|null|
|DQ18|best|42|62|50.023942|70.030730|49.443306|57.778357|12.696083|28.100518|13.622511|93.808684|94.137497|
|DQ18|last|62|62|50.010781|70.722288|49.113329|56.363269|13.026678|28.825591|13.652624|93.790151|94.406370|

VD18/VDA6所有null均因原官方源码下载失败、未启动native，真实skip记录不创建complete record/catalog。A6/A2为原历史正式best/last，只读原数据，未重训/重评；两者原120轮基线与新patience20条件分开，A2增强条件按原config。表格为重载权重的正式评估，不用训练AP代替，不称独立测试集。

## 耗时、显存、评分失败

|运行|原报告训练秒|原报告平均轮秒（含验证）|含smoke原命令累计秒|allocated MiB|reserved MiB|原报告整卡采样峰MiB|新train/best/last失败事件|
|---|---:|---:|---:|---:|---:|---:|---|
|A6|15974.054736803984|133.11712280669988|null|16718.8837890625|17854.0|18866.0|历史基线未重跑|
|A2|7937.577996438951|66.14648330365793|null|7295.923828125|8416.0|9428.0|历史基线未重跑|
|R18A|8043.168091409141|67.02640076174285|8144.328622380039|7295.9228515625|8416.0|9629.0|0/0/0|
|KDG18|14145.536487972131|117.87947073310109|14261.758937747916|10588.54052734375|12058.0|13273.0|0/0/0|
|VD18|null|null|null|null|null|null|未启动，原下载RC16|
|VDA6|null|null|null|null|null|null|未启动，原下载RC16|
|DQ18|6776.741970106959|109.30228984043482|6888.669598335167|10587.75537109375|12000.0|13217.0|0/0/0|

平均轮秒由原报告总秒/完成轮数计算，并非逐轮计时序列（原metrics无每轮秒字段）。原native三个命令秒、每阶段整卡采样峰、内部失败RC分布/最长连续失败/recovered均独立保存在evidence。三新项每项25200秒预算包含smoke与train/best/last，CPU审计/诊断/guard/下载/等待另计；实际均未超限。冻结COCO max_attempts默认8，实际失败事件不以配置8替代；无外层独立重试。allocated/reserved与整卡采样不同，无FPS/FLOPs/推理时延测量或统计显著性推断。历史baseline缺当前controller计时为null+原因，不冒称新执行。

## 冒烟与蒸馏原日志

- R18A：{"actual_RC": 0, "elapsed_seconds": 30.479136974085122, "peak_allocated_MiB": 7295.32080078125, "peak_reserved_MiB": 8416.0, "DISTILL_TEACHER_count": 0, "DISTILL_VFM_count": 0, "DISTILL_GAM_count": 0, "first_DISTILL": null, "last_DISTILL": null, "formal_performance": false}
- KDG18：{"actual_RC": 0, "elapsed_seconds": 44.59511877899058, "peak_allocated_MiB": 10587.24267578125, "peak_reserved_MiB": 12058.0, "DISTILL_TEACHER_count": 1, "DISTILL_VFM_count": 0, "DISTILL_GAM_count": 0, "first_DISTILL": "DISTILL 1 {\"loss_kd_cls\": 3.01563, \"loss_kd_box\": 8.69256}", "last_DISTILL": "DISTILL 51 {\"loss_kd_cls\": 2.91826, \"loss_kd_box\": 6.20864}", "formal_performance": false}
- DQ18：{"actual_RC": 0, "elapsed_seconds": 40.54308736813255, "peak_allocated_MiB": 10590.419921875, "peak_reserved_MiB": 12000.0, "DISTILL_TEACHER_count": 1, "DISTILL_VFM_count": 0, "DISTILL_GAM_count": 0, "first_DISTILL": "DISTILL 1 {\"loss_kd_cls\": 3.22681, \"loss_kd_box\": 8.01717}", "last_DISTILL": "DISTILL 51 {\"loss_kd_cls\": 3.22007, \"loss_kd_box\": 5.39059}", "formal_performance": false}

冒烟固定2轮/lr_drop1/40train batches/20val，仅协议验证、未当正式性能或重复归档。VD18/VDA6冒烟/GAM为空：原下载失败导致实际skip。

- R18A 正式首次/末次DISTILL：{"first": null, "last": null, "event_count": 0, "reason": "R18A is undistilled baseline; no DISTILL line"}
- KDG18 正式首次/末次DISTILL：{"first": "DISTILL 1 {\"loss_kd_cls\": 2.86475, \"loss_kd_box\": 10.72003}", "last": "DISTILL 37151 {\"loss_kd_cls\": 0.18057, \"loss_kd_box\": 2.87204}", "event_count": 744, "reason": null}
- DQ18 正式首次/末次DISTILL：{"first": "DISTILL 1 {\"loss_kd_cls\": 3.33272, \"loss_kd_box\": 10.26551}", "last": "DISTILL 19201 {\"loss_kd_cls\": 0.18427, \"loss_kd_box\": 2.38372}", "event_count": 385, "reason": null}

KDG18专用点+general300、DQ18仅专用点/general0；原A6老师只读冻结，feature0/logit1与PR91逐点前景权重不改。两DSI/GAM项未执行，首轮/末轮/最大GAM权重与比例均null+同一skip原因。

## 气孔CPU诊断

仅一次原error-breakdown，输入A6/R18A/KDG18/DQ18已验证正式best原预测，逐SHA/bytes/349uniqueIDs/annotation前后核验。四组各自F1最优阈值在0.05..0.95选取；六互斥tp/low_score/grouped/loc/cls/missed完整保留。所请求四项均用全部气孔GT分母，不强行加到100%；三个尺寸bin按1280长边缩放，每bin召回tp/GT。

|运行|实际阈值|气孔GT|检对%|低分%|框不准%|完全没框%|<8召回%|8–16召回%|16–32召回%|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|A6/s42|0.5|1636|48.655257|26.283619|11.491443|11.552567|32.391304|55.948553|50.847458|
|R18A/s42|0.5|1636|43.520782|32.640587|9.535452|12.041565|25.000000|51.661308|46.610169|
|KDG18/s42|0.5|1636|43.215159|30.990220|11.246944|11.491443|26.521739|50.589496|46.610169|
|DQ18/s42|0.5|1636|38.141809|35.513447|7.334963|16.687042|17.608696|47.052519|42.372881|

诊断28原文件已逐字节机械归档至 results/rtdetr_vs_yolo26_distill_r18_errors_2026-11-02；CPU CUDA空/线程2、无新GPU训练或重复正式评估，六分类计数/各bin tp与GT/输入SHA见evidence。

## 亲和性与一次内核观察

CPUS=0,1,2,3,4,5,6,7,8,9,10,11,12,13,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31；CPU14及同核15排除，原taskset/后代观测/CPU协议及logger亲和性不变，完整计划见evidence。只读journalctl自原队列起点 2026-11-01 15:10:04 UTC 一次，原receipt绑定；segfault CPU计数={}，machine-check匹配行数=0，不可用原因=None。仅记录本时间窗可读事实，不推断硬件因果。

## 保护与最终交付

三份complete records/errors-warnings空及catalog82原bytes保持，两skip不伪建complete记录。原所有helper/maps/失败RC/log/proof/closed包和历史成功阶段保持，不重跑。权重/rawpred实体server-only，不提交Git、不声称下载；完整console服务器与已验本地阶段包保留，Git按head200/tail5000。R不执行任何Git，原元文件/源/环境/数据/旧输出/老师保护；C89冻结0aea，Git仅P精确本项路径正常提交/非force推送，无remote/known_hosts/环境/logger变更。旧74具名未批补包不包含在本项授权或数据中。

本提交是最终事实及诊断归档；实际最终push/官方父链-tree-blob/本地完整原件与本地远端issue强绑定/四强ACK、原core最后guard与delivered、core和解析sidecar OS实际退出及十一锁释放仍需后续真实回执，不提前称整项交付；完成后才92，再94。

# Issue #149：共享查询与老师初始化事实回报

执行审核：直接执行。两组均完成原生train及正式evaluate best/last，六个阶段真实退出码全部0；两份原生autogit归档、recorder complete和catalog已核对。执行SOURCE：13fd90e0eadf461c1db696937307615db8bec4af。#146完整交付和资源释放后才开始本项，旧运行不重训不重评，原训练目录无Git操作。

两组都是R18、1280、batch6、seed42、120轮上限/lr_drop100/patience20、official增强、SQ1固定教师、general300/logit1/feature0。SH仅在蒸馏点上student_query_content=teacher；TI仅static_init=teacher，学生初值来自老师EMA，之后按自己static查询训练。固定源码和配方未改变。

## 正式best/last完整指标

AP以正式eval比例乘100，weld为合格焊缝，undercut为咬边。best选于同一349张验证集，last固定停止轮，不混用、不按正式AP重新选权重；训练期best AP另保留在事实JSON。

|运行|权重|AP50:95|AP50|AP75|overlap|porosity|slag|spatter|undercut|weld|best轮|停止轮|
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|[KDG18-SQ1SH_s42](../runs/rtdetr_vs_yolo26/KDG18-SQ1SH_s42/eval/best_metrics.json)|best|50.533094|70.639321|50.494484|56.348536|13.595678|29.084815|14.596958|95.516971|94.055606|102|120|
|[KDG18-SQ1SH_s42](../runs/rtdetr_vs_yolo26/KDG18-SQ1SH_s42/eval/last_metrics.json)|last|49.801180|70.269415|49.047499|53.074560|13.492022|28.871058|14.466482|94.756910|94.146048|102|120|
|[KDG18-SQ1TI_s42](../runs/rtdetr_vs_yolo26/KDG18-SQ1TI_s42/eval/best_metrics.json)|best|50.712591|70.764559|50.700503|57.122856|13.122404|29.106651|14.259549|95.512869|95.151214|74|94|
|[KDG18-SQ1TI_s42](../runs/rtdetr_vs_yolo26/KDG18-SQ1TI_s42/eval/last_metrics.json)|last|50.576327|71.030649|50.056081|55.469941|13.418247|29.372475|15.063301|95.437180|94.696820|74|94|

## 实测耗时与显存

墙钟来自原生退出回执；报告秒、秒/轮和框架allocated/reserved来自run_report。整卡峰每5秒采样，口径分列。

|运行|早停|墙钟秒|报告秒|秒/轮|allocated MiB|reserved MiB|整卡样本峰 MiB|scorer失败|
|---|---|---:|---:|---:|---:|---:|---:|---:|
|KDG18-SQ1SH_s42|否|14128.193856|14120.147722|117.667898|10589.242676|12060.000000|12983.000000|0|
|KDG18-SQ1TI_s42|是|11142.300102|11134.733176|118.454608|10589.242676|12060.000000|12981.000000|0|

两组实际墙钟均低于19800秒，控制器未强停；train、best、last均真实退出0，scorer失败均0。FPS/FLOPs/推理延迟未测，本issue未做内核查询。

## CPU检查与GPU冒烟

checks实际退出0：356项，355项实际通过，仅1项可选外部DINOv2源码pin跳过。本issue不使用DINOv2；query_factorial19项、R18静态查询11项、蒸馏51项实际执行。墙钟85.608767秒。

两组指定冒烟seed42、2轮、lr_drop1、40训练批/20验证图，只检查不归档：

|运行|墙钟秒|退出码|loss_kd_cls最小值|loss_kd_box最小值|allocated MiB|reserved MiB|
|---|---:|---:|---:|---:|---:|---:|
|KDG18-SQ1SH_s42|44.765485|0|2.793510|6.896090|10590.052734|12060.000000|

~~~json
{"COCO_WEIGHT_LOAD": {"matched_keys": 455, "source_keys": 464, "model_keys": 534, "reinitialized_keys": ["decoder.denoising_class_embed.weight", "decoder.enc_score_head.weight", "decoder.enc_score_head.bias", "decoder.dec_score_head.0.weight", "decoder.dec_score_head.0.bias", "decoder.dec_score_head.1.weight", "decoder.dec_score_head.1.bias", "decoder.dec_score_head.2.weight", "decoder.dec_score_head.2.bias", "decoder.static_query.embed.weight"]}, "DISTILL_TEACHER": [{"teacher": "SQ1", "path": "/home/seu/Desktop/detr/outputs/rtdetr_vs_yolo26/SQ1_s42/best.pth", "sha256": "15dddcefc3a55068de8190581fbebcbd2d4289b977dd936c14fd4195b747b55e", "epoch": 47, "best_ap": 0.5074476297157502, "parameters": 42816102, "feature_weight": 0.0, "feature_tau": 1.0, "logit_weight": 1.0, "general_points": 300, "student_query_content": "teacher", "teacher_query_content": "static"}], "STATIC_INIT_and_run_report": null}
~~~

|KDG18-SQ1TI_s42|45.260807|0|2.803660|6.918430|10590.052734|12060.000000|

~~~json
{"COCO_WEIGHT_LOAD": {"matched_keys": 455, "source_keys": 464, "model_keys": 534, "reinitialized_keys": ["decoder.denoising_class_embed.weight", "decoder.enc_score_head.weight", "decoder.enc_score_head.bias", "decoder.dec_score_head.0.weight", "decoder.dec_score_head.0.bias", "decoder.dec_score_head.1.weight", "decoder.dec_score_head.1.bias", "decoder.dec_score_head.2.weight", "decoder.dec_score_head.2.bias", "decoder.static_query.embed.weight"]}, "DISTILL_TEACHER": [{"teacher": "SQ1", "path": "/home/seu/Desktop/detr/outputs/rtdetr_vs_yolo26/SQ1_s42/best.pth", "sha256": "15dddcefc3a55068de8190581fbebcbd2d4289b977dd936c14fd4195b747b55e", "epoch": 47, "best_ap": 0.5074476297157502, "parameters": 42816102, "feature_weight": 0.0, "feature_tau": 1.0, "logit_weight": 1.0, "general_points": 300, "student_query_content": "static", "teacher_query_content": "static"}], "STATIC_INIT_and_run_report": {"source": "SQ1", "path": "/home/seu/Desktop/detr/outputs/rtdetr_vs_yolo26/SQ1_s42/best.pth", "sha256": "15dddcefc3a55068de8190581fbebcbd2d4289b977dd936c14fd4195b747b55e", "epoch": 47, "keys": ["decoder.static_query.embed.weight"], "numel": 76800}}
~~~

两组COCO455/464/534，fresh仅比普通R18多decoder.static_query.embed.weight，与146 SQ1TS一致。教师都是SQ1固定SHA、teacher_query_content static；SH学生teacher且STATIC_INIT/报告null，TI学生static且独有STATIC_INIT sourceSQ1/单一embed键/numel76800，原生run_report与日志一致。两项KD损失有限正数，评分器失败0。正式TI的相同初始化记录也已核验，SH无老师初始化。

## 原始权重、磁盘、CPU与split

sha256sum原始stdout：

~~~text
15dddcefc3a55068de8190581fbebcbd2d4289b977dd936c14fd4195b747b55e  /home/seu/Desktop/detr/outputs/rtdetr_vs_yolo26/SQ1_s42/best.pth
3ba8b5c909c9a1c4f21e96d0a7251ab1a485093955ca327d0061fef8d33c66f0  /home/seu/Desktop/detr/weights/rtdetr_r18vd_dec3_6x_coco.pth
~~~

开跑前df -h：

~~~text
文件系统        大小  已用  可用 已用% 挂载点
/dev/nvme0n1p2  1.8T  1.4T  328G   82% /
~~~

实际CPUS：0,1,2,3,4,5,6,7,8,9,10,11,12,13,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31，排除CPU14及同核15。原生taskset只遮去进程号：

~~~text
pid [进程号已省略] 的当前亲和力列表：0-13,16-31
~~~

冻结split清单SHA：87d1a8d99b37c8434e09c168067c674d17db9ab4c0488b6ac79f535d838d80a5；15,220份既有文件、原Git元数据与运行源码保护通过，未在原目录进行Git命令。

## 归档及科研交接

在固定执行SOURCE的独立worktree原生scripts/autogit.py publish归档至results/runs/rtdetr_vs_yolo26/<运行>/；两份manifest code_commit均为真实运行SOURCE。两条research_index/records/<运行>.json均complete，catalog已更新。必需配置/逐轮指标/run_report/console与正式best/last齐全，不提交权重、原始预测、数据、环境、凭据或私有运维证据。

正常push及GitHub提交链、完整相关tree/blob和关键文件独立读回、具体发布commit见交付评论。运行SOURCE与发布commit分开记录。精确指标、原生命令、原始哈希、CPU/冒烟/初始化和耗时显存见[事实JSON](issue-149-facts.json)。

Claude评论7072917959及当前正文将149科研判读门槛更新为±0.5；执行配方、种子及验收不变，146原判读不改。Codex不判定有效/无效，不自行补种子或改台账，由Claude依最新预设判读并提出后续具名任务。

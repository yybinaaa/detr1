# Issue92：VD18 阶段结果（VDA6正式阶段及最终交付尚待）

VD18 为 R18 完整COCO学生加 DINOv2 VFM语义注入/DSI/GAM；不是检测老师KD。seed42、1280 stretch、physical/effective batch6、grad1、官方增强、完整1865train/349val六类、fresh COCO无resume，120轮上限/100降LR/patience20；实际第116轮正常早停，first global best96，last116。drop_last每轮310批/1860样本，不冒称每轮取完1865。执行冻结源 a78d964d9e3eeefce9228b8bf6541da4758d3e0d；发布基线 dd914bc2fbd5544dd90a83d9da13088e69058c72 为外部PR97 pin-only更新，不冒充运行时commit。

R18源455/464/模型535，69个默认非学习BN计数buffer与两个DSI学习参数由CPU协议逐项核实；原CPU helper错误假定+2的RC1和完整log保留，新v2独立RC0强绑定修正，不重跑成功env/GAM或native。DINOv2官方commit7764ea0f912e53c92e82eb78a2a1631e92725fc8，完整weight SHA0b8b82f85de91b424aded121c7e1dcc2b7bc6d0adeea651bf73a13307fad8c73，本次外部pin实际前后SHA/bytes核验，冻结YAML原null未改；权重、源码实体及原预测仍server-only。

|正式口径|epoch|AP50:95 (%)|AP50 (%)|AP75 (%)|
|---|---:|---:|---:|---:|
|best|96|49.535273|68.759420|47.776185|
|last|116|48.920636|68.534501|47.043668|

|类别|best AP50:95 (%)|last AP50:95 (%)|
|---|---:|---:|
|overlap|55.297120|52.688109|
|porosity|13.142406|13.373752|
|slag|27.803035|27.254329|
|spatter|11.358459|11.678670|
|undercut|94.588540|94.073213|
|weld（合格焊缝）|95.022081|94.455744|

原train/best/last与三独立CPU validator均实际RC0；1..116连续finite、model/EMA严格reload、firstbest96/last116与patience20、实际1280buffer、正式349unique IDs/104700detections/12finite COCO/六类宏均值、DSI/VFM/GAM状态和日志通过。表中是同验证集独立重载best/last，不冒充独立测试集或训练期AP。

原native train/best/last命令秒：8651.947119911201, 30.928294342942536, 31.827666762983426；smoke 43.535184636944905秒计入累计 8758.238265654072秒<25200。CPU审计/guard/下载/归档/等待不计入native。run_report内部计时/allocated和整卡采样分列于evidence；缺失未测字段null+原因，不造FPS/FLOPs或统计显著性。

冻结COCO评分器默认max_attempts8，原native环境无该覆盖；实际内部失败/重试/恢复逐事件见evidence，不把内部尝试当外层独立重训或重评；不推断硬件因果。

归档 results/runs/rtdetr_vs_yolo26/VD18_s42；inspect complete，errors/warnings空。catalog旧82条和duplicates不变，新增为83。Git console按head200/tail5000，完整原件服务器保留；不提交权重/原预测/数据/环境/凭据。旧#89的VD18/VDA6 skip保留，本次成功归档是独立#92。科学解释及台账由Claude处理。

VDA6仅原smoke已通过，正式阶段须本实验正常push、官方原父链/tree/blob、本地完整native原件、同一issue正文和四强回执实际核验后才由原core继续；新distill_vfm_errors CPU诊断与最终比较/保护guard/退出锁释放仍待，不能称整项92交付。旧#74具名补包未获新授权、不含在本项传输中。


# VDA6 阶段结果（CPU诊断及最终交付尚待）

VDA6为R50完整COCO学生加官方DINOv2 ViT-B/14 VFM语义注入/DSI/GAM，初始权重15、rho2%、delta0.1pp；与VD18分别fresh，不从VD18初始化，无检测老师KD。seed42/1280stretch/physical-effective6/grad1/官方增强/完整1865train349val六类，120上限/100降LR/patience20。实际93轮正常早停，first global best73、last93；因此没有达到第100轮降LR，不把计划里程碑当实际发生。执行冻结源码 a78d964d9e3eeefce9228b8bf6541da4758d3e0d，独立发布基线 ba6cf6a02793884b363c3db2d8fcd2ac4f5a45ef，两种commit口径分开。

实际R50 COCO源匹配721/736、模型738键；两个DSI学习参数新建，其余以原预训练报告及CPU协议为准，不套用R18的69个默认BN计数buffer。DINOv2官方commit7764ea0f912e53c92e82eb78a2a1631e92725fc8、完整weight SHA0b8b82f85de91b424aded121c7e1dcc2b7bc6d0adeea651bf73a13307fad8c73，原冻结YAML null保持、外部SHA实际前后核验；实体权重/DINO源码/原预测仍server-only未下载。drop_last每轮310批/1860样本，不冒称每轮完整消费1865。

|正式口径|epoch|AP50:95 (%)|AP50 (%)|AP75 (%)|
|---|---:|---:|---:|---:|
|best|73|50.477112|70.613933|50.721226|
|last|93|50.004830|70.425592|49.042095|

|类别|best AP50:95 (%)|last AP50:95 (%)|
|---|---:|---:|
|overlap|56.867414|54.860582|
|porosity|13.863882|13.970630|
|slag|27.732888|27.497165|
|spatter|14.562606|13.772040|
|undercut|95.035268|94.898048|
|weld（合格焊缝）|94.800614|95.030511|

原train/best/last与三独立CPUvalidator全部真实RC0。1..93连续finite/firstbest73/last93与patience20，严格model-EMA/1280缓冲/optimizer-scheduler-scaler-4RNG、DSI/VFM日志及GAM轨迹、正式349unique IDs/104700detections/12finite COCO/六类宏均值均通过。同验证集重载best/last为正式口径，不当独立测试集或训练期AP。

实际native train/best/last秒：12841.545627143001, 32.44249669788405, 32.84312366414815；smoke 51.272897887043655秒计入累计 12958.104145392077秒<25200。run_report内部elapsed与allocated/reserved、整卡各阶段采样分列evidence；CPU审计/下载/guard/归档/等待不计native。冻结评分器默认8内部尝试，真实失败/恢复/RC计数逐阶段保留，不当外层重训或独立重评，无硬件因果/FPS/FLOPs推测。

原autogit归档 results/runs/rtdetr_vs_yolo26/VDA6_s42，108项原文件逐字节/日志head200-tail5000核，inspect complete/errors-warnings空；catalog旧83和duplicates保持，新增84。原VD18发布/574主原件/29强ACK收尾及旧#89的VD18/VDA6 skip均保留不改。外部main本轮为Claude登记VD18台账七文件直接子提交，已核祖先/原blob，仅独立P92正常快进保留，不改冻结C92，不改科研台账。

本阶段还须正常push、官方父链/tree/原blob、本机完整native原件与同一issue原UTF8、四强回执后由原core继续队列末保护guard和唯一kernel观察。随后仅新CPU distill_vfm_errors诊断/最终比较/归档发布/完整原件/强ACK/最后guard/delivered/退出锁释放；不把两项native成功或单阶段发布当#92全交付。科学解释和台账由Claude处理；旧#74具名补包不包含、不传输。

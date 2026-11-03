# Issue94：KDG50阶段结果（KDGK18与最终交付尚待）

KDG50是fresh完整COCO R50学生加A6 best EMA查询蒸馏，feature_weight0/logit_weight1/general_points300，small_boost默认1；无VFM/DSI/GAM。seed42、1280stretch、physical/effective batch6、grad1、官方增强、完整1865train/349val六类、无resume。120max/100降LR/patience20；实际第58轮正常早停，first global best38、last58，未执行到第100轮降LR。drop_last每轮310批/1860样本，不冒称每轮取完1865。执行冻结源 15d8f2abb3edaf38ca6edba1c43fb39f1a2b17ce，发布基线 3f64013363ea2dc832d78d85657084296d63c683 仅PR99测试快照修正；不是运行时commit。

学生COCO与A6 teacher pin、真实CPU协议、model/EMA、criterion loss_vfl1/matcher2/5/2、实际optimizer组和1280buffer均有原proof；原KDGK18共享registry故障/PR98修正及required哨兵测试假阳性辅助失败原件保留，已成功阶段不重跑。没有为PR99更新正在使用的训练clone。科学解释与台账由Claude处理。

|正式口径|epoch|AP50:95 (%)|AP50 (%)|AP75 (%)|
|---|---:|---:|---:|---:|
|best|38|50.465492|71.418748|49.724602|
|last|58|50.105813|70.384611|48.212278|

|类别|best AP50:95 (%)|last AP50:95 (%)|
|---|---:|---:|
|overlap|56.470248|54.749968|
|porosity|14.286888|14.169754|
|slag|26.986846|27.039272|
|spatter|15.574056|14.643086|
|undercut|94.518536|95.588981|
|weld（合格焊缝）|94.956378|94.443819|

原train/best/last及三独立CPU validator实际RC0；1..58连续finite、checkpoint0..57/modelEMA/firstbest38/last58/patience20、正式349unique IDs/104700detections/12finiteCOCO/六类宏均值核验通过。这里是同验证集独立重载best/last，不是独立测试集，训练AP不替代正式AP。

原native train/best/last秒：11225.123064352898, 32.866395165910944, 32.87615446187556；smoke 67.77972193108872秒计入总 11358.645335911773秒<25200。CPU审计/保护/归档/等待不计native，内部report计时与allocated、整卡采样分列evidence。未测推理延迟/FPS/FLOPs等null+原因，不推测统计显著性。冻结COCO内部max_attempts默认8，实际失败/恢复事件见evidence；原生外层每stage仅1次，不据内部尝试声称独立重训重评或硬件因果。

机械归档 results/runs/rtdetr_vs_yolo26/KDG50_s42；inspect complete/errors-warnings空，catalog旧84条与duplicates不变，新增为85。Git console=head200/tail5000，完整原console服务器保留，权重/原预测/数据/env/凭据不提交。KDGK18 formal仅在本阶段正常push、官方父图/tree/blob原bytes、本地原件与同一issue正文/四强receipt验收后由唯一原core继续；最终CPU诊断、整项比较/保护guard/退出锁释放仍待，不能称94全交付。旧#74具体补包不含本次任何传输。


# Issue94：KDGK18阶段结果（最终诊断与完整交付尚待）

fresh完整COCO R18学生加V3K best EMA查询蒸馏，feature_weight0/logit_weight1/general_points300，small_boost默认1；无DINO/DSI/GAM。seed42、1280stretch、physical/effective batch6、grad1、官方增强、完整1865train/349val六类、无resume。120max/100降LR/patience20；实际96轮正常早停、first global best76、last96，未到第100轮降LR。drop_last每轮310批/1860样本。冻结执行源 15d8f2abb3edaf38ca6edba1c43fb39f1a2b17ce，发布基线 dd71ebf4428c2b6645c37f6b1f489c629e5669d5 是Claude七台账子提交，仅独立P快进保留；CN不更新。

R18完整COCO pin 3ba8b5c909c9a1c4f21e96d0a7251ab1a485093955ca327d0061fef8d33c66f0；实际455/source464、model533、9类别头新初始化，不套用R50计数。V3K teacher pin 6d57a7284acb5e9b5dd7edde92c00fa7f880103cedf19e97c3741aa4eadf8873；真实CPU协议和原teacher/DISTILL日志证明配方。原共享registry故障/修正/required哨兵辅助失败全部留存；成功阶段不重训重评。

|正式口径|epoch|AP50:95 (%)|AP50 (%)|AP75 (%)|
|---|---:|---:|---:|---:|
|best|76|50.915799|71.540014|49.444191|
|last|96|50.849083|72.084373|48.973125|

|类别|best AP50:95 (%)|last AP50:95 (%)|
|---|---:|---:|
|overlap|57.749161|56.249120|
|porosity|13.219358|13.269071|
|slag|29.531728|29.790868|
|spatter|15.346339|15.867481|
|undercut|95.253726|95.182090|
|weld（合格焊缝）|94.394479|94.735871|

原train/best/last及三独立CPU validator实际RC0；1..96连续finite、checkpoint0..95/modelEMA/firstbest76/last96/实际1280buffer/349unique IDs/104700detections/12finiteCOCO/六类宏均值通过。是同验证集独立重载best/last，训练AP不替代正式AP，不称独立测试集。

原native train/best/last秒：11339.278507909039, 31.82048242399469, 31.827102057170123；含smoke 45.01580439391546秒总 11447.94189678412秒<25200。CPU审计/保护/归档/等待不计native；内部report耗时 11331.155166277895 秒，整卡采样峰值MiB按stage={"train": 13273.0, "best": 2949.0, "last": 2949.0}；allocated等缺top字段null+原因保留，不把缺字段当零。未测延迟/FPS/FLOPs不造值，科学解释与台账交Claude。冻结COCO内部默认8，实际失败/恢复事件={"train": {"frozen_default_max_attempts": 8, "failed_attempt_events": 0, "failed_RC_counts": {}, "recovered_events": 0, "recovered_attempt_numbers": [], "original_failed_events": [], "external_native_attempts": 1}, "best": {"frozen_default_max_attempts": 8, "failed_attempt_events": 0, "failed_RC_counts": {}, "recovered_events": 0, "recovered_attempt_numbers": [], "original_failed_events": [], "external_native_attempts": 1}, "last": {"frozen_default_max_attempts": 8, "failed_attempt_events": 0, "failed_RC_counts": {}, "recovered_events": 0, "recovered_attempt_numbers": [], "original_failed_events": [], "external_native_attempts": 1}}；外层每stage仅1次，无独立retry/resume。

机械归档 results/runs/rtdetr_vs_yolo26/KDGK18_s42，inspect complete/errors-warnings空，catalog旧85条与duplicates不变，新增86。完整console原件服务器保留，Git仅head200/tail5000；weights/rawpred/data/env/凭据不提交。阶段正常push/官方原blob/本地原件/同一评论及四强ACK后，由原core进入post_all_native guard/kernel，再仅新CPU诊断和全项发布/最后保护/退出锁释放。当前不称94全交付；96不启动，旧74具体补包不含本次传输。

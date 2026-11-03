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

# Issue96：KDS18阶段结果（KDGF18与最终交付尚待）

KDS18是fresh完整COCO R18学生加A6 best EMA查询蒸馏，feature_weight0/logit_weight1/general_points300，small_boost=4.0；无VFM/DSI/GAM。seed42、1280stretch、physical/effective batch6、grad1、官方增强、完整1865train/349val六类、无resume。120max/100降LR/patience20；实际第92轮正常早停，first global best72、last92，未执行到第100轮降LR。drop_last每轮310批/1860样本，不冒称每轮取完1865。执行冻结源 d6f30f8b359cc819859d5ef1e752a6ed63996b2a，发布基线 d6f30f8b359cc819859d5ef1e752a6ed63996b2a 与运行源相同；归档提交另列。

学生COCO与A6 teacher pin、真实CPU协议、model/EMA、criterion loss_vfl1/matcher2/5/2、实际optimizer组和1280buffer均有原proof；本项额外synthetic CPU辅助的原RC1及独立v4修正RC0/强ACK原件保持，207成功checks及两个smoke/正式原生阶段不重跑。科学解释与台账由Claude处理。

|正式口径|epoch|AP50:95 (%)|AP50 (%)|AP75 (%)|
|---|---:|---:|---:|---:|
|best|72|50.530116|70.381485|49.342073|
|last|92|50.460988|70.668813|49.672457|

|类别|best AP50:95 (%)|last AP50:95 (%)|
|---|---:|---:|
|overlap|56.027457|56.030257|
|porosity|12.847454|13.157539|
|slag|28.982229|28.827161|
|spatter|14.453002|14.567271|
|undercut|96.046276|95.664412|
|weld（合格焊缝）|94.824279|94.519291|

原train/best/last及三独立CPU validator实际RC0；1..92连续finite、checkpoint0..91/modelEMA/firstbest72/last92/patience20、正式349unique IDs/104700detections/12finiteCOCO/六类宏均值核验通过。这里是同验证集独立重载best/last，不是独立测试集，训练AP不替代正式AP。

原native train/best/last秒：10883.017709248932, 31.399319824995473, 31.812855938915163；smoke 45.02723814104684秒计入总 10991.25712315389秒<25200。CPU审计/保护/归档/等待不计native，内部report计时与allocated、整卡采样分列evidence。未测推理延迟/FPS/FLOPs等null+原因，不推测统计显著性。冻结COCO内部max_attempts默认8，实际失败/恢复事件见evidence；原生外层每stage仅1次，不据内部尝试声称独立重训重评或硬件因果。

机械归档 results/runs/rtdetr_vs_yolo26/KDS18_s42；inspect complete/errors-warnings空，catalog旧86条与duplicates不变，新增为87。Git console=head200/tail5000，完整原console服务器保留，权重/原预测/数据/env/凭据不提交。KDGF18 formal仅在本阶段正常push、官方父图/tree/blob原bytes、本地原件与同一issue正文/四强receipt验收后由唯一原core继续；最终CPU诊断、整项比较/保护guard/退出锁释放仍待，不能称96全交付。旧#74具体补包不含本次任何传输。

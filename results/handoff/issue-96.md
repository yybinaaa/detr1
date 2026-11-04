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


## KDGF18阶段正式结果（最终诊断与整项交付尚待）

KDGF18是fresh完整COCO R18学生加A6 best EMA查询蒸馏与三层编码器CWD特征蒸馏；feature_weight5/feature_tau1/logit_weight1/general_points300，small_boost默认1、原DISTILL_TEACHER没有该字段。无VFM/DSI/GAM，推理为原R18学生。seed42、1280stretch、physical/effective batch6、grad1、官方增强、完整1865train/349val六类、无resume。120max/100降LR/patience20；实际完成120轮、first global best104、last120，early_stopped=false。drop_last每轮310批/1860样本，不能称每轮取完1865。

运行冻结源 d6f30f8b359cc819859d5ef1e752a6ed63996b2a；独立发布克隆只fast-forward到 13704b54672b92b59207d6f7eaee3e28be9c34b3，其直接父为KDS18阶段c653，外部仅Claude七个台账文件且前后官方blob已核验，未更新运行源。学生COCO SHA3ba8、A6 teacher SHA48ae，实际455/464载入与9类别头新初始化、model/EMA、criterion loss_vfl1/matcher2/5/2、optimizer组及1280buffer均按原CPU证明。科学解释和台账由Claude处理。

|正式口径|epoch|AP50:95 (%)|AP50 (%)|AP75 (%)|
|---|---:|---:|---:|---:|
|best|104|51.000977|71.647187|50.342816|
|last|120|50.905360|71.686335|50.361337|

|类别|best AP50:95 (%)|last AP50:95 (%)|
|---|---:|---:|
|overlap|55.824417|54.605396|
|porosity|13.424481|13.538543|
|slag|28.656265|28.707398|
|spatter|16.768079|17.620657|
|undercut|95.939637|95.487156|
|weld（合格焊缝）|95.392985|95.473012|

原train/best/last与三独立CPU均实际RC0，1..120连续finite、checkpoint0..119、firstglobalbest104/last120、modelEMA、正式349unique IDs/104700detections/12finiteCOCO/六类宏均值及原seal通过。同验证集独立重载best/last，不是独立测试集；训练AP不替代正式AP。

原native train/best/last秒：14360.706173003884, 31.37218830198981, 31.37190844793804；smoke 45.01307500596158秒计入总 14468.463344759773秒<25200。CPU/保护/归档/等待不计native。原report内部train 14352.700709477067秒，allocated 10588.541015625MiB/reserved 12058.0MiB；整卡5秒采样各stage最大值 {'train': 13276.0, 'best': 2949.0, 'last': 2949.0}MiB，仅采样值不是连续峰值。每轮耗时在最终整项回报中仅按现有逐轮日志列出；未记录的字段为null并注明原因。推理延迟/FPS/FLOPs未测；冻结COCO默认max_attempts8，原实际失败/恢复事件见evidence，每native外层1次。

首末DISTILL原字段：{"DISTILL_first": {"loss_kd_feat": 112.69352, "loss_kd_cls": 2.86507, "loss_kd_box": 10.71937, "logged_step": 1}, "DISTILL_last": {"loss_kd_feat": 31.59334, "loss_kd_cls": 0.20127, "loss_kd_box": 2.93177, "logged_step": 37151}, "DISTILL_count": 744}。

机械归档 results/runs/rtdetr_vs_yolo26/KDGF18_s42；inspect complete/errors-warnings空，catalog旧87条及duplicates不变新增88。Git console=head200/tail5000，完整原console服务器保留，权重/rawpred/data/env/credentials不提交。KDS18原阶段不重跑；当前KDGF18阶段本地/官方/同一issue与四强ACK、原post_all_native guard/kernel、新CPU气孔诊断/最终比较/整项发布全包/最后guard与退出锁释放仍待，不能称整个96已交付。旧74具名补包不含在本次范围。

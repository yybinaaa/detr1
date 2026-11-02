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

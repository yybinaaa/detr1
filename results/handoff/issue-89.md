<!-- issue89_DQ18_phase_result -->
# Issue89：DQ18 阶段结果（其余适用阶段尚待）

DQ18 为 R18 完整COCO学生与官方增强、使用原A6正式best老师进行查询蒸馏；仅查询专用蒸馏点、general_points0按原配置执行，feature_weight0，无DSI/GAM；分类项使用已审核PR91逐点老师前景权重，未改变配方。seed42、1280 stretch、physical/effective batch6、grad1、完整1865train/349val六类、fresh COCO无resume，120轮上限/第100轮降LR/patience20；实际早停于62轮、first global best42、last62；patience20连续20轮未刷新，未到第100轮降LR。原drop_last每轮310批/1860样本，不冒称每轮取完1865。执行源码 0aea250a1d8f1f22b51caebaeac16b427d6a6aa2。实际R18 COCO匹配455/source464，模型state533键，原报告列明9个类别头键初始化，其余初始化/缓冲来源按原报告和模型协议保留，不套用R50的721/736。

|正式口径|epoch|AP50:95 (%)|AP50 (%)|AP75 (%)|
|---|---:|---:|---:|---:|
|best|42|50.023942|70.030730|49.443306|
|last|62|50.010781|70.722288|49.113329|

|类别|best AP50:95 (%)|last AP50:95 (%)|
|---|---:|---:|
|overlap|57.778357|56.363269|
|porosity|12.696083|13.026678|
|slag|28.100518|28.825591|
|spatter|13.622511|13.652624|
|undercut|93.808684|93.790151|
|weld（合格焊缝）|94.137497|94.406370|

原train/best/last均实际RC0；三原validate89_v1均因已证实DISTILL数字步数解析RC1保留，新validate89_v2独立CPU真实RC0/原失败强绑定并由原core消费ACK；1..62连续finite、model/EMA严格reload、firstbest42/last62、实际1280buffer、正式349unique IDs/12finite COCO/六类宏均值通过。表中是同验证集独立重载best/last，不冒充独立测试集或训练期AP。

原native train/best/last命令秒：6784.881265523145, 31.42079876596108, 31.82444667792879；smoke 40.54308736813255秒计入累计 6888.669598335167秒<25200。run_report内部计时、allocated峰值与各阶段整卡采样峰值单列于evidence，CPU审计/guard/下载/归档/等待不计入native。

冻结COCO评分器当前默认max_attempts8，原native环境无该覆盖；完整console失败事件/真实RC分布/最长连续失败/recovered见evidence，不把内部子尝试当外层独立重训或重评。无证据不确定硬件因果，不造FPS/FLOPs/时延。

归档 results/runs/rtdetr_vs_yolo26/DQ18_s42；inspect complete，errors/warnings空。catalog旧81条和duplicates不变，新增为82。Git console按head200/tail5000，完整原件服务器保留；权重/原预测不提交，实体未下载。科学解释与改进台账交Claude。

R18A/KDG18阶段已真实发布并适用验收通过，其旧原件和结果保持；DQ18三项原生阶段与CPU核验已完成；VD18/VDA6因官方DINO源码实际RC16按issue例外跳过，DINO身份/正式指标null+原因，无换源或独立重试。新distill_r18_errors CPU诊断、最终比较/全交付仍待。原core持queue/runner两锁等待本款正常push、官方原父链/tree/blob、本地原件、同一issue正文和四强回执后，才自行执行post-all-native保护核验并等待最终CPU诊断和全交付，不把本款完成说五项成功。


## 既往阶段（旧待办以最新一节为准）

<!-- issue89_VDA6_skip_result -->
# Issue89：VDA6 按原例外跳过

官方DINOv2源码唯一外层下载命令实际RC16/90.49953274894506秒，原日志 curl: (16) Error in the HTTP2 framing layer。没有源码包、源码提取、DINO权重下载或VFM forward；不把原curl参数--retry3当实际三次尝试。本项未运行smoke/train/best/last，native累计0秒，正式best/last AP、DINO源码和权重身份均null，原因保留在本项skip JSON及原下载receipt/log。遵循#89原下载失败例外，不换源、不额外独立重试、不改batch。未来#92的新获取授权仅用于#92。

本项状态skipped；没有训练输出可inspect，不创建complete run或catalog记录，catalog81条原bytes保持。原R18A/KDG18成功阶段不重跑；DQ18正式训练和最终CPU诊断/比较/全交付仍待原控制器继续。源码 0aea250a1d8f1f22b51caebaeac16b427d6a6aa2 冻结，科学解释留Claude。不称五组实验成功。

## 既往阶段（以最新事实覆盖旧待办）

<!-- issue89_VD18_skip_result -->
# Issue89：VD18 按原例外跳过

官方DINOv2源码唯一外层下载命令实际RC16/90.49953274894506秒，原日志 curl: (16) Error in the HTTP2 framing layer。没有源码包、源码提取、DINO权重下载或VFM forward；不把原curl参数--retry3当实际三次尝试。本项未运行smoke/train/best/last，native累计0秒，正式best/last AP、DINO源码和权重身份均null，原因保留在本项skip JSON及原下载receipt/log。遵循#89原下载失败例外，不换源、不额外独立重试、不改batch。未来#92的新获取授权仅用于#92。

本项状态skipped；没有训练输出可inspect，不创建complete run或catalog记录，catalog81条原bytes保持。原R18A/KDG18成功阶段不重跑；DQ18正式训练和最终CPU诊断/比较/全交付仍待原控制器继续。源码 0aea250a1d8f1f22b51caebaeac16b427d6a6aa2 冻结，科学解释留Claude。不称五组实验成功。

## 既往阶段（以最新事实覆盖旧待办）

<!-- issue89_KDG18_phase_result -->
# Issue89：KDG18 阶段结果（其余适用阶段尚待）

KDG18 为 R18 完整COCO学生与官方增强、使用原A6正式best老师进行查询蒸馏；KD-DETR通用300点与专用蒸馏点按原配置执行，feature_weight0，无DSI/GAM；分类项使用已审核PR91逐点老师前景权重，未改变配方。seed42、1280 stretch、physical/effective batch6、grad1、完整1865train/349val六类、fresh COCO无resume，120轮上限/第100轮降LR/patience20；实际完整120轮结束、未早停，first global best116、last120。原drop_last每轮310批/1860样本，不冒称每轮取完1865。执行源码 0aea250a1d8f1f22b51caebaeac16b427d6a6aa2。实际R18 COCO匹配455/source464，模型state533键，原报告列明9个类别头键初始化，其余初始化/缓冲来源按原报告和模型协议保留，不套用R50的721/736。

|正式口径|epoch|AP50:95 (%)|AP50 (%)|AP75 (%)|
|---|---:|---:|---:|---:|
|best|116|50.971005|71.610187|49.708260|
|last|120|50.916932|71.553255|49.293850|

|类别|best AP50:95 (%)|last AP50:95 (%)|
|---|---:|---:|
|overlap|56.282033|56.282364|
|porosity|13.366050|13.343252|
|slag|29.668915|29.513457|
|spatter|15.611866|15.538261|
|undercut|95.988939|96.033884|
|weld（合格焊缝）|94.908223|94.790373|

原train/best/last均实际RC0；三原validate89_v1均因已证实DISTILL数字步数解析RC1保留，新validate89_v2独立CPU真实RC0/原失败强绑定并由原core消费ACK；1..120连续finite、model/EMA严格reload、firstbest116/last120、实际1280buffer、正式349unique IDs/12finite COCO/六类宏均值通过。表中是同验证集独立重载best/last，不冒充独立测试集或训练期AP。

原native train/best/last命令秒：14154.020741340937, 31.34176590689458, 31.801311721093953；smoke 44.59511877899058秒计入累计 14261.758937747916秒<25200。run_report内部计时、allocated峰值与各阶段整卡采样峰值单列于evidence，CPU审计/guard/下载/归档/等待不计入native。

冻结COCO评分器当前默认max_attempts8，原native环境无该覆盖；完整console失败事件/真实RC分布/最长连续失败/recovered见evidence，不把内部子尝试当外层独立重训或重评。无证据不确定硬件因果，不造FPS/FLOPs/时延。

归档 results/runs/rtdetr_vs_yolo26/KDG18_s42；inspect complete，errors/warnings空。catalog旧80条和duplicates不变，新增为81。Git console按head200/tail5000，完整原件服务器保留；权重/原预测不提交，实体未下载。科学解释与改进台账交Claude。

R18A阶段已真实发布并适用验收通过，其旧原件和结果保持；DQ18仅原smoke已通过，正式阶段未开始；VD18/VDA6因官方DINO源码实际RC16按issue例外跳过，DINO身份/正式指标null+原因，无换源或独立重试。新distill_r18_errors CPU诊断、最终比较/全交付仍待。原core持queue/runner两锁等待本款正常push、官方原父链/tree/blob、本地原件、同一issue正文和四强回执后才下一正式实验，不把本款完成说五项成功。


## 既往R18A阶段（旧待办以最新一节为准）

# Issue89：R18A 阶段结果（其余适用阶段尚待）

R18A 为 R18 完整COCO学生与官方增强基线，本项无蒸馏老师/DSI/GAM。seed42、1280 stretch、physical/effective batch6、grad1、完整1865train/349val六类、fresh COCO无resume，120轮上限/第100轮降LR/patience20；实际完整120轮结束、未早停，first global best110、last120。原drop_last每轮310批/1860样本，不冒称每轮取完1865。执行源码 0aea250a1d8f1f22b51caebaeac16b427d6a6aa2。实际R18 COCO匹配455/source464，模型state533键，原报告列明9个类别头键初始化，其余初始化/缓冲来源按原报告和模型协议保留，不套用R50的721/736。

|正式口径|epoch|AP50:95 (%)|AP50 (%)|AP75 (%)|
|---|---:|---:|---:|---:|
|best|110|49.640455|69.278022|48.816514|
|last|120|49.511639|69.588934|48.527980|

|类别|best AP50:95 (%)|last AP50:95 (%)|
|---|---:|---:|
|overlap|54.614628|53.989959|
|porosity|12.999012|13.006939|
|slag|28.457259|28.153941|
|spatter|12.040922|12.502371|
|undercut|95.238705|95.214931|
|weld（合格焊缝）|94.492204|94.201691|

原train/best/last与三独立CPU validator均实际RC0；1..120连续finite、model/EMA严格reload、firstbest110/last120、实际1280buffer、正式349unique IDs/12finite COCO/六类宏均值通过。表中是同验证集独立重载best/last，不冒充独立测试集或训练期AP。

原native train/best/last命令秒：8051.184412037954, 31.335480882087722, 31.329592485912144；smoke 30.479136974085122秒计入累计 8144.328622380039秒<25200。run_report内部计时、allocated峰值与各阶段整卡采样峰值单列于evidence，CPU审计/guard/下载/归档/等待不计入native。

冻结COCO评分器当前默认max_attempts8，原native环境无该覆盖；完整console失败事件/真实RC分布/最长连续失败/recovered见evidence，不把内部子尝试当外层独立重训或重评。无证据不确定硬件因果，不造FPS/FLOPs/时延。

归档 results/runs/rtdetr_vs_yolo26/R18A_s42；inspect complete，errors/warnings空。catalog旧79条和duplicates不变，新增为80。Git console按head200/tail5000，完整原件服务器保留；权重/原预测不提交，实体未下载。科学解释与改进台账交Claude。

KDG18/DQ18仅各原smoke已通过，正式阶段未开始；VD18/VDA6因官方DINO源码实际RC16按issue例外跳过，DINO身份/正式指标null+原因，无换源或独立重试。新distill_r18_errors CPU诊断、最终比较/全交付仍待。原core持queue/runner两锁等待本款正常push、官方原父链/tree/blob、本地原件、同一issue正文和四强回执后才下一正式实验，不把本款完成说五项成功。

# Issue #146：老师与学生两侧查询组合事实回报

执行审核：直接执行。PR #145 已合并，六组均按seed42、R18、1280、batch6、120轮上限、lr_drop100、patience20、official增强串行完成；每组train、正式evaluate best、正式evaluate last真实退出码均为0。原生归档及六条recorder complete已核对。执行SOURCE：5e4c643c1c72975a77efe508b9bdf803b5c99031。科研判读与台账交Claude。

历史A6/SQ1/SQ9及其他运行、数据、权重只读；没有重训、重评旧运行，没有改配方、环境或执行源码。监控连接和结果交接曾中断/延迟，恢复后直接核对原生完成回执；未重启成功阶段。

## CPU检查与GPU冒烟

原生checks实际退出0：349项，348实际通过，1项可选外部DINOv2源码pin跳过；本issue不用DINOv2。query_factorial12项、R18静态查询11项、蒸馏51项实际运行，墙钟80.599982秒。

两组指定冒烟均seed42、2轮、lr_drop1、40训练批、20验证图，只检查、不归档。

|冒烟运行|墙钟秒|退出码|loss_kd_cls最小值|loss_kd_box最小值|allocated MiB|reserved MiB|
|---|---:|---:|---:|---:|---:|---:|
|KDG18-SQ1TS_s42|42.794850|0|2.786460|6.876030|10590.052734|12060.000000|

~~~json
{"COCO_WEIGHT_LOAD": {"matched_keys": 455, "source_keys": 464, "model_keys": 534, "reinitialized_keys": ["decoder.denoising_class_embed.weight", "decoder.enc_score_head.weight", "decoder.enc_score_head.bias", "decoder.dec_score_head.0.weight", "decoder.dec_score_head.0.bias", "decoder.dec_score_head.1.weight", "decoder.dec_score_head.1.bias", "decoder.dec_score_head.2.weight", "decoder.dec_score_head.2.bias", "decoder.static_query.embed.weight"]}, "DISTILL_TEACHER": [{"teacher": "SQ1", "path": "/home/seu/Desktop/detr/outputs/rtdetr_vs_yolo26/SQ1_s42/best.pth", "sha256": "15dddcefc3a55068de8190581fbebcbd2d4289b977dd936c14fd4195b747b55e", "epoch": 47, "best_ap": 0.5074476297157502, "parameters": 42816102, "feature_weight": 0.0, "feature_tau": 1.0, "logit_weight": 1.0, "general_points": 300, "student_query_content": "static", "teacher_query_content": "static"}]}
~~~

|KDG18-SQ9TS_s42|44.777144|0|3.354740|7.640760|10590.015137|12060.000000|

~~~json
{"COCO_WEIGHT_LOAD": {"matched_keys": 455, "source_keys": 464, "model_keys": 534, "reinitialized_keys": ["decoder.denoising_class_embed.weight", "decoder.enc_score_head.weight", "decoder.enc_score_head.bias", "decoder.dec_score_head.0.weight", "decoder.dec_score_head.0.bias", "decoder.dec_score_head.1.weight", "decoder.dec_score_head.1.bias", "decoder.dec_score_head.2.weight", "decoder.dec_score_head.2.bias", "decoder.static_query.embed.weight"]}, "DISTILL_TEACHER": [{"teacher": "SQ9", "path": "/home/seu/Desktop/detr/outputs/rtdetr_vs_yolo26/SQ9_s42/best.pth", "sha256": "ca8ed51057be6fc04cfe2c224659ebbaf68d5dd58d60995325bdf52e6f0d8847", "epoch": 65, "best_ap": 0.503013187253574, "parameters": 42816102, "feature_weight": 0.0, "feature_tau": 1.0, "logit_weight": 1.0, "general_points": 300, "student_query_content": "static", "teacher_query_content": "static"}]}
~~~

两组教师分别SQ1/SQ9，固定SHA正确；学生、教师query_content均static。COCO加载455/464/534，fresh键仅比普通R18多decoder.static_query.embed.weight；两项蒸馏损失有限正数，评分器失败0。

## 正式best/last指标

以下是正式eval的0–1比例乘100，weld为合格焊缝。best是在同一349张验证集上选取的轮次；last为停止轮，不混用、重选或把训练期AP替换成正式AP。

|运行|权重|AP50:95|AP50|AP75|overlap|porosity|slag|spatter|undercut|weld|best轮|停止轮|
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|[SQ9-R18_s42](../runs/rtdetr_vs_yolo26/SQ9-R18_s42/eval/best_metrics.json)|best|49.630568|69.390919|49.124133|56.548009|13.085510|28.087354|12.409058|93.444987|94.208492|81|101|
|[SQ9-R18_s42](../runs/rtdetr_vs_yolo26/SQ9-R18_s42/eval/last_metrics.json)|last|49.475531|69.379577|49.176842|54.436515|13.450135|28.631098|12.602287|94.006938|93.726214|81|101|
|[KDG18-SQ9_s42](../runs/rtdetr_vs_yolo26/KDG18-SQ9_s42/eval/best_metrics.json)|best|50.761940|70.663028|49.114969|57.814949|13.160497|28.540824|15.280073|95.349234|94.426063|62|82|
|[KDG18-SQ9_s42](../runs/rtdetr_vs_yolo26/KDG18-SQ9_s42/eval/last_metrics.json)|last|50.590759|70.901087|49.246333|56.256492|13.325738|28.543228|15.248322|95.614101|94.556674|62|82|
|[KDG18-SQ1T_s42](../runs/rtdetr_vs_yolo26/KDG18-SQ1T_s42/eval/best_metrics.json)|best|50.392946|70.446323|48.810990|56.289699|13.579705|29.430198|14.206415|94.643221|94.208437|104|120|
|[KDG18-SQ1T_s42](../runs/rtdetr_vs_yolo26/KDG18-SQ1T_s42/eval/last_metrics.json)|last|50.339964|70.620235|49.253067|56.480072|13.765309|29.471309|13.968966|94.635090|93.719037|104|120|
|[KDG18-SQ1TS_s42](../runs/rtdetr_vs_yolo26/KDG18-SQ1TS_s42/eval/best_metrics.json)|best|50.562866|70.726630|49.439180|56.318770|13.374557|28.564648|15.694629|95.018789|94.405802|84|104|
|[KDG18-SQ1TS_s42](../runs/rtdetr_vs_yolo26/KDG18-SQ1TS_s42/eval/last_metrics.json)|last|50.120735|70.422919|48.094690|53.758713|13.588970|28.735802|15.351951|94.622670|94.666302|84|104|
|[KDG18-SQ9T_s42](../runs/rtdetr_vs_yolo26/KDG18-SQ9T_s42/eval/best_metrics.json)|best|50.064614|70.467974|48.627675|55.191869|13.197980|29.341166|14.149470|94.156173|94.351023|80|100|
|[KDG18-SQ9T_s42](../runs/rtdetr_vs_yolo26/KDG18-SQ9T_s42/eval/last_metrics.json)|last|49.965949|70.421702|48.203043|54.289523|13.586244|29.285018|13.776513|94.502783|94.355613|80|100|
|[KDG18-SQ9TS_s42](../runs/rtdetr_vs_yolo26/KDG18-SQ9TS_s42/eval/best_metrics.json)|best|50.756985|71.499321|49.940885|57.634307|13.236906|28.529711|15.852253|95.490084|93.798646|65|85|
|[KDG18-SQ9TS_s42](../runs/rtdetr_vs_yolo26/KDG18-SQ9TS_s42/eval/last_metrics.json)|last|50.640980|71.505342|50.254330|56.946639|13.576284|28.478449|15.595284|95.071952|94.177270|65|85|

## 实测耗时与显存

墙钟来自各阶段原生退出回执，报告秒和平均秒/轮来自run_report；allocated/reserved是框架峰值，整卡样本峰每5秒采样，口径分别列示。

|运行|早停|墙钟秒|报告秒|秒/轮|allocated MiB|reserved MiB|整卡样本峰 MiB|scorer失败|
|---|---|---:|---:|---:|---:|---:|---:|---:|
|SQ9-R18_s42|是|6713.448370|6706.085111|66.396882|7296.522461|8418.000000|9339.000000|0|
|KDG18-SQ9_s42|是|9680.838867|9673.371908|117.967950|10588.442871|12060.000000|12983.000000|0|
|KDG18-SQ1T_s42|否|14150.424326|14142.771575|117.856430|10588.833984|12062.000000|12985.000000|0|
|KDG18-SQ1TS_s42|是|12273.726661|12265.993428|117.942244|10589.242676|12060.000000|12983.000000|0|
|KDG18-SQ9T_s42|是|11792.836878|11785.195693|117.851957|10588.833984|12062.000000|12985.000000|0|
|KDG18-SQ9TS_s42|是|10041.545485|10033.593382|118.042275|10588.735352|12060.000000|12983.000000|0|

所有训练实际墙钟均低于19800秒预算。三阶段真实退出均0，未发生控制器强停；本issue未要求内核查询，本次未查询。FPS、FLOPs和推理延迟未测。

## 原始权重、磁盘与CPU证据

sha256sum原始stdout：

~~~text
48ae4d391d07ddeb10473d606b721481ddab917df4c8894975e9a29eb7308c28  /home/seu/Desktop/detr/outputs/rtdetr_vs_yolo26/A6_s42/best.pth
15dddcefc3a55068de8190581fbebcbd2d4289b977dd936c14fd4195b747b55e  /home/seu/Desktop/detr/outputs/rtdetr_vs_yolo26/SQ1_s42/best.pth
ca8ed51057be6fc04cfe2c224659ebbaf68d5dd58d60995325bdf52e6f0d8847  /home/seu/Desktop/detr/outputs/rtdetr_vs_yolo26/SQ9_s42/best.pth
3ba8b5c909c9a1c4f21e96d0a7251ab1a485093955ca327d0061fef8d33c66f0  /home/seu/Desktop/detr/weights/rtdetr_r18vd_dec3_6x_coco.pth
~~~

开跑前df -h原始输出：

~~~text
文件系统        大小  已用  可用 已用% 挂载点
/dev/nvme0n1p2  1.8T  1.4T  363G   80% /
~~~

实际CPUS：0,1,2,3,4,5,6,7,8,9,10,11,12,13,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31，排除CPU14及同核15。taskset原始输出只遮去进程号：

~~~text
pid [进程号已省略] 的当前亲和力列表：0-13,16-31
~~~

冻结split清单SHA：87d1a8d99b37c8434e09c168067c674d17db9ab4c0488b6ac79f535d838d80a5。完整split指纹、权重/正式证明SHA、COCO/教师行、原生命令及精确指标见[事实JSON](issue-146-facts.json)。

## 命令、归档和交接

执行环境DETR_ROOT=/home/seu/Desktop/detr、AUTOGIT=0、AUTOGIT_PUSH=0；既有venv、taskset CPU列表。先run.sh checks及两组指定冒烟；正式顺序SQ9-R18→KDG18-SQ9→KDG18-SQ1T→KDG18-SQ1TS→KDG18-SQ9T→KDG18-SQ9TS，每组seed42训练后evaluate --weights best及last。未在原训练目录运行任何Git命令，原Git元数据和14,386历史输入/源码保护通过。

六组在固定执行SOURCE的独立worktree用原生scripts/autogit.py publish归档至results/runs/rtdetr_vs_yolo26/<运行>/；manifest code_commit均为真实执行SOURCE。六条research_index/records/<运行>.json均complete，catalog已更新。各组必需best/last指标、metrics.jsonl、run_report、config、comparison_run与console齐全；不提交权重、原始预测、数据、环境、凭据或私有运维审计。

具体正常push提交与独立GitHub commit/tree/blob回读核验在交付评论说明；执行SOURCE和结果发布提交分别记录。原始历史归档保持只读，科研判读和improvement ledger由Claude完成。

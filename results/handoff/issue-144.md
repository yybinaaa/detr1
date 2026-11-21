# Issue #144：SQ1、SQ1-R18补种子事实回报

执行审核：直接执行。按issue具名例外给SQ1、SQ1-R18各补seed43/44；四组train及各自原生best/last正式评估均真实退出0，原生归档与四条recorder complete核对完成。科研判读和台账更新交Claude。

执行SOURCE：5e70700938955eac43c6965b3f26565020e3c2e4。1280、batch6、120轮上限、lr_drop100、patience20、official增强、静态查询replace、无蒸馏。原seed42、A6/R18A/KDG18既有结果只读，不重训、不重评；未改训练源码、环境或配方。

CPU checks实际退出0：337项，336通过，1项可选外部DINOv2源码pin跳过。相关R18静态查询11项等实际通过；原生墙钟68.589822秒。按issue明确不做额外冒烟。

## 权重、磁盘及CPU原始证据

以下直接读取sha256sum原始stdout，修正启动评论多写一个1的转写错误；实际权重与预检始终一致。

~~~text
dfaafa5a3d29958a360c35f1fad553a6f287bfae9967e8ee007e65cff21ddf45  /home/seu/Desktop/detr/weights/rtdetr_r50vd_coco.pth
3ba8b5c909c9a1c4f21e96d0a7251ab1a485093955ca327d0061fef8d33c66f0  /home/seu/Desktop/detr/weights/rtdetr_r18vd_dec3_6x_coco.pth
~~~

开跑前df -h原始输出：

~~~text
文件系统        大小  已用  可用 已用% 挂载点
/dev/nvme0n1p2  1.8T  1.4T  391G   78% /
~~~

实际CPUS：0,1,2,3,4,5,6,7,8,9,10,11,12,13,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31，排除CPU14及同核15。taskset原始输出仅省略机器进程号：

~~~text
pid [进程号已省略] 的当前亲和力列表：0-13,16-31
~~~

四个正式输出及同名console事先不存在；冻结split清单SHA：87d1a8d99b37c8434e09c168067c674d17db9ab4c0488b6ac79f535d838d80a5。原训练目录不执行任何Git命令，以原Git元数据集合/stat/SHA与历史输入保护核对，首尾未变。

## 正式best与last指标

下表全部为正式eval指标的0–1原值乘100，六类中weld为合格焊缝。best是在同一349张验证图上选出的轮次，不能作独立测试集；last固定为停止轮。保留正式best/last与训练期指标各自原值，不按正式AP重新选权重。包括要求的12个运行，另列KDG18三个描述性对照。

|运行|口径|AP50:95|AP50|AP75|overlap|porosity|slag|spatter|undercut|weld|best轮|停止轮|
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|[SQ1_s43](../runs/rtdetr_vs_yolo26/SQ1_s43/eval/best_metrics.json)|best|49.999291|70.063367|49.092699|55.841573|13.157631|28.914244|14.227380|93.187356|94.667559|59|79|
|[SQ1_s43](../runs/rtdetr_vs_yolo26/SQ1_s43/eval/last_metrics.json)|last|50.297611|70.940568|48.868034|55.306598|13.695074|28.455383|15.131459|94.363456|94.833694|59|79|
|[SQ1_s44](../runs/rtdetr_vs_yolo26/SQ1_s44/eval/best_metrics.json)|best|50.450862|71.116683|49.401416|56.684013|13.947591|28.977780|14.393049|94.446245|94.256492|58|78|
|[SQ1_s44](../runs/rtdetr_vs_yolo26/SQ1_s44/eval/last_metrics.json)|last|50.466468|71.627196|49.455036|56.035342|14.065454|28.940078|14.487904|95.022200|94.247831|58|78|
|[SQ1-R18_s43](../runs/rtdetr_vs_yolo26/SQ1-R18_s43/eval/best_metrics.json)|best|49.791434|69.256502|49.255026|56.754857|12.819726|27.994358|12.540285|94.899760|93.739619|99|119|
|[SQ1-R18_s43](../runs/rtdetr_vs_yolo26/SQ1-R18_s43/eval/last_metrics.json)|last|49.596406|69.215415|48.247936|55.552883|12.594854|27.751674|12.391227|94.958097|94.329700|99|119|
|[SQ1-R18_s44](../runs/rtdetr_vs_yolo26/SQ1-R18_s44/eval/best_metrics.json)|best|50.143391|70.421806|49.907384|55.635963|13.305176|28.071985|14.566548|95.351338|93.929336|110|120|
|[SQ1-R18_s44](../runs/rtdetr_vs_yolo26/SQ1-R18_s44/eval/last_metrics.json)|last|49.962397|70.141158|49.704975|55.377528|13.464912|28.078369|13.584597|95.319749|93.949230|110|120|
|[A6_s42](../runs/rtdetr_vs_yolo26/A6_s42/eval/best_metrics.json)|best|49.713577|71.106349|47.155754|51.223310|14.779020|28.316434|13.350316|94.634433|95.977948|59|120|
|[A6_s42](../runs/rtdetr_vs_yolo26/A6_s42/eval/last_metrics.json)|last|48.721040|70.436593|45.001460|46.609820|14.533662|26.589730|14.136022|95.093352|95.363655|59|120|
|[A6_s43](../rtdetr_vs_yolo26_2026-10-06/runs/A6_s43/eval/best_metrics.json)|best|50.167401|70.559034|49.077538|53.794732|13.560050|28.704962|15.694218|94.582068|94.668379|76|120|
|[A6_s43](../rtdetr_vs_yolo26_2026-10-06/runs/A6_s43/eval/last_metrics.json)|last|49.383617|70.303561|47.764354|50.128048|13.346022|28.264841|15.138140|94.772700|94.651948|76|120|
|[A6_s44](../rtdetr_vs_yolo26_2026-10-06/runs/A6_s44/eval/best_metrics.json)|best|50.220358|70.166839|49.722970|55.608885|13.277351|28.496305|14.467879|94.843560|94.628165|114|120|
|[A6_s44](../rtdetr_vs_yolo26_2026-10-06/runs/A6_s44/eval/last_metrics.json)|last|49.978777|70.084548|49.530813|54.394038|13.359158|28.350729|14.243655|94.982594|94.542489|114|120|
|[R18A_s42](../runs/rtdetr_vs_yolo26/R18A_s42/eval/best_metrics.json)|best|49.640455|69.278022|48.816514|54.614628|12.999012|28.457259|12.040922|95.238705|94.492204|110|120|
|[R18A_s42](../runs/rtdetr_vs_yolo26/R18A_s42/eval/last_metrics.json)|last|49.511639|69.588934|48.527980|53.989959|13.006939|28.153941|12.502371|95.214931|94.201691|110|120|
|[R18A_s43](../runs/rtdetr_vs_yolo26/R18A_s43/eval/best_metrics.json)|best|49.785047|70.438610|48.966997|55.559103|13.095517|28.130592|12.945532|94.897968|94.081571|105|120|
|[R18A_s43](../runs/rtdetr_vs_yolo26/R18A_s43/eval/last_metrics.json)|last|49.365925|69.902490|48.313004|54.175211|12.953035|27.836450|12.427066|94.497716|94.306070|105|120|
|[R18A_s44](../runs/rtdetr_vs_yolo26/R18A_s44/eval/best_metrics.json)|best|49.499508|69.403929|48.321643|55.241448|13.159725|28.118490|11.393631|94.512378|94.571374|88|108|
|[R18A_s44](../runs/rtdetr_vs_yolo26/R18A_s44/eval/last_metrics.json)|last|49.320047|68.883409|47.661359|53.987364|13.109792|27.956890|10.869893|95.411420|94.584919|88|108|
|[KDG18_s42](../runs/rtdetr_vs_yolo26/KDG18_s42/eval/best_metrics.json)|best|50.971005|71.610187|49.708260|56.282033|13.366050|29.668915|15.611866|95.988939|94.908223|116|120|
|[KDG18_s42](../runs/rtdetr_vs_yolo26/KDG18_s42/eval/last_metrics.json)|last|50.916932|71.553255|49.293850|56.282364|13.343252|29.513457|15.538261|96.033884|94.790373|116|120|
|[KDG18_s43](../runs/rtdetr_vs_yolo26/KDG18_s43/eval/best_metrics.json)|best|50.238807|70.447893|49.259059|55.797544|13.421185|28.810511|13.917743|95.384178|94.101682|109|120|
|[KDG18_s43](../runs/rtdetr_vs_yolo26/KDG18_s43/eval/last_metrics.json)|last|50.029049|70.503661|48.593653|54.094998|13.570421|29.026306|13.698619|95.479706|94.304242|109|120|
|[KDG18_s44](../runs/rtdetr_vs_yolo26/KDG18_s44/eval/best_metrics.json)|best|50.529364|70.562910|49.677376|55.277727|13.200149|29.059712|15.023452|95.636803|94.978342|87|107|
|[KDG18_s44](../runs/rtdetr_vs_yolo26/KDG18_s44/eval/last_metrics.json)|last|50.401068|70.057650|49.032867|54.167618|13.370667|28.633623|15.048060|95.997920|95.188518|87|107|
|[SQ1_s42](../runs/rtdetr_vs_yolo26/SQ1_s42/eval/best_metrics.json)|best|50.660494|71.313993|50.543321|55.458704|14.028666|29.566391|16.108665|94.409196|94.391341|48|68|
|[SQ1_s42](../runs/rtdetr_vs_yolo26/SQ1_s42/eval/last_metrics.json)|last|50.557456|71.539036|49.403033|54.487898|14.145025|29.591547|16.303293|94.192051|94.624923|48|68|
|[SQ1-R18_s42](../runs/rtdetr_vs_yolo26/SQ1-R18_s42/eval/best_metrics.json)|best|50.248532|70.438746|49.116204|56.150078|12.958914|28.928183|14.299315|94.696551|94.458148|97|117|
|[SQ1-R18_s42](../runs/rtdetr_vs_yolo26/SQ1-R18_s42/eval/last_metrics.json)|last|49.785856|70.049083|48.135194|54.744328|13.117591|28.365566|13.155488|94.808605|94.523561|97|117|

## 耗时与显存

新四组墙钟来自真实阶段退出回执；报告秒/记录轮数为平均每轮耗时。历史运行仅列原run_report中的实测字段，未记录的墙钟不补造。allocated/reserved为框架峰值，整卡样本峰为5秒采样。

|运行|早停|墙钟秒|报告秒|秒/轮|allocated MiB|reserved MiB|整卡样本峰 MiB|
|---|---|---:|---:|---:|---:|---:|---:|
|SQ1_s43|是|10189.719130|10182.412820|128.891302|16720.635742|17838.000000|18774.000000|
|SQ1_s44|是|10074.264554|10066.880626|129.062572|16726.583008|17876.000000|18815.000000|
|SQ1-R18_s43|是|7920.102568|7912.848435|66.494525|7296.616211|8412.000000|9348.000000|
|SQ1-R18_s44|否|7970.736065|7963.068240|66.358902|7296.868652|8418.000000|9339.000000|
|A6_s42|否|未记录|15974.054737|133.117123|16718.883789|17854.000000|未记录|
|A6_s43|否|未记录|15981.982208|133.183185|16719.454102|17816.000000|未记录|
|A6_s44|否|未记录|15943.763912|132.864699|16724.152832|17836.000000|未记录|
|R18A_s42|否|未记录|8043.168091|67.026401|7295.922852|8416.000000|未记录|
|R18A_s43|否|未记录|7944.367171|66.203060|7295.696777|8416.000000|未记录|
|R18A_s44|是|未记录|7198.425608|66.652089|7294.963379|8376.000000|未记录|
|KDG18_s42|否|未记录|14145.536488|117.879471|10588.540527|12058.000000|未记录|
|KDG18_s43|否|未记录|14172.321304|118.102678|10588.541992|12058.000000|未记录|
|KDG18_s44|是|未记录|12650.682939|118.230682|10584.364258|12028.000000|未记录|
|SQ1_s42|是|未记录|8828.084317|129.824769|16720.636230|17838.000000|未记录|
|SQ1-R18_s42|是|未记录|7772.477315|66.431430|7296.501465|8418.000000|未记录|

新四组均未达到18000秒，无超时、OOM、非零退出或scorer失败事件。监控连接恢复后确认原队列已经完成；归档交接发生延误，未中断或重启训练。按本issue不查询内核日志。

## COCO_WEIGHT_LOAD逐字段核对

- SQ1：新seed43、44均与该实验seed42归档完全一致，含decoder.static_query.embed.weight。

~~~json
{"matched_keys": 721, "source_keys": 736, "model_keys": 737, "reinitialized_keys": ["decoder.denoising_class_embed.weight", "decoder.enc_score_head.weight", "decoder.enc_score_head.bias", "decoder.dec_score_head.0.weight", "decoder.dec_score_head.0.bias", "decoder.dec_score_head.1.weight", "decoder.dec_score_head.1.bias", "decoder.dec_score_head.2.weight", "decoder.dec_score_head.2.bias", "decoder.dec_score_head.3.weight", "decoder.dec_score_head.3.bias", "decoder.dec_score_head.4.weight", "decoder.dec_score_head.4.bias", "decoder.dec_score_head.5.weight", "decoder.dec_score_head.5.bias", "decoder.static_query.embed.weight"]}
~~~

- SQ1-R18：新seed43、44均与该实验seed42归档完全一致，含decoder.static_query.embed.weight。

~~~json
{"matched_keys": 455, "source_keys": 464, "model_keys": 534, "reinitialized_keys": ["decoder.denoising_class_embed.weight", "decoder.enc_score_head.weight", "decoder.enc_score_head.bias", "decoder.dec_score_head.0.weight", "decoder.dec_score_head.0.bias", "decoder.dec_score_head.1.weight", "decoder.dec_score_head.1.bias", "decoder.dec_score_head.2.weight", "decoder.dec_score_head.2.bias", "decoder.static_query.embed.weight"]}
~~~

## 多种子机械算术（不作科研判读）

|实验|对照|口径|s42差pp|s43差pp|s44差pp|配对均值pp|样本标准差pp|
|---|---|---|---:|---:|---:|---:|---:|
|SQ1|A6|best|0.946917|-0.168111|0.230504|0.336437|0.565012|
|SQ1|A6|last|1.836416|0.913994|0.487691|1.079367|0.689403|
|SQ1-R18|R18A|best|0.608076|0.006387|0.643883|0.419449|0.358170|
|SQ1-R18|R18A|last|0.274218|0.230481|0.642351|0.382350|0.226227|

三种子均值/样本标准差，以及SQ1-R18相对KDG18、A6的均值差，完整原值见[事实JSON](issue-144-facts.json)。A6为120轮无早停，SQ1为patience20；按issue规定主比较best，last单独列示，不改变协议。

## 原生命令与归档核对

实际命令：bash rtdetr_vs_yolo26/run.sh checks；按SQ1_s43→SQ1_s44→SQ1-R18_s43→SQ1-R18_s44顺序原生train，每组成功后evaluate --weights best及last。执行设DETR_ROOT、AUTOGIT=0、AUTOGIT_PUSH=0；结果在固定SOURCE的独立worktree用scripts/autogit.py publish原生归档。

四组results/runs/rtdetr_vs_yolo26/<运行>/均含指标、日志、配置与autogit_manifest，四份manifest code_commit为真实执行SOURCE。四条research_index/records/<运行>.json均complete，catalog已更新。只提交本任务归档、派生索引和事实文档，不提交权重、原始预测、数据、环境或运维凭据。

正常push和独立GitHub commit/tree/blob读回证明、具体提交哈希见交付评论；未由Codex更新改进台账或作有效/无效结论。

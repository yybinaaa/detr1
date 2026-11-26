# Issue #158 部分执行交接

# #158：漏检、解码与条件续训实测（部分交付）

运行源码 3286e5ca8d53e065a40203458b78691bca16fd42（PR #159）。A、B、三项D判定均RC0；C155/C156导入SciPy即退出，尚无重放结果，**本任务未完成，不能称全部验证通过**。修复请求见[原issue](https://github.com/yybinaaa/detr1/issues/158#issuecomment-7168749101)。历史155/156和本次首次失败均保留。

## A：逐目标得失

原正式best AP50:95=50.97100451%，B0=50.50553556%，G2=50.63457207%。三份既有trace可用，无新增前向。自身工作点与原模型两折留出冻结截点分别统计，D只使用后者。

|原模型冻结截点|B0丢失/找回|G2丢失/找回|共同丢失|
|---|---:|---:|---:|
|porosity|37/26|43/23|24|
|spatter|4/4|5/6|4|

共同丢失24+4，交并28/61=45.901639%未达50%。[漏检表](tables/missed_targets.csv)、[原生得失](native/A/transitions.json)、[原因计数](native/A/loss_causes.json)、[代表案例索引](representative_cases_index.json)。完整targets.jsonl与图片留服务器。G2 trace有2个舍入边界不确定项；missing_evidence原样保留。raw_eligible_not_published不能单独定位top-K根因，编码器覆盖仅描述，解释边界见native/A/summary.json的cause_scope。

## B：原s42同一INT8引擎的独占配对测速

原500图EntropyCalibrator2引擎SHA1954528c229b208619b4ee26659f489d8c0647396d6d3dd8b5b85ed52386a578。每对4轮AB/BA、349图，每臂1396条样本；50次warmup及每臂整套热身不计。端到端包含读取/解码/预处理/推理/后处理；独立工件验收待有标签非重叠工件。

|解码|默认→候选E2E P95(ms)|P95变化|AP变化(pp)|飞溅召回变化(pp)|全部门槛|
|---|---:|---:|---:|---:|---|
|cv2_reduced2|148.886→62.937|-57.728%|+0.085099|-2.307692|未通过|
|pil_draft|145.576→82.480|-43.342%|+0.165010|-1.538462|未通过|

cv2_reduced2的slag/spatter未过实际FP/图门，spatter召回也低于-1pp；pil_draft的spatter同样未过召回和实际FP/图门。均未成为可用候选，不能仅据速度/AP宣布符合条件。两次default AP精确相同，与原151归档差0。[部署表](tables/deployment.csv)、[四类召回与实际误检](tables/critical_recall.csv)、[分阶段P50/P95](tables/latency_stages.csv)。

## C：启动错误与修复需求

两次native RC1均在from scipy.optimize import linear_sum_assignment模块导入时退出，无summary，**不是已完成的科学逐序失败**。[ORT状态表](tables/ort_replay.csv)和[命令](checks/commands.json)保留首次RC/耗时/日志。原量化环境ORT GPU1.18.0无SciPy；CPU环境ORT1.15.1/SciPy1.11.4，不能切环境冒充原配置。未安装包、改容差、重排预测或覆写旧证据。

另C155源码把执行包装回执SHA d6775308...误用于原始replay.json。服务器与既有Git原始回执均SHA ec3517768a35881b37a164b93487db3f7dbfb8590f3ac40fdfb04928a776dd01、87493字节且JSON相同，包装回执SHA也正确。需修复类型绑定，不改历史scope，[实核](checks/c155_scope_contract.json)。待Claude关联修复PR合并，仅续缺失C155/C156，A/B和历史成功阶段不重跑。

## D、验证和资源

b0/g2/candidate原生命令均RC0/eligible=false；父门不通过，0组新训练、0个新引擎，低学习率是否值得跟进没有本轮训练证据。无新增run，recorder inspect/catalog不适用；诊断用自身manifest核验。

本机52项CPU单测（27+25）0跳过、14组原生decoder CPU前反向、Python/Bash语法通过，不将开发端81项计作本机实测。A耗时13.889秒，B耗时554.189秒；B整卡已用显存5秒采样峰值1068MiB（含桌面基线）。450输入执行前后全文SHA一致；旧155/156及旧源码/发布检出保护通过。主控因C缺失返回1，scope_complete=false。权重、引擎、NPZ、完整预测、逐帧延迟留服务器，轻量输入/输出清单随档；代码与归档提交分别留源。科研结论由Claude按原issue复核。


原生归档提交 d8373b140ca5219c6be24320cf31f4739ca59aa3。任务未完成，C等待关联实现修复；A/B/D与历史155/156成功阶段不重跑。


## 2026-11-26 C续跑最终交付

C155/C156已按ea13ce36修复完成，完整回执均科学RC1；严格0/60和1/18，匹配后固定工作点GT命中集合不变，详见[完整交接](issue-158-completion.md)。原部分交付及首次错误原文保留。新原生归档提交 fabaa5438d9956856ffcecc41dba1c685619302a。本单全部要求的执行范围完成，但不称所有验证通过；保留issue开放供Claude判读，继续原半小时训练/GitHub监控。

# Issue #49：G3 seed 42 结果

## 评估与执行

评估结论：有建议但已执行。原参数新训练、独立完整 COCO 初始化；60轮训练及 best/last 两次正式重载评估均 RC0 且验证通过。

执行代码：`45f39fdc5d0f8053743622d1fe6e6eced969982f`；实验源码基线：`45f39fdc5d0f8053743622d1fe6e6eced969982f`。归档提交另列于来源文件和 issue 回报。

```bash
export DETR_ROOT=/home/seu/Desktop/detr AUTOGIT=0 AUTOGIT_PUSH=0 PYTHONUNBUFFERED=1 GIT_OPTIONAL_LOCKS=0
export DFINE_VENV=$DETR_ROOT/.code_sync/issue30_20261010/.venv_dfine
export DFINE_PYTHON=$DFINE_VENV/bin/python
cd /tmp/detr1_issue_diag3
bash dfine_weld/run.sh train G3 --seed 42
bash dfine_weld/run.sh evaluate G3 --seed 42 --weights best
bash dfine_weld/run.sh evaluate G3 --seed 42 --weights last
```

监督脚本逐阶段执行上述原命令，核验通过后才继续；独立会话及原队列 flock 防止重复启动。

## 正式比较（百分数；best 为主，last 为对照）

|实验|权重|best轮次|AP50:95|AP50|AP75|
|---|---|---:|---:|---:|---:|
|G3|best|37|49.646026|69.745133|48.929141|
|G3|last|37|48.492760|68.126823|46.723894|
|D3|best|40|49.413117|69.044567|47.735116|
|D3|last|40|48.665915|68.420917|46.667541|
|G1|best|42|48.915195|68.887885|47.560488|
|G1|last|42|48.230442|68.571550|45.966467|
|G2|best|33|49.714431|69.961415|47.830203|
|G2|last|33|48.880610|68.861281|46.680419|
|A6|best|59|49.713577|71.106349|47.155754|
|A6|last|59|48.721040|70.436593|45.001460|

|实验|训练秒|allocated峰值MiB|显存来源|
|---|---:|---:|---|
|G3|6846.355|15344.000|native console max mem|
|D3|6831.867|15344.000|native console max mem|
|G1|6838.044|15344.000|native console max mem|
|G2|6826.267|15344.000|native console max mem|
|A6|15974.055|16718.884|run_report.peak_allocated_mib|

|实验|权重|overlap|porosity|slag|spatter|undercut|weld|
|---|---|---:|---:|---:|---:|---:|---:|
|G3|best|50.752781|14.196019|28.846333|13.480743|94.831872|95.768410|
|G3|last|48.081697|13.952339|27.479178|10.887684|95.064007|95.491657|
|D3|best|52.312473|14.378275|29.590819|10.522306|94.509708|95.165121|
|D3|last|49.055633|14.221161|28.670361|10.514203|94.221757|95.312375|
|G1|best|52.629849|13.792956|28.481447|10.374923|93.840275|94.371722|
|G1|last|49.467372|13.993348|27.804841|9.948228|93.636429|94.532434|
|G2|best|54.650999|14.136923|28.780225|11.829933|94.146559|94.741948|
|G2|last|50.907490|14.714039|28.727743|9.477688|94.766132|94.690567|
|A6|best|51.223310|14.779020|28.316434|13.350316|94.634433|95.977948|
|A6|last|46.609820|14.533662|26.589730|14.136022|95.093352|95.363655|

`weld`为合格焊缝，`undercut`为咬边。完整精确比例值见 CSV/JSON。

## 损失参数

实际构建：DFINECriterion，loss_ddf=0.5，distill_temperature=5；具体文件及SHA见JSON。

## 第40/54/60轮训练验证AP

|轮次（从1计数）|AP50:95（%）|
|---:|---:|
|40|49.369982|
|54|48.703782|
|60|48.492760|

G3 对 A6 seed42 正式 best 的差值为 **-0.067550 pp**；按 issue 的 +0.8pp 门槛计算：**未达到**。这是指定规则的数值比较，不作额外统计推断或最终科研解释。

训练期 best AP50:95=37轮的 49.646027%；正式重载 best=49.646026%，差值 -0.000000030pp。

## 耗时与显存

|阶段|退出码|实际墙钟秒|整卡采样显存下界MiB|
|---|---:|---:|---:|
|G3_train|0|6846.355|19000|
|G3_best|0|26.207|3572|
|G3_last|0|26.205|3572|

训练原生日志时长：`1:54:02`；日志 max mem（allocated峰值）**15344MiB**（14.984GiB）。整卡每2秒采样是观测峰值下界，含桌面/运行时，与allocated口径不同。

## 完整性与异常

审计 integrity_passed=true：4616个保护文件、376个源码文件、四环境及冻结数据通过。原训练目录未执行任何Git命令；元数据/index/refs/原队列字节保持。

本轮预检与温度参数真实解析见 preflight_summary.json；默认温度5的公式经AST回归核验保持。

训练和评估本轮无失败、无续训。配置在第40轮后降学习率、零基第54轮起关闭三项强增强，collate.stop_epoch=100000000，未启用官方第二阶段验证回滚。

## 限制与交接

- 单种子42；非统计显著性检验
- D-FINE新训练长度为60轮，与A6的120轮不同
- best在同一验证集选优，正式重载评估仍使用该验证集
- 正式eval值与训练期最佳AP均保留，不覆盖原值
- best 与 last 为两个独立正式评估；历史 D3/G1/G2/A6 只读复用，不重跑或改写。
- 归档核对使用原 paper-experiment-recorder inspect/catalog；真实status及提交在 issue 回报和 source_provenance.json 中列出。
- 改进实验台账的后续科研登记交给分析方，本任务不更改历史数字。

原目录以下三个既有提交未纳入本次推送，且保留全部历史：

- cb2e883595a4e260f8267b387399499e1e98e5ee exp(quant): 归档A2_s42 onnxruntime fp32量化评估结果
- 3c633e4e8b100bae97cd038649f5d131dd2c3f85 exp(quant): 归档量化汇总表
- daf048026372dd27d89f7eb9204411ed501c3ba7 docs(quant): 回报v5引擎成功及评估失败

## 归档与核对

- 原生归档提交：`c328a19bf5f4ca48e6aa191983664d54e753cca9`。
- `research_index/records/G3_s42.json`：**complete**，errors为空、warnings为空。
- 核对记录、catalog、本文与交接的实际提交见 issue #49 回报。
- 训练始终在执行克隆 `/tmp/detr1_issue_diag3` 使用实验源码 `45f39fdc5d0f8053743622d1fe6e6eced969982f`；归档 cwd 为独立发布克隆 `/tmp/detr1_round2_publish_20261018`。发布克隆基于本项归档前的 main `b3c15cbadf6a14de474488b5eac986582f0c043e`，未用于运行训练或评估。
- 自动归档 `autogit_manifest.json` 的 `code_commit` 为发布克隆归档前 HEAD `b3c15cbadf6a14de474488b5eac986582f0c043e`，与真实训练的 `execution_code_commit` 分别记录；实验源码基线仍为 `45f39fdc5d0f8053743622d1fe6e6eced969982f`。原仓库元数据和全部既有历史按完整性清单保护。

```bash
cd /tmp/detr1_round2_publish_20261018
AUTOGIT=1 AUTOGIT_PUSH=0 python3 scripts/autogit.py publish --dest results/runs/dfine_weld/G3_s42 --source /home/seu/Desktop/detr/outputs/dfine_weld/G3_s42 --source /home/seu/Desktop/detr/logs/dfine_weld/G3_s42_console.log=console.log --message 'exp(dfine): 归档 G3_s42 训练与评估结果'
python3 .agents/skills/paper-experiment-recorder/scripts/record_experiment.py inspect results/runs/dfine_weld/G3_s42 --repo-root . --out research_index/records/G3_s42.json
python3 .agents/skills/paper-experiment-recorder/scripts/record_experiment.py catalog --repo-root . --out research_index/experiment_catalog.json
```

### 文件

- [总体表](overall.csv)、[六类AP表](perclass.csv)、[40/54/60轮](focus_epochs.csv)、[精确值](summary.json)
- [审计](audit.json)、[来源](source_provenance.json)、[原始归档SHA](archive_files_sha256.json)
- [原始正式归档](https://github.com/yybinaaa/detr1/tree/c328a19bf5f4ca48e6aa191983664d54e753cca9/results/runs/dfine_weld/G3_s42)

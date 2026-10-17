# Issue #45：G1 seed 42 结果

## 评估与执行

评估结论：有建议但已执行。原参数新训练、独立完整 COCO 初始化；60轮训练及 best/last 两次正式重载评估均 RC0 且验证通过。

执行代码：`e9ba37b82520c6c1654c3e8078c69ac6bca608eb`；实验源码基线：`61bfce6aa25fdf56729fc4baae449a8144ff7b88`。归档提交另列于来源文件和 issue 回报。

```bash
export DETR_ROOT=/home/seu/Desktop/detr AUTOGIT=0 AUTOGIT_PUSH=0 PYTHONUNBUFFERED=1 GIT_OPTIONAL_LOCKS=0
export DFINE_VENV=$DETR_ROOT/.code_sync/issue30_20261010/.venv_dfine
export DFINE_PYTHON=$DFINE_VENV/bin/python
cd /tmp/detr1_issue_diag3
bash dfine_weld/run.sh train G1 --seed 42
bash dfine_weld/run.sh evaluate G1 --seed 42 --weights best
bash dfine_weld/run.sh evaluate G1 --seed 42 --weights last
```

监督脚本逐阶段执行上述原命令，核验通过后才继续；独立会话及原队列 flock 防止重复启动。

## 正式比较（百分数；best 为主，last 为对照）

|实验|权重|best轮次|AP50:95|AP50|AP75|
|---|---|---:|---:|---:|---:|
|G1|best|42|48.915195|68.887885|47.560488|
|G1|last|42|48.230442|68.571550|45.966467|
|D3|best|40|49.413117|69.044567|47.735116|
|D3|last|40|48.665915|68.420917|46.667541|
|D1|best|32|49.574493|69.629282|48.105356|
|D1|last|32|48.064165|67.533934|45.750111|
|A6|best|59|49.713577|71.106349|47.155754|
|A6|last|59|48.721040|70.436593|45.001460|

|实验|权重|overlap|porosity|slag|spatter|undercut|weld|
|---|---|---:|---:|---:|---:|---:|---:|
|G1|best|52.629849|13.792956|28.481447|10.374923|93.840275|94.371722|
|G1|last|49.467372|13.993348|27.804841|9.948228|93.636429|94.532434|
|D3|best|52.312473|14.378275|29.590819|10.522306|94.509708|95.165121|
|D3|last|49.055633|14.221161|28.670361|10.514203|94.221757|95.312375|
|D1|best|51.889649|13.798786|29.496160|12.018217|94.626697|95.617447|
|D1|last|46.641375|14.036820|27.799441|10.393840|94.441033|95.072481|
|A6|best|51.223310|14.779020|28.316434|13.350316|94.634433|95.977948|
|A6|last|46.609820|14.533662|26.589730|14.136022|95.093352|95.363655|

`weld`为合格焊缝，`undercut`为咬边。完整精确比例值见 CSV/JSON。

## 第40/54/60轮训练验证AP

|轮次（从1计数）|AP50:95（%）|
|---:|---:|
|40|48.513774|
|54|48.280615|
|60|48.230657|

G1 对 A6 seed42 正式 best 的差值为 **-0.798382 pp**；按 issue 的 +0.8pp 门槛计算：**未达到**。这是指定规则的数值比较，不作额外统计推断或最终科研解释。

训练期 best AP50:95=42轮的 48.915290%；正式重载 best=48.915195%，差值 -0.000094998pp。

## 耗时与显存

|阶段|退出码|实际墙钟秒|整卡采样显存下界MiB|
|---|---:|---:|---:|
|G1_train|0|6838.044|19000|
|G1_best|0|26.193|3572|
|G1_last|0|26.204|3572|

训练原生日志时长：`1:53:53`；日志 max mem（allocated峰值）**15344MiB**（14.984GiB）。整卡每2秒采样是观测峰值下界，含桌面/运行时，与allocated口径不同。

## 完整性与异常

审计 integrity_passed=true：4121个保护文件、370个源码文件、四环境及冻结数据通过。原训练目录未执行任何Git命令；元数据/index/refs/原队列字节保持。

首次辅助预检严格比较历史YOLO环境时退出：仅YOLO新增einops0.8.1，实际D-FINE/DETR/量化环境与原freeze完全一致；保留首次日志/脚本后改为保护本轮已核实YOLO状态，未改实验源码、配方或环境。

首次辅助预检错误尾部：

```text
Traceback (most recent call last):
  File "/home/seu/Desktop/detr/.code_sync/dfine_round1_20261017/preflight.py", line 117, in <module>
    if __name__=='__main__':main()
                            ^^^^^^
  File "/home/seu/Desktop/detr/.code_sync/dfine_round1_20261017/preflight.py", line 77, in main
    assert freeze==x['freeze'],'Environment changed since prior baseline: '+name
           ^^^^^^^^^^^^^^^^^^^
AssertionError: Environment changed since prior baseline: yolo
```

训练和评估本轮无失败、无续训。配置在第40轮后降学习率、零基第54轮起关闭三项强增强，collate.stop_epoch=100000000，未启用官方第二阶段验证回滚。

## 限制与交接

- 单种子42；非统计显著性检验
- D-FINE新训练长度为60轮，与A6的120轮不同
- best在同一验证集选优，正式重载评估仍使用该验证集
- 正式eval值与训练期最佳AP均保留，不覆盖原值
- best 与 last 为两个独立正式评估；历史 D1/D2/A6 只读复用，不重跑或改写。
- 归档核对使用原 paper-experiment-recorder inspect/catalog；真实status及提交在 issue 回报和 source_provenance.json 中列出。
- 改进实验台账的后续科研登记交给分析方，本任务不更改历史数字。

原目录以下三个既有提交未纳入本次推送，且保留全部历史：

- cb2e883595a4e260f8267b387399499e1e98e5ee exp(quant): 归档A2_s42 onnxruntime fp32量化评估结果
- 3c633e4e8b100bae97cd038649f5d131dd2c3f85 exp(quant): 归档量化汇总表
- daf048026372dd27d89f7eb9204411ed501c3ba7 docs(quant): 回报v5引擎成功及评估失败

## 归档与核对

- 原生归档提交：`efd7f549e5967b3c29303e86e9b36e1f6a6b125c`。
- `research_index/records/G1_s42.json`：**complete**，errors为空、warnings为空。
- 核对记录、catalog、本文与交接的实际提交见 issue #45 回报。
- 临时克隆首次归档准备因未设提交身份退出，未暂存任何文件；随后复用已发布802aad提交的作者/noreply信息，并与现有GitHub账号匹配，仅配置新临时克隆身份，原仓库和remote未改。

```bash
AUTOGIT=1 AUTOGIT_PUSH=0 python3 scripts/autogit.py publish --dest results/runs/dfine_weld/G1_s42 --source /home/seu/Desktop/detr/outputs/dfine_weld/G1_s42 --source /home/seu/Desktop/detr/logs/dfine_weld/G1_s42_console.log=console.log --message 'exp(dfine): 归档 G1_s42 训练与评估结果'
python3 .agents/skills/paper-experiment-recorder/scripts/record_experiment.py inspect results/runs/dfine_weld/G1_s42 --repo-root . --out research_index/records/G1_s42.json
python3 .agents/skills/paper-experiment-recorder/scripts/record_experiment.py catalog --repo-root . --out research_index/experiment_catalog.json
```

### 文件

- [总体表](overall.csv)、[六类AP表](perclass.csv)、[40/54/60轮](focus_epochs.csv)、[精确值](summary.json)
- [审计](audit.json)、[来源](source_provenance.json)、[原始归档SHA](archive_files_sha256.json)
- [原始正式归档](https://github.com/yybinaaa/detr1/tree/efd7f549e5967b3c29303e86e9b36e1f6a6b125c/results/runs/dfine_weld/G1_s42)

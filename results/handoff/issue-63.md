# Issue #63：D2与A6三种子正式结果

两种子120轮训练及best/last共六阶段真实RC0、独立验收通过；以下只读采集现有正式指标。
所有表内AP均为百分数；JSON/CSV保留未舍入原比例，差值单位为百分点。best轮次为一基，last行仍列该运行的best轮次。

## 整体指标（完整12行，可直接贴issue）

| 模型 | seed | 权重 | AP50:95 | AP50 | AP75 | best轮次 |
|---|---:|---|---:|---:|---:|---:|
| D2 | 42 | best | 49.976531 | 70.138834 | 47.733293 | 40 |
| D2 | 42 | last | 48.655214 | 68.965135 | 46.809349 | 40 |
| D2 | 43 | best | 49.748647 | 69.655751 | 49.393581 | 28 |
| D2 | 43 | last | 48.366123 | 68.270468 | 47.168916 | 28 |
| D2 | 44 | best | 49.592045 | 69.887531 | 48.891800 | 42 |
| D2 | 44 | last | 48.551324 | 68.532450 | 47.251771 | 42 |
| A6 | 42 | best | 49.713577 | 71.106349 | 47.155754 | 59 |
| A6 | 42 | last | 48.721040 | 70.436593 | 45.001460 | 59 |
| A6 | 43 | best | 50.167401 | 70.559034 | 49.077538 | 76 |
| A6 | 43 | last | 49.383617 | 70.303561 | 47.764354 | 76 |
| A6 | 44 | best | 50.220358 | 70.166839 | 49.722970 | 114 |
| A6 | 44 | last | 49.978777 | 70.084548 | 49.530813 | 114 |

## 六类AP50:95（完整12行，可直接贴issue）

| 模型 | seed | 权重 | overlap | porosity | slag | spatter | undercut | weld | best轮次 |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| D2 | 42 | best | 53.062699 | 14.304573 | 30.185113 | 12.216015 | 94.815237 | 95.275547 | 40 |
| D2 | 42 | last | 46.788162 | 13.478383 | 28.173613 | 12.605396 | 95.241610 | 95.644121 | 40 |
| D2 | 43 | best | 54.202808 | 13.544267 | 28.976792 | 11.907182 | 95.231913 | 94.628920 | 28 |
| D2 | 43 | last | 47.150274 | 13.680235 | 28.088978 | 11.191200 | 95.312653 | 94.773400 | 28 |
| D2 | 44 | best | 54.026018 | 13.834105 | 30.270399 | 10.820728 | 94.611045 | 93.989974 | 42 |
| D2 | 44 | last | 52.280582 | 13.404889 | 27.756962 | 9.921533 | 94.690078 | 93.253902 | 42 |
| A6 | 42 | best | 51.223310 | 14.779020 | 28.316434 | 13.350316 | 94.634433 | 95.977948 | 59 |
| A6 | 42 | last | 46.609820 | 14.533662 | 26.589730 | 14.136022 | 95.093352 | 95.363655 | 59 |
| A6 | 43 | best | 53.794732 | 13.560050 | 28.704962 | 15.694218 | 94.582068 | 94.668379 | 76 |
| A6 | 43 | last | 50.128048 | 13.346022 | 28.264841 | 15.138140 | 94.772700 | 94.651948 | 76 |
| A6 | 44 | best | 55.608885 | 13.277351 | 28.496305 | 14.467879 | 94.843560 | 94.628165 | 114 |
| A6 | 44 | last | 54.394038 | 13.359158 | 28.350729 | 14.243655 | 94.982594 | 94.542489 | 114 |

## 配对统计与解释口径

每个seed的D2减同seed A6，best和last分别统计；mean/sampleSD使用ddof=1，完整未舍入数值见summary.json的paired_statistics。
A6 best均值 50.033778555397198%，样本标准差 0.278564137489875 pp；ledger的2倍标准差为 0.557128274979749 pp。
issue所写“约1.11”是算术不一致；此处仅呈现原始三seed统计及精确阈值，优劣解释交由Claude。

## 来源与限制

新增D2 seed43/44执行源码`9e502f1c434a669ac026131abb75119f58352152`；历史D2 seed42真实执行源码`e5e561f8af3407c8d807e96eab23d9d2d1c8f296`。A6沿用历史原生评估，不能把新执行commit套给全部历史运行。
input_sha256.json记录本次读取输入的原字节SHA；不包含权重或原始预测内容。预测只流式读取metadata，跳过results数组。
预测元数据按真实schema验证：D-FINE直接annotation SHA必验；历史A6须完整split（含验证标注SHA）及受保护split-manifest原字节SHA一致。任何已存在但错误或为null的指纹字段均拒绝。
各run的prediction_fingerprint_validation明确记录所用来源；12份指标仍分别强制annotation、完整split及保护SHA一致。
- 仅采集既有正式评估结果，不训练、不推理、不重跑评估。
- best沿用各运行原生日志选择的EMA及best预测元数据轮次，不用此次正式指标重新选轮次。
- best选择与正式报告使用同一349张验证集，不能解释为独立测试集表现。
- 三种子配对统计不自动生成优劣或显著性结论；结果解释交由Claude。
- 本采集器核验全部实际读取输入的保护SHA，不替代训练完成后的完整历史审计。

## 执行与资源核验

评估结论：直接执行。D2 seed43/44各自从同一完整COCO权重独立初始化，均无resume、训练120轮、关闭早停，milestone=[100]、物理batch=6、1280 stretch、AMP/EMA；强增强policy及collate.stop_epoch均为100000000。两seed的loss_ddf=0、distill_temperature=5、use_go_indices=True由全新CPU进程实际构造criterion核验。六阶段实际RC与验证RC全部为0。

| seed | train秒 | best评估秒 | last评估秒 | best轮次 | allocated峰值MiB | 整卡采样峰值下界MiB |
|---:|---:|---:|---:|---:|---:|---:|
| 43 | 13642.121584415 | 26.207521915 | 26.198697090 | 28 | 15468 | 19032 |
| 44 | 13648.337132931 | 26.202591658 | 26.203791618 | 42 | 15464 | 19032 |

allocated为训练日志max mem，整卡为每2秒采样的下界，两个口径分别保存。best为120轮训练AP首次全局最大对应的best_stg1，正式评估重新加载各自EMA、fp32/cuda、同一349张验证集；训练期AP与正式重载的细微差异保留在验证记录，不能拿正式AP重新选择epoch。

### 实际训练与评估命令

```bash
export DETR_ROOT=/home/seu/Desktop/detr AUTOGIT=0 AUTOGIT_PUSH=0 PYTHONUNBUFFERED=1
export DFINE_PYTHON=/home/seu/Desktop/detr/.code_sync/issue30_20261010/.venv_dfine/bin/python
cd /tmp/detr1_issue63
bash dfine_weld/run.sh train D2 --seed 43
bash dfine_weld/run.sh evaluate D2 --seed 43 --weights best
bash dfine_weld/run.sh evaluate D2 --seed 43 --weights last
bash dfine_weld/run.sh train D2 --seed 44
bash dfine_weld/run.sh evaluate D2 --seed 44 --weights best
bash dfine_weld/run.sh evaluate D2 --seed 44 --weights last
```

### 原生归档与索引

训练/评估执行代码为`9e502f1c434a669ac026131abb75119f58352152`；历史D2_s42执行代码为`e5e561f8af3407c8d807e96eab23d9d2d1c8f296`。发布基线为`f03be18deb439a870557a70ed76fd3a817331092`，独立发布克隆`/tmp/detr1_issue63_publish_20261019`不执行训练或评估。自动归档manifest.code_commit表示P归档前HEAD，真实训练代码单列为execution_code_commit。

- D2_s43：archive_commit=`dc7abd6a238abd235891a36d1977c153a139d47c`，publication_base_commit=`f03be18deb439a870557a70ed76fd3a817331092`；[原生归档](https://github.com/yybinaaa/detr1/tree/dc7abd6a238abd235891a36d1977c153a139d47c/results/runs/dfine_weld/D2_s43)，8个允许文件、合计2379061字节；inspect **complete**，errors/warnings均为空。
- D2_s44：archive_commit=`51c3b2e61fd7e51c88d33ecd9612db3070b7bb0a`，publication_base_commit=`dc7abd6a238abd235891a36d1977c153a139d47c`；[原生归档](https://github.com/yybinaaa/detr1/tree/51c3b2e61fd7e51c88d33ecd9612db3070b7bb0a/results/runs/dfine_weld/D2_s44)，8个允许文件、合计2378939字节；inspect **complete**，errors/warnings均为空。

```bash
cd /tmp/detr1_issue63_publish_20261019
AUTOGIT=1 AUTOGIT_PUSH=0 python3 scripts/autogit.py publish --dest results/runs/dfine_weld/D2_s43 --source /home/seu/Desktop/detr/outputs/dfine_weld/D2_s43 --source /home/seu/Desktop/detr/logs/dfine_weld/D2_s43_console.log=console.log --message 'exp(dfine): 归档 D2_s43 训练与评估结果'
AUTOGIT=1 AUTOGIT_PUSH=0 python3 scripts/autogit.py publish --dest results/runs/dfine_weld/D2_s44 --source /home/seu/Desktop/detr/outputs/dfine_weld/D2_s44 --source /home/seu/Desktop/detr/logs/dfine_weld/D2_s44_console.log=console.log --message 'exp(dfine): 归档 D2_s44 训练与评估结果'
python3 .agents/skills/paper-experiment-recorder/scripts/record_experiment.py inspect results/runs/dfine_weld/D2_s43 --repo-root . --out research_index/records/D2_s43.json
python3 .agents/skills/paper-experiment-recorder/scripts/record_experiment.py inspect results/runs/dfine_weld/D2_s44 --repo-root . --out research_index/records/D2_s44.json
python3 .agents/skills/paper-experiment-recorder/scripts/record_experiment.py catalog --repo-root . --out research_index/experiment_catalog.json
```

两个原生归档与本报告/索引的三个实际提交，在最终issue回复及本地index_record.json逐一列明；本文随最后的docs提交保存。

### 完整性与辅助检查

完成后的完整审计与发布前完整审计均passed；原R目录没有执行任何Git命令，原Git/index/queue字节、冻结1865/349划分、四环境、全部历史与本轮两seed原生结果保持。新执行C的全部tracked文件逐SHA冻结，PR后的默认criterion行为及FDR常量回归通过；CPU预检与validator接口核验文件随报告保存。

第一次只读采集辅助检查将旧A6预测也强制要求直接annotation_sha256，实际旧A6用完整split_fingerprint证明同一标注；真实失败脚本、日志及RC完整保留。修正只兼容旧A6缺省字段，既有错误/空字段仍拒绝，保护SHA和原指标没有改变。该辅助失败发生在六阶段全部成功后，未产生训练/评估失败，也没有重跑训练或评估。

发布辅助克隆/root已建立后，首次无-z枚举Git路径使中文路径被core.quotepath转义，出现FileNotFoundError并真实RC1。首脚本和日志保留；新continuation使用NUL分隔补齐发布baseline及完整审计。没有改变原生实验，也没有重跑训练或评估。

A6三种子best的2倍样本标准差（ddof=1）为 **0.5571282749797494 pp**；issue所写约1.11属于算术不一致。完整未舍入配对统计随summary.json保存，结果解释交由Claude。

### 原目录三项未推送提交

- `cb2e883595a4e260f8267b387399499e1e98e5ee` exp(quant): 归档A2_s42 onnxruntime fp32量化评估结果
- `3c633e4e8b100bae97cd038649f5d131dd2c3f85` exp(quant): 归档量化汇总表
- `daf048026372dd27d89f7eb9204411ed501c3ba7` docs(quant): 回报v5引擎成功及评估失败

三项原提交保持原状，本次新增提交范围不包含它们。原生权重、原始预测、数据和环境没有加入Git或交付包；正式预测仅以SHA及必要metadata证明记录。

### 交付文件

- [总体CSV](../dfine_d2_multiseed_2026-10-19/overall.csv)、[六类CSV](../dfine_d2_multiseed_2026-10-19/perclass.csv)、[未舍入精确值与三种子配对统计](../dfine_d2_multiseed_2026-10-19/summary.json)
- [执行/发布来源](../dfine_d2_multiseed_2026-10-19/source_provenance.json)、[实际命令与时间](../dfine_d2_multiseed_2026-10-19/stage_commands_timing.json)、[完整审计](../dfine_d2_multiseed_2026-10-19/full_integrity_audit.json)、[发布前完整审计](../dfine_d2_multiseed_2026-10-19/pre_publication_full_audit.json)
- [原始输入SHA](../dfine_d2_multiseed_2026-10-19/input_sha256.json)、[原生归档SHA](../dfine_d2_multiseed_2026-10-19/archive_files_sha256.json)、[辅助采集检查说明](../dfine_d2_multiseed_2026-10-19/auxiliary_failure_summary.json)


### 普通合并的发布来源（2026-10-19）

用户已明确授权普通 merge 后继续交付。原两个归档和索引三个提交保持原哈希；独立发布克隆合并 main `3ba894a8edd8245a7e26376cfae4acc9d4a11fbd` 的两项既有提交，保留其代码与误检拼图归档。训练执行克隆仍为 `9e502f1c434a669ac026131abb75119f58352152`，不使用合并后的代码重跑实验。本文上列三个提交描述归档/索引阶段，最终 merge 提交与完整父图见 issue #63 和新交付包 `records/merge_record.json`；[合并来源](https://github.com/yybinaaa/detr1/blob/main/results/dfine_d2_multiseed_2026-10-19/publication_merge_provenance.json)列出认证远端文件 SHA。旧发布基线与旧核包证据按历史快照保留。

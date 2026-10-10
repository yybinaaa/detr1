<!-- issue30_20261010 -->
# Issue #30 任务交接

评估结论：有建议但已执行。按更新issue在临时克隆执行，#32先完成；实验/评估完整性验收通过。结论只限本次单seed和恢复路径。

D1−D2 的 AP50–95：last -0.5910、best -0.4020 个百分点。D1 未显示 GO-LSD 的增益。相对 A6，D1 last -0.6569、best -0.1391；D2 last -0.0658、best +0.2630 个百分点。建议保留 A6 为现有基线；是否迁移 GO-LSD 需要更完整的种子对照。

## 总体与逐类结果

| 模型 | 权重 | AP50–95 (%) | AP50 (%) | AP75 (%) | AR@100 (%) | AR50@100 (%) | best轮次 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| D1 | last | 48.0642 | 67.5339 | 45.7501 | 60.7163 | 88.2816 | 32 |
| D1 | best | 49.5745 | 69.6293 | 48.1054 | 62.9247 | 91.0229 | 32 |
| D2 | last | 48.6552 | 68.9651 | 46.8093 | 60.9952 | 88.9435 | 40 |
| D2 | best | 49.9765 | 70.1388 | 47.7333 | 63.5989 | 92.2239 | 40 |
| A6 | last | 48.7210 | 70.4366 | 45.0015 | 62.5665 | 91.1183 | 59 |
| A6 | best | 49.7136 | 71.1063 | 47.1558 | 62.7490 | 90.7530 | 59 |

| 模型 | 权重 | overlap | porosity | slag | spatter | undercut | weld |
| --- | --- | --- | --- | --- | --- | --- | --- |
| D1 | last | 46.6414 | 14.0368 | 27.7994 | 10.3938 | 94.4410 | 95.0725 |
| D1 | best | 51.8896 | 13.7988 | 29.4962 | 12.0182 | 94.6267 | 95.6174 |
| D2 | last | 46.7882 | 13.4784 | 28.1736 | 12.6054 | 95.2416 | 95.6441 |
| D2 | best | 53.0627 | 14.3046 | 30.1851 | 12.2160 | 94.8152 | 95.2755 |
| A6 | last | 46.6098 | 14.5337 | 26.5897 | 14.1360 | 95.0934 | 95.3637 |
| A6 | best | 51.2233 | 14.7790 | 28.3164 | 13.3503 | 94.6344 | 95.9779 |

D1/D2 seed42；同完整 COCO 独立初始化；1865训练/349验证；1280拉伸、增强前长边1280；120轮、physical batch6、无梯度累积；AdamW 1e-4/骨干1e-5、第100轮降LR；AMP/EMA；全程官方增强、无早停/二阶段/多尺度。D2 仅 loss_ddf 从1.5置0。统一评估 FP32，候选置信度0.001/maxdet300，COCO maxDets100；AR@100 是 IoU0.50:0.05:0.95 的平均召回，AR50@100 是 IoU0.50 的召回，均非固定置信度 Recall。

这是 seed42 单次对照，不计算三种子均值/标准差。D1 断电后使用官方 --resume，checkpoint 未保存 RNG 状态，不能声称与不间断训练逐位相同。best 在同一验证集选择；D-FINE 按原生 faster-coco-eval 逐轮 AP 选 best，表中为统一 COCO 终评，A6 原报告指标保持。未测推理时延或完整 GFLOPs，不能从本任务推断部署优势。

## 耗时与显存

D1 执行耗时界 3.8666–3.9607 小时，含断电前训练段和续训命令、排除停机等待；平均 115.997–118.822 秒/完成轮。续训命令 8532.859 秒，原生 Training time=2:21:59 仅覆盖续训75轮。D2 命令 13742.643 秒（3.8174小时），平均 114.522秒/轮，原生 Training time=3:48:58。D1/D2 日志 max mem 均15344MiB（PyTorch allocated，约14.98GiB）；runner整卡2秒采样下界分别为续训17682MiB、D2 18594MiB。D1断电前完整采样峰值未保存，启动PID快照18554MiB，不能以续训峰值代表全程峰值。A6旧报告耗时15974.055秒，allocated峰值16718.884MiB。

| 阶段 | RC | 秒 | 整卡2s峰值下界(MiB) | 校验 |
| --- | --- | --- | --- | --- |
| setup_environment_corrected | 0 | 20.144 | 490 | True |
| weights | 0 | 82.571 | 490 | True |
| smoke_train | 0 | 123.019 | 19070 | True |
| smoke_evaluate | 0 | 22.169 | 3626 | True |
| D1_train | 0 | 8532.859 | 17682 | True |
| D1_last | 0 | 26.203 | 3166 | True |
| D1_best | 0 | 26.197 | 3166 | True |
| D2_train | 0 | 13742.643 | 18594 | True |
| D2_last | 0 | 26.200 | 3166 | True |
| D2_best | 0 | 26.194 | 3166 | True |

## 实际执行代码、目录与命令

执行代码 `e5e561f8af3407c8d807e96eab23d9d2d1c8f296`（含PR29/31）；cwd `/tmp/detr1_issue_diag3`。

```bash
export DETR_ROOT=/home/seu/Desktop/detr
export AUTOGIT=0
export AUTOGIT_PUSH=0
export PYTHONUNBUFFERED=1
export DFINE_VENV=/home/seu/Desktop/detr/.code_sync/issue30_20261010/.venv_dfine
export DFINE_PYTHON=/home/seu/Desktop/detr/.code_sync/issue30_20261010/.venv_dfine/bin/python
cd /tmp/detr1_issue_diag3
```

原中断命令另为 `bash dfine_weld/run.sh train D1 --seed 42`，RC未知。所有底层command/env/cwd/时间/pid均见stage_records.json与provenance.json。

### setup_environment_corrected

```bash
bash dfine_weld/run.sh setup-env
```

### weights

```bash
bash dfine_weld/run.sh weights
```

### smoke_train

```bash
bash dfine_weld/run.sh train D1 --seed 1 -- -u epochs=1
```

### smoke_evaluate

```bash
bash dfine_weld/run.sh evaluate D1 --seed 1 -u epochs=1
```

### D1_train

```bash
bash dfine_weld/run.sh train D1 --seed 42 --resume
```

### D1_last

```bash
bash dfine_weld/run.sh evaluate D1 --seed 42 --weights last
```

### D1_best

```bash
bash dfine_weld/run.sh evaluate D1 --seed 42 --weights best
```

### D2_train

```bash
bash dfine_weld/run.sh train D2 --seed 42
```

### D2_last

```bash
bash dfine_weld/run.sh evaluate D2 --seed 42 --weights last
```

### D2_best

```bash
bash dfine_weld/run.sh evaluate D2 --seed 42 --weights best
```

收尾核验：

```bash
DETR_ROOT=/home/seu/Desktop/detr /home/seu/Desktop/detr/benchmarks/.venv/bin/python /home/seu/Desktop/detr/.code_sync/issue30_20261010/collect.py
```

手动定向归档，每组在临时克隆执行且不自动push：

```bash
AUTOGIT=1 AUTOGIT_PUSH=0 python3 scripts/autogit.py publish --dest results/runs/dfine_weld/D1_s42 --source /home/seu/Desktop/detr/outputs/dfine_weld/D1_s42 --source /home/seu/Desktop/detr/logs/dfine_weld/D1_s42_console.log=console.log --message "exp(dfine): 归档 D1_s42 训练与评估结果"
AUTOGIT=1 AUTOGIT_PUSH=0 python3 scripts/autogit.py publish --dest results/runs/dfine_weld/D2_s42 --source /home/seu/Desktop/detr/outputs/dfine_weld/D2_s42 --source /home/seu/Desktop/detr/logs/dfine_weld/D2_s42_console.log=console.log --message "exp(dfine): 归档 D2_s42 训练与评估结果"
```

D1/D2归档commit：

```text
{
  "D1": "c6d4f543c148fd7423c140ac2193b1b5aebce7cc",
  "D2": "cd801c1bbb10cbab23fbc20402a74fc59db3f9bf"
}
```

本文件与汇总的实际commit见issue最终回报与本地publication_record.json；避免把自引用commit写进其自身。autogit_manifest.code_commit 是各归档前HEAD，实际训练提交以execution_code_commit/provenance为准。

## 异常、恢复与建议

D1 在第46轮断电，已保存45轮；用户明确批准恢复后，加载模型/EMA/optimizer/lr_scheduler/scaler，从第46轮续至120轮。断电前命令退出码未知（null）；10个成功逻辑阶段不把它改写为RC0。官方续训重置 best 统计，续训候选为零基52；全120轮首次最高AP为零基31（第32轮），因此按预先记录的核验规则恢复封存的第32轮最佳权重原字节，保留续训候选，不修改权重张量或指标。见 best_selection_after_resume.json。

首次 setup-env 因原环境嵌套 .pth 只引用第一层、找不到 torch2.0.1+cu118 而 RC1（20.143秒）。实际新环境放在 .code_sync/issue30_20261010/.venv_dfine，通过两个原 site-packages 共享模块，pip check通过，原三个环境不变；不声称默认 benchmarks/.venv_dfine 安装成功。冒烟辅助检查先误把 anchors/valid_mask 当成未加载学习参数；只修辅助检查，无重跑训练。未加载可训练参数仅分类头/去噪类别嵌入，原 model 分辨率坐标 buffers 与1280重建值精确一致。正式EMA anchors有限值最大误差见各training_validation.json（D1约0.00029993），非学习参数的EMA累积舍入记录保留，valid_mask一致。恢复前SHA转录多抄一个字符的误报也保留，重算64位SHA一致。重启清理 /tmp 克隆，按原提交重建364源码一致；旧stash对象已丢失，33份#32工作文件字节封存核验通过。

辅助程序修正仅安装路径与验收/队列收尾；未改实验源码、训练配置、门槛，未重跑冒烟或旧参考。恢复执行由用户“恢复训练”明确批准。建议更完整的种子对照后再决定迁移GO-LSD，D1与D2本次差异不能单独证明自蒸馏的普遍效果。

## 完整性与原历史

审计 integrity_passed=true、execution_complete=true；2966保护文件、364源码、4环境freeze、冻结1865/349数据、initial/last/best identity、4评估同349IDs/标注/宏平均核验通过。标注SHA `d0d14670a74b0e5f8b3e63bc00acc8a37f6275c1ba706734f557c6641e5a11d9`；完整COCO权重SHA `f1d76b20c06610e03fa833ac9524337635e5e74204f22f4f8721174f19303d78`。原HEAD `daf048026372dd27d89f7eb9204411ed501c3ba7`、工作区/index/队列锁字节保持，原3个未推送提交与122旧日志保留：

```text
daf048026372dd27d89f7eb9204411ed501c3ba7 docs(quant): 回报v5引擎成功及评估失败
3c633e4e8b100bae97cd038649f5d131dd2c3f85 exp(quant): 归档量化汇总表
cb2e883595a4e260f8267b387399499e1e98e5ee exp(quant): 归档 A2_s42 onnxruntime fp32 量化评估结果
```

## 失败末30行（历史保留）

### 首次setup失败

```text
The conflict is caused by:
    calflops 0.3.2 depends on torch>=1.1.0
    calflops 0.3.1 depends on torch>=1.1.0
    calflops 0.3.0 depends on torch>=1.1.0
    calflops 0.2.9 depends on torch>=1.1.0
    calflops 0.2.8 depends on torch>=1.1.0
    calflops 0.2.7 depends on torch>=1.1.0
    calflops 0.2.6 depends on torch>=1.1.0
    calflops 0.2.5 depends on torch>=1.1.0
    calflops 0.2.0 depends on torch>=1.1.0
    calflops 0.1.0 depends on torch>=1.1.0
    calflops 0.0.9 depends on torch>=1.1.0
    calflops 0.0.8 depends on torch>=1.1.0
    calflops 0.0.7 depends on torch>=1.1.0
    calflops 0.0.6 depends on torch>=1.1.0
    calflops 0.0.5 depends on torch>=1.1.0
    calflops 0.0.4 depends on torch>=1.1.0
    calflops 0.0.3 depends on torch>=1.1.0
    calflops 0.0.2 depends on torch>=1.1.0
    calflops 0.0.1 depends on torch>=1.1.0
    The user requested (constraint) torch==2.0.1+cu118

To fix this you could try to:
1. loosen the range of package versions you've specified
2. remove package versions to allow pip attempt to solve the dependency conflict

ERROR: ResolutionImpossible: for help visit https://pip.pypa.io/en/latest/topics/dependency-resolution/#dealing-with-dependency-conflicts

[notice] A new release of pip is available: 24.0 -> 26.2.1
[notice] To update, run: /home/seu/Desktop/detr/benchmarks/.venv_dfine/bin/python -m pip install --upgrade pip
```

### 断电训练段

```text
Test:  [40/88]  eta: 0:00:05    time: 0.1044  data: 0.0026  max mem: 15344
Test:  [50/88]  eta: 0:00:04    time: 0.1199  data: 0.0232  max mem: 15344
Test:  [60/88]  eta: 0:00:03    time: 0.1192  data: 0.0268  max mem: 15344
Test:  [70/88]  eta: 0:00:02    time: 0.1096  data: 0.0178  max mem: 15344
Test:  [80/88]  eta: 0:00:00    time: 0.1146  data: 0.0227  max mem: 15344
Test:  [87/88]  eta: 0:00:00    time: 0.1160  data: 0.0277  max mem: 15344
Test: Total time: 0:00:10 (0.1208 s / it)
Metrics: {'f1': 0.5597104945717731, 'precision': 0.5658536585365853, 'recall': 0.5536992840095465, 'iou': 0.28558028704423866, 'TPs': 1392, 'FPs': 1068, 'FNs': 1122}
Averaged stats: 
Accumulating evaluation results...
COCOeval_opt.accumulate() finished...
DONE (t=0.01s).
IoU metric: bbox
 Average Precision  (AP) @[ IoU=0.50:0.95 | area=   all | maxDets=100 ] = 0.491
 Average Precision  (AP) @[ IoU=0.50      | area=   all | maxDets=100 ] = 0.696
 Average Precision  (AP) @[ IoU=0.75      | area=   all | maxDets=100 ] = 0.469
 Average Precision  (AP) @[ IoU=0.50:0.95 | area= small | maxDets=100 ] = 0.085
 Average Precision  (AP) @[ IoU=0.50:0.95 | area=medium | maxDets=100 ] = 0.297
 Average Precision  (AP) @[ IoU=0.50:0.95 | area= large | maxDets=100 ] = 0.540
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets=  1 ] = 0.383
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets= 10 ] = 0.540
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets=100 ] = 0.626
 Average Recall     (AR) @[ IoU=0.50:0.95 | area= small | maxDets=100 ] = 0.213
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=medium | maxDets=100 ] = 0.446
 Average Recall     (AR) @[ IoU=0.50:0.95 | area= large | maxDets=100 ] = 0.661
 Average Recall     (AR) @[ IoU=0.50      | area=   all | maxDets=100 ] = 0.910
 Average Recall     (AR) @[ IoU=0.75      | area=   all | maxDets=100 ] = 0.625
best_stat: {'epoch': 31, 'coco_eval_bbox': 0.49574609414120707}
Epoch: [45/120]  [  0/310]  eta: 0:07:55  lr: 0.000010  loss: 21.3364 (21.3364)  loss_vfl: 0.3005 (0.3005)  loss_bbox: 0.0464 (0.0464)  loss_giou: 0.2142 (0.2142)  loss_fgl: 0.9463 (0.9463)  loss_vfl_aux_0: 0.4172 (0.4172)  loss_bbox_aux_0: 0.0582 (0.0582)  loss_giou_aux_0: 0.2421 (0.2421)  loss_fgl_aux_0: 1.0183 (1.0183)  loss_ddf_aux_0: 0.0726 (0.0726)  loss_vfl_aux_1: 0.3560 (0.3560)  loss_bbox_aux_1: 0.0462 (0.0462)  loss_giou_aux_1: 0.2125 (0.2125)  loss_fgl_aux_1: 0.9520 (0.9520)  loss_ddf_aux_1: 0.0150 (0.0150)  loss_vfl_aux_2: 0.3352 (0.3352)  loss_bbox_aux_2: 0.0457 (0.0457)  loss_giou_aux_2: 0.2086 (0.2086)  loss_fgl_aux_2: 0.9480 (0.9480)  loss_ddf_aux_2: 0.0030 (0.0030)  loss_vfl_aux_3: 0.3276 (0.3276)  loss_bbox_aux_3: 0.0463 (0.0463)  loss_giou_aux_3: 0.2134 (0.2134)  loss_fgl_aux_3: 0.9463 (0.9463)  loss_ddf_aux_3: 0.0003 (0.0003)  loss_vfl_aux_4: 0.3032 (0.3032)  loss_bbox_aux_4: 0.0464 (0.0464)  loss_giou_aux_4: 0.2143 (0.2143)  loss_fgl_aux_4: 0.9464 (0.9464)  loss_ddf_aux_4: 0.0000 (0.0000)  loss_vfl_pre: 0.4133 (0.4133)  loss_bbox_pre: 0.0573 (0.0573)  loss_giou_pre: 0.2437 (0.2437)  loss_vfl_enc_0: 0.4368 (0.4368)  loss_bbox_enc_0: 0.1030 (0.1030)  loss_giou_enc_0: 0.3454 (0.3454)  loss_vfl_dn_0: 0.4153 (0.4153)  loss_bbox_dn_0: 0.0903 (0.0903)  loss_giou_dn_0: 0.3020 (0.3020)  loss_fgl_dn_0: 1.1641 (1.1641)  loss_ddf_dn_0: 0.2402 (0.2402)  loss_vfl_dn_1: 0.3086 (0.3086)  loss_bbox_dn_1: 0.0485 (0.0485)  loss_giou_dn_1: 0.2150 (0.2150)  loss_fgl_dn_1: 0.9115 (0.9115)  loss_ddf_dn_1: 0.0179 (0.0179)  loss_vfl_dn_2: 0.2898 (0.2898)  loss_bbox_dn_2: 0.0456 (0.0456)  loss_giou_dn_2: 0.2044 (0.2044)  loss_fgl_dn_2: 0.8878 (0.8878)  loss_ddf_dn_2: 0.0020 (0.0020)  loss_vfl_dn_3: 0.2871 (0.2871)  loss_bbox_dn_3: 0.0464 (0.0464)  loss_giou_dn_3: 0.2050 (0.2050)  loss_fgl_dn_3: 0.8897 (0.8897)  loss_ddf_dn_3: 0.0001 (0.0001)  loss_vfl_dn_4: 0.2864 (0.2864)  loss_bbox_dn_4: 0.0464 (0.0464)  loss_giou_dn_4: 0.2054 (0.2054)  loss_fgl_dn_4: 0.8897 (0.8897)  loss_ddf_dn_4: -0.0000 (-0.0000)  loss_vfl_dn_5: 0.2854 (0.2854)  loss_bbox_dn_5: 0.0464 (0.0464)  loss_giou_dn_5: 0.2054 (0.2054)  loss_fgl_dn_5: 0.8897 (0.8897)  loss_ddf_dn_5: 0.0000 (0.0000)  loss_vfl_dn_pre: 0.4153 (0.4153)  loss_bbox_dn_pre: 0.1086 (0.1086)  loss_giou_dn_pre: 0.3046 (0.3046)  time: 1.5340  data: 1.2109  max mem: 15344
Epoch: [45/120]  [100/310]  eta: 0:01:13  lr: 0.000010  loss: 30.0469 (30.0254)  loss_vfl: 0.4683 (0.4827)  loss_bbox: 0.0485 (0.0543)  loss_giou: 0.6223 (0.6737)  loss_fgl: 1.0445 (1.0340)  loss_vfl_aux_0: 0.5244 (0.5432)  loss_bbox_aux_0: 0.0505 (0.0604)  loss_giou_aux_0: 0.6550 (0.6938)  loss_fgl_aux_0: 1.0802 (1.0514)  loss_ddf_aux_0: 0.0524 (0.0552)  loss_vfl_aux_1: 0.4937 (0.5088)  loss_bbox_aux_1: 0.0492 (0.0552)  loss_giou_aux_1: 0.6278 (0.6775)  loss_fgl_aux_1: 1.0505 (1.0364)  loss_ddf_aux_1: 0.0111 (0.0112)  loss_vfl_aux_2: 0.4800 (0.4975)  loss_bbox_aux_2: 0.0480 (0.0543)  loss_giou_aux_2: 0.6173 (0.6740)  loss_fgl_aux_2: 1.0432 (1.0341)  loss_ddf_aux_2: 0.0019 (0.0021)  loss_vfl_aux_3: 0.4790 (0.4865)  loss_bbox_aux_3: 0.0482 (0.0543)  loss_giou_aux_3: 0.6218 (0.6736)  loss_fgl_aux_3: 1.0440 (1.0340)  loss_ddf_aux_3: 0.0001 (0.0001)  loss_vfl_aux_4: 0.4717 (0.4816)  loss_bbox_aux_4: 0.0485 (0.0543)  loss_giou_aux_4: 0.6224 (0.6737)  loss_fgl_aux_4: 1.0445 (1.0340)  loss_ddf_aux_4: 0.0000 (0.0001)  loss_vfl_pre: 0.5239 (0.5428)  loss_bbox_pre: 0.0506 (0.0609)  loss_giou_pre: 0.6530 (0.6928)  loss_vfl_enc_0: 0.5625 (0.5656)  loss_bbox_enc_0: 0.0673 (0.0818)  loss_giou_enc_0: 0.7186 (0.7550)  loss_vfl_dn_0: 0.4504 (0.4495)  loss_bbox_dn_0: 0.0612 (0.0666)  loss_giou_dn_0: 0.5986 (0.6169)  loss_fgl_dn_0: 1.1580 (1.1382)  loss_ddf_dn_0: 0.2264 (0.2337)  loss_vfl_dn_1: 0.3931 (0.4005)  loss_bbox_dn_1: 0.0384 (0.0430)  loss_giou_dn_1: 0.4572 (0.5021)  loss_fgl_dn_1: 1.0720 (1.0739)  loss_ddf_dn_1: 0.0231 (0.0243)  loss_vfl_dn_2: 0.3892 (0.3920)  loss_bbox_dn_2: 0.0365 (0.0404)  loss_giou_dn_2: 0.4494 (0.4900)  loss_fgl_dn_2: 1.0709 (1.0689)  loss_ddf_dn_2: 0.0037 (0.0046)  loss_vfl_dn_3: 0.3857 (0.3876)  loss_bbox_dn_3: 0.0355 (0.0400)  loss_giou_dn_3: 0.4457 (0.4870)  loss_fgl_dn_3: 1.0704 (1.0699)  loss_ddf_dn_3: 0.0002 (0.0002)  loss_vfl_dn_4: 0.3835 (0.3867)  loss_bbox_dn_4: 0.0355 (0.0400)  loss_giou_dn_4: 0.4462 (0.4869)  loss_fgl_dn_4: 1.0698 (1.0699)  loss_ddf_dn_4: 0.0000 (0.0000)  loss_vfl_dn_5: 0.3838 (0.3872)  loss_bbox_dn_5: 0.0355 (0.0400)  loss_giou_dn_5: 0.4462 (0.4869)  loss_fgl_dn_5: 1.0698 (1.0699)  loss_ddf_dn_5: 0.0000 (0.0000)  loss_vfl_dn_pre: 0.4509 (0.4497)  loss_bbox_dn_pre: 0.0640 (0.0708)  loss_giou_dn_pre: 0.5941 (0.6172)  time: 0.3335  data: 0.0039  max mem: 15344
```

## 完整归档清单

- `CHANGELOG.md`
- `results/dfine_weld_2026-10-11/README.md`
- `results/dfine_weld_2026-10-11/audit.json`
- `results/dfine_weld_2026-10-11/best_selection_after_resume.json`
- `results/dfine_weld_2026-10-11/collected_comparison.csv`
- `results/dfine_weld_2026-10-11/comparison.csv`
- `results/dfine_weld_2026-10-11/environment_correction.json`
- `results/dfine_weld_2026-10-11/file_sha256.json`
- `results/dfine_weld_2026-10-11/integrity_baseline.json`
- `results/dfine_weld_2026-10-11/per_class_metrics.csv`
- `results/dfine_weld_2026-10-11/provenance.json`
- `results/dfine_weld_2026-10-11/recovery_preflight.json`
- `results/dfine_weld_2026-10-11/run_records.json`
- `results/dfine_weld_2026-10-11/smoke_buffer_revalidation.json`
- `results/dfine_weld_2026-10-11/stage_records.json`
- `results/dfine_weld_2026-10-11/status.json`
- `results/dfine_weld_2026-10-11/training_times.json`
- `results/handoff/issue-30.md`
- `results/runs/dfine_weld/D1_s42/autogit_manifest.json`
- `results/runs/dfine_weld/D1_s42/configuration.yml`
- `results/runs/dfine_weld/D1_s42/console.log`
- `results/runs/dfine_weld/D1_s42/eval/best_metrics.json`
- `results/runs/dfine_weld/D1_s42/eval/last_metrics.json`
- `results/runs/dfine_weld/D1_s42/execution.json`
- `results/runs/dfine_weld/D1_s42/log.txt`
- `results/runs/dfine_weld/D1_s42/training_validation.json`
- `results/runs/dfine_weld/D2_s42/autogit_manifest.json`
- `results/runs/dfine_weld/D2_s42/configuration.yml`
- `results/runs/dfine_weld/D2_s42/console.log`
- `results/runs/dfine_weld/D2_s42/eval/best_metrics.json`
- `results/runs/dfine_weld/D2_s42/eval/last_metrics.json`
- `results/runs/dfine_weld/D2_s42/execution.json`
- `results/runs/dfine_weld/D2_s42/log.txt`
- `results/runs/dfine_weld/D2_s42/training_validation.json`

源、结果、SHA与文件路径详见 [本轮README](../dfine_weld_2026-10-11/README.md) 和 [provenance](../dfine_weld_2026-10-11/provenance.json)。未归档权重、模型、原始预测、数据、环境、凭据或旧日志；本地final_run包含本轮原日志审计，Git仅按issue归档新console截断日志与原生日志log.txt。issue保持open。

归档首次因重建临时克隆缺少Git作者身份而未提交；已只在临时克隆复用原现有身份，原仓库Git配置未改。相关记录见publication_anomalies.json。

补充归档文件：`results/dfine_weld_2026-10-11/publication_anomalies.json`。

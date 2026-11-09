# #116：去掉离群格的CWD蒸馏实验事实交接


<!-- issue116_OCW18_phase_20261109 -->
## 2026-11-09：OCW18阶段归档，#116尚未全部交付

评估结论：直接执行。冻结执行 `48bfbd851b1b8abe90668c21d360b4272d98a831`，发布基线 `17c4853cfc602c3bf9826c1a02320f6093197500`。原训练目录无Git操作；执行克隆未更新，发布main上的其他新增源码没有用于本次训练。完整COCO R18 fresh、A6老师、seed42、1280 stretch、official、batch6/effective6/accum1、120轮上限/lr100/早停20；CWD去掉老师最大1%格子、feature_weight5、tau1/logit1/general300。实际训练在116轮早停，best96、last116；train/best/last及独立CPU核验均RC0。

|正式权重|epoch|AP50:95 %|AP50 %|AP75 %|
|---|---:|---:|---:|---:|
|best|96|50.759777|70.876065|49.284902|
|last|116|50.499220|70.862947|48.772361|

|六类|best AP50:95 %|last AP50:95 %|
|---|---:|---:|
|overlap|56.361535|55.631145|
|porosity|12.984978|13.127915|
|slag|29.601046|29.029270|
|spatter|15.085680|14.649655|
|undercut|95.293385|95.298628|
|weld|95.232039|95.258705|

weld为合格焊缝，undercut为咬边。AP来自独立重载best/last在同一验证集上的正式评估；训练AP仅用于选优。seed42单种子、同验证集选best，不表述为独立测试或最终科研结论。三阶段原生验证器核对349唯一图像、104700条有限预测、六类、配置、逐轮连续指标及权重身份；本辅助没有重训、重评、诊断或张量重新加载。

原命令耗时秒：`{"train": 14124.726234616013, "best": 30.692652554018423, "last": 30.663402606995078}`；含自身smoke 44.76785797599587秒共14230.850147753023秒，低于25200秒；CPU核验/归档/发布等待不计native。原run_report资源：`{"elapsed_seconds": 14116.902822753997, "peak_allocated_mib": 10588.541015625, "peak_reserved_mib": 12058.0}`；训练命令平均121.76488133289666秒/轮（含启动、每轮验证，非纯训练步耗时）。整卡5秒采样最大MiB：`{"train": 13210.0, "best": 2885.0, "last": 2885.0}`，可能漏峰，和原allocated/reserved分别报告。

scorer实际失败/恢复事件：

```json
{
  "train": {
    "actual_failed_attempt_count": 0,
    "failed_attempt_events": [],
    "recovered_events": [],
    "independent_native_attempts": 1,
    "count_scope": "Actual printed COCO_EVAL_FAILED_ATTEMPT events, not the configured retry maximum."
  },
  "best": {
    "actual_failed_attempt_count": 0,
    "failed_attempt_events": [],
    "recovered_events": [],
    "independent_native_attempts": 1,
    "count_scope": "Actual printed COCO_EVAL_FAILED_ATTEMPT events, not the configured retry maximum."
  },
  "last": {
    "actual_failed_attempt_count": 0,
    "failed_attempt_events": [],
    "recovered_events": [],
    "independent_native_attempts": 1,
    "count_scope": "Actual printed COCO_EVAL_FAILED_ATTEMPT events, not the configured retry maximum."
  }
}
```

原console首末DISTILL：

```text
DISTILL 1 {"loss_kd_feat": 62.76385, "loss_kd_cls": 2.86573, "loss_kd_box": 10.72005}
DISTILL 35951 {"loss_kd_feat": 7.42017, "loss_kd_cls": 0.17538, "loss_kd_box": 2.49658}
```

最后实际训练轮116的loss_kd_feat打印行算术均值=8.270572857142856，行数=7，step=[35651, 35701, 35751, 35801, 35851, 35901, 35951]。这是原始打印样本均值，不是该轮全部310个batch的均值。

两组smoke均仅作检查，不归档为正式结果；全部四条原DISTILL如下：

```text
OCW18 DISTILL 1 {"loss_kd_feat": 65.95393, "loss_kd_cls": 3.01503, "loss_kd_box": 8.69078}
OCW18 DISTILL 51 {"loss_kd_feat": 16.29235, "loss_kd_cls": 2.96947, "loss_kd_box": 6.37415}
OCW18W DISTILL 1 {"loss_kd_feat": 131.91037, "loss_kd_cls": 3.01558, "loss_kd_box": 8.68753}
OCW18W DISTILL 51 {"loss_kd_feat": 32.34268, "loss_kd_cls": 3.01079, "loss_kd_box": 6.50012}
```

两组loss_kd_feat均有限，分别未超过230/460；各smoke采样峰MiB：`{"OCW18": 13210.0, "OCW18W": 13210.0}`，采样口径同上。

实际`CPUS=0,1,2,3,4,5,6,7,8,9,10,11,12,13,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31`，排除`[14, 15]`；`taskset -pc`原输出：

```text
pid 1166655 的当前亲和力列表：0-13,16-31

```

原生子进程亲和性快照见阶段receipt；瞬时进程可能未采到，不声称逐个全覆盖。inspect状态complete，errors/warnings为空；catalog旧101项保持，仅新增OCW18一项至102，duplicates保持。归档`results/runs/rtdetr_vs_yolo26/OCW18_s42`，日志按现有autogit head200/tail5000处理并逐源核对；完整console/权重/raw predictions仍在服务器，不入Git。当前只生成本地两提交；尚待正常push、官方原blob、本地确定性包及issue全文核验后写真实四证ACK，再继续OCW18W。OCW18W正式实验、小目标误差/feature-focus/query-trace、参考模型完整对比、队列结束后一次kernel新故障查询与最终交付仍待完成，本阶段不称#116完成；科研解释与台账登记留Claude。


<!-- issue116_OCW18W_phase_20261109 -->
## 2026-11-09：OCW18W阶段归档，#116尚未全部交付

评估结论：直接执行。冻结执行 `48bfbd851b1b8abe90668c21d360b4272d98a831`，发布基线 `ec1a8a84c3d9de61cff8617a2cc36fca46a4ebf0`。原训练目录无Git操作；执行克隆未更新，发布main上的其他新增源码没有用于本次训练。完整COCO R18 fresh、A6老师、seed42、1280 stretch、official、batch6/effective6/accum1、120轮上限/lr100/早停20；CWD去掉老师最大1%格子、feature_weight10、tau1/logit1/general300。实际训练在95轮早停，best75、last95；train/best/last及独立CPU核验均RC0。

|正式权重|epoch|AP50:95 %|AP50 %|AP75 %|
|---|---:|---:|---:|---:|
|best|75|50.312312|70.258809|49.243918|
|last|95|50.141615|70.560384|48.216014|

|六类|best AP50:95 %|last AP50:95 %|
|---|---:|---:|
|overlap|56.250974|55.046143|
|porosity|12.719470|12.915596|
|slag|29.261813|29.377499|
|spatter|14.636862|14.472114|
|undercut|94.909414|94.729923|
|weld|94.095338|94.308412|

weld为合格焊缝，undercut为咬边。AP来自独立重载best/last在同一验证集上的正式评估；训练AP仅用于选优。seed42单种子、同验证集选best，不表述为独立测试或最终科研结论。三阶段原生验证器核对349唯一图像、104700条有限预测、六类、配置、逐轮连续指标及权重身份；本辅助没有重训、重评、诊断或张量重新加载。

原命令耗时秒：`{"train": 11527.857768472983, "best": 30.16669777900097, "last": 30.174982747994363}`；含自身smoke 44.79505574400537秒共11632.994504743983秒，低于25200秒；CPU核验/归档/发布等待不计native。原run_report资源：`{"elapsed_seconds": 11519.875812763989, "peak_allocated_mib": 10588.541015625, "peak_reserved_mib": 12058.0}`；训练命令平均121.34587124708403秒/轮（含启动、每轮验证，非纯训练步耗时）。整卡5秒采样最大MiB：`{"train": 13210.0, "best": 2883.0, "last": 2883.0}`，可能漏峰，和原allocated/reserved分别报告。

scorer实际失败/恢复事件：

```json
{
  "train": {
    "actual_failed_attempt_count": 0,
    "failed_attempt_events": [],
    "recovered_events": [],
    "independent_native_attempts": 1,
    "count_scope": "Actual printed COCO_EVAL_FAILED_ATTEMPT events, not the configured retry maximum."
  },
  "best": {
    "actual_failed_attempt_count": 0,
    "failed_attempt_events": [],
    "recovered_events": [],
    "independent_native_attempts": 1,
    "count_scope": "Actual printed COCO_EVAL_FAILED_ATTEMPT events, not the configured retry maximum."
  },
  "last": {
    "actual_failed_attempt_count": 0,
    "failed_attempt_events": [],
    "recovered_events": [],
    "independent_native_attempts": 1,
    "count_scope": "Actual printed COCO_EVAL_FAILED_ATTEMPT events, not the configured retry maximum."
  }
}
```

原console首末DISTILL：

```text
DISTILL 1 {"loss_kd_feat": 125.52847, "loss_kd_cls": 2.86397, "loss_kd_box": 10.71928}
DISTILL 29401 {"loss_kd_feat": 8.38977, "loss_kd_cls": 0.1926, "loss_kd_box": 3.28768}
```

最后实际训练轮95的loss_kd_feat打印行算术均值=15.530866666666666，行数=6，step=[29151, 29201, 29251, 29301, 29351, 29401]。这是原始打印样本均值，不是该轮全部310个batch的均值。

两组smoke均仅作检查，不归档为正式结果；全部四条原DISTILL如下：

```text
OCW18 DISTILL 1 {"loss_kd_feat": 65.95393, "loss_kd_cls": 3.01503, "loss_kd_box": 8.69078}
OCW18 DISTILL 51 {"loss_kd_feat": 16.29235, "loss_kd_cls": 2.96947, "loss_kd_box": 6.37415}
OCW18W DISTILL 1 {"loss_kd_feat": 131.91037, "loss_kd_cls": 3.01558, "loss_kd_box": 8.68753}
OCW18W DISTILL 51 {"loss_kd_feat": 32.34268, "loss_kd_cls": 3.01079, "loss_kd_box": 6.50012}
```

两组loss_kd_feat均有限，分别未超过230/460；各smoke采样峰MiB：`{"OCW18": 13210.0, "OCW18W": 13210.0}`，采样口径同上。

实际`CPUS=0,1,2,3,4,5,6,7,8,9,10,11,12,13,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31`，排除`[14, 15]`；`taskset -pc`原输出：

```text
pid 1166655 的当前亲和力列表：0-13,16-31

```

原生子进程亲和性快照见阶段receipt；瞬时进程可能未采到，不声称逐个全覆盖。inspect状态complete，errors/warnings为空；catalog旧102项保持，仅新增OCW18W一项至103，duplicates保持。归档`results/runs/rtdetr_vs_yolo26/OCW18W_s42`，日志按现有autogit head200/tail5000处理并逐源核对；完整console/权重/raw predictions仍在服务器，不入Git。当前只生成本地两提交；尚待正常push、官方原blob、本地确定性包及issue全文核验后写真实四证ACK，再进行训练后诊断。小目标误差/feature-focus/query-trace、参考模型完整对比、队列结束后一次kernel新故障查询与最终交付仍待完成，本阶段不称#116完成；科研解释与台账登记留Claude。

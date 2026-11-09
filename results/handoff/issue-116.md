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


<!-- issue116_final_factual_archive -->
# 2026-11-09：#116原生与诊断事实汇总，待最终发布验收

两组训练及best/last、CPU核验、阶段发布ACK均已完成；执行源固定`48bfbd851b1b8abe90668c21d360b4272d98a831`。以下原报告全文保留。诊断新归档`results/rtdetr_vs_yolo26_distill_ocw_errors_2026-11-09`，旧训练归档、两条complete记录、103项catalog和原始文件保持。

# #116：OCW18与OCW18W实验事实汇总

A6、R18A、KDG18、KDGF18、新两组均为seed42。下表AP均为百分数，取各自独立重载best/last后的正式评估；best在同一验证集选择，结果不是独立测试。weld是合格焊缝，undercut是咬边。

|实验|权重|AP50:95 %|AP50 %|AP75 %|overlap|porosity|slag|spatter|undercut|weld|best轮|停止轮|停止原因|
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
|A6|best|49.713577|71.106349|47.155754|51.223310|14.779020|28.316434|13.350316|94.634433|95.977948|59|120|max_epochs|
|A6|last|48.721040|70.436593|45.001460|46.609820|14.533662|26.589730|14.136022|95.093352|95.363655|59|120|max_epochs|
|R18A|best|49.640455|69.278022|48.816514|54.614628|12.999012|28.457259|12.040922|95.238705|94.492204|110|120|max_epochs|
|R18A|last|49.511639|69.588934|48.527980|53.989959|13.006939|28.153941|12.502371|95.214931|94.201691|110|120|max_epochs|
|KDG18|best|50.971005|71.610187|49.708260|56.282033|13.366050|29.668915|15.611866|95.988939|94.908223|116|120|max_epochs|
|KDG18|last|50.916932|71.553255|49.293850|56.282364|13.343252|29.513457|15.538261|96.033884|94.790373|116|120|max_epochs|
|KDGF18|best|51.000977|71.647187|50.342816|55.824417|13.424481|28.656265|16.768079|95.939637|95.392985|104|120|max_epochs|
|KDGF18|last|50.905360|71.686335|50.361337|54.605396|13.538543|28.707398|17.620657|95.487156|95.473012|104|120|max_epochs|
|OCW18|best|50.759777|70.876065|49.284902|56.361535|12.984978|29.601046|15.085680|95.293385|95.232039|96|116|early_stopping|
|OCW18|last|50.499220|70.862947|48.772361|55.631145|13.127915|29.029270|14.649655|95.298628|95.258705|96|116|early_stopping|
|OCW18W|best|50.312312|70.258809|49.243918|56.250974|12.719470|29.261813|14.636862|94.909414|94.095338|75|95|early_stopping|
|OCW18W|last|50.141615|70.560384|48.216014|55.046143|12.915596|29.377499|14.472114|94.729923|94.308412|75|95|early_stopping|

## 新实验的训练资源、scorer原始事件与DISTILL

执行源固定`48bfbd851b1b8abe90668c21d360b4272d98a831`。两组从原COCO权重各自fresh初始化，120轮上限、20轮无严格提升早停。OCW18实际116轮/best96，OCW18W实际95轮/best75。原生三阶段与对应CPU核验实际退出码均为0；来源见facts中的stage_validations。以下均值只取原始打印的DISTILL行，不冒充该轮全部batch均值。

### OCW18

原console首末DISTILL：

```text
DISTILL 1 {"loss_kd_feat": 62.76385, "loss_kd_cls": 2.86573, "loss_kd_box": 10.72005}
DISTILL 35951 {"loss_kd_feat": 7.42017, "loss_kd_cls": 0.17538, "loss_kd_box": 2.49658}
```

最后实际训练轮116：loss_kd_feat打印行均值=8.270572857142856，行数=7，step=[35651, 35701, 35751, 35801, 35851, 35901, 35951]。

资源、耗时及实际scorer失败/恢复事件：

```json
{
  "resources": {
    "elapsed_seconds": 14116.902822753997,
    "peak_allocated_mib": 10588.541015625,
    "peak_reserved_mib": 12058.0
  },
  "native_seconds_by_stage": {
    "train": 14124.726234616013,
    "best": 30.692652554018423,
    "last": 30.663402606995078
  },
  "native_seconds_including_own_smoke": 14230.850147753023,
  "native_train_seconds_per_epoch_including_startup_and_validation": 121.76488133289666,
  "whole_card_5s_sample_max_MiB_by_stage": {
    "train": 13210.0,
    "best": 2885.0,
    "last": 2885.0
  },
  "sampling_scope": "Nominal five-second whole-card observations; may miss peaks; allocator peaks are separate native report values.",
  "COCO_scorer_actual_events": {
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
}
```

### OCW18W

原console首末DISTILL：

```text
DISTILL 1 {"loss_kd_feat": 125.52847, "loss_kd_cls": 2.86397, "loss_kd_box": 10.71928}
DISTILL 29401 {"loss_kd_feat": 8.38977, "loss_kd_cls": 0.1926, "loss_kd_box": 3.28768}
```

最后实际训练轮95：loss_kd_feat打印行均值=15.530866666666666，行数=6，step=[29151, 29201, 29251, 29301, 29351, 29401]。

资源、耗时及实际scorer失败/恢复事件：

```json
{
  "resources": {
    "elapsed_seconds": 11519.875812763989,
    "peak_allocated_mib": 10588.541015625,
    "peak_reserved_mib": 12058.0
  },
  "native_seconds_by_stage": {
    "train": 11527.857768472983,
    "best": 30.16669777900097,
    "last": 30.174982747994363
  },
  "native_seconds_including_own_smoke": 11632.994504743983,
  "native_train_seconds_per_epoch_including_startup_and_validation": 121.34587124708403,
  "whole_card_5s_sample_max_MiB_by_stage": {
    "train": 13210.0,
    "best": 2883.0,
    "last": 2883.0
  },
  "sampling_scope": "Nominal five-second whole-card observations; may miss peaks; allocator peaks are separate native report values.",
  "COCO_scorer_actual_events": {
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
}
```

## 两组冒烟与CPU亲和性

冒烟为各2轮、40个训练batch、20张验证图，只用于门槛与路径检查；四条原始DISTILL完整列出。两组feature loss分别满足有限且不超过230/460的约定。冒烟AP不作为正式结果。

```text
OCW18 DISTILL 1 {"loss_kd_feat": 65.95393, "loss_kd_cls": 3.01503, "loss_kd_box": 8.69078}
OCW18 DISTILL 51 {"loss_kd_feat": 16.29235, "loss_kd_cls": 2.96947, "loss_kd_box": 6.37415}
OCW18W DISTILL 1 {"loss_kd_feat": 131.91037, "loss_kd_cls": 3.01558, "loss_kd_box": 8.68753}
OCW18W DISTILL 51 {"loss_kd_feat": 32.34268, "loss_kd_cls": 3.01079, "loss_kd_box": 6.50012}
```

```json
{
  "OCW18": {
    "native_seconds": 44.76785797599587,
    "whole_card_5s_sample_max_MiB": 13210.0,
    "native_report": {
      "elapsed_seconds": 37.07567048497731,
      "peak_allocated_mib": 10587.2431640625,
      "peak_reserved_mib": 12058.0
    },
    "scope": "Two-epoch smoke; no formal AP. Whole-card samples may miss peaks; allocated/reserved are separate native values."
  },
  "OCW18W": {
    "native_seconds": 44.79505574400537,
    "whole_card_5s_sample_max_MiB": 13210.0,
    "native_report": {
      "elapsed_seconds": 37.05099546100246,
      "peak_allocated_mib": 10587.2431640625,
      "peak_reserved_mib": 12058.0
    },
    "scope": "Two-epoch smoke; no formal AP. Whole-card samples may miss peaks; allocated/reserved are separate native values."
  }
}
```

实际`CPUS=0,1,2,3,4,5,6,7,8,9,10,11,12,13,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31`，排除CPU及同核逻辑CPU`[14, 15]`。

`taskset -pc`原输出：

```text
pid 1166655 的当前亲和力列表：0-13,16-31
```

## 诊断口径与原表

以下三个原生Markdown文件全文嵌入，保留全部原表和原始定义。误差分解阈值来自JSON中的definition与每个运行threshold；query_trace阈值分别来自各自JSON的threshold。两者匹配口径不同；六种GT去向保留“合并”和“错类”，不将其删掉后把四项强凑为100%。零GT尺寸档保留。AR@100是COCO跨IoU召回，不是固定阈值Recall。

feature_focus的FGD/CWD/PKD统计按原诊断定义报告，不将通用CWD诊断梯度等同于OCW实际去掉离群格后的训练损失。

```json
{
  "error_breakdown": {
    "definition": {
      "match_iou": 0.5,
      "loc_iou": 0.1,
      "cover": 0.7,
      "group_area": 2.0,
      "size_bins_1280": [
        "<8",
        "8-16",
        "16-32",
        "32-96",
        ">=96"
      ],
      "gt_kinds": [
        "tp",
        "low_score",
        "grouped",
        "loc",
        "cls",
        "missed"
      ],
      "det_kinds": [
        "tp",
        "dup",
        "grouped",
        "loc",
        "cls",
        "bg"
      ],
      "threshold": "per-run F1-optimal over 0.05..0.95"
    },
    "annotations_sha256": "d0d14670a74b0e5f8b3e63bc00acc8a37f6275c1ba706734f557c6641e5a11d9",
    "per_run": {
      "A6/s42": {
        "threshold": 0.5,
        "f1": 0.570501115844999,
        "predictions": "/home/seu/Desktop/detr/outputs/rtdetr_vs_yolo26/A6_s42/eval/best_predictions.json"
      },
      "R18A/s42": {
        "threshold": 0.5,
        "f1": 0.540407156076496,
        "predictions": "/home/seu/Desktop/detr/outputs/rtdetr_vs_yolo26/R18A_s42/eval/best_predictions.json"
      },
      "KDG18/s42": {
        "threshold": 0.5,
        "f1": 0.5538397328881469,
        "predictions": "/home/seu/Desktop/detr/outputs/rtdetr_vs_yolo26/KDG18_s42/eval/best_predictions.json"
      },
      "KDGF18/s42": {
        "threshold": 0.5,
        "f1": 0.5528386136508612,
        "predictions": "/home/seu/Desktop/detr/outputs/rtdetr_vs_yolo26/KDGF18_s42/eval/best_predictions.json"
      },
      "OCW18/s42": {
        "threshold": 0.5,
        "f1": 0.5473460721868365,
        "predictions": "/home/seu/Desktop/detr/outputs/rtdetr_vs_yolo26/OCW18_s42/eval/best_predictions.json"
      },
      "OCW18W/s42": {
        "threshold": 0.5,
        "f1": 0.5460824519749622,
        "predictions": "/home/seu/Desktop/detr/outputs/rtdetr_vs_yolo26/OCW18W_s42/eval/best_predictions.json"
      }
    }
  },
  "feature_focus": {
    "OCW18": {
      "student": {
        "run": "/home/seu/Desktop/detr/outputs/rtdetr_vs_yolo26/OCW18_s42",
        "experiment": "OCW18",
        "seed": 42,
        "weights": "best",
        "epoch": 96,
        "checkpoint_sha256": "2ccfc8d56aab932a73c62f5e4fabf70e97d8a60a8b993463c294790b8aa7a165"
      },
      "teacher": {
        "teacher": "A6",
        "path": "/home/seu/Desktop/detr/outputs/rtdetr_vs_yolo26/A6_s42/best.pth",
        "sha256": "48ae4d391d07ddeb10473d606b721481ddab917df4c8894975e9a29eb7308c28",
        "epoch": 58,
        "best_ap": 0.49711823378768444,
        "parameters": 42739302
      },
      "images": 349,
      "settings": {
        "fgd_temperature": 0.5,
        "cwd_tau": 1.0,
        "outlier_share": 0.01
      },
      "classes": [
        "overlap",
        "porosity",
        "slag",
        "spatter",
        "undercut",
        "weld"
      ]
    },
    "OCW18W": {
      "student": {
        "run": "/home/seu/Desktop/detr/outputs/rtdetr_vs_yolo26/OCW18W_s42",
        "experiment": "OCW18W",
        "seed": 42,
        "weights": "best",
        "epoch": 75,
        "checkpoint_sha256": "4f1c1db2366c3f00b61789f73da8b5937a1dac9ea1d76634ca9e7fc5abaae86d"
      },
      "teacher": {
        "teacher": "A6",
        "path": "/home/seu/Desktop/detr/outputs/rtdetr_vs_yolo26/A6_s42/best.pth",
        "sha256": "48ae4d391d07ddeb10473d606b721481ddab917df4c8894975e9a29eb7308c28",
        "epoch": 58,
        "best_ap": 0.49711823378768444,
        "parameters": 42739302
      },
      "images": 349,
      "settings": {
        "fgd_temperature": 0.5,
        "cwd_tau": 1.0,
        "outlier_share": 0.01
      },
      "classes": [
        "overlap",
        "porosity",
        "slag",
        "spatter",
        "undercut",
        "weld"
      ]
    }
  },
  "query_trace": {
    "A6": {
      "run": {
        "path": "/home/seu/Desktop/detr/outputs/rtdetr_vs_yolo26/A6_s42",
        "experiment": "A6",
        "seed": 42,
        "weights": "best",
        "epoch": 59,
        "checkpoint_sha256": "48ae4d391d07ddeb10473d606b721481ddab917df4c8894975e9a29eb7308c28"
      },
      "images": 349,
      "threshold": 0.5,
      "classes": [
        "overlap",
        "porosity",
        "slag",
        "spatter",
        "undercut",
        "weld"
      ]
    },
    "OCW18": {
      "run": {
        "path": "/home/seu/Desktop/detr/outputs/rtdetr_vs_yolo26/OCW18_s42",
        "experiment": "OCW18",
        "seed": 42,
        "weights": "best",
        "epoch": 96,
        "checkpoint_sha256": "2ccfc8d56aab932a73c62f5e4fabf70e97d8a60a8b993463c294790b8aa7a165"
      },
      "images": 349,
      "threshold": 0.5,
      "classes": [
        "overlap",
        "porosity",
        "slag",
        "spatter",
        "undercut",
        "weld"
      ]
    },
    "OCW18W": {
      "run": {
        "path": "/home/seu/Desktop/detr/outputs/rtdetr_vs_yolo26/OCW18W_s42",
        "experiment": "OCW18W",
        "seed": 42,
        "weights": "best",
        "epoch": 75,
        "checkpoint_sha256": "4f1c1db2366c3f00b61789f73da8b5937a1dac9ea1d76634ca9e7fc5abaae86d"
      },
      "images": 349,
      "threshold": 0.5,
      "classes": [
        "overlap",
        "porosity",
        "slag",
        "spatter",
        "undercut",
        "weld"
      ]
    }
  }
}
```

---

## 误差分解原文：三类去向及尺寸召回

原文件：`/home/seu/Desktop/detr/outputs/rtdetr_vs_yolo26/distill_ocw_errors/error_breakdown/error_breakdown.md`；SHA256：`f3b249325f0bbe282e6ad5987084c8c39f17d87478671a71469c44637e9b9fe8`。

# 误差分解：漏检、误检从哪里来

验证集 349 张，weld 为合格焊缝。每个运行取各自 F1 最优阈值，同类 IoU ≥ 0.5 贪心匹配；分类规则见 error_breakdown.py 开头。组内为均值 ± 样本标准差。

| 运行 | 阈值 | F1 |
|---|---|---|
| A6/s42 | 0.50 | 0.5705 |
| R18A/s42 | 0.50 | 0.5404 |
| KDG18/s42 | 0.50 | 0.5538 |
| KDGF18/s42 | 0.50 | 0.5528 |
| OCW18/s42 | 0.50 | 0.5473 |
| OCW18W/s42 | 0.50 | 0.5461 |

## A6（1 个运行）

### 每类 GT 的去向（占该类 GT 的 %）

| 类别 | GT 数 | 检对 | 分数低于阈值 | 被大框合并 | 框不准 | 错类 | 完全没框 |
|---|---|---|---|---|---|---|---|
| overlap | 112 | 78.6 | 17.9 | 0.0 | 3.6 | 0.0 | 0.0 |
| porosity | 1636 | 48.7 | 26.3 | 2.0 | 11.5 | 0.0 | 11.6 |
| slag | 453 | 64.2 | 29.8 | 0.7 | 3.5 | 0.0 | 1.8 |
| spatter | 130 | 38.5 | 54.6 | 2.3 | 1.5 | 0.0 | 3.1 |
| undercut | 77 | 97.4 | 2.6 | 0.0 | 0.0 | 0.0 | 0.0 |
| weld | 106 | 100.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |

### 每类误检的来源（个数）

| 类别 | 检对 | 重复框 | 被大框合并 | 框不准 | 错类 | 背景误检 |
|---|---|---|---|---|---|---|
| overlap | 88 | 0 | 0 | 6 | 0 | 8 |
| porosity | 796 | 2 | 21 | 436 | 0 | 185 |
| slag | 291 | 2 | 2 | 87 | 0 | 160 |
| spatter | 50 | 1 | 5 | 43 | 0 | 49 |
| undercut | 75 | 0 | 0 | 0 | 0 | 0 |
| weld | 106 | 0 | 0 | 0 | 2 | 0 |

### 召回率按目标大小（1280 长边下的 √面积，单元格为召回 % 与 GT 数）

| 类别 | <8 | 8-16 | 16-32 | 32-96 | >=96 |
|---|---|---|---|---|---|
| overlap | — | — | 0 (2) | 79 (94) | 88 (16) |
| porosity | 32 (460) | 56 (933) | 51 (236) | 71 (7) | — |
| slag | — | 83 (6) | 63 (226) | 65 (220) | 0 (1) |
| spatter | — | — | — | 41 (51) | 37 (79) |
| undercut | — | — | — | — | 97 (77) |
| weld | — | — | — | — | 100 (106) |

## R18A（1 个运行）

### 每类 GT 的去向（占该类 GT 的 %）

| 类别 | GT 数 | 检对 | 分数低于阈值 | 被大框合并 | 框不准 | 错类 | 完全没框 |
|---|---|---|---|---|---|---|---|
| overlap | 112 | 85.7 | 14.3 | 0.0 | 0.0 | 0.0 | 0.0 |
| porosity | 1636 | 43.5 | 32.6 | 2.3 | 9.5 | 0.0 | 12.0 |
| slag | 453 | 62.9 | 31.8 | 0.4 | 2.6 | 0.0 | 2.2 |
| spatter | 130 | 31.5 | 60.0 | 1.5 | 2.3 | 0.0 | 4.6 |
| undercut | 77 | 96.1 | 3.9 | 0.0 | 0.0 | 0.0 | 0.0 |
| weld | 106 | 100.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |

### 每类误检的来源（个数）

| 类别 | 检对 | 重复框 | 被大框合并 | 框不准 | 错类 | 背景误检 |
|---|---|---|---|---|---|---|
| overlap | 96 | 0 | 0 | 6 | 0 | 20 |
| porosity | 712 | 11 | 25 | 446 | 0 | 175 |
| slag | 285 | 3 | 3 | 85 | 0 | 145 |
| spatter | 41 | 4 | 4 | 55 | 0 | 44 |
| undercut | 74 | 0 | 0 | 0 | 0 | 0 |
| weld | 106 | 1 | 0 | 0 | 3 | 5 |

### 召回率按目标大小（1280 长边下的 √面积，单元格为召回 % 与 GT 数）

| 类别 | <8 | 8-16 | 16-32 | 32-96 | >=96 |
|---|---|---|---|---|---|
| overlap | — | — | 100 (2) | 85 (94) | 88 (16) |
| porosity | 25 (460) | 52 (933) | 47 (236) | 71 (7) | — |
| slag | — | 67 (6) | 59 (226) | 67 (220) | 0 (1) |
| spatter | — | — | — | 35 (51) | 29 (79) |
| undercut | — | — | — | — | 96 (77) |
| weld | — | — | — | — | 100 (106) |

## KDG18（1 个运行）

### 每类 GT 的去向（占该类 GT 的 %）

| 类别 | GT 数 | 检对 | 分数低于阈值 | 被大框合并 | 框不准 | 错类 | 完全没框 |
|---|---|---|---|---|---|---|---|
| overlap | 112 | 78.6 | 21.4 | 0.0 | 0.0 | 0.0 | 0.0 |
| porosity | 1636 | 43.2 | 31.0 | 3.1 | 11.2 | 0.0 | 11.5 |
| slag | 453 | 66.4 | 29.1 | 0.4 | 2.2 | 0.0 | 1.8 |
| spatter | 130 | 38.5 | 55.4 | 2.3 | 0.8 | 0.0 | 3.1 |
| undercut | 77 | 98.7 | 1.3 | 0.0 | 0.0 | 0.0 | 0.0 |
| weld | 106 | 99.1 | 0.9 | 0.0 | 0.0 | 0.0 | 0.0 |

### 每类误检的来源（个数）

| 类别 | 检对 | 重复框 | 被大框合并 | 框不准 | 错类 | 背景误检 |
|---|---|---|---|---|---|---|
| overlap | 88 | 0 | 0 | 4 | 0 | 16 |
| porosity | 707 | 14 | 28 | 455 | 0 | 147 |
| slag | 301 | 0 | 2 | 60 | 0 | 135 |
| spatter | 50 | 4 | 2 | 48 | 0 | 31 |
| undercut | 76 | 0 | 0 | 0 | 0 | 0 |
| weld | 105 | 1 | 0 | 0 | 2 | 2 |

### 召回率按目标大小（1280 长边下的 √面积，单元格为召回 % 与 GT 数）

| 类别 | <8 | 8-16 | 16-32 | 32-96 | >=96 |
|---|---|---|---|---|---|
| overlap | — | — | 100 (2) | 77 (94) | 88 (16) |
| porosity | 27 (460) | 51 (933) | 47 (236) | 43 (7) | — |
| slag | — | 67 (6) | 64 (226) | 70 (220) | 0 (1) |
| spatter | — | — | — | 41 (51) | 37 (79) |
| undercut | — | — | — | — | 99 (77) |
| weld | — | — | — | — | 99 (106) |

## KDGF18（1 个运行）

### 每类 GT 的去向（占该类 GT 的 %）

| 类别 | GT 数 | 检对 | 分数低于阈值 | 被大框合并 | 框不准 | 错类 | 完全没框 |
|---|---|---|---|---|---|---|---|
| overlap | 112 | 78.6 | 21.4 | 0.0 | 0.0 | 0.0 | 0.0 |
| porosity | 1636 | 42.6 | 32.2 | 2.8 | 10.0 | 0.0 | 12.4 |
| slag | 453 | 61.6 | 35.3 | 0.4 | 1.3 | 0.0 | 1.3 |
| spatter | 130 | 42.3 | 51.5 | 2.3 | 0.8 | 0.0 | 3.1 |
| undercut | 77 | 98.7 | 1.3 | 0.0 | 0.0 | 0.0 | 0.0 |
| weld | 106 | 99.1 | 0.9 | 0.0 | 0.0 | 0.0 | 0.0 |

### 每类误检的来源（个数）

| 类别 | 检对 | 重复框 | 被大框合并 | 框不准 | 错类 | 背景误检 |
|---|---|---|---|---|---|---|
| overlap | 88 | 0 | 0 | 6 | 0 | 20 |
| porosity | 697 | 18 | 27 | 403 | 0 | 139 |
| slag | 279 | 1 | 3 | 65 | 0 | 115 |
| spatter | 55 | 10 | 2 | 47 | 0 | 28 |
| undercut | 76 | 0 | 0 | 0 | 0 | 0 |
| weld | 105 | 0 | 0 | 0 | 3 | 2 |

### 召回率按目标大小（1280 长边下的 √面积，单元格为召回 % 与 GT 数）

| 类别 | <8 | 8-16 | 16-32 | 32-96 | >=96 |
|---|---|---|---|---|---|
| overlap | — | — | 0 (2) | 79 (94) | 88 (16) |
| porosity | 22 (460) | 51 (933) | 47 (236) | 57 (7) | — |
| slag | — | 67 (6) | 58 (226) | 66 (220) | 0 (1) |
| spatter | — | — | — | 41 (51) | 43 (79) |
| undercut | — | — | — | — | 99 (77) |
| weld | — | — | — | — | 99 (106) |

## OCW18（1 个运行）

### 每类 GT 的去向（占该类 GT 的 %）

| 类别 | GT 数 | 检对 | 分数低于阈值 | 被大框合并 | 框不准 | 错类 | 完全没框 |
|---|---|---|---|---|---|---|---|
| overlap | 112 | 78.6 | 21.4 | 0.0 | 0.0 | 0.0 | 0.0 |
| porosity | 1636 | 41.7 | 33.3 | 2.6 | 9.4 | 0.0 | 13.1 |
| slag | 453 | 63.8 | 32.5 | 0.2 | 1.3 | 0.0 | 2.2 |
| spatter | 130 | 36.9 | 56.2 | 1.5 | 0.8 | 0.0 | 4.6 |
| undercut | 77 | 98.7 | 1.3 | 0.0 | 0.0 | 0.0 | 0.0 |
| weld | 106 | 100.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |

### 每类误检的来源（个数）

| 类别 | 检对 | 重复框 | 被大框合并 | 框不准 | 错类 | 背景误检 |
|---|---|---|---|---|---|---|
| overlap | 88 | 0 | 0 | 4 | 0 | 16 |
| porosity | 682 | 19 | 30 | 408 | 0 | 143 |
| slag | 289 | 3 | 4 | 60 | 0 | 119 |
| spatter | 48 | 3 | 3 | 44 | 0 | 45 |
| undercut | 76 | 1 | 0 | 0 | 0 | 0 |
| weld | 106 | 0 | 0 | 0 | 3 | 2 |

### 召回率按目标大小（1280 长边下的 √面积，单元格为召回 % 与 GT 数）

| 类别 | <8 | 8-16 | 16-32 | 32-96 | >=96 |
|---|---|---|---|---|---|
| overlap | — | — | 100 (2) | 77 (94) | 88 (16) |
| porosity | 22 (460) | 50 (933) | 45 (236) | 57 (7) | — |
| slag | — | 67 (6) | 60 (226) | 68 (220) | 0 (1) |
| spatter | — | — | — | 41 (51) | 34 (79) |
| undercut | — | — | — | — | 99 (77) |
| weld | — | — | — | — | 100 (106) |

## OCW18W（1 个运行）

### 每类 GT 的去向（占该类 GT 的 %）

| 类别 | GT 数 | 检对 | 分数低于阈值 | 被大框合并 | 框不准 | 错类 | 完全没框 |
|---|---|---|---|---|---|---|---|
| overlap | 112 | 80.4 | 19.6 | 0.0 | 0.0 | 0.0 | 0.0 |
| porosity | 1636 | 40.8 | 31.0 | 2.6 | 10.5 | 0.0 | 15.1 |
| slag | 453 | 62.7 | 32.9 | 0.2 | 2.4 | 0.0 | 1.8 |
| spatter | 130 | 31.5 | 60.8 | 1.5 | 1.5 | 0.0 | 4.6 |
| undercut | 77 | 100.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| weld | 106 | 99.1 | 0.9 | 0.0 | 0.0 | 0.0 | 0.0 |

### 每类误检的来源（个数）

| 类别 | 检对 | 重复框 | 被大框合并 | 框不准 | 错类 | 背景误检 |
|---|---|---|---|---|---|---|
| overlap | 90 | 0 | 0 | 4 | 0 | 18 |
| porosity | 668 | 13 | 25 | 410 | 0 | 128 |
| slag | 284 | 6 | 3 | 53 | 0 | 104 |
| spatter | 41 | 1 | 2 | 41 | 0 | 35 |
| undercut | 77 | 2 | 0 | 0 | 1 | 0 |
| weld | 105 | 1 | 0 | 0 | 4 | 3 |

### 召回率按目标大小（1280 长边下的 √面积，单元格为召回 % 与 GT 数）

| 类别 | <8 | 8-16 | 16-32 | 32-96 | >=96 |
|---|---|---|---|---|---|
| overlap | — | — | 0 (2) | 81 (94) | 88 (16) |
| porosity | 21 (460) | 49 (933) | 46 (236) | 43 (7) | — |
| slag | — | 67 (6) | 58 (226) | 68 (220) | 0 (1) |
| spatter | — | — | — | 31 (51) | 32 (79) |
| undercut | — | — | — | — | 100 (77) |
| weld | — | — | — | — | 99 (106) |

## 数据统计

### val：349 张，2514 个框，6 种图像尺寸

常见尺寸：4096×3072（151），5712×4284（117），4032×3024（59），4284×5712（12），3072×4096（6）

| 类别 | 框数 | 图数 | 单图最多 | √面积 原图 p10/p50/p90 | √面积 1280 p10/p50/p90 | 1280 下 <8 / <16 / <32 px |
|---|---|---|---|---|---|---|
| overlap | 112 | 32 | 5 | 196.2/260.5/360.6 | 58.2/79.0/101.6 | 0% / 0% / 2% |
| porosity | 1636 | 67 | 84 | 20.5/35.7/64.9 | 6.2/10.2/17.8 | 28% / 85% / 100% |
| slag | 453 | 63 | 24 | 80.4/116.7/195.9 | 20.8/31.5/52.4 | 0% / 1% / 51% |
| spatter | 130 | 40 | 11 | 256.7/433.2/750.5 | 65.9/110.1/190.9 | 0% / 0% / 0% |
| undercut | 77 | 77 | 1 | 923.4/1688.8/2213.3 | 258.3/477.5/649.6 | 0% / 0% / 0% |
| weld | 106 | 106 | 1 | 968.5/1538.4/2371.6 | 248.5/391.9/617.2 | 0% / 0% / 0% |

同一图内 IoU ≥ 0.7 的 GT 框对：无

### train：1865 张，13861 个框，6 种图像尺寸

常见尺寸：4096×3072（829），5712×4284（567），4032×3024（362），4284×5712（63），3072×4096（29）

| 类别 | 框数 | 图数 | 单图最多 | √面积 原图 p10/p50/p90 | √面积 1280 p10/p50/p90 | 1280 下 <8 / <16 / <32 px |
|---|---|---|---|---|---|---|
| overlap | 2445 | 564 | 10 | 180.4/266.4/380.3 | 50.0/73.9/108.8 | 0% / 0% / 0% |
| porosity | 7981 | 297 | 87 | 19.2/32.8/55.5 | 5.8/9.2/15.4 | 35% / 91% / 100% |
| slag | 2261 | 297 | 26 | 77.9/124.7/205.5 | 20.5/33.1/56.4 | 0% / 2% / 47% |
| spatter | 478 | 148 | 10 | 204.1/394.3/812.3 | 52.9/97.0/200.0 | 0% / 0% / 0% |
| undercut | 285 | 285 | 1 | 906.9/1572.3/2325.8 | 261.6/461.1/667.5 | 0% / 0% / 0% |
| weld | 411 | 411 | 1 | 958.0/1570.4/2516.0 | 239.3/405.0/657.1 | 0% / 0% / 0% |

同一图内 IoU ≥ 0.7 的 GT 框对：无

## 漏检拼图

黄框 = GT（绿框 = 检对的参照），红 = 同类检测，品红 = 他类检测，橙 = 阈值以下最好的同类框；标签为去向、1280 下大小、IoU ≥ 0.5 的同类框最高分。

- A6 / porosity（A6/s42）：漏检 840 个，拼图 48 个 [tiles/A6/porosity_missed.png](tiles/A6/porosity_missed.png)，检对参照 16 个 [tiles/A6/porosity_detected.png](tiles/A6/porosity_detected.png)
- A6 / spatter（A6/s42）：漏检 80 个，拼图 48 个 [tiles/A6/spatter_missed.png](tiles/A6/spatter_missed.png)，检对参照 16 个 [tiles/A6/spatter_detected.png](tiles/A6/spatter_detected.png)
- A6 / slag（A6/s42）：漏检 162 个，拼图 48 个 [tiles/A6/slag_missed.png](tiles/A6/slag_missed.png)，检对参照 16 个 [tiles/A6/slag_detected.png](tiles/A6/slag_detected.png)
- R18A / porosity（R18A/s42）：漏检 924 个，拼图 48 个 [tiles/R18A/porosity_missed.png](tiles/R18A/porosity_missed.png)，检对参照 16 个 [tiles/R18A/porosity_detected.png](tiles/R18A/porosity_detected.png)
- R18A / spatter（R18A/s42）：漏检 89 个，拼图 48 个 [tiles/R18A/spatter_missed.png](tiles/R18A/spatter_missed.png)，检对参照 16 个 [tiles/R18A/spatter_detected.png](tiles/R18A/spatter_detected.png)
- R18A / slag（R18A/s42）：漏检 168 个，拼图 48 个 [tiles/R18A/slag_missed.png](tiles/R18A/slag_missed.png)，检对参照 16 个 [tiles/R18A/slag_detected.png](tiles/R18A/slag_detected.png)
- KDG18 / porosity（KDG18/s42）：漏检 929 个，拼图 48 个 [tiles/KDG18/porosity_missed.png](tiles/KDG18/porosity_missed.png)，检对参照 16 个 [tiles/KDG18/porosity_detected.png](tiles/KDG18/porosity_detected.png)
- KDG18 / spatter（KDG18/s42）：漏检 80 个，拼图 48 个 [tiles/KDG18/spatter_missed.png](tiles/KDG18/spatter_missed.png)，检对参照 16 个 [tiles/KDG18/spatter_detected.png](tiles/KDG18/spatter_detected.png)
- KDG18 / slag（KDG18/s42）：漏检 152 个，拼图 48 个 [tiles/KDG18/slag_missed.png](tiles/KDG18/slag_missed.png)，检对参照 16 个 [tiles/KDG18/slag_detected.png](tiles/KDG18/slag_detected.png)
- KDGF18 / porosity（KDGF18/s42）：漏检 939 个，拼图 48 个 [tiles/KDGF18/porosity_missed.png](tiles/KDGF18/porosity_missed.png)，检对参照 16 个 [tiles/KDGF18/porosity_detected.png](tiles/KDGF18/porosity_detected.png)
- KDGF18 / spatter（KDGF18/s42）：漏检 75 个，拼图 48 个 [tiles/KDGF18/spatter_missed.png](tiles/KDGF18/spatter_missed.png)，检对参照 16 个 [tiles/KDGF18/spatter_detected.png](tiles/KDGF18/spatter_detected.png)
- KDGF18 / slag（KDGF18/s42）：漏检 174 个，拼图 48 个 [tiles/KDGF18/slag_missed.png](tiles/KDGF18/slag_missed.png)，检对参照 16 个 [tiles/KDGF18/slag_detected.png](tiles/KDGF18/slag_detected.png)
- OCW18 / porosity（OCW18/s42）：漏检 954 个，拼图 48 个 [tiles/OCW18/porosity_missed.png](tiles/OCW18/porosity_missed.png)，检对参照 16 个 [tiles/OCW18/porosity_detected.png](tiles/OCW18/porosity_detected.png)
- OCW18 / spatter（OCW18/s42）：漏检 82 个，拼图 48 个 [tiles/OCW18/spatter_missed.png](tiles/OCW18/spatter_missed.png)，检对参照 16 个 [tiles/OCW18/spatter_detected.png](tiles/OCW18/spatter_detected.png)
- OCW18 / slag（OCW18/s42）：漏检 164 个，拼图 48 个 [tiles/OCW18/slag_missed.png](tiles/OCW18/slag_missed.png)，检对参照 16 个 [tiles/OCW18/slag_detected.png](tiles/OCW18/slag_detected.png)
- OCW18W / porosity（OCW18W/s42）：漏检 968 个，拼图 48 个 [tiles/OCW18W/porosity_missed.png](tiles/OCW18W/porosity_missed.png)，检对参照 16 个 [tiles/OCW18W/porosity_detected.png](tiles/OCW18W/porosity_detected.png)
- OCW18W / spatter（OCW18W/s42）：漏检 89 个，拼图 48 个 [tiles/OCW18W/spatter_missed.png](tiles/OCW18W/spatter_missed.png)，检对参照 16 个 [tiles/OCW18W/spatter_detected.png](tiles/OCW18W/spatter_detected.png)
- OCW18W / slag（OCW18W/s42）：漏检 169 个，拼图 48 个 [tiles/OCW18W/slag_missed.png](tiles/OCW18W/slag_missed.png)，检对参照 16 个 [tiles/OCW18W/slag_detected.png](tiles/OCW18W/slag_detected.png)

全部漏检框（每组第一个运行）列在 missed_boxes.csv，可按文件名回看原图核对标注。


---

## 特征诊断原文：新学生首表及stride8三类行

原文件：`/home/seu/Desktop/detr/outputs/rtdetr_vs_yolo26/distill_ocw_errors/feature_focus/README.md`；SHA256：`ba48012389d4f046562eeddf34a844c25696a55b00d7e5135505c153883248c1`。

# 编码器特征蒸馏的权重落在哪里

验证集、训练输入尺寸，老师为冻结的 A6，学生为各运行的 best EMA。FGD 注意力是 softmax(mean_c |f| / 0.5)；CWD 目标是每个通道在格子上的 softmax(f / 1)；离群格是老师 mean_c |f| 最大的 1% 格子（至少一格）；CWD 梯度是学生每格 Σ_c |p_s − p_t|；格子与框有重叠就算在框内；标准化按单张图做（训练时按 6 张一批）。生成命令见 feature_focus.py 开头。

## OCW18W_s42

学生 `/home/seu/Desktop/detr/outputs/rtdetr_vs_yolo26/OCW18W_s42`（best），老师 A6（`48ae4d391d07`），验证图 349 张。

| 层 | FGD 注意力最大格占比 %（原始 / 标准化，中位） | 最大/中位 mean\|f\| | 最大格在边缘 % | 最大格在框内 % | CWD 目标在前 1% 格的质量 % | CWD 梯度在离群格 % | PKD 损失在离群格 % | 学生最大格占比 %（中位） | 学生最大格与老师同格 % |
|---|---|---|---|---|---|---|---|---|---|
| stride8 | 100.0 / 100.0 | 80.2 | 100.0 | 0.0 | 80.2 | 71.0 | 22.0 | 99.9 | 89.7 |
| stride16 | 100.0 / 100.0 | 81.2 | 99.4 | 0.0 | 70.9 | 55.0 | 26.9 | 100.0 | 96.3 |
| stride32 | 100.0 / 98.6 | 34.5 | 100.0 | 0.0 | 69.3 | 51.9 | 38.4 | 76.2 | 93.1 |

各类框内（含该类的图上平均；富集 = 占比 / 框所占格子比例，1 表示与面积相当）：

| 层 | 类别 | 图数 | 框占格子 % | CWD 目标质量 % | CWD 目标富集 | CWD 梯度占比 % | CWD 梯度富集 | PKD 损失占比 % | PKD 损失富集 |
|---|---|---|---|---|---|---|---|---|---|
| stride8 | overlap | 32 | 2.3 | 0.7 | 0.353 | 0.9 | 0.441 | 3.2 | 1.49 |
| stride8 | porosity | 67 | 0.6 | 0.5 | 0.809 | 0.6 | 0.984 | 2.2 | 3.84 |
| stride8 | slag | 63 | 1.1 | 0.6 | 0.5 | 0.7 | 0.628 | 2.4 | 2.21 |
| stride8 | spatter | 40 | 5.7 | 2.0 | 0.374 | 2.5 | 0.477 | 7.0 | 1.44 |
| stride8 | undercut | 77 | 19.1 | 3.9 | 0.231 | 5.2 | 0.307 | 16.7 | 1.05 |
| stride8 | weld | 106 | 16.8 | 4.2 | 0.281 | 5.4 | 0.359 | 16.3 | 1.13 |
| stride16 | overlap | 32 | 2.6 | 1.7 | 0.8 | 2.7 | 1.25 | 5.1 | 2.12 |
| stride16 | porosity | 67 | 0.9 | 0.6 | 0.693 | 1.0 | 1.13 | 2.3 | 2.56 |
| stride16 | slag | 63 | 1.4 | 1.6 | 1.11 | 2.6 | 1.87 | 4.2 | 2.92 |
| stride16 | spatter | 40 | 6.2 | 3.3 | 0.558 | 4.7 | 0.811 | 8.7 | 1.6 |
| stride16 | undercut | 77 | 19.7 | 7.8 | 0.45 | 10.1 | 0.59 | 16.4 | 0.986 |
| stride16 | weld | 106 | 17.3 | 7.9 | 0.529 | 10.4 | 0.69 | 16.9 | 1.13 |
| stride32 | overlap | 32 | 3.4 | 1.2 | 0.446 | 2.3 | 0.767 | 3.7 | 1.21 |
| stride32 | porosity | 67 | 1.4 | 0.6 | 0.409 | 1.1 | 0.732 | 2.4 | 1.62 |
| stride32 | slag | 63 | 2.1 | 1.0 | 0.496 | 2.1 | 1.02 | 3.3 | 1.6 |
| stride32 | spatter | 40 | 7.3 | 3.0 | 0.407 | 4.7 | 0.635 | 7.9 | 1.17 |
| stride32 | undercut | 77 | 20.9 | 7.7 | 0.399 | 12.2 | 0.625 | 18.1 | 1 |
| stride32 | weld | 106 | 18.5 | 7.4 | 0.443 | 11.4 | 0.673 | 17.3 | 1.07 |

老师最大格最常出现的位置（行, 列：图数）：stride8 (0, 0)：327、(0, 159)：9、(0, 154)：3、(0, 34)：2、(0, 103)：1；stride16 (0, 0)：328、(0, 79)：13、(0, 77)：2、(78, 6)：1、(0, 11)：1；stride32 (0, 0)：320、(39, 4)：7、(0, 39)：7、(39, 0)：7、(0, 38)：2

## OCW18_s42

学生 `/home/seu/Desktop/detr/outputs/rtdetr_vs_yolo26/OCW18_s42`（best），老师 A6（`48ae4d391d07`），验证图 349 张。

| 层 | FGD 注意力最大格占比 %（原始 / 标准化，中位） | 最大/中位 mean\|f\| | 最大格在边缘 % | 最大格在框内 % | CWD 目标在前 1% 格的质量 % | CWD 梯度在离群格 % | PKD 损失在离群格 % | 学生最大格占比 %（中位） | 学生最大格与老师同格 % |
|---|---|---|---|---|---|---|---|---|---|
| stride8 | 100.0 / 100.0 | 80.2 | 100.0 | 0.0 | 80.2 | 70.7 | 22.3 | 100.0 | 87.7 |
| stride16 | 100.0 / 100.0 | 81.2 | 99.4 | 0.0 | 70.9 | 53.5 | 26.5 | 100.0 | 95.1 |
| stride32 | 100.0 / 98.6 | 34.5 | 100.0 | 0.0 | 69.3 | 54.7 | 39.6 | 91.5 | 92.6 |

各类框内（含该类的图上平均；富集 = 占比 / 框所占格子比例，1 表示与面积相当）：

| 层 | 类别 | 图数 | 框占格子 % | CWD 目标质量 % | CWD 目标富集 | CWD 梯度占比 % | CWD 梯度富集 | PKD 损失占比 % | PKD 损失富集 |
|---|---|---|---|---|---|---|---|---|---|
| stride8 | overlap | 32 | 2.3 | 0.7 | 0.353 | 0.8 | 0.414 | 3.2 | 1.47 |
| stride8 | porosity | 67 | 0.6 | 0.5 | 0.809 | 0.5 | 0.902 | 2.1 | 3.57 |
| stride8 | slag | 63 | 1.1 | 0.6 | 0.5 | 0.6 | 0.575 | 2.3 | 2.07 |
| stride8 | spatter | 40 | 5.7 | 2.0 | 0.374 | 2.4 | 0.448 | 7.0 | 1.42 |
| stride8 | undercut | 77 | 19.1 | 3.9 | 0.231 | 5.2 | 0.303 | 16.7 | 1.05 |
| stride8 | weld | 106 | 16.8 | 4.2 | 0.281 | 5.4 | 0.354 | 16.4 | 1.14 |
| stride16 | overlap | 32 | 2.6 | 1.7 | 0.8 | 2.7 | 1.23 | 5.2 | 2.16 |
| stride16 | porosity | 67 | 0.9 | 0.6 | 0.693 | 1.0 | 1.14 | 2.5 | 2.81 |
| stride16 | slag | 63 | 1.4 | 1.6 | 1.11 | 2.5 | 1.79 | 4.2 | 2.99 |
| stride16 | spatter | 40 | 6.2 | 3.3 | 0.558 | 4.7 | 0.802 | 8.7 | 1.6 |
| stride16 | undercut | 77 | 19.7 | 7.8 | 0.45 | 10.4 | 0.604 | 17.1 | 1.04 |
| stride16 | weld | 106 | 17.3 | 7.9 | 0.529 | 10.7 | 0.704 | 17.6 | 1.2 |
| stride32 | overlap | 32 | 3.4 | 1.2 | 0.446 | 2.2 | 0.737 | 3.9 | 1.26 |
| stride32 | porosity | 67 | 1.4 | 0.6 | 0.409 | 1.0 | 0.686 | 2.6 | 1.7 |
| stride32 | slag | 63 | 2.1 | 1.0 | 0.496 | 2.0 | 0.959 | 3.5 | 1.69 |
| stride32 | spatter | 40 | 7.3 | 3.0 | 0.407 | 4.5 | 0.594 | 7.9 | 1.16 |
| stride32 | undercut | 77 | 20.9 | 7.7 | 0.399 | 11.5 | 0.591 | 18.5 | 1.04 |
| stride32 | weld | 106 | 18.5 | 7.4 | 0.443 | 10.9 | 0.643 | 17.8 | 1.11 |

老师最大格最常出现的位置（行, 列：图数）：stride8 (0, 0)：327、(0, 159)：9、(0, 154)：3、(0, 34)：2、(0, 103)：1；stride16 (0, 0)：328、(0, 79)：13、(0, 77)：2、(78, 6)：1、(0, 11)：1；stride32 (0, 0)：320、(39, 4)：7、(0, 39)：7、(39, 0)：7、(0, 38)：2


---

## 查询追踪原文：与A6逐框对比整表

原文件：`/home/seu/Desktop/detr/outputs/rtdetr_vs_yolo26/distill_ocw_errors/query_trace/README.md`；SHA256：`81327546beb478a9561556ca0cb264307b6b179b06fa76962d033fb43a0ecac6`。

# RT-DETR 的查询有没有选到小缺陷

验证集、训练输入尺寸，各运行的 best EMA。RT-DETR 按编码器每格的最高类别分数取前 300 格作为查询；“覆盖”指选中的格子里至少有一格与框重叠（任一层，框比格子小时取它所在的格子）；“检出查询”指最终框与 GT 的 IoU ≥ 0.5 的查询里 GT 类分数最高的那个；检出 / 低分 / 没框按阈值 0.5 划分（#108 各运行的 F1 最优阈值），逐框统计、不做一对一匹配，所以与 #108 漏检去向的数字略有出入；尺寸和距离按长边 1280 像素。生成命令见 query_trace.py 开头。

## 与 A6_s42 逐框对比

“A6_s42 检出、本运行没检出”的框按本运行的去向拆开（框数）；最后一列是反过来的框数。

| 运行 | 类别 | GT | 少检出 | 覆盖·低分 | 未覆盖·低分 | 覆盖·没框 | 未覆盖·没框 | 多检出 |
|---|---|---|---|---|---|---|---|---|
| OCW18W_s42 | porosity | 1636 | 207 | 156 | 0 | 51 | 0 | 80 |
| OCW18W_s42 | spatter | 130 | 13 | 13 | 0 | 0 | 0 | 4 |
| OCW18W_s42 | slag | 453 | 38 | 37 | 0 | 1 | 0 | 31 |
| OCW18_s42 | porosity | 1636 | 188 | 148 | 0 | 40 | 0 | 75 |
| OCW18_s42 | spatter | 130 | 11 | 11 | 0 | 0 | 0 | 9 |
| OCW18_s42 | slag | 453 | 36 | 36 | 0 | 0 | 0 | 34 |

## A6_s42

349 张验证图，A6 seed 42，best（第 59 轮），每张图 300 个查询，阈值 0.5。

查询来自哪一层、落在哪里（每张图的平均占比 %；某类框上的占比只在有该类的图上平均）：

| stride 8 | stride 16 | stride 32 | 不在任何框上 | porosity 框上 | spatter 框上 | slag 框上 | overlap 框上 | undercut 框上 | weld 框上 |
|---|---|---|---|---|---|---|---|---|---|
| 65.9 | 0.5 | 33.7 | 56.4 | 41.2 | 34.6 | 27.5 | 15.8 | 54.9 | 50.7 |

每类框的去向（% of GT；覆盖 = 选中的格子与框重叠）：

| 类别 | GT | 覆盖 % | 检出 % | 低分 % | 没框 % | 覆盖·低分 | 未覆盖·低分 | 覆盖·没框 | 未覆盖·没框 | 未覆盖·检出 | 每框选中格数（中位） |
|---|---|---|---|---|---|---|---|---|---|---|---|
| porosity | 1636 | 99.8 | 48.6 | 27.0 | 24.4 | 27.0 | 0.0 | 24.1 | 0.2 | 0.0 | 6 |
| spatter | 130 | 100.0 | 38.5 | 54.6 | 6.9 | 54.6 | 0.0 | 6.9 | 0.0 | 0.0 | 25 |
| slag | 453 | 100.0 | 64.2 | 30.0 | 5.7 | 30.0 | 0.0 | 5.7 | 0.0 | 0.0 | 10 |
| overlap | 112 | 100.0 | 78.6 | 17.9 | 3.6 | 17.9 | 0.0 | 3.6 | 0.0 | 0.0 | 12 |
| undercut | 77 | 100.0 | 97.4 | 2.6 | 0.0 | 2.6 | 0.0 | 0.0 | 0.0 | 0.0 | 176 |
| weld | 106 | 100.0 | 100.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 146 |

检出查询从哪里来（有 IoU ≥ 0.5 查询的框；层占比 %，起点格在框内 %，起点格中心到框中心的距离和起点框 IoU 取中位数）：

| 类别 | 有检出查询的框 | stride 8 | stride 16 | stride 32 | 起点在框内 % | 距离 px | 起点 IoU | 低分框的分数 |
|---|---|---|---|---|---|---|---|---|
| porosity | 1237 | 90.3 | 0.0 | 9.7 | 99.1 | 3.4 | 0.62 | 0.352 |
| spatter | 121 | 0.0 | 0.0 | 100.0 | 98.3 | 19.4 | 0.66 | 0.323 |
| slag | 427 | 35.1 | 0.0 | 64.9 | 99.8 | 7.9 | 0.69 | 0.297 |
| overlap | 108 | 1.9 | 0.0 | 98.1 | 100.0 | 11.8 | 0.78 | 0.136 |
| undercut | 77 | 0.0 | 0.0 | 100.0 | 100.0 | 189.2 | 0.81 | 0.361 |
| weld | 106 | 0.0 | 0.0 | 100.0 | 100.0 | 125.5 | 0.85 | — |

没被选中的框差多少（框内格子的最好名次，0 为最高；编码器 GT 类分数按去向取中位数）：

| 类别 | 未覆盖框 | 最好名次中位 | 名次 < 600 % | 名次 < 1200 % | 编码器分数·检出 | 编码器分数·低分 | 编码器分数·没框 |
|---|---|---|---|---|---|---|---|
| porosity | 4 | 436 | 75.0 | 100.0 | 0.583 | 0.484 | 0.504 |
| spatter | 0 | — | — | — | 0.661 | 0.400 | 0.344 |
| slag | 0 | — | — | — | 0.711 | 0.425 | 0.557 |
| overlap | 0 | — | — | — | 0.875 | 0.184 | 0.525 |
| undercut | 0 | — | — | — | 0.722 | 0.517 | — |
| weld | 0 | — | — | — | 0.804 | — | — |

按尺寸（长边 1280 像素下 sqrt(面积)）：GT 数，覆盖 / 检出 / 低分 / 没框 %

| 类别 | <8 | 8-16 | 16-32 | 32-96 | >=96 |
|---|---|---|---|---|---|
| porosity | 460：100 / 32 / 33 / 35 | 933：100 / 56 / 24 / 20 | 236：100 / 51 / 26 / 23 | 7：100 / 71 / 14 / 14 | — |
| spatter | — | — | — | 51：100 / 41 / 45 / 14 | 79：100 / 37 / 61 / 3 |
| slag | — | 6：100 / 83 / 17 / 0 | 226：100 / 63 / 33 / 4 | 220：100 / 65 / 27 / 7 | 1：100 / 0 / 100 / 0 |

## OCW18W_s42

349 张验证图，OCW18W seed 42，best（第 75 轮），每张图 300 个查询，阈值 0.5。

查询来自哪一层、落在哪里（每张图的平均占比 %；某类框上的占比只在有该类的图上平均）：

| stride 8 | stride 16 | stride 32 | 不在任何框上 | porosity 框上 | spatter 框上 | slag 框上 | overlap 框上 | undercut 框上 | weld 框上 |
|---|---|---|---|---|---|---|---|---|---|
| 60.1 | 1.1 | 38.8 | 58.1 | 40.7 | 36.4 | 31.7 | 16.0 | 46.5 | 48.8 |

每类框的去向（% of GT；覆盖 = 选中的格子与框重叠）：

| 类别 | GT | 覆盖 % | 检出 % | 低分 % | 没框 % | 覆盖·低分 | 未覆盖·低分 | 覆盖·没框 | 未覆盖·没框 | 未覆盖·检出 | 每框选中格数（中位） |
|---|---|---|---|---|---|---|---|---|---|---|---|
| porosity | 1636 | 99.6 | 40.8 | 31.0 | 28.2 | 31.0 | 0.0 | 27.8 | 0.4 | 0.0 | 6 |
| spatter | 130 | 100.0 | 31.5 | 60.8 | 7.7 | 60.8 | 0.0 | 7.7 | 0.0 | 0.0 | 25 |
| slag | 453 | 100.0 | 62.7 | 33.6 | 3.8 | 33.6 | 0.0 | 3.8 | 0.0 | 0.0 | 12 |
| overlap | 112 | 100.0 | 80.4 | 19.6 | 0.0 | 19.6 | 0.0 | 0.0 | 0.0 | 0.0 | 13 |
| undercut | 77 | 100.0 | 100.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 144 |
| weld | 106 | 100.0 | 99.1 | 0.9 | 0.0 | 0.9 | 0.0 | 0.0 | 0.0 | 0.0 | 121 |

检出查询从哪里来（有 IoU ≥ 0.5 查询的框；层占比 %，起点格在框内 %，起点格中心到框中心的距离和起点框 IoU 取中位数）：

| 类别 | 有检出查询的框 | stride 8 | stride 16 | stride 32 | 起点在框内 % | 距离 px | 起点 IoU | 低分框的分数 |
|---|---|---|---|---|---|---|---|---|
| porosity | 1175 | 92.1 | 0.0 | 7.9 | 99.8 | 3.2 | 0.63 | 0.367 |
| spatter | 120 | 0.0 | 0.0 | 100.0 | 99.2 | 18.7 | 0.70 | 0.325 |
| slag | 436 | 25.9 | 0.0 | 74.1 | 100.0 | 9.1 | 0.70 | 0.279 |
| overlap | 112 | 1.8 | 0.0 | 98.2 | 100.0 | 11.9 | 0.80 | 0.276 |
| undercut | 77 | 0.0 | 0.0 | 100.0 | 100.0 | 141.1 | 0.87 | — |
| weld | 106 | 0.0 | 0.0 | 100.0 | 100.0 | 129.7 | 0.87 | 0.177 |

没被选中的框差多少（框内格子的最好名次，0 为最高；编码器 GT 类分数按去向取中位数）：

| 类别 | 未覆盖框 | 最好名次中位 | 名次 < 600 % | 名次 < 1200 % | 编码器分数·检出 | 编码器分数·低分 | 编码器分数·没框 |
|---|---|---|---|---|---|---|---|
| porosity | 6 | 410 | 83.3 | 100.0 | 0.548 | 0.449 | 0.474 |
| spatter | 0 | — | — | — | 0.597 | 0.421 | 0.335 |
| slag | 0 | — | — | — | 0.643 | 0.412 | 0.461 |
| overlap | 0 | — | — | — | 0.835 | 0.434 | — |
| undercut | 0 | — | — | — | 0.641 | — | — |
| weld | 0 | — | — | — | 0.756 | 0.358 | — |

按尺寸（长边 1280 像素下 sqrt(面积)）：GT 数，覆盖 / 检出 / 低分 / 没框 %

| 类别 | <8 | 8-16 | 16-32 | 32-96 | >=96 |
|---|---|---|---|---|---|
| porosity | 460：99 / 21 / 35 / 44 | 933：100 / 49 / 30 / 21 | 236：100 / 46 / 27 / 27 | 7：100 / 43 / 29 / 29 | — |
| spatter | — | — | — | 51：100 / 31 / 57 / 12 | 79：100 / 32 / 63 / 5 |
| slag | — | 6：100 / 67 / 33 / 0 | 226：100 / 58 / 39 / 3 | 220：100 / 68 / 27 / 5 | 1：100 / 0 / 100 / 0 |

## OCW18_s42

349 张验证图，OCW18 seed 42，best（第 96 轮），每张图 300 个查询，阈值 0.5。

查询来自哪一层、落在哪里（每张图的平均占比 %；某类框上的占比只在有该类的图上平均）：

| stride 8 | stride 16 | stride 32 | 不在任何框上 | porosity 框上 | spatter 框上 | slag 框上 | overlap 框上 | undercut 框上 | weld 框上 |
|---|---|---|---|---|---|---|---|---|---|
| 59.4 | 0.4 | 40.1 | 56.2 | 40.9 | 36.3 | 30.8 | 17.4 | 52.9 | 50.4 |

每类框的去向（% of GT；覆盖 = 选中的格子与框重叠）：

| 类别 | GT | 覆盖 % | 检出 % | 低分 % | 没框 % | 覆盖·低分 | 未覆盖·低分 | 覆盖·没框 | 未覆盖·没框 | 未覆盖·检出 | 每框选中格数（中位） |
|---|---|---|---|---|---|---|---|---|---|---|---|
| porosity | 1636 | 99.6 | 41.7 | 33.4 | 24.9 | 33.4 | 0.0 | 24.5 | 0.4 | 0.0 | 6 |
| spatter | 130 | 100.0 | 36.9 | 56.2 | 6.9 | 56.2 | 0.0 | 6.9 | 0.0 | 0.0 | 25 |
| slag | 453 | 100.0 | 63.8 | 32.9 | 3.3 | 32.9 | 0.0 | 3.3 | 0.0 | 0.0 | 11 |
| overlap | 112 | 100.0 | 78.6 | 21.4 | 0.0 | 21.4 | 0.0 | 0.0 | 0.0 | 0.0 | 14 |
| undercut | 77 | 100.0 | 98.7 | 1.3 | 0.0 | 1.3 | 0.0 | 0.0 | 0.0 | 0.0 | 158 |
| weld | 106 | 100.0 | 100.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 141 |

检出查询从哪里来（有 IoU ≥ 0.5 查询的框；层占比 %，起点格在框内 %，起点格中心到框中心的距离和起点框 IoU 取中位数）：

| 类别 | 有检出查询的框 | stride 8 | stride 16 | stride 32 | 起点在框内 % | 距离 px | 起点 IoU | 低分框的分数 |
|---|---|---|---|---|---|---|---|---|
| porosity | 1228 | 91.3 | 0.0 | 8.7 | 99.7 | 3.3 | 0.62 | 0.359 |
| spatter | 121 | 0.0 | 0.0 | 100.0 | 99.2 | 19.9 | 0.67 | 0.316 |
| slag | 438 | 28.3 | 0.0 | 71.7 | 100.0 | 9.0 | 0.70 | 0.253 |
| overlap | 112 | 1.8 | 0.0 | 98.2 | 100.0 | 11.8 | 0.80 | 0.313 |
| undercut | 77 | 0.0 | 0.0 | 100.0 | 100.0 | 136.8 | 0.88 | 0.471 |
| weld | 106 | 0.0 | 0.0 | 100.0 | 100.0 | 128.4 | 0.87 | — |

没被选中的框差多少（框内格子的最好名次，0 为最高；编码器 GT 类分数按去向取中位数）：

| 类别 | 未覆盖框 | 最好名次中位 | 名次 < 600 % | 名次 < 1200 % | 编码器分数·检出 | 编码器分数·低分 | 编码器分数·没框 |
|---|---|---|---|---|---|---|---|
| porosity | 7 | 348 | 100.0 | 100.0 | 0.551 | 0.452 | 0.482 |
| spatter | 0 | — | — | — | 0.603 | 0.431 | 0.355 |
| slag | 0 | — | — | — | 0.657 | 0.414 | 0.480 |
| overlap | 0 | — | — | — | 0.851 | 0.374 | — |
| undercut | 0 | — | — | — | 0.733 | 0.415 | — |
| weld | 0 | — | — | — | 0.799 | — | — |

按尺寸（长边 1280 像素下 sqrt(面积)）：GT 数，覆盖 / 检出 / 低分 / 没框 %

| 类别 | <8 | 8-16 | 16-32 | 32-96 | >=96 |
|---|---|---|---|---|---|
| porosity | 460：99 / 22 / 40 / 38 | 933：100 / 50 / 31 / 19 | 236：100 / 45 / 32 / 23 | 7：100 / 57 / 43 / 0 | — |
| spatter | — | — | — | 51：100 / 41 / 49 / 10 | 79：100 / 34 / 61 / 5 |
| slag | — | 6：100 / 67 / 33 / 0 | 226：100 / 60 / 38 / 3 | 220：100 / 68 / 28 / 4 | 1：100 / 0 / 100 / 0 |

---

## 当前交付边界

这是已完成原生与诊断的事实报告生成结果。未在此运行kernel查询、Git归档、push、issue发布或ACK，也未释放队列锁。最终发布、官方原件、本地包、issue回读、kernel新故障记录及锁释放须由后续真实回执核验；本报告不提前宣布#116完整交付。科学解释和改进实验台账由Claude负责。FPS、推理延迟、FLOPs未在本任务测量。


## 队列末已有一次kernel查询的实际回执

本发布辅助只读取已有回执和日志，没有再次查询kernel。成功时列出本次查询匹配的原文（无匹配为[]）；权限或其他失败时不把空匹配解释为无错误，不推断硬件根因。

```json
{
  "existing_query_only_no_query_here": true,
  "returncode": 0,
  "query_read_succeeded": true,
  "reason": null,
  "original_receipt": {
    "issue": 116,
    "returncode": 0,
    "reason": null,
    "command": [
      "journalctl",
      "-k",
      "--since",
      "2026-11-09 01:26:40 UTC",
      "--until",
      "2026-11-09 13:08:43 UTC",
      "--no-pager",
      "-o",
      "short-iso"
    ],
    "since_utc": "2026-11-09 01:26:40 UTC",
    "until_utc": "2026-11-09 13:08:43 UTC",
    "raw_log": {
      "path": "/home/seu/Desktop/detr/.code_sync/issue116_20261109_v1/kernel_once116.log",
      "sha256": "e27361d87a12c0aa417ece7e98a73fa9293c62c2e300456f78ee4b0e73091fb7",
      "bytes": 1803
    },
    "matching_raw_lines": [],
    "elapsed_seconds": 0.06438673898810521,
    "causal_root_cause": null,
    "at": 1794229723.0934787
  },
  "original_receipt_identity": {
    "sha256": "25e4a635d3abbe27858ce2402f08ee23f169d30aa6bbeee423e8bdc86d94ae2a",
    "bytes": 660
  },
  "log_path": "/home/seu/Desktop/detr/.code_sync/issue116_20261109_v1/kernel_once116.log",
  "log_identity": {
    "sha256": "e27361d87a12c0aa417ece7e98a73fa9293c62c2e300456f78ee4b0e73091fb7",
    "bytes": 1803
  },
  "matching_raw_lines": [],
  "since_utc": "2026-11-09 01:26:40 UTC",
  "until_utc": "2026-11-09 13:08:43 UTC",
  "CPU_numbers": "Retained only in the original matching lines; no inferred CPU or root cause.",
  "raw_query_output_on_failure": null,
  "causal_root_cause": null,
  "scope": "The existing current-queue query only; no inference about unavailable or earlier-boot logs."
}
```

## 发布和最终验收仍待发生

本次仅准备诊断归档与文档两条本地提交；尚未正常push、官方commit/tree/blob原字节核验、本地包验收、issue全文读回或写入final ACK。原controller仍持队列锁；只有后续真实四证通过、ACK被消费、进程退出且锁释放，才可宣布完整交付并推进下一任务。没有重跑成功原生、旧模型评估或诊断；科研解释和台账由Claude负责。

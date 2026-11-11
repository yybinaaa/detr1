# #112: SQ1-SQ5


<!-- issue112_SQ1_phase -->
## 2026-11-10：SQ1阶段归档，#112尚未全部交付

冻结执行`7ff899f596983f287ac146a33121fabd25597552`，发布基线`7ff899f596983f287ac146a33121fabd25597552`。R50完整COCO fresh、A6协议、seed42、1280 stretch、official、batch6/effective6/accum1、120轮上限/lr100/早停20；融合`replace`，无蒸馏。实际停止68轮/best48，停止原因`early_stopping`。train/best/last与独立CPU核验均真实RC0。

|正式权重|epoch|AP50:95 %|AP50 %|AP75 %|
|---|---:|---:|---:|---:|
|best|48|50.660494|71.313993|50.543321|
|last|68|50.557456|71.539036|49.403033|

|类别|best AP50:95 %|last AP50:95 %|
|---|---:|---:|
|overlap|55.458704|54.487898|
|porosity|14.028666|14.145025|
|slag|29.566391|29.591547|
|spatter|16.108665|16.303293|
|undercut|94.409196|94.192051|
|weld|94.391341|94.624923|

weld为合格焊缝，undercut为咬边。AP来自独立重载best/last在同一验证集上的正式评估，不是独立测试；AR@100不是固定阈值Recall。CPU辅助只核元数据、日志、预测和权重身份，不声称额外张量重载。

原COCO_WEIGHT_LOAD（静态键与原类别键以精确列表核对）：

```text
COCO_WEIGHT_LOAD {"matched_keys": 721, "source_keys": 736, "model_keys": 737, "reinitialized_keys": ["decoder.denoising_class_embed.weight", "decoder.enc_score_head.weight", "decoder.enc_score_head.bias", "decoder.dec_score_head.0.weight", "decoder.dec_score_head.0.bias", "decoder.dec_score_head.1.weight", "decoder.dec_score_head.1.bias", "decoder.dec_score_head.2.weight", "decoder.dec_score_head.2.bias", "decoder.dec_score_head.3.weight", "decoder.dec_score_head.3.bias", "decoder.dec_score_head.4.weight", "decoder.dec_score_head.4.bias", "decoder.dec_score_head.5.weight", "decoder.dec_score_head.5.bias", "decoder.static_query.embed.weight"]}
```

资源/耗时/scorer实际事件（整卡5秒采样可能漏峰，与原allocated/reserved分别报告；19800秒只计本组smoke+train+best+last）：

```json
{
  "resources": {
    "elapsed_seconds": 8828.084316826018,
    "peak_allocated_mib": 16720.63623046875,
    "peak_reserved_mib": 17838.0
  },
  "stage_resources": {
    "train": {
      "native_seconds": 8835.10030482398,
      "whole_card_5s_sample_max_MiB": 18987.0,
      "sampling_scope": "Whole-card nominal 5-second samples; may miss peaks; not an allocator peak."
    },
    "best": {
      "native_seconds": 32.20648074900964,
      "whole_card_5s_sample_max_MiB": 4367.0,
      "sampling_scope": "Whole-card nominal 5-second samples; may miss peaks; not an allocator peak."
    },
    "last": {
      "native_seconds": 32.709406549984124,
      "whole_card_5s_sample_max_MiB": 4367.0,
      "sampling_scope": "Whole-card nominal 5-second samples; may miss peaks; not an allocator peak."
    }
  },
  "native_train_seconds_per_epoch": 129.92794565917617,
  "COCO_scorer_actual_events": {
    "train": {
      "actual_failed_attempt_count": 0,
      "failed_attempt_events": [],
      "recovered_events": [],
      "independent_native_attempts": 1,
      "scope": "Actual printed failed/recovered events, not configured maximum attempts."
    },
    "best": {
      "actual_failed_attempt_count": 0,
      "failed_attempt_events": [],
      "recovered_events": [],
      "independent_native_attempts": 1,
      "scope": "Actual printed failed/recovered events, not configured maximum attempts."
    },
    "last": {
      "actual_failed_attempt_count": 0,
      "failed_attempt_events": [],
      "recovered_events": [],
      "independent_native_attempts": 1,
      "scope": "Actual printed failed/recovered events, not configured maximum attempts."
    }
  }
}
```

本组原生合计秒：8956.893876346963；共享checks/CPU审核/发布等待不计入本组预算。

本组smoke原COCO加载行：

```text
COCO_WEIGHT_LOAD {"matched_keys": 721, "source_keys": 736, "model_keys": 737, "reinitialized_keys": ["decoder.denoising_class_embed.weight", "decoder.enc_score_head.weight", "decoder.enc_score_head.bias", "decoder.dec_score_head.0.weight", "decoder.dec_score_head.0.bias", "decoder.dec_score_head.1.weight", "decoder.dec_score_head.1.bias", "decoder.dec_score_head.2.weight", "decoder.dec_score_head.2.bias", "decoder.dec_score_head.3.weight", "decoder.dec_score_head.3.bias", "decoder.dec_score_head.4.weight", "decoder.dec_score_head.4.bias", "decoder.dec_score_head.5.weight", "decoder.dec_score_head.5.bias", "decoder.static_query.embed.weight"]}
```

真实CPU checks：257项，skip=1。五组smoke实际状态按证据保存，失败/跳组不写为成功。

实际CPUS=`0,1,2,3,4,5,6,7,8,9,10,11,12,13,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31`，排除`[14, 15]`；完整native亲和性原快照见receipt。

inspect complete，errors/warnings为空；catalog旧103项保持，新增至104，duplicates不变。归档`results/runs/rtdetr_vs_yolo26/SQ1_s42`；小文件逐源字节、日志head200/tail5000核对。完整console、权重及原预测保留服务器。执行克隆C与原R保持，原R无Git操作。

本辅助仅生成两条本地提交；正常push、官方原blob、本地包、issue全文及真实四证ACK仍待完成。其余SQ组、最终CPU诊断/完整对比及最终退出释放按真实进度继续；不得重跑成功native。科研解释和台账由Claude负责。

当前仍存活控制器的taskset只读快照（不补造已退出native进程的输出）：

```text
pid 1508197 的当前亲和力列表：0-13,16-31
```

五组smoke原COCO_WEIGHT_LOAD（实际失败者保留失败状态）：

```text
SQ1 COCO_WEIGHT_LOAD {"matched_keys": 721, "source_keys": 736, "model_keys": 737, "reinitialized_keys": ["decoder.denoising_class_embed.weight", "decoder.enc_score_head.weight", "decoder.enc_score_head.bias", "decoder.dec_score_head.0.weight", "decoder.dec_score_head.0.bias", "decoder.dec_score_head.1.weight", "decoder.dec_score_head.1.bias", "decoder.dec_score_head.2.weight", "decoder.dec_score_head.2.bias", "decoder.dec_score_head.3.weight", "decoder.dec_score_head.3.bias", "decoder.dec_score_head.4.weight", "decoder.dec_score_head.4.bias", "decoder.dec_score_head.5.weight", "decoder.dec_score_head.5.bias", "decoder.static_query.embed.weight"]}
SQ2 COCO_WEIGHT_LOAD {"matched_keys": 721, "source_keys": 736, "model_keys": 737, "reinitialized_keys": ["decoder.denoising_class_embed.weight", "decoder.enc_score_head.weight", "decoder.enc_score_head.bias", "decoder.dec_score_head.0.weight", "decoder.dec_score_head.0.bias", "decoder.dec_score_head.1.weight", "decoder.dec_score_head.1.bias", "decoder.dec_score_head.2.weight", "decoder.dec_score_head.2.bias", "decoder.dec_score_head.3.weight", "decoder.dec_score_head.3.bias", "decoder.dec_score_head.4.weight", "decoder.dec_score_head.4.bias", "decoder.dec_score_head.5.weight", "decoder.dec_score_head.5.bias", "decoder.static_query.embed.weight"]}
SQ3 COCO_WEIGHT_LOAD {"matched_keys": 721, "source_keys": 736, "model_keys": 739, "reinitialized_keys": ["decoder.denoising_class_embed.weight", "decoder.enc_score_head.weight", "decoder.enc_score_head.bias", "decoder.dec_score_head.0.weight", "decoder.dec_score_head.0.bias", "decoder.dec_score_head.1.weight", "decoder.dec_score_head.1.bias", "decoder.dec_score_head.2.weight", "decoder.dec_score_head.2.bias", "decoder.dec_score_head.3.weight", "decoder.dec_score_head.3.bias", "decoder.dec_score_head.4.weight", "decoder.dec_score_head.4.bias", "decoder.dec_score_head.5.weight", "decoder.dec_score_head.5.bias", "decoder.static_query.embed.weight", "decoder.static_query.proj.weight", "decoder.static_query.proj.bias"]}
SQ4 COCO_WEIGHT_LOAD {"matched_keys": 721, "source_keys": 736, "model_keys": 739, "reinitialized_keys": ["decoder.denoising_class_embed.weight", "decoder.enc_score_head.weight", "decoder.enc_score_head.bias", "decoder.dec_score_head.0.weight", "decoder.dec_score_head.0.bias", "decoder.dec_score_head.1.weight", "decoder.dec_score_head.1.bias", "decoder.dec_score_head.2.weight", "decoder.dec_score_head.2.bias", "decoder.dec_score_head.3.weight", "decoder.dec_score_head.3.bias", "decoder.dec_score_head.4.weight", "decoder.dec_score_head.4.bias", "decoder.dec_score_head.5.weight", "decoder.dec_score_head.5.bias", "decoder.static_query.embed.weight", "decoder.static_query.gate.weight", "decoder.static_query.gate.bias"]}
SQ5 COCO_WEIGHT_LOAD {"matched_keys": 721, "source_keys": 736, "model_keys": 743, "reinitialized_keys": ["decoder.denoising_class_embed.weight", "decoder.enc_score_head.weight", "decoder.enc_score_head.bias", "decoder.dec_score_head.0.weight", "decoder.dec_score_head.0.bias", "decoder.dec_score_head.1.weight", "decoder.dec_score_head.1.bias", "decoder.dec_score_head.2.weight", "decoder.dec_score_head.2.bias", "decoder.dec_score_head.3.weight", "decoder.dec_score_head.3.bias", "decoder.dec_score_head.4.weight", "decoder.dec_score_head.4.bias", "decoder.dec_score_head.5.weight", "decoder.dec_score_head.5.bias", "decoder.static_query.embed.weight", "decoder.static_query.gate.weight", "decoder.static_query.gate.bias", "decoder.static_query.attn.in_proj_weight", "decoder.static_query.attn.in_proj_bias", "decoder.static_query.attn.out_proj.weight", "decoder.static_query.attn.out_proj.bias"]}
```


<!-- issue112_SQ2_phase -->
## 2026-11-10：SQ2阶段归档，#112尚未全部交付

冻结执行`7ff899f596983f287ac146a33121fabd25597552`，发布基线`d874feffaef9c829c24f78e050d40d7eb861da74`。R50完整COCO fresh、A6协议、seed42、1280 stretch、official、batch6/effective6/accum1、120轮上限/lr100/早停20；融合`add`，无蒸馏。实际停止65轮/best45，停止原因`early_stopping`。train/best/last与独立CPU核验均真实RC0。

|正式权重|epoch|AP50:95 %|AP50 %|AP75 %|
|---|---:|---:|---:|---:|
|best|45|50.141523|70.909084|49.701856|
|last|65|50.180236|70.872912|49.961281|

|类别|best AP50:95 %|last AP50:95 %|
|---|---:|---:|
|overlap|53.715979|54.198224|
|porosity|14.411886|14.820768|
|slag|28.838481|28.054197|
|spatter|15.317552|14.435967|
|undercut|93.358242|94.657250|
|weld|95.206999|94.915009|

weld为合格焊缝，undercut为咬边。AP来自独立重载best/last在同一验证集上的正式评估，不是独立测试；AR@100不是固定阈值Recall。CPU辅助只核元数据、日志、预测和权重身份，不声称额外张量重载。

原COCO_WEIGHT_LOAD（静态键与原类别键以精确列表核对）：

```text
COCO_WEIGHT_LOAD {"matched_keys": 721, "source_keys": 736, "model_keys": 737, "reinitialized_keys": ["decoder.denoising_class_embed.weight", "decoder.enc_score_head.weight", "decoder.enc_score_head.bias", "decoder.dec_score_head.0.weight", "decoder.dec_score_head.0.bias", "decoder.dec_score_head.1.weight", "decoder.dec_score_head.1.bias", "decoder.dec_score_head.2.weight", "decoder.dec_score_head.2.bias", "decoder.dec_score_head.3.weight", "decoder.dec_score_head.3.bias", "decoder.dec_score_head.4.weight", "decoder.dec_score_head.4.bias", "decoder.dec_score_head.5.weight", "decoder.dec_score_head.5.bias", "decoder.static_query.embed.weight"]}
```

资源/耗时/scorer实际事件（整卡5秒采样可能漏峰，与原allocated/reserved分别报告；19800秒只计本组smoke+train+best+last）：

```json
{
  "resources": {
    "elapsed_seconds": 8432.453693457006,
    "peak_allocated_mib": 16720.63623046875,
    "peak_reserved_mib": 17838.0
  },
  "stage_resources": {
    "train": {
      "native_seconds": 8439.967466909002,
      "whole_card_5s_sample_max_MiB": 18987.0,
      "sampling_scope": "Whole-card nominal 5-second samples; may miss peaks; not an allocator peak."
    },
    "best": {
      "native_seconds": 32.20538462200784,
      "whole_card_5s_sample_max_MiB": 4367.0,
      "sampling_scope": "Whole-card nominal 5-second samples; may miss peaks; not an allocator peak."
    },
    "last": {
      "native_seconds": 32.19962396202027,
      "whole_card_5s_sample_max_MiB": 4367.0,
      "sampling_scope": "Whole-card nominal 5-second samples; may miss peaks; not an allocator peak."
    }
  },
  "native_train_seconds_per_epoch": 129.84565333706158,
  "COCO_scorer_actual_events": {
    "train": {
      "actual_failed_attempt_count": 0,
      "failed_attempt_events": [],
      "recovered_events": [],
      "independent_native_attempts": 1,
      "scope": "Actual printed failed/recovered events, not configured maximum attempts."
    },
    "best": {
      "actual_failed_attempt_count": 0,
      "failed_attempt_events": [],
      "recovered_events": [],
      "independent_native_attempts": 1,
      "scope": "Actual printed failed/recovered events, not configured maximum attempts."
    },
    "last": {
      "actual_failed_attempt_count": 0,
      "failed_attempt_events": [],
      "recovered_events": [],
      "independent_native_attempts": 1,
      "scope": "Actual printed failed/recovered events, not configured maximum attempts."
    }
  }
}
```

本组原生合计秒：8554.168754135026；共享checks/CPU审核/发布等待不计入本组预算。

本组smoke原COCO加载行：

```text
COCO_WEIGHT_LOAD {"matched_keys": 721, "source_keys": 736, "model_keys": 737, "reinitialized_keys": ["decoder.denoising_class_embed.weight", "decoder.enc_score_head.weight", "decoder.enc_score_head.bias", "decoder.dec_score_head.0.weight", "decoder.dec_score_head.0.bias", "decoder.dec_score_head.1.weight", "decoder.dec_score_head.1.bias", "decoder.dec_score_head.2.weight", "decoder.dec_score_head.2.bias", "decoder.dec_score_head.3.weight", "decoder.dec_score_head.3.bias", "decoder.dec_score_head.4.weight", "decoder.dec_score_head.4.bias", "decoder.dec_score_head.5.weight", "decoder.dec_score_head.5.bias", "decoder.static_query.embed.weight"]}
```

真实CPU checks：257项，skip=1。五组smoke实际状态按证据保存，失败/跳组不写为成功。

实际CPUS=`0,1,2,3,4,5,6,7,8,9,10,11,12,13,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31`，排除`[14, 15]`；完整native亲和性原快照见receipt。

inspect complete，errors/warnings为空；catalog旧104项保持，新增至105，duplicates不变。归档`results/runs/rtdetr_vs_yolo26/SQ2_s42`；小文件逐源字节、日志head200/tail5000核对。完整console、权重及原预测保留服务器。执行克隆C与原R保持，原R无Git操作。

本辅助仅生成两条本地提交；正常push、官方原blob、本地包、issue全文及真实四证ACK仍待完成。其余SQ组、最终CPU诊断/完整对比及最终退出释放按真实进度继续；不得重跑成功native。科研解释和台账由Claude负责。

当前仍存活控制器的taskset只读快照（不补造已退出native进程的输出）：

```text
pid 1508197 的当前亲和力列表：0-13,16-31
```

五组smoke原COCO_WEIGHT_LOAD（实际失败者保留失败状态）：

```text
SQ1 COCO_WEIGHT_LOAD {"matched_keys": 721, "source_keys": 736, "model_keys": 737, "reinitialized_keys": ["decoder.denoising_class_embed.weight", "decoder.enc_score_head.weight", "decoder.enc_score_head.bias", "decoder.dec_score_head.0.weight", "decoder.dec_score_head.0.bias", "decoder.dec_score_head.1.weight", "decoder.dec_score_head.1.bias", "decoder.dec_score_head.2.weight", "decoder.dec_score_head.2.bias", "decoder.dec_score_head.3.weight", "decoder.dec_score_head.3.bias", "decoder.dec_score_head.4.weight", "decoder.dec_score_head.4.bias", "decoder.dec_score_head.5.weight", "decoder.dec_score_head.5.bias", "decoder.static_query.embed.weight"]}
SQ2 COCO_WEIGHT_LOAD {"matched_keys": 721, "source_keys": 736, "model_keys": 737, "reinitialized_keys": ["decoder.denoising_class_embed.weight", "decoder.enc_score_head.weight", "decoder.enc_score_head.bias", "decoder.dec_score_head.0.weight", "decoder.dec_score_head.0.bias", "decoder.dec_score_head.1.weight", "decoder.dec_score_head.1.bias", "decoder.dec_score_head.2.weight", "decoder.dec_score_head.2.bias", "decoder.dec_score_head.3.weight", "decoder.dec_score_head.3.bias", "decoder.dec_score_head.4.weight", "decoder.dec_score_head.4.bias", "decoder.dec_score_head.5.weight", "decoder.dec_score_head.5.bias", "decoder.static_query.embed.weight"]}
SQ3 COCO_WEIGHT_LOAD {"matched_keys": 721, "source_keys": 736, "model_keys": 739, "reinitialized_keys": ["decoder.denoising_class_embed.weight", "decoder.enc_score_head.weight", "decoder.enc_score_head.bias", "decoder.dec_score_head.0.weight", "decoder.dec_score_head.0.bias", "decoder.dec_score_head.1.weight", "decoder.dec_score_head.1.bias", "decoder.dec_score_head.2.weight", "decoder.dec_score_head.2.bias", "decoder.dec_score_head.3.weight", "decoder.dec_score_head.3.bias", "decoder.dec_score_head.4.weight", "decoder.dec_score_head.4.bias", "decoder.dec_score_head.5.weight", "decoder.dec_score_head.5.bias", "decoder.static_query.embed.weight", "decoder.static_query.proj.weight", "decoder.static_query.proj.bias"]}
SQ4 COCO_WEIGHT_LOAD {"matched_keys": 721, "source_keys": 736, "model_keys": 739, "reinitialized_keys": ["decoder.denoising_class_embed.weight", "decoder.enc_score_head.weight", "decoder.enc_score_head.bias", "decoder.dec_score_head.0.weight", "decoder.dec_score_head.0.bias", "decoder.dec_score_head.1.weight", "decoder.dec_score_head.1.bias", "decoder.dec_score_head.2.weight", "decoder.dec_score_head.2.bias", "decoder.dec_score_head.3.weight", "decoder.dec_score_head.3.bias", "decoder.dec_score_head.4.weight", "decoder.dec_score_head.4.bias", "decoder.dec_score_head.5.weight", "decoder.dec_score_head.5.bias", "decoder.static_query.embed.weight", "decoder.static_query.gate.weight", "decoder.static_query.gate.bias"]}
SQ5 COCO_WEIGHT_LOAD {"matched_keys": 721, "source_keys": 736, "model_keys": 743, "reinitialized_keys": ["decoder.denoising_class_embed.weight", "decoder.enc_score_head.weight", "decoder.enc_score_head.bias", "decoder.dec_score_head.0.weight", "decoder.dec_score_head.0.bias", "decoder.dec_score_head.1.weight", "decoder.dec_score_head.1.bias", "decoder.dec_score_head.2.weight", "decoder.dec_score_head.2.bias", "decoder.dec_score_head.3.weight", "decoder.dec_score_head.3.bias", "decoder.dec_score_head.4.weight", "decoder.dec_score_head.4.bias", "decoder.dec_score_head.5.weight", "decoder.dec_score_head.5.bias", "decoder.static_query.embed.weight", "decoder.static_query.gate.weight", "decoder.static_query.gate.bias", "decoder.static_query.attn.in_proj_weight", "decoder.static_query.attn.in_proj_bias", "decoder.static_query.attn.out_proj.weight", "decoder.static_query.attn.out_proj.bias"]}
```


<!-- issue112_SQ3_phase -->
## 2026-11-10：SQ3阶段归档，#112尚未全部交付

冻结执行`7ff899f596983f287ac146a33121fabd25597552`，发布基线`c1563929ef26dbacbbaef5d220a37b0689275062`。R50完整COCO fresh、A6协议、seed42、1280 stretch、official、batch6/effective6/accum1、120轮上限/lr100/早停20；融合`concat_linear`，无蒸馏。实际停止83轮/best63，停止原因`early_stopping`。train/best/last与独立CPU核验均真实RC0。

|正式权重|epoch|AP50:95 %|AP50 %|AP75 %|
|---|---:|---:|---:|---:|
|best|63|50.081499|70.958347|48.916403|
|last|83|49.744462|70.409403|47.431447|

|类别|best AP50:95 %|last AP50:95 %|
|---|---:|---:|
|overlap|55.508820|54.689670|
|porosity|14.375657|14.089003|
|slag|27.472196|27.752824|
|spatter|13.548867|11.762705|
|undercut|95.131220|95.248875|
|weld|94.452238|94.923693|

weld为合格焊缝，undercut为咬边。AP来自独立重载best/last在同一验证集上的正式评估，不是独立测试；AR@100不是固定阈值Recall。CPU辅助只核元数据、日志、预测和权重身份，不声称额外张量重载。

原COCO_WEIGHT_LOAD（静态键与原类别键以精确列表核对）：

```text
COCO_WEIGHT_LOAD {"matched_keys": 721, "source_keys": 736, "model_keys": 739, "reinitialized_keys": ["decoder.denoising_class_embed.weight", "decoder.enc_score_head.weight", "decoder.enc_score_head.bias", "decoder.dec_score_head.0.weight", "decoder.dec_score_head.0.bias", "decoder.dec_score_head.1.weight", "decoder.dec_score_head.1.bias", "decoder.dec_score_head.2.weight", "decoder.dec_score_head.2.bias", "decoder.dec_score_head.3.weight", "decoder.dec_score_head.3.bias", "decoder.dec_score_head.4.weight", "decoder.dec_score_head.4.bias", "decoder.dec_score_head.5.weight", "decoder.dec_score_head.5.bias", "decoder.static_query.embed.weight", "decoder.static_query.proj.weight", "decoder.static_query.proj.bias"]}
```

资源/耗时/scorer实际事件（整卡5秒采样可能漏峰，与原allocated/reserved分别报告；19800秒只计本组smoke+train+best+last）：

```json
{
  "resources": {
    "elapsed_seconds": 10781.621903291001,
    "peak_allocated_mib": 16725.400390625,
    "peak_reserved_mib": 17860.0
  },
  "stage_resources": {
    "train": {
      "native_seconds": 10788.758009383979,
      "whole_card_5s_sample_max_MiB": 19012.0,
      "sampling_scope": "Whole-card nominal 5-second samples; may miss peaks; not an allocator peak."
    },
    "best": {
      "native_seconds": 32.18904174398631,
      "whole_card_5s_sample_max_MiB": 4367.0,
      "sampling_scope": "Whole-card nominal 5-second samples; may miss peaks; not an allocator peak."
    },
    "last": {
      "native_seconds": 32.69234612697619,
      "whole_card_5s_sample_max_MiB": 4367.0,
      "sampling_scope": "Whole-card nominal 5-second samples; may miss peaks; not an allocator peak."
    }
  },
  "native_train_seconds_per_epoch": 129.98503625763828,
  "COCO_scorer_actual_events": {
    "train": {
      "actual_failed_attempt_count": 0,
      "failed_attempt_events": [],
      "recovered_events": [],
      "independent_native_attempts": 1,
      "scope": "Actual printed failed/recovered events, not configured maximum attempts."
    },
    "best": {
      "actual_failed_attempt_count": 0,
      "failed_attempt_events": [],
      "recovered_events": [],
      "independent_native_attempts": 1,
      "scope": "Actual printed failed/recovered events, not configured maximum attempts."
    },
    "last": {
      "actual_failed_attempt_count": 0,
      "failed_attempt_events": [],
      "recovered_events": [],
      "independent_native_attempts": 1,
      "scope": "Actual printed failed/recovered events, not configured maximum attempts."
    }
  }
}
```

本组原生合计秒：10902.468167807936；共享checks/CPU审核/发布等待不计入本组预算。

本组smoke原COCO加载行：

```text
COCO_WEIGHT_LOAD {"matched_keys": 721, "source_keys": 736, "model_keys": 739, "reinitialized_keys": ["decoder.denoising_class_embed.weight", "decoder.enc_score_head.weight", "decoder.enc_score_head.bias", "decoder.dec_score_head.0.weight", "decoder.dec_score_head.0.bias", "decoder.dec_score_head.1.weight", "decoder.dec_score_head.1.bias", "decoder.dec_score_head.2.weight", "decoder.dec_score_head.2.bias", "decoder.dec_score_head.3.weight", "decoder.dec_score_head.3.bias", "decoder.dec_score_head.4.weight", "decoder.dec_score_head.4.bias", "decoder.dec_score_head.5.weight", "decoder.dec_score_head.5.bias", "decoder.static_query.embed.weight", "decoder.static_query.proj.weight", "decoder.static_query.proj.bias"]}
```

真实CPU checks：257项，skip=1。五组smoke实际状态按证据保存，失败/跳组不写为成功。

实际CPUS=`0,1,2,3,4,5,6,7,8,9,10,11,12,13,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31`，排除`[14, 15]`；完整native亲和性原快照见receipt。

inspect complete，errors/warnings为空；catalog旧105项保持，新增至106，duplicates不变。归档`results/runs/rtdetr_vs_yolo26/SQ3_s42`；小文件逐源字节、日志head200/tail5000核对。完整console、权重及原预测保留服务器。执行克隆C与原R保持，原R无Git操作。

本辅助仅生成两条本地提交；正常push、官方原blob、本地包、issue全文及真实四证ACK仍待完成。其余SQ组、最终CPU诊断/完整对比及最终退出释放按真实进度继续；不得重跑成功native。科研解释和台账由Claude负责。

当前仍存活控制器的taskset只读快照（不补造已退出native进程的输出）：

```text
pid 1508197 的当前亲和力列表：0-13,16-31
```

五组smoke原COCO_WEIGHT_LOAD（实际失败者保留失败状态）：

```text
SQ1 COCO_WEIGHT_LOAD {"matched_keys": 721, "source_keys": 736, "model_keys": 737, "reinitialized_keys": ["decoder.denoising_class_embed.weight", "decoder.enc_score_head.weight", "decoder.enc_score_head.bias", "decoder.dec_score_head.0.weight", "decoder.dec_score_head.0.bias", "decoder.dec_score_head.1.weight", "decoder.dec_score_head.1.bias", "decoder.dec_score_head.2.weight", "decoder.dec_score_head.2.bias", "decoder.dec_score_head.3.weight", "decoder.dec_score_head.3.bias", "decoder.dec_score_head.4.weight", "decoder.dec_score_head.4.bias", "decoder.dec_score_head.5.weight", "decoder.dec_score_head.5.bias", "decoder.static_query.embed.weight"]}
SQ2 COCO_WEIGHT_LOAD {"matched_keys": 721, "source_keys": 736, "model_keys": 737, "reinitialized_keys": ["decoder.denoising_class_embed.weight", "decoder.enc_score_head.weight", "decoder.enc_score_head.bias", "decoder.dec_score_head.0.weight", "decoder.dec_score_head.0.bias", "decoder.dec_score_head.1.weight", "decoder.dec_score_head.1.bias", "decoder.dec_score_head.2.weight", "decoder.dec_score_head.2.bias", "decoder.dec_score_head.3.weight", "decoder.dec_score_head.3.bias", "decoder.dec_score_head.4.weight", "decoder.dec_score_head.4.bias", "decoder.dec_score_head.5.weight", "decoder.dec_score_head.5.bias", "decoder.static_query.embed.weight"]}
SQ3 COCO_WEIGHT_LOAD {"matched_keys": 721, "source_keys": 736, "model_keys": 739, "reinitialized_keys": ["decoder.denoising_class_embed.weight", "decoder.enc_score_head.weight", "decoder.enc_score_head.bias", "decoder.dec_score_head.0.weight", "decoder.dec_score_head.0.bias", "decoder.dec_score_head.1.weight", "decoder.dec_score_head.1.bias", "decoder.dec_score_head.2.weight", "decoder.dec_score_head.2.bias", "decoder.dec_score_head.3.weight", "decoder.dec_score_head.3.bias", "decoder.dec_score_head.4.weight", "decoder.dec_score_head.4.bias", "decoder.dec_score_head.5.weight", "decoder.dec_score_head.5.bias", "decoder.static_query.embed.weight", "decoder.static_query.proj.weight", "decoder.static_query.proj.bias"]}
SQ4 COCO_WEIGHT_LOAD {"matched_keys": 721, "source_keys": 736, "model_keys": 739, "reinitialized_keys": ["decoder.denoising_class_embed.weight", "decoder.enc_score_head.weight", "decoder.enc_score_head.bias", "decoder.dec_score_head.0.weight", "decoder.dec_score_head.0.bias", "decoder.dec_score_head.1.weight", "decoder.dec_score_head.1.bias", "decoder.dec_score_head.2.weight", "decoder.dec_score_head.2.bias", "decoder.dec_score_head.3.weight", "decoder.dec_score_head.3.bias", "decoder.dec_score_head.4.weight", "decoder.dec_score_head.4.bias", "decoder.dec_score_head.5.weight", "decoder.dec_score_head.5.bias", "decoder.static_query.embed.weight", "decoder.static_query.gate.weight", "decoder.static_query.gate.bias"]}
SQ5 COCO_WEIGHT_LOAD {"matched_keys": 721, "source_keys": 736, "model_keys": 743, "reinitialized_keys": ["decoder.denoising_class_embed.weight", "decoder.enc_score_head.weight", "decoder.enc_score_head.bias", "decoder.dec_score_head.0.weight", "decoder.dec_score_head.0.bias", "decoder.dec_score_head.1.weight", "decoder.dec_score_head.1.bias", "decoder.dec_score_head.2.weight", "decoder.dec_score_head.2.bias", "decoder.dec_score_head.3.weight", "decoder.dec_score_head.3.bias", "decoder.dec_score_head.4.weight", "decoder.dec_score_head.4.bias", "decoder.dec_score_head.5.weight", "decoder.dec_score_head.5.bias", "decoder.static_query.embed.weight", "decoder.static_query.gate.weight", "decoder.static_query.gate.bias", "decoder.static_query.attn.in_proj_weight", "decoder.static_query.attn.in_proj_bias", "decoder.static_query.attn.out_proj.weight", "decoder.static_query.attn.out_proj.bias"]}
```


<!-- issue112_SQ4_phase -->
## 2026-11-10：SQ4阶段归档，#112尚未全部交付

冻结执行`7ff899f596983f287ac146a33121fabd25597552`，发布基线`1f9b8fe559ac26500b4c8fc562f9eafbc3a8f86b`。R50完整COCO fresh、A6协议、seed42、1280 stretch、official、batch6/effective6/accum1、120轮上限/lr100/早停20；融合`concat_gate`，无蒸馏。实际停止66轮/best46，停止原因`early_stopping`。train/best/last与独立CPU核验均真实RC0。

|正式权重|epoch|AP50:95 %|AP50 %|AP75 %|
|---|---:|---:|---:|---:|
|best|46|50.267796|70.820407|49.510907|
|last|66|50.143024|70.601906|48.963566|

|类别|best AP50:95 %|last AP50:95 %|
|---|---:|---:|
|overlap|56.283907|54.162831|
|porosity|14.667494|14.664745|
|slag|27.957950|28.354347|
|spatter|14.068050|13.710697|
|undercut|94.574519|95.312239|
|weld|94.054856|94.653282|

weld为合格焊缝，undercut为咬边。AP来自独立重载best/last在同一验证集上的正式评估，不是独立测试；AR@100不是固定阈值Recall。CPU辅助只核元数据、日志、预测和权重身份，不声称额外张量重载。

原COCO_WEIGHT_LOAD（静态键与原类别键以精确列表核对）：

```text
COCO_WEIGHT_LOAD {"matched_keys": 721, "source_keys": 736, "model_keys": 739, "reinitialized_keys": ["decoder.denoising_class_embed.weight", "decoder.enc_score_head.weight", "decoder.enc_score_head.bias", "decoder.dec_score_head.0.weight", "decoder.dec_score_head.0.bias", "decoder.dec_score_head.1.weight", "decoder.dec_score_head.1.bias", "decoder.dec_score_head.2.weight", "decoder.dec_score_head.2.bias", "decoder.dec_score_head.3.weight", "decoder.dec_score_head.3.bias", "decoder.dec_score_head.4.weight", "decoder.dec_score_head.4.bias", "decoder.dec_score_head.5.weight", "decoder.dec_score_head.5.bias", "decoder.static_query.embed.weight", "decoder.static_query.gate.weight", "decoder.static_query.gate.bias"]}
```

资源/耗时/scorer实际事件（整卡5秒采样可能漏峰，与原allocated/reserved分别报告；19800秒只计本组smoke+train+best+last）：

```json
{
  "resources": {
    "elapsed_seconds": 8562.816608060995,
    "peak_allocated_mib": 16726.279296875,
    "peak_reserved_mib": 17858.0
  },
  "stage_resources": {
    "train": {
      "native_seconds": 8570.211730620009,
      "whole_card_5s_sample_max_MiB": 19007.0,
      "sampling_scope": "Whole-card nominal 5-second samples; may miss peaks; not an allocator peak."
    },
    "best": {
      "native_seconds": 32.21516867101309,
      "whole_card_5s_sample_max_MiB": 4367.0,
      "sampling_scope": "Whole-card nominal 5-second samples; may miss peaks; not an allocator peak."
    },
    "last": {
      "native_seconds": 32.71444630602491,
      "whole_card_5s_sample_max_MiB": 4367.0,
      "sampling_scope": "Whole-card nominal 5-second samples; may miss peaks; not an allocator peak."
    }
  },
  "native_train_seconds_per_epoch": 129.85169288818196,
  "COCO_scorer_actual_events": {
    "train": {
      "actual_failed_attempt_count": 0,
      "failed_attempt_events": [],
      "recovered_events": [],
      "independent_native_attempts": 1,
      "scope": "Actual printed failed/recovered events, not configured maximum attempts."
    },
    "best": {
      "actual_failed_attempt_count": 0,
      "failed_attempt_events": [],
      "recovered_events": [],
      "independent_native_attempts": 1,
      "scope": "Actual printed failed/recovered events, not configured maximum attempts."
    },
    "last": {
      "actual_failed_attempt_count": 0,
      "failed_attempt_events": [],
      "recovered_events": [],
      "independent_native_attempts": 1,
      "scope": "Actual printed failed/recovered events, not configured maximum attempts."
    }
  }
}
```

本组原生合计秒：8683.958827744034；共享checks/CPU审核/发布等待不计入本组预算。

本组smoke原COCO加载行：

```text
COCO_WEIGHT_LOAD {"matched_keys": 721, "source_keys": 736, "model_keys": 739, "reinitialized_keys": ["decoder.denoising_class_embed.weight", "decoder.enc_score_head.weight", "decoder.enc_score_head.bias", "decoder.dec_score_head.0.weight", "decoder.dec_score_head.0.bias", "decoder.dec_score_head.1.weight", "decoder.dec_score_head.1.bias", "decoder.dec_score_head.2.weight", "decoder.dec_score_head.2.bias", "decoder.dec_score_head.3.weight", "decoder.dec_score_head.3.bias", "decoder.dec_score_head.4.weight", "decoder.dec_score_head.4.bias", "decoder.dec_score_head.5.weight", "decoder.dec_score_head.5.bias", "decoder.static_query.embed.weight", "decoder.static_query.gate.weight", "decoder.static_query.gate.bias"]}
```

真实CPU checks：257项，skip=1。五组smoke实际状态按证据保存，失败/跳组不写为成功。

实际CPUS=`0,1,2,3,4,5,6,7,8,9,10,11,12,13,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31`，排除`[14, 15]`；完整native亲和性原快照见receipt。

inspect complete，errors/warnings为空；catalog旧106项保持，新增至107，duplicates不变。归档`results/runs/rtdetr_vs_yolo26/SQ4_s42`；小文件逐源字节、日志head200/tail5000核对。完整console、权重及原预测保留服务器。执行克隆C与原R保持，原R无Git操作。

本辅助仅生成两条本地提交；正常push、官方原blob、本地包、issue全文及真实四证ACK仍待完成。其余SQ组、最终CPU诊断/完整对比及最终退出释放按真实进度继续；不得重跑成功native。科研解释和台账由Claude负责。

当前仍存活控制器的taskset只读快照（不补造已退出native进程的输出）：

```text
pid 1508197 的当前亲和力列表：0-13,16-31
```

五组smoke原COCO_WEIGHT_LOAD（实际失败者保留失败状态）：

```text
SQ1 COCO_WEIGHT_LOAD {"matched_keys": 721, "source_keys": 736, "model_keys": 737, "reinitialized_keys": ["decoder.denoising_class_embed.weight", "decoder.enc_score_head.weight", "decoder.enc_score_head.bias", "decoder.dec_score_head.0.weight", "decoder.dec_score_head.0.bias", "decoder.dec_score_head.1.weight", "decoder.dec_score_head.1.bias", "decoder.dec_score_head.2.weight", "decoder.dec_score_head.2.bias", "decoder.dec_score_head.3.weight", "decoder.dec_score_head.3.bias", "decoder.dec_score_head.4.weight", "decoder.dec_score_head.4.bias", "decoder.dec_score_head.5.weight", "decoder.dec_score_head.5.bias", "decoder.static_query.embed.weight"]}
SQ2 COCO_WEIGHT_LOAD {"matched_keys": 721, "source_keys": 736, "model_keys": 737, "reinitialized_keys": ["decoder.denoising_class_embed.weight", "decoder.enc_score_head.weight", "decoder.enc_score_head.bias", "decoder.dec_score_head.0.weight", "decoder.dec_score_head.0.bias", "decoder.dec_score_head.1.weight", "decoder.dec_score_head.1.bias", "decoder.dec_score_head.2.weight", "decoder.dec_score_head.2.bias", "decoder.dec_score_head.3.weight", "decoder.dec_score_head.3.bias", "decoder.dec_score_head.4.weight", "decoder.dec_score_head.4.bias", "decoder.dec_score_head.5.weight", "decoder.dec_score_head.5.bias", "decoder.static_query.embed.weight"]}
SQ3 COCO_WEIGHT_LOAD {"matched_keys": 721, "source_keys": 736, "model_keys": 739, "reinitialized_keys": ["decoder.denoising_class_embed.weight", "decoder.enc_score_head.weight", "decoder.enc_score_head.bias", "decoder.dec_score_head.0.weight", "decoder.dec_score_head.0.bias", "decoder.dec_score_head.1.weight", "decoder.dec_score_head.1.bias", "decoder.dec_score_head.2.weight", "decoder.dec_score_head.2.bias", "decoder.dec_score_head.3.weight", "decoder.dec_score_head.3.bias", "decoder.dec_score_head.4.weight", "decoder.dec_score_head.4.bias", "decoder.dec_score_head.5.weight", "decoder.dec_score_head.5.bias", "decoder.static_query.embed.weight", "decoder.static_query.proj.weight", "decoder.static_query.proj.bias"]}
SQ4 COCO_WEIGHT_LOAD {"matched_keys": 721, "source_keys": 736, "model_keys": 739, "reinitialized_keys": ["decoder.denoising_class_embed.weight", "decoder.enc_score_head.weight", "decoder.enc_score_head.bias", "decoder.dec_score_head.0.weight", "decoder.dec_score_head.0.bias", "decoder.dec_score_head.1.weight", "decoder.dec_score_head.1.bias", "decoder.dec_score_head.2.weight", "decoder.dec_score_head.2.bias", "decoder.dec_score_head.3.weight", "decoder.dec_score_head.3.bias", "decoder.dec_score_head.4.weight", "decoder.dec_score_head.4.bias", "decoder.dec_score_head.5.weight", "decoder.dec_score_head.5.bias", "decoder.static_query.embed.weight", "decoder.static_query.gate.weight", "decoder.static_query.gate.bias"]}
SQ5 COCO_WEIGHT_LOAD {"matched_keys": 721, "source_keys": 736, "model_keys": 743, "reinitialized_keys": ["decoder.denoising_class_embed.weight", "decoder.enc_score_head.weight", "decoder.enc_score_head.bias", "decoder.dec_score_head.0.weight", "decoder.dec_score_head.0.bias", "decoder.dec_score_head.1.weight", "decoder.dec_score_head.1.bias", "decoder.dec_score_head.2.weight", "decoder.dec_score_head.2.bias", "decoder.dec_score_head.3.weight", "decoder.dec_score_head.3.bias", "decoder.dec_score_head.4.weight", "decoder.dec_score_head.4.bias", "decoder.dec_score_head.5.weight", "decoder.dec_score_head.5.bias", "decoder.static_query.embed.weight", "decoder.static_query.gate.weight", "decoder.static_query.gate.bias", "decoder.static_query.attn.in_proj_weight", "decoder.static_query.attn.in_proj_bias", "decoder.static_query.attn.out_proj.weight", "decoder.static_query.attn.out_proj.bias"]}
```


<!-- issue112_SQ5_phase -->
## 2026-11-11：SQ5阶段归档，#112尚未全部交付

冻结执行`7ff899f596983f287ac146a33121fabd25597552`，发布基线`1f7be0ad616a40581fc945f145d59541b18822de`。R50完整COCO fresh、A6协议、seed42、1280 stretch、official、batch6/effective6/accum1、120轮上限/lr100/早停20；融合`cross_attn_gate`，无蒸馏。实际停止79轮/best59，停止原因`early_stopping`。train/best/last与独立CPU核验均真实RC0。

|正式权重|epoch|AP50:95 %|AP50 %|AP75 %|
|---|---:|---:|---:|---:|
|best|59|49.900251|69.641022|49.213759|
|last|79|49.521532|69.635335|47.638875|

|类别|best AP50:95 %|last AP50:95 %|
|---|---:|---:|
|overlap|55.230169|54.563359|
|porosity|13.314054|13.390300|
|slag|27.538865|26.535790|
|spatter|14.190222|14.032038|
|undercut|94.829624|94.556387|
|weld|94.298570|94.051318|

weld为合格焊缝，undercut为咬边。AP来自独立重载best/last在同一验证集上的正式评估，不是独立测试；AR@100不是固定阈值Recall。CPU辅助只核元数据、日志、预测和权重身份，不声称额外张量重载。

原COCO_WEIGHT_LOAD（静态键与原类别键以精确列表核对）：

```text
COCO_WEIGHT_LOAD {"matched_keys": 721, "source_keys": 736, "model_keys": 743, "reinitialized_keys": ["decoder.denoising_class_embed.weight", "decoder.enc_score_head.weight", "decoder.enc_score_head.bias", "decoder.dec_score_head.0.weight", "decoder.dec_score_head.0.bias", "decoder.dec_score_head.1.weight", "decoder.dec_score_head.1.bias", "decoder.dec_score_head.2.weight", "decoder.dec_score_head.2.bias", "decoder.dec_score_head.3.weight", "decoder.dec_score_head.3.bias", "decoder.dec_score_head.4.weight", "decoder.dec_score_head.4.bias", "decoder.dec_score_head.5.weight", "decoder.dec_score_head.5.bias", "decoder.static_query.embed.weight", "decoder.static_query.gate.weight", "decoder.static_query.gate.bias", "decoder.static_query.attn.in_proj_weight", "decoder.static_query.attn.in_proj_bias", "decoder.static_query.attn.out_proj.weight", "decoder.static_query.attn.out_proj.bias"]}
```

资源/耗时/scorer实际事件（整卡5秒采样可能漏峰，与原allocated/reserved分别报告；19800秒只计本组smoke+train+best+last）：

```json
{
  "resources": {
    "elapsed_seconds": 10250.26845839998,
    "peak_allocated_mib": 16739.6357421875,
    "peak_reserved_mib": 17886.0
  },
  "stage_resources": {
    "train": {
      "native_seconds": 10257.727368014981,
      "whole_card_5s_sample_max_MiB": 19035.0,
      "sampling_scope": "Whole-card nominal 5-second samples; may miss peaks; not an allocator peak."
    },
    "best": {
      "native_seconds": 32.19719991995953,
      "whole_card_5s_sample_max_MiB": 4369.0,
      "sampling_scope": "Whole-card nominal 5-second samples; may miss peaks; not an allocator peak."
    },
    "last": {
      "native_seconds": 32.208470250014216,
      "whole_card_5s_sample_max_MiB": 4369.0,
      "sampling_scope": "Whole-card nominal 5-second samples; may miss peaks; not an allocator peak."
    }
  },
  "native_train_seconds_per_epoch": 129.84465022803772,
  "COCO_scorer_actual_events": {
    "train": {
      "actual_failed_attempt_count": 0,
      "failed_attempt_events": [],
      "recovered_events": [],
      "independent_native_attempts": 1,
      "scope": "Actual printed failed/recovered events, not configured maximum attempts."
    },
    "best": {
      "actual_failed_attempt_count": 0,
      "failed_attempt_events": [],
      "recovered_events": [],
      "independent_native_attempts": 1,
      "scope": "Actual printed failed/recovered events, not configured maximum attempts."
    },
    "last": {
      "actual_failed_attempt_count": 0,
      "failed_attempt_events": [],
      "recovered_events": [],
      "independent_native_attempts": 1,
      "scope": "Actual printed failed/recovered events, not configured maximum attempts."
    }
  }
}
```

本组原生合计秒：10370.93165372897；共享checks/CPU审核/发布等待不计入本组预算。

本组smoke原COCO加载行：

```text
COCO_WEIGHT_LOAD {"matched_keys": 721, "source_keys": 736, "model_keys": 743, "reinitialized_keys": ["decoder.denoising_class_embed.weight", "decoder.enc_score_head.weight", "decoder.enc_score_head.bias", "decoder.dec_score_head.0.weight", "decoder.dec_score_head.0.bias", "decoder.dec_score_head.1.weight", "decoder.dec_score_head.1.bias", "decoder.dec_score_head.2.weight", "decoder.dec_score_head.2.bias", "decoder.dec_score_head.3.weight", "decoder.dec_score_head.3.bias", "decoder.dec_score_head.4.weight", "decoder.dec_score_head.4.bias", "decoder.dec_score_head.5.weight", "decoder.dec_score_head.5.bias", "decoder.static_query.embed.weight", "decoder.static_query.gate.weight", "decoder.static_query.gate.bias", "decoder.static_query.attn.in_proj_weight", "decoder.static_query.attn.in_proj_bias", "decoder.static_query.attn.out_proj.weight", "decoder.static_query.attn.out_proj.bias"]}
```

真实CPU checks：257项，skip=1。五组smoke实际状态按证据保存，失败/跳组不写为成功。

实际CPUS=`0,1,2,3,4,5,6,7,8,9,10,11,12,13,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31`，排除`[14, 15]`；完整native亲和性原快照见receipt。

inspect complete，errors/warnings为空；catalog旧107项保持，新增至108，duplicates不变。归档`results/runs/rtdetr_vs_yolo26/SQ5_s42`；小文件逐源字节、日志head200/tail5000核对。完整console、权重及原预测保留服务器。执行克隆C与原R保持，原R无Git操作。

本辅助仅生成两条本地提交；正常push、官方原blob、本地包、issue全文及真实四证ACK仍待完成。其余SQ组、最终CPU诊断/完整对比及最终退出释放按真实进度继续；不得重跑成功native。科研解释和台账由Claude负责。

当前仍存活控制器的taskset只读快照（不补造已退出native进程的输出）：

```text
pid 1508197 的当前亲和力列表：0-13,16-31
```

五组smoke原COCO_WEIGHT_LOAD（实际失败者保留失败状态）：

```text
SQ1 COCO_WEIGHT_LOAD {"matched_keys": 721, "source_keys": 736, "model_keys": 737, "reinitialized_keys": ["decoder.denoising_class_embed.weight", "decoder.enc_score_head.weight", "decoder.enc_score_head.bias", "decoder.dec_score_head.0.weight", "decoder.dec_score_head.0.bias", "decoder.dec_score_head.1.weight", "decoder.dec_score_head.1.bias", "decoder.dec_score_head.2.weight", "decoder.dec_score_head.2.bias", "decoder.dec_score_head.3.weight", "decoder.dec_score_head.3.bias", "decoder.dec_score_head.4.weight", "decoder.dec_score_head.4.bias", "decoder.dec_score_head.5.weight", "decoder.dec_score_head.5.bias", "decoder.static_query.embed.weight"]}
SQ2 COCO_WEIGHT_LOAD {"matched_keys": 721, "source_keys": 736, "model_keys": 737, "reinitialized_keys": ["decoder.denoising_class_embed.weight", "decoder.enc_score_head.weight", "decoder.enc_score_head.bias", "decoder.dec_score_head.0.weight", "decoder.dec_score_head.0.bias", "decoder.dec_score_head.1.weight", "decoder.dec_score_head.1.bias", "decoder.dec_score_head.2.weight", "decoder.dec_score_head.2.bias", "decoder.dec_score_head.3.weight", "decoder.dec_score_head.3.bias", "decoder.dec_score_head.4.weight", "decoder.dec_score_head.4.bias", "decoder.dec_score_head.5.weight", "decoder.dec_score_head.5.bias", "decoder.static_query.embed.weight"]}
SQ3 COCO_WEIGHT_LOAD {"matched_keys": 721, "source_keys": 736, "model_keys": 739, "reinitialized_keys": ["decoder.denoising_class_embed.weight", "decoder.enc_score_head.weight", "decoder.enc_score_head.bias", "decoder.dec_score_head.0.weight", "decoder.dec_score_head.0.bias", "decoder.dec_score_head.1.weight", "decoder.dec_score_head.1.bias", "decoder.dec_score_head.2.weight", "decoder.dec_score_head.2.bias", "decoder.dec_score_head.3.weight", "decoder.dec_score_head.3.bias", "decoder.dec_score_head.4.weight", "decoder.dec_score_head.4.bias", "decoder.dec_score_head.5.weight", "decoder.dec_score_head.5.bias", "decoder.static_query.embed.weight", "decoder.static_query.proj.weight", "decoder.static_query.proj.bias"]}
SQ4 COCO_WEIGHT_LOAD {"matched_keys": 721, "source_keys": 736, "model_keys": 739, "reinitialized_keys": ["decoder.denoising_class_embed.weight", "decoder.enc_score_head.weight", "decoder.enc_score_head.bias", "decoder.dec_score_head.0.weight", "decoder.dec_score_head.0.bias", "decoder.dec_score_head.1.weight", "decoder.dec_score_head.1.bias", "decoder.dec_score_head.2.weight", "decoder.dec_score_head.2.bias", "decoder.dec_score_head.3.weight", "decoder.dec_score_head.3.bias", "decoder.dec_score_head.4.weight", "decoder.dec_score_head.4.bias", "decoder.dec_score_head.5.weight", "decoder.dec_score_head.5.bias", "decoder.static_query.embed.weight", "decoder.static_query.gate.weight", "decoder.static_query.gate.bias"]}
SQ5 COCO_WEIGHT_LOAD {"matched_keys": 721, "source_keys": 736, "model_keys": 743, "reinitialized_keys": ["decoder.denoising_class_embed.weight", "decoder.enc_score_head.weight", "decoder.enc_score_head.bias", "decoder.dec_score_head.0.weight", "decoder.dec_score_head.0.bias", "decoder.dec_score_head.1.weight", "decoder.dec_score_head.1.bias", "decoder.dec_score_head.2.weight", "decoder.dec_score_head.2.bias", "decoder.dec_score_head.3.weight", "decoder.dec_score_head.3.bias", "decoder.dec_score_head.4.weight", "decoder.dec_score_head.4.bias", "decoder.dec_score_head.5.weight", "decoder.dec_score_head.5.bias", "decoder.static_query.embed.weight", "decoder.static_query.gate.weight", "decoder.static_query.gate.bias", "decoder.static_query.attn.in_proj_weight", "decoder.static_query.attn.in_proj_bias", "decoder.static_query.attn.out_proj.weight", "decoder.static_query.attn.out_proj.bias"]}
```


<!-- issue112_final_factual_archive -->
# 2026-11-11：#112原生与静态查询诊断事实，待最终验收

运行源固定`7ff899f596983f287ac146a33121fabd25597552`；五组阶段ACK已被原控制器消费。新诊断归档`results/rtdetr_vs_yolo26_static_query_errors_2026-11-11`。以下保留原报告全文；旧训练归档、记录、catalog与阶段历史保持。

## #112 最终事实回报（尚待发布验收与队列释放）

A6 与五个 SQ 的原正式 best/last 评估如下；均为同一 349 图验证集，不是独立测试集。AP 列均为百分数；六类列为各类 AP50:95。原 best/停止轮来自真实 run_report，不使用训练期 AP 替代。

|运行|权重|AP50:95|AP50|AP75|overlap|porosity|slag|spatter|undercut|weld|best轮|停止轮|停止原因|
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
|A6|best|49.714|71.106|47.156|51.223|14.779|28.316|13.350|94.634|95.978|59|120|max_epochs|
|A6|last|48.721|70.437|45.001|46.610|14.534|26.590|14.136|95.093|95.364|59|120|max_epochs|
|SQ1|best|50.660|71.314|50.543|55.459|14.029|29.566|16.109|94.409|94.391|48|68|early_stopping|
|SQ1|last|50.557|71.539|49.403|54.488|14.145|29.592|16.303|94.192|94.625|48|68|early_stopping|
|SQ2|best|50.142|70.909|49.702|53.716|14.412|28.838|15.318|93.358|95.207|45|65|early_stopping|
|SQ2|last|50.180|70.873|49.961|54.198|14.821|28.054|14.436|94.657|94.915|45|65|early_stopping|
|SQ3|best|50.081|70.958|48.916|55.509|14.376|27.472|13.549|95.131|94.452|63|83|early_stopping|
|SQ3|last|49.744|70.409|47.431|54.690|14.089|27.753|11.763|95.249|94.924|63|83|early_stopping|
|SQ4|best|50.268|70.820|49.511|56.284|14.667|27.958|14.068|94.575|94.055|46|66|early_stopping|
|SQ4|last|50.143|70.602|48.964|54.163|14.665|28.354|13.711|95.312|94.653|46|66|early_stopping|
|SQ5|best|49.900|69.641|49.214|55.230|13.314|27.539|14.190|94.830|94.299|59|79|early_stopping|
|SQ5|last|49.522|69.635|47.639|54.563|13.390|26.536|14.032|94.556|94.051|59|79|early_stopping|

### 资源、实际 scorer 事件与五组 smoke

命令墙钟含启动与验证；每轮秒为 train 墙钟/实轮数。原 report 内秒另列。整卡显存为名义 5 秒采样，可能漏峰；allocated/reserved 为原分配器指标，均为 MiB。

|运行|train秒|report秒|含smoke总native秒|train秒/轮|allocated|reserved|整卡train/best/last|失败train/best/last|恢复train/best/last|
|---|---|---|---|---|---|---|---|---|---|
|SQ1|8835.100|8828.084|8956.894|129.928|16720.636|17838.000|18987/4367/4367|0/0/0|0/0/0|
|SQ2|8439.967|8432.454|8554.169|129.846|16720.636|17838.000|18987/4367/4367|0/0/0|0/0/0|
|SQ3|10788.758|10781.622|10902.468|129.985|16725.400|17860.000|19012/4367/4367|0/0/0|0/0/0|
|SQ4|8570.212|8562.817|8683.959|129.852|16726.279|17858.000|19007/4367/4367|0/0/0|0/0/0|
|SQ5|10257.727|10250.268|10370.932|129.845|16739.636|17886.000|19035/4369/4369|0/0/0|0/0/0|

实际失败/恢复原事件与每个命令耗时及来源已完整保存在 evidence；以上是实际事件计数，不是配置的最大重试次数。

|smoke|实轮|fresh key数|native秒|整卡采样MiB|
|---|---|---|---|---|
|SQ1|2|16|56.878|19023|
|SQ2|2|16|49.796|19023|
|SQ3|2|18|48.829|18969|
|SQ4|2|18|48.817|18969|
|SQ5|2|22|48.799|18977|

原 checks：257 项、skip 1，未重跑检查。
实际 CPUS：`0,1,2,3,4,5,6,7,8,9,10,11,12,13,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31`。排除 CPU14 及同核集合；原 taskset -pc 各阶段快照保存在 evidence。

### best 预测的误差分解

以下每个运行使用其自身 F1 最优阈值（0.05..0.95，步长0.05），同类 IoU≥0.5 贪心匹配。GT 六去向全部保留：检对、低分、合并、定位、错类、完全没框。尺寸召回为此阈值下 TP/GT，不是 COCO AR@100；零 GT 不填 0。weld 为合格焊缝。

|运行|F1最优阈值|F1|
|---|---|---|
|A6|0.50|0.5705|
|SQ1|0.50|0.5625|
|SQ2|0.50|0.5732|
|SQ3|0.50|0.5718|
|SQ4|0.50|0.5709|
|SQ5|0.50|0.5526|

|运行|类别|GT|检对%|低分%|合并%|定位%|错类%|完全没框%|
|---|---|---|---|---|---|---|---|---|
|A6|overlap|112|78.571|17.857|0.000|3.571|0.000|0.000|
|A6|porosity|1636|48.655|26.284|2.017|11.491|0.000|11.553|
|A6|slag|453|64.238|29.801|0.662|3.532|0.000|1.766|
|A6|spatter|130|38.462|54.615|2.308|1.538|0.000|3.077|
|A6|undercut|77|97.403|2.597|0.000|0.000|0.000|0.000|
|A6|weld|106|100.000|0.000|0.000|0.000|0.000|0.000|
|SQ1|overlap|112|83.929|12.500|0.000|1.786|0.000|1.786|
|SQ1|porosity|1636|45.721|28.973|2.506|11.369|0.000|11.430|
|SQ1|slag|453|60.486|34.658|0.000|2.649|0.000|2.208|
|SQ1|spatter|130|35.385|53.077|1.538|3.077|0.000|6.923|
|SQ1|undercut|77|100.000|0.000|0.000|0.000|0.000|0.000|
|SQ1|weld|106|100.000|0.000|0.000|0.000|0.000|0.000|
|SQ2|overlap|112|76.786|21.429|0.000|1.786|0.000|0.000|
|SQ2|porosity|1636|47.066|27.567|2.323|10.575|0.000|12.469|
|SQ2|slag|453|64.018|32.009|0.000|1.987|0.000|1.987|
|SQ2|spatter|130|36.154|55.385|0.769|1.538|0.000|6.154|
|SQ2|undercut|77|97.403|2.597|0.000|0.000|0.000|0.000|
|SQ2|weld|106|99.057|0.943|0.000|0.000|0.000|0.000|
|SQ3|overlap|112|87.500|10.714|0.000|0.000|0.000|1.786|
|SQ3|porosity|1636|49.022|24.694|1.956|11.919|0.000|12.408|
|SQ3|slag|453|63.135|27.815|0.442|5.519|0.000|3.091|
|SQ3|spatter|130|37.692|54.615|1.538|1.538|0.000|4.615|
|SQ3|undercut|77|98.701|1.299|0.000|0.000|0.000|0.000|
|SQ3|weld|106|100.000|0.000|0.000|0.000|0.000|0.000|
|SQ4|overlap|112|85.714|12.500|0.000|1.786|0.000|0.000|
|SQ4|porosity|1636|46.577|28.117|2.262|11.247|0.000|11.797|
|SQ4|slag|453|64.901|26.711|0.442|5.077|0.000|2.870|
|SQ4|spatter|130|30.769|61.538|1.538|2.308|0.000|3.846|
|SQ4|undercut|77|94.805|5.195|0.000|0.000|0.000|0.000|
|SQ4|weld|106|100.000|0.000|0.000|0.000|0.000|0.000|
|SQ5|overlap|112|82.143|16.071|0.000|1.786|0.000|0.000|
|SQ5|porosity|1636|45.599|27.017|2.323|12.347|0.000|12.714|
|SQ5|slag|453|62.693|29.801|0.221|3.974|0.000|3.311|
|SQ5|spatter|130|36.923|53.846|2.308|1.538|0.000|5.385|
|SQ5|undercut|77|98.701|1.299|0.000|0.000|0.000|0.000|
|SQ5|weld|106|99.057|0.943|0.000|0.000|0.000|0.000|

porosity / spatter / slag 按目标大小的召回 %（括号为 GT 数；1280 长边下 √面积）：

|运行|类别|<8|8-16|16-32|32-96|>=96|
|---|---|---|---|---|---|---|
|A6|porosity|32.391 (460)|55.949 (933)|50.847 (236)|71.429 (7)|— (GT=0)|
|A6|slag|— (GT=0)|83.333 (6)|62.832 (226)|65.455 (220)|0.000 (1)|
|A6|spatter|— (GT=0)|— (GT=0)|— (GT=0)|41.176 (51)|36.709 (79)|
|SQ1|porosity|28.696 (460)|52.840 (933)|50.000 (236)|71.429 (7)|— (GT=0)|
|SQ1|slag|— (GT=0)|66.667 (6)|55.310 (226)|65.909 (220)|0.000 (1)|
|SQ1|spatter|— (GT=0)|— (GT=0)|— (GT=0)|45.098 (51)|29.114 (79)|
|SQ2|porosity|28.478 (460)|55.091 (933)|50.847 (236)|71.429 (7)|— (GT=0)|
|SQ2|slag|— (GT=0)|83.333 (6)|64.159 (226)|63.636 (220)|0.000 (1)|
|SQ2|spatter|— (GT=0)|— (GT=0)|— (GT=0)|37.255 (51)|35.443 (79)|
|SQ3|porosity|31.739 (460)|57.128 (933)|50.847 (236)|42.857 (7)|— (GT=0)|
|SQ3|slag|— (GT=0)|66.667 (6)|60.177 (226)|66.364 (220)|0.000 (1)|
|SQ3|spatter|— (GT=0)|— (GT=0)|— (GT=0)|45.098 (51)|32.911 (79)|
|SQ4|porosity|28.261 (460)|54.341 (933)|51.695 (236)|42.857 (7)|— (GT=0)|
|SQ4|slag|— (GT=0)|66.667 (6)|65.044 (226)|65.000 (220)|0.000 (1)|
|SQ4|spatter|— (GT=0)|— (GT=0)|— (GT=0)|31.373 (51)|30.380 (79)|
|SQ5|porosity|30.435 (460)|52.733 (933)|47.034 (236)|42.857 (7)|— (GT=0)|
|SQ5|slag|— (GT=0)|83.333 (6)|61.062 (226)|64.091 (220)|0.000 (1)|
|SQ5|spatter|— (GT=0)|— (GT=0)|— (GT=0)|45.098 (51)|31.646 (79)|

### 本队列的一次 kernel 查询

UTC 窗口：2026-11-09 14:01:03 UTC → 2026-11-11 03:19:06 UTC。实际 RC=0；reason=None。
成功读取；下列为匹配 mce/machine check/hardware error/segfault 的完整原行，保留原文 CPU 编号；不据此推断因果根因。
成功读取的新时间段内无上述匹配原行。

五组阶段归档/回报已各自完成；此报告及最终诊断归档仍待正常 push、官方原件/本地/issue 全文验收，随后才可写最终 ACK 并观察原控制器/诊断进程退出及锁释放。当前不得宣称 #112 已完整交付或放行后续任务。

## A6 原资源与日志记录

```json
{
  "resources": {
    "elapsed_seconds": 15974.054736803984,
    "peak_allocated_mib": 16718.8837890625,
    "peak_reserved_mib": 17854.0
  },
  "scorer_log": null,
  "scorer_events": null,
  "scope": "Existing A6 report/log only; no A6 reevaluation. Missing log is unknown, not zero failures."
}
```

## 五组 smoke 的原 COCO_WEIGHT_LOAD 行

```text
SQ1: COCO_WEIGHT_LOAD {"matched_keys": 721, "source_keys": 736, "model_keys": 737, "reinitialized_keys": ["decoder.denoising_class_embed.weight", "decoder.enc_score_head.weight", "decoder.enc_score_head.bias", "decoder.dec_score_head.0.weight", "decoder.dec_score_head.0.bias", "decoder.dec_score_head.1.weight", "decoder.dec_score_head.1.bias", "decoder.dec_score_head.2.weight", "decoder.dec_score_head.2.bias", "decoder.dec_score_head.3.weight", "decoder.dec_score_head.3.bias", "decoder.dec_score_head.4.weight", "decoder.dec_score_head.4.bias", "decoder.dec_score_head.5.weight", "decoder.dec_score_head.5.bias", "decoder.static_query.embed.weight"]}
SQ2: COCO_WEIGHT_LOAD {"matched_keys": 721, "source_keys": 736, "model_keys": 737, "reinitialized_keys": ["decoder.denoising_class_embed.weight", "decoder.enc_score_head.weight", "decoder.enc_score_head.bias", "decoder.dec_score_head.0.weight", "decoder.dec_score_head.0.bias", "decoder.dec_score_head.1.weight", "decoder.dec_score_head.1.bias", "decoder.dec_score_head.2.weight", "decoder.dec_score_head.2.bias", "decoder.dec_score_head.3.weight", "decoder.dec_score_head.3.bias", "decoder.dec_score_head.4.weight", "decoder.dec_score_head.4.bias", "decoder.dec_score_head.5.weight", "decoder.dec_score_head.5.bias", "decoder.static_query.embed.weight"]}
SQ3: COCO_WEIGHT_LOAD {"matched_keys": 721, "source_keys": 736, "model_keys": 739, "reinitialized_keys": ["decoder.denoising_class_embed.weight", "decoder.enc_score_head.weight", "decoder.enc_score_head.bias", "decoder.dec_score_head.0.weight", "decoder.dec_score_head.0.bias", "decoder.dec_score_head.1.weight", "decoder.dec_score_head.1.bias", "decoder.dec_score_head.2.weight", "decoder.dec_score_head.2.bias", "decoder.dec_score_head.3.weight", "decoder.dec_score_head.3.bias", "decoder.dec_score_head.4.weight", "decoder.dec_score_head.4.bias", "decoder.dec_score_head.5.weight", "decoder.dec_score_head.5.bias", "decoder.static_query.embed.weight", "decoder.static_query.proj.weight", "decoder.static_query.proj.bias"]}
SQ4: COCO_WEIGHT_LOAD {"matched_keys": 721, "source_keys": 736, "model_keys": 739, "reinitialized_keys": ["decoder.denoising_class_embed.weight", "decoder.enc_score_head.weight", "decoder.enc_score_head.bias", "decoder.dec_score_head.0.weight", "decoder.dec_score_head.0.bias", "decoder.dec_score_head.1.weight", "decoder.dec_score_head.1.bias", "decoder.dec_score_head.2.weight", "decoder.dec_score_head.2.bias", "decoder.dec_score_head.3.weight", "decoder.dec_score_head.3.bias", "decoder.dec_score_head.4.weight", "decoder.dec_score_head.4.bias", "decoder.dec_score_head.5.weight", "decoder.dec_score_head.5.bias", "decoder.static_query.embed.weight", "decoder.static_query.gate.weight", "decoder.static_query.gate.bias"]}
SQ5: COCO_WEIGHT_LOAD {"matched_keys": 721, "source_keys": 736, "model_keys": 743, "reinitialized_keys": ["decoder.denoising_class_embed.weight", "decoder.enc_score_head.weight", "decoder.enc_score_head.bias", "decoder.dec_score_head.0.weight", "decoder.dec_score_head.0.bias", "decoder.dec_score_head.1.weight", "decoder.dec_score_head.1.bias", "decoder.dec_score_head.2.weight", "decoder.dec_score_head.2.bias", "decoder.dec_score_head.3.weight", "decoder.dec_score_head.3.bias", "decoder.dec_score_head.4.weight", "decoder.dec_score_head.4.bias", "decoder.dec_score_head.5.weight", "decoder.dec_score_head.5.bias", "decoder.static_query.embed.weight", "decoder.static_query.gate.weight", "decoder.static_query.gate.bias", "decoder.static_query.attn.in_proj_weight", "decoder.static_query.attn.in_proj_bias", "decoder.static_query.attn.out_proj.weight", "decoder.static_query.attn.out_proj.bias"]}
```

## 原 taskset 快照及实际 scorer 原事件

```json
{
  "SQ1": {
    "taskset_actual": {
      "raw": "pid 1508197 的当前亲和力列表：0-13,16-31\n",
      "actual_allowed": [
        0,
        1,
        2,
        3,
        4,
        5,
        6,
        7,
        8,
        9,
        10,
        11,
        12,
        13,
        16,
        17,
        18,
        19,
        20,
        21,
        22,
        23,
        24,
        25,
        26,
        27,
        28,
        29,
        30,
        31
      ],
      "scope": "Current live controller snapshot; original native placements remain in their actual receipts/observations."
    },
    "COCO_scorer_actual_events": {
      "train": {
        "actual_failed_attempt_count": 0,
        "failed_attempt_events": [],
        "recovered_events": [],
        "independent_native_attempts": 1,
        "scope": "Actual printed failed/recovered events, not configured maximum attempts."
      },
      "best": {
        "actual_failed_attempt_count": 0,
        "failed_attempt_events": [],
        "recovered_events": [],
        "independent_native_attempts": 1,
        "scope": "Actual printed failed/recovered events, not configured maximum attempts."
      },
      "last": {
        "actual_failed_attempt_count": 0,
        "failed_attempt_events": [],
        "recovered_events": [],
        "independent_native_attempts": 1,
        "scope": "Actual printed failed/recovered events, not configured maximum attempts."
      }
    }
  },
  "SQ2": {
    "taskset_actual": {
      "raw": "pid 1508197 的当前亲和力列表：0-13,16-31\n",
      "actual_allowed": [
        0,
        1,
        2,
        3,
        4,
        5,
        6,
        7,
        8,
        9,
        10,
        11,
        12,
        13,
        16,
        17,
        18,
        19,
        20,
        21,
        22,
        23,
        24,
        25,
        26,
        27,
        28,
        29,
        30,
        31
      ],
      "scope": "Current live controller snapshot; original native placements remain in their actual receipts/observations."
    },
    "COCO_scorer_actual_events": {
      "train": {
        "actual_failed_attempt_count": 0,
        "failed_attempt_events": [],
        "recovered_events": [],
        "independent_native_attempts": 1,
        "scope": "Actual printed failed/recovered events, not configured maximum attempts."
      },
      "best": {
        "actual_failed_attempt_count": 0,
        "failed_attempt_events": [],
        "recovered_events": [],
        "independent_native_attempts": 1,
        "scope": "Actual printed failed/recovered events, not configured maximum attempts."
      },
      "last": {
        "actual_failed_attempt_count": 0,
        "failed_attempt_events": [],
        "recovered_events": [],
        "independent_native_attempts": 1,
        "scope": "Actual printed failed/recovered events, not configured maximum attempts."
      }
    }
  },
  "SQ3": {
    "taskset_actual": {
      "raw": "pid 1508197 的当前亲和力列表：0-13,16-31\n",
      "actual_allowed": [
        0,
        1,
        2,
        3,
        4,
        5,
        6,
        7,
        8,
        9,
        10,
        11,
        12,
        13,
        16,
        17,
        18,
        19,
        20,
        21,
        22,
        23,
        24,
        25,
        26,
        27,
        28,
        29,
        30,
        31
      ],
      "scope": "Current live controller snapshot; original native placements remain in their actual receipts/observations."
    },
    "COCO_scorer_actual_events": {
      "train": {
        "actual_failed_attempt_count": 0,
        "failed_attempt_events": [],
        "recovered_events": [],
        "independent_native_attempts": 1,
        "scope": "Actual printed failed/recovered events, not configured maximum attempts."
      },
      "best": {
        "actual_failed_attempt_count": 0,
        "failed_attempt_events": [],
        "recovered_events": [],
        "independent_native_attempts": 1,
        "scope": "Actual printed failed/recovered events, not configured maximum attempts."
      },
      "last": {
        "actual_failed_attempt_count": 0,
        "failed_attempt_events": [],
        "recovered_events": [],
        "independent_native_attempts": 1,
        "scope": "Actual printed failed/recovered events, not configured maximum attempts."
      }
    }
  },
  "SQ4": {
    "taskset_actual": {
      "raw": "pid 1508197 的当前亲和力列表：0-13,16-31\n",
      "actual_allowed": [
        0,
        1,
        2,
        3,
        4,
        5,
        6,
        7,
        8,
        9,
        10,
        11,
        12,
        13,
        16,
        17,
        18,
        19,
        20,
        21,
        22,
        23,
        24,
        25,
        26,
        27,
        28,
        29,
        30,
        31
      ],
      "scope": "Current live controller snapshot; original native placements remain in their actual receipts/observations."
    },
    "COCO_scorer_actual_events": {
      "train": {
        "actual_failed_attempt_count": 0,
        "failed_attempt_events": [],
        "recovered_events": [],
        "independent_native_attempts": 1,
        "scope": "Actual printed failed/recovered events, not configured maximum attempts."
      },
      "best": {
        "actual_failed_attempt_count": 0,
        "failed_attempt_events": [],
        "recovered_events": [],
        "independent_native_attempts": 1,
        "scope": "Actual printed failed/recovered events, not configured maximum attempts."
      },
      "last": {
        "actual_failed_attempt_count": 0,
        "failed_attempt_events": [],
        "recovered_events": [],
        "independent_native_attempts": 1,
        "scope": "Actual printed failed/recovered events, not configured maximum attempts."
      }
    }
  },
  "SQ5": {
    "taskset_actual": {
      "raw": "pid 1508197 的当前亲和力列表：0-13,16-31\n",
      "actual_allowed": [
        0,
        1,
        2,
        3,
        4,
        5,
        6,
        7,
        8,
        9,
        10,
        11,
        12,
        13,
        16,
        17,
        18,
        19,
        20,
        21,
        22,
        23,
        24,
        25,
        26,
        27,
        28,
        29,
        30,
        31
      ],
      "scope": "Current live controller snapshot; original native placements remain in their actual receipts/observations."
    },
    "COCO_scorer_actual_events": {
      "train": {
        "actual_failed_attempt_count": 0,
        "failed_attempt_events": [],
        "recovered_events": [],
        "independent_native_attempts": 1,
        "scope": "Actual printed failed/recovered events, not configured maximum attempts."
      },
      "best": {
        "actual_failed_attempt_count": 0,
        "failed_attempt_events": [],
        "recovered_events": [],
        "independent_native_attempts": 1,
        "scope": "Actual printed failed/recovered events, not configured maximum attempts."
      },
      "last": {
        "actual_failed_attempt_count": 0,
        "failed_attempt_events": [],
        "recovered_events": [],
        "independent_native_attempts": 1,
        "scope": "Actual printed failed/recovered events, not configured maximum attempts."
      }
    }
  }
}
```

## 原 error_breakdown.md 完整原文

下文未改写；拼图相对路径以原诊断 error_breakdown 目录为基准。

# 误差分解：漏检、误检从哪里来

验证集 349 张，weld 为合格焊缝。每个运行取各自 F1 最优阈值，同类 IoU ≥ 0.5 贪心匹配；分类规则见 error_breakdown.py 开头。组内为均值 ± 样本标准差。

| 运行 | 阈值 | F1 |
|---|---|---|
| A6/s42 | 0.50 | 0.5705 |
| SQ1/s42 | 0.50 | 0.5625 |
| SQ2/s42 | 0.50 | 0.5732 |
| SQ3/s42 | 0.50 | 0.5718 |
| SQ4/s42 | 0.50 | 0.5709 |
| SQ5/s42 | 0.50 | 0.5526 |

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

## SQ1（1 个运行）

### 每类 GT 的去向（占该类 GT 的 %）

| 类别 | GT 数 | 检对 | 分数低于阈值 | 被大框合并 | 框不准 | 错类 | 完全没框 |
|---|---|---|---|---|---|---|---|
| overlap | 112 | 83.9 | 12.5 | 0.0 | 1.8 | 0.0 | 1.8 |
| porosity | 1636 | 45.7 | 29.0 | 2.5 | 11.4 | 0.0 | 11.4 |
| slag | 453 | 60.5 | 34.7 | 0.0 | 2.6 | 0.0 | 2.2 |
| spatter | 130 | 35.4 | 53.1 | 1.5 | 3.1 | 0.0 | 6.9 |
| undercut | 77 | 100.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| weld | 106 | 100.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |

### 每类误检的来源（个数）

| 类别 | 检对 | 重复框 | 被大框合并 | 框不准 | 错类 | 背景误检 |
|---|---|---|---|---|---|---|
| overlap | 94 | 0 | 0 | 6 | 0 | 19 |
| porosity | 748 | 8 | 13 | 454 | 0 | 149 |
| slag | 274 | 2 | 2 | 73 | 0 | 124 |
| spatter | 46 | 2 | 4 | 28 | 0 | 35 |
| undercut | 77 | 0 | 0 | 0 | 1 | 0 |
| weld | 106 | 1 | 0 | 0 | 1 | 1 |

### 召回率按目标大小（1280 长边下的 √面积，单元格为召回 % 与 GT 数）

| 类别 | <8 | 8-16 | 16-32 | 32-96 | >=96 |
|---|---|---|---|---|---|
| overlap | — | — | 0 (2) | 85 (94) | 88 (16) |
| porosity | 29 (460) | 53 (933) | 50 (236) | 71 (7) | — |
| slag | — | 67 (6) | 55 (226) | 66 (220) | 0 (1) |
| spatter | — | — | — | 45 (51) | 29 (79) |
| undercut | — | — | — | — | 100 (77) |
| weld | — | — | — | — | 100 (106) |

## SQ2（1 个运行）

### 每类 GT 的去向（占该类 GT 的 %）

| 类别 | GT 数 | 检对 | 分数低于阈值 | 被大框合并 | 框不准 | 错类 | 完全没框 |
|---|---|---|---|---|---|---|---|
| overlap | 112 | 76.8 | 21.4 | 0.0 | 1.8 | 0.0 | 0.0 |
| porosity | 1636 | 47.1 | 27.6 | 2.3 | 10.6 | 0.0 | 12.5 |
| slag | 453 | 64.0 | 32.0 | 0.0 | 2.0 | 0.0 | 2.0 |
| spatter | 130 | 36.2 | 55.4 | 0.8 | 1.5 | 0.0 | 6.2 |
| undercut | 77 | 97.4 | 2.6 | 0.0 | 0.0 | 0.0 | 0.0 |
| weld | 106 | 99.1 | 0.9 | 0.0 | 0.0 | 0.0 | 0.0 |

### 每类误检的来源（个数）

| 类别 | 检对 | 重复框 | 被大框合并 | 框不准 | 错类 | 背景误检 |
|---|---|---|---|---|---|---|
| overlap | 86 | 0 | 0 | 8 | 0 | 15 |
| porosity | 770 | 11 | 22 | 417 | 0 | 137 |
| slag | 290 | 3 | 1 | 72 | 0 | 137 |
| spatter | 47 | 3 | 3 | 28 | 0 | 40 |
| undercut | 75 | 1 | 0 | 0 | 1 | 0 |
| weld | 105 | 1 | 0 | 0 | 4 | 0 |

### 召回率按目标大小（1280 长边下的 √面积，单元格为召回 % 与 GT 数）

| 类别 | <8 | 8-16 | 16-32 | 32-96 | >=96 |
|---|---|---|---|---|---|
| overlap | — | — | 0 (2) | 79 (94) | 75 (16) |
| porosity | 28 (460) | 55 (933) | 51 (236) | 71 (7) | — |
| slag | — | 83 (6) | 64 (226) | 64 (220) | 0 (1) |
| spatter | — | — | — | 37 (51) | 35 (79) |
| undercut | — | — | — | — | 97 (77) |
| weld | — | — | — | — | 99 (106) |

## SQ3（1 个运行）

### 每类 GT 的去向（占该类 GT 的 %）

| 类别 | GT 数 | 检对 | 分数低于阈值 | 被大框合并 | 框不准 | 错类 | 完全没框 |
|---|---|---|---|---|---|---|---|
| overlap | 112 | 87.5 | 10.7 | 0.0 | 0.0 | 0.0 | 1.8 |
| porosity | 1636 | 49.0 | 24.7 | 2.0 | 11.9 | 0.0 | 12.4 |
| slag | 453 | 63.1 | 27.8 | 0.4 | 5.5 | 0.0 | 3.1 |
| spatter | 130 | 37.7 | 54.6 | 1.5 | 1.5 | 0.0 | 4.6 |
| undercut | 77 | 98.7 | 1.3 | 0.0 | 0.0 | 0.0 | 0.0 |
| weld | 106 | 100.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |

### 每类误检的来源（个数）

| 类别 | 检对 | 重复框 | 被大框合并 | 框不准 | 错类 | 背景误检 |
|---|---|---|---|---|---|---|
| overlap | 98 | 0 | 0 | 6 | 0 | 12 |
| porosity | 802 | 5 | 16 | 473 | 0 | 179 |
| slag | 286 | 2 | 0 | 85 | 0 | 143 |
| spatter | 49 | 5 | 8 | 46 | 0 | 43 |
| undercut | 76 | 0 | 0 | 0 | 1 | 0 |
| weld | 106 | 0 | 0 | 0 | 1 | 0 |

### 召回率按目标大小（1280 长边下的 √面积，单元格为召回 % 与 GT 数）

| 类别 | <8 | 8-16 | 16-32 | 32-96 | >=96 |
|---|---|---|---|---|---|
| overlap | — | — | 0 (2) | 89 (94) | 88 (16) |
| porosity | 32 (460) | 57 (933) | 51 (236) | 43 (7) | — |
| slag | — | 67 (6) | 60 (226) | 66 (220) | 0 (1) |
| spatter | — | — | — | 45 (51) | 33 (79) |
| undercut | — | — | — | — | 99 (77) |
| weld | — | — | — | — | 100 (106) |

## SQ4（1 个运行）

### 每类 GT 的去向（占该类 GT 的 %）

| 类别 | GT 数 | 检对 | 分数低于阈值 | 被大框合并 | 框不准 | 错类 | 完全没框 |
|---|---|---|---|---|---|---|---|
| overlap | 112 | 85.7 | 12.5 | 0.0 | 1.8 | 0.0 | 0.0 |
| porosity | 1636 | 46.6 | 28.1 | 2.3 | 11.2 | 0.0 | 11.8 |
| slag | 453 | 64.9 | 26.7 | 0.4 | 5.1 | 0.0 | 2.9 |
| spatter | 130 | 30.8 | 61.5 | 1.5 | 2.3 | 0.0 | 3.8 |
| undercut | 77 | 94.8 | 5.2 | 0.0 | 0.0 | 0.0 | 0.0 |
| weld | 106 | 100.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |

### 每类误检的来源（个数）

| 类别 | 检对 | 重复框 | 被大框合并 | 框不准 | 错类 | 背景误检 |
|---|---|---|---|---|---|---|
| overlap | 96 | 0 | 0 | 4 | 0 | 14 |
| porosity | 762 | 8 | 14 | 422 | 0 | 152 |
| slag | 294 | 1 | 0 | 78 | 0 | 147 |
| spatter | 40 | 0 | 4 | 31 | 0 | 38 |
| undercut | 73 | 0 | 0 | 0 | 1 | 0 |
| weld | 106 | 0 | 0 | 0 | 4 | 0 |

### 召回率按目标大小（1280 长边下的 √面积，单元格为召回 % 与 GT 数）

| 类别 | <8 | 8-16 | 16-32 | 32-96 | >=96 |
|---|---|---|---|---|---|
| overlap | — | — | 100 (2) | 85 (94) | 88 (16) |
| porosity | 28 (460) | 54 (933) | 52 (236) | 43 (7) | — |
| slag | — | 67 (6) | 65 (226) | 65 (220) | 0 (1) |
| spatter | — | — | — | 31 (51) | 30 (79) |
| undercut | — | — | — | — | 95 (77) |
| weld | — | — | — | — | 100 (106) |

## SQ5（1 个运行）

### 每类 GT 的去向（占该类 GT 的 %）

| 类别 | GT 数 | 检对 | 分数低于阈值 | 被大框合并 | 框不准 | 错类 | 完全没框 |
|---|---|---|---|---|---|---|---|
| overlap | 112 | 82.1 | 16.1 | 0.0 | 1.8 | 0.0 | 0.0 |
| porosity | 1636 | 45.6 | 27.0 | 2.3 | 12.3 | 0.0 | 12.7 |
| slag | 453 | 62.7 | 29.8 | 0.2 | 4.0 | 0.0 | 3.3 |
| spatter | 130 | 36.9 | 53.8 | 2.3 | 1.5 | 0.0 | 5.4 |
| undercut | 77 | 98.7 | 1.3 | 0.0 | 0.0 | 0.0 | 0.0 |
| weld | 106 | 99.1 | 0.9 | 0.0 | 0.0 | 0.0 | 0.0 |

### 每类误检的来源（个数）

| 类别 | 检对 | 重复框 | 被大框合并 | 框不准 | 错类 | 背景误检 |
|---|---|---|---|---|---|---|
| overlap | 92 | 0 | 0 | 6 | 0 | 14 |
| porosity | 746 | 10 | 18 | 483 | 0 | 173 |
| slag | 284 | 2 | 1 | 79 | 0 | 150 |
| spatter | 48 | 0 | 7 | 33 | 0 | 46 |
| undercut | 76 | 0 | 0 | 0 | 1 | 1 |
| weld | 105 | 0 | 0 | 0 | 1 | 0 |

### 召回率按目标大小（1280 长边下的 √面积，单元格为召回 % 与 GT 数）

| 类别 | <8 | 8-16 | 16-32 | 32-96 | >=96 |
|---|---|---|---|---|---|
| overlap | — | — | 100 (2) | 81 (94) | 88 (16) |
| porosity | 30 (460) | 53 (933) | 47 (236) | 43 (7) | — |
| slag | — | 83 (6) | 61 (226) | 64 (220) | 0 (1) |
| spatter | — | — | — | 45 (51) | 32 (79) |
| undercut | — | — | — | — | 99 (77) |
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
- SQ1 / porosity（SQ1/s42）：漏检 888 个，拼图 48 个 [tiles/SQ1/porosity_missed.png](tiles/SQ1/porosity_missed.png)，检对参照 16 个 [tiles/SQ1/porosity_detected.png](tiles/SQ1/porosity_detected.png)
- SQ1 / spatter（SQ1/s42）：漏检 84 个，拼图 48 个 [tiles/SQ1/spatter_missed.png](tiles/SQ1/spatter_missed.png)，检对参照 16 个 [tiles/SQ1/spatter_detected.png](tiles/SQ1/spatter_detected.png)
- SQ1 / slag（SQ1/s42）：漏检 179 个，拼图 48 个 [tiles/SQ1/slag_missed.png](tiles/SQ1/slag_missed.png)，检对参照 16 个 [tiles/SQ1/slag_detected.png](tiles/SQ1/slag_detected.png)
- SQ2 / porosity（SQ2/s42）：漏检 866 个，拼图 48 个 [tiles/SQ2/porosity_missed.png](tiles/SQ2/porosity_missed.png)，检对参照 16 个 [tiles/SQ2/porosity_detected.png](tiles/SQ2/porosity_detected.png)
- SQ2 / spatter（SQ2/s42）：漏检 83 个，拼图 48 个 [tiles/SQ2/spatter_missed.png](tiles/SQ2/spatter_missed.png)，检对参照 16 个 [tiles/SQ2/spatter_detected.png](tiles/SQ2/spatter_detected.png)
- SQ2 / slag（SQ2/s42）：漏检 163 个，拼图 48 个 [tiles/SQ2/slag_missed.png](tiles/SQ2/slag_missed.png)，检对参照 16 个 [tiles/SQ2/slag_detected.png](tiles/SQ2/slag_detected.png)
- SQ3 / porosity（SQ3/s42）：漏检 834 个，拼图 48 个 [tiles/SQ3/porosity_missed.png](tiles/SQ3/porosity_missed.png)，检对参照 16 个 [tiles/SQ3/porosity_detected.png](tiles/SQ3/porosity_detected.png)
- SQ3 / spatter（SQ3/s42）：漏检 81 个，拼图 48 个 [tiles/SQ3/spatter_missed.png](tiles/SQ3/spatter_missed.png)，检对参照 16 个 [tiles/SQ3/spatter_detected.png](tiles/SQ3/spatter_detected.png)
- SQ3 / slag（SQ3/s42）：漏检 167 个，拼图 48 个 [tiles/SQ3/slag_missed.png](tiles/SQ3/slag_missed.png)，检对参照 16 个 [tiles/SQ3/slag_detected.png](tiles/SQ3/slag_detected.png)
- SQ4 / porosity（SQ4/s42）：漏检 874 个，拼图 48 个 [tiles/SQ4/porosity_missed.png](tiles/SQ4/porosity_missed.png)，检对参照 16 个 [tiles/SQ4/porosity_detected.png](tiles/SQ4/porosity_detected.png)
- SQ4 / spatter（SQ4/s42）：漏检 90 个，拼图 48 个 [tiles/SQ4/spatter_missed.png](tiles/SQ4/spatter_missed.png)，检对参照 16 个 [tiles/SQ4/spatter_detected.png](tiles/SQ4/spatter_detected.png)
- SQ4 / slag（SQ4/s42）：漏检 159 个，拼图 48 个 [tiles/SQ4/slag_missed.png](tiles/SQ4/slag_missed.png)，检对参照 16 个 [tiles/SQ4/slag_detected.png](tiles/SQ4/slag_detected.png)
- SQ5 / porosity（SQ5/s42）：漏检 890 个，拼图 48 个 [tiles/SQ5/porosity_missed.png](tiles/SQ5/porosity_missed.png)，检对参照 16 个 [tiles/SQ5/porosity_detected.png](tiles/SQ5/porosity_detected.png)
- SQ5 / spatter（SQ5/s42）：漏检 82 个，拼图 48 个 [tiles/SQ5/spatter_missed.png](tiles/SQ5/spatter_missed.png)，检对参照 16 个 [tiles/SQ5/spatter_detected.png](tiles/SQ5/spatter_detected.png)
- SQ5 / slag（SQ5/s42）：漏检 169 个，拼图 48 个 [tiles/SQ5/slag_missed.png](tiles/SQ5/slag_missed.png)，检对参照 16 个 [tiles/SQ5/slag_detected.png](tiles/SQ5/slag_detected.png)

全部漏检框（每组第一个运行）列在 missed_boxes.csv，可按文件名回看原图核对标注。


## kernel 查询完整原始 stdout/stderr

```text
2026-11-10T00:00:00+0800 seu-System-Product-Name kernel: audit: type=1400 audit(1794240000.937:150): apparmor="DENIED" operation="capable" class="cap" profile="/usr/sbin/cupsd" pid=1553661 comm="cupsd" capability=12  capname="net_admin"
2026-11-11T00:00:00+0800 seu-System-Product-Name kernel: audit: type=1400 audit(1794326400.775:151): apparmor="DENIED" operation="capable" class="cap" profile="/usr/sbin/cupsd" pid=2082409 comm="cupsd" capability=12  capname="net_admin"
```


本次准备诊断归档与事实文档的两条本地提交。正常push、官方原字节、本地包、同条issue全文读回、final ACK消费及真实进程退出和锁释放仍待后续完成。原kernel查询以既有真实回执和原文为准；没有在此再次查询。科研解释和台账由Claude负责。

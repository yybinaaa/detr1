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

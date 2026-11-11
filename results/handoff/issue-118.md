# #118: SQ4Z/SQ5Z/SQ6/SQ7


<!-- issue118_SQ4Z_phase -->
## 2026-11-11：SQ4Z阶段归档，#118尚未全部交付

冻结执行`9eb59133f5cc9f09361d3cb6e11d3c85d9bf044b`，发布基线`9eb59133f5cc9f09361d3cb6e11d3c85d9bf044b`。R50完整COCO fresh、A6协议、seed42、1280 stretch、official、batch6/effective6/accum1、120轮上限/lr100/早停20；融合`concat_gate`，无蒸馏。实际停止70轮/best50，停止原因`early_stopping`。train/best/last与独立CPU核验均真实RC0。

|正式权重|epoch|AP50:95 %|AP50 %|AP75 %|
|---|---:|---:|---:|---:|
|best|50|50.110739|70.529089|48.929655|
|last|70|49.531408|70.520672|47.413099|

|类别|best AP50:95 %|last AP50:95 %|
|---|---:|---:|
|overlap|56.526670|55.052937|
|porosity|14.220589|14.007796|
|slag|27.337285|27.478713|
|spatter|13.866512|13.482157|
|undercut|94.136690|93.438112|
|weld|94.576686|93.728732|

weld为合格焊缝，undercut为咬边。AP来自独立重载best/last在同一验证集上的正式评估，不是独立测试；AR@100不是固定阈值Recall。CPU辅助只核元数据、日志、预测和权重身份，不声称额外张量重载。

原COCO_WEIGHT_LOAD（静态键与原类别键以精确列表核对）：

```text
COCO_WEIGHT_LOAD {"matched_keys": 721, "source_keys": 736, "model_keys": 740, "reinitialized_keys": ["decoder.denoising_class_embed.weight", "decoder.enc_score_head.weight", "decoder.enc_score_head.bias", "decoder.dec_score_head.0.weight", "decoder.dec_score_head.0.bias", "decoder.dec_score_head.1.weight", "decoder.dec_score_head.1.bias", "decoder.dec_score_head.2.weight", "decoder.dec_score_head.2.bias", "decoder.dec_score_head.3.weight", "decoder.dec_score_head.3.bias", "decoder.dec_score_head.4.weight", "decoder.dec_score_head.4.bias", "decoder.dec_score_head.5.weight", "decoder.dec_score_head.5.bias", "decoder.static_query.gamma", "decoder.static_query.embed.weight", "decoder.static_query.gate.weight", "decoder.static_query.gate.bias"]}
```

资源/耗时/scorer实际事件（整卡5秒采样可能漏峰，与原allocated/reserved分别报告；19800秒只计本组smoke+train+best+last）：

```json
{
  "resources": {
    "elapsed_seconds": 9083.06593734998,
    "peak_allocated_mib": 16728.74560546875,
    "peak_reserved_mib": 17860.0
  },
  "stage_resources": {
    "train": {
      "native_seconds": 9094.03261230397,
      "whole_card_5s_sample_max_MiB": 19009.0,
      "sampling_scope": "Whole-card nominal 5-second samples; may miss peaks; not an allocator peak."
    },
    "best": {
      "native_seconds": 33.20091171003878,
      "whole_card_5s_sample_max_MiB": 4367.0,
      "sampling_scope": "Whole-card nominal 5-second samples; may miss peaks; not an allocator peak."
    },
    "last": {
      "native_seconds": 32.69924001797335,
      "whole_card_5s_sample_max_MiB": 4367.0,
      "sampling_scope": "Whole-card nominal 5-second samples; may miss peaks; not an allocator peak."
    }
  },
  "native_train_seconds_per_epoch": 129.91475160434243,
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

本组原生合计秒：9217.322155718983；共享checks/CPU审核/发布等待不计入本组预算。

本组smoke原COCO加载行：

```text
COCO_WEIGHT_LOAD {"matched_keys": 721, "source_keys": 736, "model_keys": 740, "reinitialized_keys": ["decoder.denoising_class_embed.weight", "decoder.enc_score_head.weight", "decoder.enc_score_head.bias", "decoder.dec_score_head.0.weight", "decoder.dec_score_head.0.bias", "decoder.dec_score_head.1.weight", "decoder.dec_score_head.1.bias", "decoder.dec_score_head.2.weight", "decoder.dec_score_head.2.bias", "decoder.dec_score_head.3.weight", "decoder.dec_score_head.3.bias", "decoder.dec_score_head.4.weight", "decoder.dec_score_head.4.bias", "decoder.dec_score_head.5.weight", "decoder.dec_score_head.5.bias", "decoder.static_query.gamma", "decoder.static_query.embed.weight", "decoder.static_query.gate.weight", "decoder.static_query.gate.bias"]}
```

真实CPU checks：266项，skip=1。五组smoke实际状态按证据保存，失败/跳组不写为成功。

实际CPUS=`0,1,2,3,4,5,6,7,8,9,10,11,12,13,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31`，排除`[14, 15]`；完整native亲和性原快照见receipt。

inspect complete，errors/warnings为空；catalog旧108项保持，新增至109，duplicates不变。归档`results/runs/rtdetr_vs_yolo26/SQ4Z_s42`；小文件逐源字节、日志head200/tail5000核对。完整console、权重及原预测保留服务器。执行克隆C与原R保持，原R无Git操作。

本辅助仅生成两条本地提交；正常push、官方原blob、本地包、issue全文及真实四证ACK仍待完成。其余SQ组、最终CPU诊断/完整对比及最终退出释放按真实进度继续；不得重跑成功native。科研解释和台账由Claude负责。

当前仍存活控制器的taskset只读快照（不补造已退出native进程的输出）：

```text
pid 2361938 的当前亲和力列表：0-13,16-31
```

五组smoke原COCO_WEIGHT_LOAD（实际失败者保留失败状态）：

```text
SQ4Z COCO_WEIGHT_LOAD {"matched_keys": 721, "source_keys": 736, "model_keys": 740, "reinitialized_keys": ["decoder.denoising_class_embed.weight", "decoder.enc_score_head.weight", "decoder.enc_score_head.bias", "decoder.dec_score_head.0.weight", "decoder.dec_score_head.0.bias", "decoder.dec_score_head.1.weight", "decoder.dec_score_head.1.bias", "decoder.dec_score_head.2.weight", "decoder.dec_score_head.2.bias", "decoder.dec_score_head.3.weight", "decoder.dec_score_head.3.bias", "decoder.dec_score_head.4.weight", "decoder.dec_score_head.4.bias", "decoder.dec_score_head.5.weight", "decoder.dec_score_head.5.bias", "decoder.static_query.gamma", "decoder.static_query.embed.weight", "decoder.static_query.gate.weight", "decoder.static_query.gate.bias"]}
SQ5Z COCO_WEIGHT_LOAD {"matched_keys": 721, "source_keys": 736, "model_keys": 744, "reinitialized_keys": ["decoder.denoising_class_embed.weight", "decoder.enc_score_head.weight", "decoder.enc_score_head.bias", "decoder.dec_score_head.0.weight", "decoder.dec_score_head.0.bias", "decoder.dec_score_head.1.weight", "decoder.dec_score_head.1.bias", "decoder.dec_score_head.2.weight", "decoder.dec_score_head.2.bias", "decoder.dec_score_head.3.weight", "decoder.dec_score_head.3.bias", "decoder.dec_score_head.4.weight", "decoder.dec_score_head.4.bias", "decoder.dec_score_head.5.weight", "decoder.dec_score_head.5.bias", "decoder.static_query.gamma", "decoder.static_query.embed.weight", "decoder.static_query.gate.weight", "decoder.static_query.gate.bias", "decoder.static_query.attn.in_proj_weight", "decoder.static_query.attn.in_proj_bias", "decoder.static_query.attn.out_proj.weight", "decoder.static_query.attn.out_proj.bias"]}
SQ6 COCO_WEIGHT_LOAD {"matched_keys": 721, "source_keys": 736, "model_keys": 737, "reinitialized_keys": ["decoder.denoising_class_embed.weight", "decoder.enc_score_head.weight", "decoder.enc_score_head.bias", "decoder.dec_score_head.0.weight", "decoder.dec_score_head.0.bias", "decoder.dec_score_head.1.weight", "decoder.dec_score_head.1.bias", "decoder.dec_score_head.2.weight", "decoder.dec_score_head.2.bias", "decoder.dec_score_head.3.weight", "decoder.dec_score_head.3.bias", "decoder.dec_score_head.4.weight", "decoder.dec_score_head.4.bias", "decoder.dec_score_head.5.weight", "decoder.dec_score_head.5.bias", "decoder.static_query.tokens"]}
SQ7 COCO_WEIGHT_LOAD {"matched_keys": 721, "source_keys": 736, "model_keys": 739, "reinitialized_keys": ["decoder.denoising_class_embed.weight", "decoder.enc_score_head.weight", "decoder.enc_score_head.bias", "decoder.dec_score_head.0.weight", "decoder.dec_score_head.0.bias", "decoder.dec_score_head.1.weight", "decoder.dec_score_head.1.bias", "decoder.dec_score_head.2.weight", "decoder.dec_score_head.2.bias", "decoder.dec_score_head.3.weight", "decoder.dec_score_head.3.bias", "decoder.dec_score_head.4.weight", "decoder.dec_score_head.4.bias", "decoder.dec_score_head.5.weight", "decoder.dec_score_head.5.bias", "decoder.static_query.tokens", "decoder.static_query.image_proj.weight", "decoder.static_query.image_proj.bias"]}
```


<!-- issue118_SQ5Z_phase -->
## 2026-11-11：SQ5Z阶段归档，#118尚未全部交付

冻结执行`9eb59133f5cc9f09361d3cb6e11d3c85d9bf044b`，发布基线`c173d3f108cbe53046361353e67b6480dbf1c03b`。R50完整COCO fresh、A6协议、seed42、1280 stretch、official、batch6/effective6/accum1、120轮上限/lr100/早停20；融合`cross_attn_gate`，无蒸馏。实际停止71轮/best51，停止原因`early_stopping`。train/best/last与独立CPU核验均真实RC0。

|正式权重|epoch|AP50:95 %|AP50 %|AP75 %|
|---|---:|---:|---:|---:|
|best|51|50.111541|70.912559|48.869512|
|last|71|49.976592|70.912781|48.994142|

|类别|best AP50:95 %|last AP50:95 %|
|---|---:|---:|
|overlap|53.947248|54.379169|
|porosity|13.874266|14.138653|
|slag|27.731556|27.559273|
|spatter|16.283484|15.574103|
|undercut|94.709358|94.438971|
|weld|94.123334|93.769381|

weld为合格焊缝，undercut为咬边。AP来自独立重载best/last在同一验证集上的正式评估，不是独立测试；AR@100不是固定阈值Recall。CPU辅助只核元数据、日志、预测和权重身份，不声称额外张量重载。

原COCO_WEIGHT_LOAD（静态键与原类别键以精确列表核对）：

```text
COCO_WEIGHT_LOAD {"matched_keys": 721, "source_keys": 736, "model_keys": 744, "reinitialized_keys": ["decoder.denoising_class_embed.weight", "decoder.enc_score_head.weight", "decoder.enc_score_head.bias", "decoder.dec_score_head.0.weight", "decoder.dec_score_head.0.bias", "decoder.dec_score_head.1.weight", "decoder.dec_score_head.1.bias", "decoder.dec_score_head.2.weight", "decoder.dec_score_head.2.bias", "decoder.dec_score_head.3.weight", "decoder.dec_score_head.3.bias", "decoder.dec_score_head.4.weight", "decoder.dec_score_head.4.bias", "decoder.dec_score_head.5.weight", "decoder.dec_score_head.5.bias", "decoder.static_query.gamma", "decoder.static_query.embed.weight", "decoder.static_query.gate.weight", "decoder.static_query.gate.bias", "decoder.static_query.attn.in_proj_weight", "decoder.static_query.attn.in_proj_bias", "decoder.static_query.attn.out_proj.weight", "decoder.static_query.attn.out_proj.bias"]}
```

资源/耗时/scorer实际事件（整卡5秒采样可能漏峰，与原allocated/reserved分别报告；19800秒只计本组smoke+train+best+last）：

```json
{
  "resources": {
    "elapsed_seconds": 9221.500297905004,
    "peak_allocated_mib": 16740.5185546875,
    "peak_reserved_mib": 17886.0
  },
  "stage_resources": {
    "train": {
      "native_seconds": 9229.072770625993,
      "whole_card_5s_sample_max_MiB": 19035.0,
      "sampling_scope": "Whole-card nominal 5-second samples; may miss peaks; not an allocator peak."
    },
    "best": {
      "native_seconds": 32.19832200900419,
      "whole_card_5s_sample_max_MiB": 4369.0,
      "sampling_scope": "Whole-card nominal 5-second samples; may miss peaks; not an allocator peak."
    },
    "last": {
      "native_seconds": 32.22466293902835,
      "whole_card_5s_sample_max_MiB": 4369.0,
      "sampling_scope": "Whole-card nominal 5-second samples; may miss peaks; not an allocator peak."
    }
  },
  "native_train_seconds_per_epoch": 129.98694043135202,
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

本组原生合计秒：9345.817649967037；共享checks/CPU审核/发布等待不计入本组预算。

本组smoke原COCO加载行：

```text
COCO_WEIGHT_LOAD {"matched_keys": 721, "source_keys": 736, "model_keys": 744, "reinitialized_keys": ["decoder.denoising_class_embed.weight", "decoder.enc_score_head.weight", "decoder.enc_score_head.bias", "decoder.dec_score_head.0.weight", "decoder.dec_score_head.0.bias", "decoder.dec_score_head.1.weight", "decoder.dec_score_head.1.bias", "decoder.dec_score_head.2.weight", "decoder.dec_score_head.2.bias", "decoder.dec_score_head.3.weight", "decoder.dec_score_head.3.bias", "decoder.dec_score_head.4.weight", "decoder.dec_score_head.4.bias", "decoder.dec_score_head.5.weight", "decoder.dec_score_head.5.bias", "decoder.static_query.gamma", "decoder.static_query.embed.weight", "decoder.static_query.gate.weight", "decoder.static_query.gate.bias", "decoder.static_query.attn.in_proj_weight", "decoder.static_query.attn.in_proj_bias", "decoder.static_query.attn.out_proj.weight", "decoder.static_query.attn.out_proj.bias"]}
```

真实CPU checks：266项，skip=1。五组smoke实际状态按证据保存，失败/跳组不写为成功。

实际CPUS=`0,1,2,3,4,5,6,7,8,9,10,11,12,13,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31`，排除`[14, 15]`；完整native亲和性原快照见receipt。

inspect complete，errors/warnings为空；catalog旧109项保持，新增至110，duplicates不变。归档`results/runs/rtdetr_vs_yolo26/SQ5Z_s42`；小文件逐源字节、日志head200/tail5000核对。完整console、权重及原预测保留服务器。执行克隆C与原R保持，原R无Git操作。

本辅助仅生成两条本地提交；正常push、官方原blob、本地包、issue全文及真实四证ACK仍待完成。其余SQ组、最终CPU诊断/完整对比及最终退出释放按真实进度继续；不得重跑成功native。科研解释和台账由Claude负责。

当前仍存活控制器的taskset只读快照（不补造已退出native进程的输出）：

```text
pid 2361938 的当前亲和力列表：0-13,16-31
```

五组smoke原COCO_WEIGHT_LOAD（实际失败者保留失败状态）：

```text
SQ4Z COCO_WEIGHT_LOAD {"matched_keys": 721, "source_keys": 736, "model_keys": 740, "reinitialized_keys": ["decoder.denoising_class_embed.weight", "decoder.enc_score_head.weight", "decoder.enc_score_head.bias", "decoder.dec_score_head.0.weight", "decoder.dec_score_head.0.bias", "decoder.dec_score_head.1.weight", "decoder.dec_score_head.1.bias", "decoder.dec_score_head.2.weight", "decoder.dec_score_head.2.bias", "decoder.dec_score_head.3.weight", "decoder.dec_score_head.3.bias", "decoder.dec_score_head.4.weight", "decoder.dec_score_head.4.bias", "decoder.dec_score_head.5.weight", "decoder.dec_score_head.5.bias", "decoder.static_query.gamma", "decoder.static_query.embed.weight", "decoder.static_query.gate.weight", "decoder.static_query.gate.bias"]}
SQ5Z COCO_WEIGHT_LOAD {"matched_keys": 721, "source_keys": 736, "model_keys": 744, "reinitialized_keys": ["decoder.denoising_class_embed.weight", "decoder.enc_score_head.weight", "decoder.enc_score_head.bias", "decoder.dec_score_head.0.weight", "decoder.dec_score_head.0.bias", "decoder.dec_score_head.1.weight", "decoder.dec_score_head.1.bias", "decoder.dec_score_head.2.weight", "decoder.dec_score_head.2.bias", "decoder.dec_score_head.3.weight", "decoder.dec_score_head.3.bias", "decoder.dec_score_head.4.weight", "decoder.dec_score_head.4.bias", "decoder.dec_score_head.5.weight", "decoder.dec_score_head.5.bias", "decoder.static_query.gamma", "decoder.static_query.embed.weight", "decoder.static_query.gate.weight", "decoder.static_query.gate.bias", "decoder.static_query.attn.in_proj_weight", "decoder.static_query.attn.in_proj_bias", "decoder.static_query.attn.out_proj.weight", "decoder.static_query.attn.out_proj.bias"]}
SQ6 COCO_WEIGHT_LOAD {"matched_keys": 721, "source_keys": 736, "model_keys": 737, "reinitialized_keys": ["decoder.denoising_class_embed.weight", "decoder.enc_score_head.weight", "decoder.enc_score_head.bias", "decoder.dec_score_head.0.weight", "decoder.dec_score_head.0.bias", "decoder.dec_score_head.1.weight", "decoder.dec_score_head.1.bias", "decoder.dec_score_head.2.weight", "decoder.dec_score_head.2.bias", "decoder.dec_score_head.3.weight", "decoder.dec_score_head.3.bias", "decoder.dec_score_head.4.weight", "decoder.dec_score_head.4.bias", "decoder.dec_score_head.5.weight", "decoder.dec_score_head.5.bias", "decoder.static_query.tokens"]}
SQ7 COCO_WEIGHT_LOAD {"matched_keys": 721, "source_keys": 736, "model_keys": 739, "reinitialized_keys": ["decoder.denoising_class_embed.weight", "decoder.enc_score_head.weight", "decoder.enc_score_head.bias", "decoder.dec_score_head.0.weight", "decoder.dec_score_head.0.bias", "decoder.dec_score_head.1.weight", "decoder.dec_score_head.1.bias", "decoder.dec_score_head.2.weight", "decoder.dec_score_head.2.bias", "decoder.dec_score_head.3.weight", "decoder.dec_score_head.3.bias", "decoder.dec_score_head.4.weight", "decoder.dec_score_head.4.bias", "decoder.dec_score_head.5.weight", "decoder.dec_score_head.5.bias", "decoder.static_query.tokens", "decoder.static_query.image_proj.weight", "decoder.static_query.image_proj.bias"]}
```


<!-- issue118_SQ6_phase -->
## 2026-11-12：SQ6阶段归档，#118尚未全部交付

冻结执行`9eb59133f5cc9f09361d3cb6e11d3c85d9bf044b`，发布基线`dba9eb8c6d01a2c36a95c410ee9550f06f9dfc2f`。R50完整COCO fresh、A6协议、seed42、1280 stretch、official、batch6/effective6/accum1、120轮上限/lr100/早停20；融合`none`，无蒸馏。实际停止83轮/best63，停止原因`early_stopping`。train/best/last与独立CPU核验均真实RC0。

|正式权重|epoch|AP50:95 %|AP50 %|AP75 %|
|---|---:|---:|---:|---:|
|best|63|50.504044|70.494836|49.479541|
|last|83|50.302575|70.629324|49.403695|

|类别|best AP50:95 %|last AP50:95 %|
|---|---:|---:|
|overlap|57.269934|55.591389|
|porosity|13.515155|13.487297|
|slag|27.968198|27.660611|
|spatter|14.988972|15.516501|
|undercut|94.095961|94.992691|
|weld|95.186046|94.566958|

weld为合格焊缝，undercut为咬边。AP来自独立重载best/last在同一验证集上的正式评估，不是独立测试；AR@100不是固定阈值Recall。CPU辅助只核元数据、日志、预测和权重身份，不声称额外张量重载。

原COCO_WEIGHT_LOAD（静态键与原类别键以精确列表核对）：

```text
COCO_WEIGHT_LOAD {"matched_keys": 721, "source_keys": 736, "model_keys": 737, "reinitialized_keys": ["decoder.denoising_class_embed.weight", "decoder.enc_score_head.weight", "decoder.enc_score_head.bias", "decoder.dec_score_head.0.weight", "decoder.dec_score_head.0.bias", "decoder.dec_score_head.1.weight", "decoder.dec_score_head.1.bias", "decoder.dec_score_head.2.weight", "decoder.dec_score_head.2.bias", "decoder.dec_score_head.3.weight", "decoder.dec_score_head.3.bias", "decoder.dec_score_head.4.weight", "decoder.dec_score_head.4.bias", "decoder.dec_score_head.5.weight", "decoder.dec_score_head.5.bias", "decoder.static_query.tokens"]}
```

资源/耗时/scorer实际事件（整卡5秒采样可能漏峰，与原allocated/reserved分别报告；19800秒只计本组smoke+train+best+last）：

```json
{
  "resources": {
    "elapsed_seconds": 10787.916679231974,
    "peak_allocated_mib": 16733.779296875,
    "peak_reserved_mib": 17874.0
  },
  "stage_resources": {
    "train": {
      "native_seconds": 10795.492946146987,
      "whole_card_5s_sample_max_MiB": 19023.0,
      "sampling_scope": "Whole-card nominal 5-second samples; may miss peaks; not an allocator peak."
    },
    "best": {
      "native_seconds": 32.19697544700466,
      "whole_card_5s_sample_max_MiB": 4367.0,
      "sampling_scope": "Whole-card nominal 5-second samples; may miss peaks; not an allocator peak."
    },
    "last": {
      "native_seconds": 32.70126873202389,
      "whole_card_5s_sample_max_MiB": 4367.0,
      "sampling_scope": "Whole-card nominal 5-second samples; may miss peaks; not an allocator peak."
    }
  },
  "native_train_seconds_per_epoch": 130.0661800740601,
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

本组原生合计秒：10914.735860142042；共享checks/CPU审核/发布等待不计入本组预算。

本组smoke原COCO加载行：

```text
COCO_WEIGHT_LOAD {"matched_keys": 721, "source_keys": 736, "model_keys": 737, "reinitialized_keys": ["decoder.denoising_class_embed.weight", "decoder.enc_score_head.weight", "decoder.enc_score_head.bias", "decoder.dec_score_head.0.weight", "decoder.dec_score_head.0.bias", "decoder.dec_score_head.1.weight", "decoder.dec_score_head.1.bias", "decoder.dec_score_head.2.weight", "decoder.dec_score_head.2.bias", "decoder.dec_score_head.3.weight", "decoder.dec_score_head.3.bias", "decoder.dec_score_head.4.weight", "decoder.dec_score_head.4.bias", "decoder.dec_score_head.5.weight", "decoder.dec_score_head.5.bias", "decoder.static_query.tokens"]}
```

真实CPU checks：266项，skip=1。五组smoke实际状态按证据保存，失败/跳组不写为成功。

实际CPUS=`0,1,2,3,4,5,6,7,8,9,10,11,12,13,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31`，排除`[14, 15]`；完整native亲和性原快照见receipt。

inspect complete，errors/warnings为空；catalog旧110项保持，新增至111，duplicates不变。归档`results/runs/rtdetr_vs_yolo26/SQ6_s42`；小文件逐源字节、日志head200/tail5000核对。完整console、权重及原预测保留服务器。执行克隆C与原R保持，原R无Git操作。

本辅助仅生成两条本地提交；正常push、官方原blob、本地包、issue全文及真实四证ACK仍待完成。其余SQ组、最终CPU诊断/完整对比及最终退出释放按真实进度继续；不得重跑成功native。科研解释和台账由Claude负责。

当前仍存活控制器的taskset只读快照（不补造已退出native进程的输出）：

```text
pid 2361938 的当前亲和力列表：0-13,16-31
```

五组smoke原COCO_WEIGHT_LOAD（实际失败者保留失败状态）：

```text
SQ4Z COCO_WEIGHT_LOAD {"matched_keys": 721, "source_keys": 736, "model_keys": 740, "reinitialized_keys": ["decoder.denoising_class_embed.weight", "decoder.enc_score_head.weight", "decoder.enc_score_head.bias", "decoder.dec_score_head.0.weight", "decoder.dec_score_head.0.bias", "decoder.dec_score_head.1.weight", "decoder.dec_score_head.1.bias", "decoder.dec_score_head.2.weight", "decoder.dec_score_head.2.bias", "decoder.dec_score_head.3.weight", "decoder.dec_score_head.3.bias", "decoder.dec_score_head.4.weight", "decoder.dec_score_head.4.bias", "decoder.dec_score_head.5.weight", "decoder.dec_score_head.5.bias", "decoder.static_query.gamma", "decoder.static_query.embed.weight", "decoder.static_query.gate.weight", "decoder.static_query.gate.bias"]}
SQ5Z COCO_WEIGHT_LOAD {"matched_keys": 721, "source_keys": 736, "model_keys": 744, "reinitialized_keys": ["decoder.denoising_class_embed.weight", "decoder.enc_score_head.weight", "decoder.enc_score_head.bias", "decoder.dec_score_head.0.weight", "decoder.dec_score_head.0.bias", "decoder.dec_score_head.1.weight", "decoder.dec_score_head.1.bias", "decoder.dec_score_head.2.weight", "decoder.dec_score_head.2.bias", "decoder.dec_score_head.3.weight", "decoder.dec_score_head.3.bias", "decoder.dec_score_head.4.weight", "decoder.dec_score_head.4.bias", "decoder.dec_score_head.5.weight", "decoder.dec_score_head.5.bias", "decoder.static_query.gamma", "decoder.static_query.embed.weight", "decoder.static_query.gate.weight", "decoder.static_query.gate.bias", "decoder.static_query.attn.in_proj_weight", "decoder.static_query.attn.in_proj_bias", "decoder.static_query.attn.out_proj.weight", "decoder.static_query.attn.out_proj.bias"]}
SQ6 COCO_WEIGHT_LOAD {"matched_keys": 721, "source_keys": 736, "model_keys": 737, "reinitialized_keys": ["decoder.denoising_class_embed.weight", "decoder.enc_score_head.weight", "decoder.enc_score_head.bias", "decoder.dec_score_head.0.weight", "decoder.dec_score_head.0.bias", "decoder.dec_score_head.1.weight", "decoder.dec_score_head.1.bias", "decoder.dec_score_head.2.weight", "decoder.dec_score_head.2.bias", "decoder.dec_score_head.3.weight", "decoder.dec_score_head.3.bias", "decoder.dec_score_head.4.weight", "decoder.dec_score_head.4.bias", "decoder.dec_score_head.5.weight", "decoder.dec_score_head.5.bias", "decoder.static_query.tokens"]}
SQ7 COCO_WEIGHT_LOAD {"matched_keys": 721, "source_keys": 736, "model_keys": 739, "reinitialized_keys": ["decoder.denoising_class_embed.weight", "decoder.enc_score_head.weight", "decoder.enc_score_head.bias", "decoder.dec_score_head.0.weight", "decoder.dec_score_head.0.bias", "decoder.dec_score_head.1.weight", "decoder.dec_score_head.1.bias", "decoder.dec_score_head.2.weight", "decoder.dec_score_head.2.bias", "decoder.dec_score_head.3.weight", "decoder.dec_score_head.3.bias", "decoder.dec_score_head.4.weight", "decoder.dec_score_head.4.bias", "decoder.dec_score_head.5.weight", "decoder.dec_score_head.5.bias", "decoder.static_query.tokens", "decoder.static_query.image_proj.weight", "decoder.static_query.image_proj.bias"]}
```


<!-- issue118_SQ7_phase -->
## 2026-11-12：SQ7阶段归档，#118尚未全部交付

冻结执行`9eb59133f5cc9f09361d3cb6e11d3c85d9bf044b`，发布基线`899a67f03c7e910c1884d1f0f260dfba8f9fee77`。R50完整COCO fresh、A6协议、seed42、1280 stretch、official、batch6/effective6/accum1、120轮上限/lr100/早停20；融合`none`，无蒸馏。实际停止61轮/best41，停止原因`early_stopping`。train/best/last与独立CPU核验均真实RC0。

|正式权重|epoch|AP50:95 %|AP50 %|AP75 %|
|---|---:|---:|---:|---:|
|best|41|49.830327|70.447759|48.545384|
|last|61|49.716036|70.215407|48.076017|

|类别|best AP50:95 %|last AP50:95 %|
|---|---:|---:|
|overlap|53.022170|52.232555|
|porosity|14.267179|14.155194|
|slag|27.458635|26.579343|
|spatter|15.183868|15.401968|
|undercut|94.812828|95.025072|
|weld|94.237281|94.902084|

weld为合格焊缝，undercut为咬边。AP来自独立重载best/last在同一验证集上的正式评估，不是独立测试；AR@100不是固定阈值Recall。CPU辅助只核元数据、日志、预测和权重身份，不声称额外张量重载。

原COCO_WEIGHT_LOAD（静态键与原类别键以精确列表核对）：

```text
COCO_WEIGHT_LOAD {"matched_keys": 721, "source_keys": 736, "model_keys": 739, "reinitialized_keys": ["decoder.denoising_class_embed.weight", "decoder.enc_score_head.weight", "decoder.enc_score_head.bias", "decoder.dec_score_head.0.weight", "decoder.dec_score_head.0.bias", "decoder.dec_score_head.1.weight", "decoder.dec_score_head.1.bias", "decoder.dec_score_head.2.weight", "decoder.dec_score_head.2.bias", "decoder.dec_score_head.3.weight", "decoder.dec_score_head.3.bias", "decoder.dec_score_head.4.weight", "decoder.dec_score_head.4.bias", "decoder.dec_score_head.5.weight", "decoder.dec_score_head.5.bias", "decoder.static_query.tokens", "decoder.static_query.image_proj.weight", "decoder.static_query.image_proj.bias"]}
```

资源/耗时/scorer实际事件（整卡5秒采样可能漏峰，与原allocated/reserved分别报告；19800秒只计本组smoke+train+best+last）：

```json
{
  "resources": {
    "elapsed_seconds": 7948.119899511978,
    "peak_allocated_mib": 16731.05810546875,
    "peak_reserved_mib": 17892.0
  },
  "stage_resources": {
    "train": {
      "native_seconds": 7955.494331552007,
      "whole_card_5s_sample_max_MiB": 19041.0,
      "sampling_scope": "Whole-card nominal 5-second samples; may miss peaks; not an allocator peak."
    },
    "best": {
      "native_seconds": 33.19807997799944,
      "whole_card_5s_sample_max_MiB": 4367.0,
      "sampling_scope": "Whole-card nominal 5-second samples; may miss peaks; not an allocator peak."
    },
    "last": {
      "native_seconds": 32.70246253203368,
      "whole_card_5s_sample_max_MiB": 4367.0,
      "sampling_scope": "Whole-card nominal 5-second samples; may miss peaks; not an allocator peak."
    }
  },
  "native_train_seconds_per_epoch": 130.4179398615083,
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

本组原生合计秒：8073.770209466049；共享checks/CPU审核/发布等待不计入本组预算。

本组smoke原COCO加载行：

```text
COCO_WEIGHT_LOAD {"matched_keys": 721, "source_keys": 736, "model_keys": 739, "reinitialized_keys": ["decoder.denoising_class_embed.weight", "decoder.enc_score_head.weight", "decoder.enc_score_head.bias", "decoder.dec_score_head.0.weight", "decoder.dec_score_head.0.bias", "decoder.dec_score_head.1.weight", "decoder.dec_score_head.1.bias", "decoder.dec_score_head.2.weight", "decoder.dec_score_head.2.bias", "decoder.dec_score_head.3.weight", "decoder.dec_score_head.3.bias", "decoder.dec_score_head.4.weight", "decoder.dec_score_head.4.bias", "decoder.dec_score_head.5.weight", "decoder.dec_score_head.5.bias", "decoder.static_query.tokens", "decoder.static_query.image_proj.weight", "decoder.static_query.image_proj.bias"]}
```

真实CPU checks：266项，skip=1。五组smoke实际状态按证据保存，失败/跳组不写为成功。

实际CPUS=`0,1,2,3,4,5,6,7,8,9,10,11,12,13,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31`，排除`[14, 15]`；完整native亲和性原快照见receipt。

inspect complete，errors/warnings为空；catalog旧111项保持，新增至112，duplicates不变。归档`results/runs/rtdetr_vs_yolo26/SQ7_s42`；小文件逐源字节、日志head200/tail5000核对。完整console、权重及原预测保留服务器。执行克隆C与原R保持，原R无Git操作。

本辅助仅生成两条本地提交；正常push、官方原blob、本地包、issue全文及真实四证ACK仍待完成。其余SQ组、最终CPU诊断/完整对比及最终退出释放按真实进度继续；不得重跑成功native。科研解释和台账由Claude负责。

当前仍存活控制器的taskset只读快照（不补造已退出native进程的输出）：

```text
pid 2361938 的当前亲和力列表：0-13,16-31
```

五组smoke原COCO_WEIGHT_LOAD（实际失败者保留失败状态）：

```text
SQ4Z COCO_WEIGHT_LOAD {"matched_keys": 721, "source_keys": 736, "model_keys": 740, "reinitialized_keys": ["decoder.denoising_class_embed.weight", "decoder.enc_score_head.weight", "decoder.enc_score_head.bias", "decoder.dec_score_head.0.weight", "decoder.dec_score_head.0.bias", "decoder.dec_score_head.1.weight", "decoder.dec_score_head.1.bias", "decoder.dec_score_head.2.weight", "decoder.dec_score_head.2.bias", "decoder.dec_score_head.3.weight", "decoder.dec_score_head.3.bias", "decoder.dec_score_head.4.weight", "decoder.dec_score_head.4.bias", "decoder.dec_score_head.5.weight", "decoder.dec_score_head.5.bias", "decoder.static_query.gamma", "decoder.static_query.embed.weight", "decoder.static_query.gate.weight", "decoder.static_query.gate.bias"]}
SQ5Z COCO_WEIGHT_LOAD {"matched_keys": 721, "source_keys": 736, "model_keys": 744, "reinitialized_keys": ["decoder.denoising_class_embed.weight", "decoder.enc_score_head.weight", "decoder.enc_score_head.bias", "decoder.dec_score_head.0.weight", "decoder.dec_score_head.0.bias", "decoder.dec_score_head.1.weight", "decoder.dec_score_head.1.bias", "decoder.dec_score_head.2.weight", "decoder.dec_score_head.2.bias", "decoder.dec_score_head.3.weight", "decoder.dec_score_head.3.bias", "decoder.dec_score_head.4.weight", "decoder.dec_score_head.4.bias", "decoder.dec_score_head.5.weight", "decoder.dec_score_head.5.bias", "decoder.static_query.gamma", "decoder.static_query.embed.weight", "decoder.static_query.gate.weight", "decoder.static_query.gate.bias", "decoder.static_query.attn.in_proj_weight", "decoder.static_query.attn.in_proj_bias", "decoder.static_query.attn.out_proj.weight", "decoder.static_query.attn.out_proj.bias"]}
SQ6 COCO_WEIGHT_LOAD {"matched_keys": 721, "source_keys": 736, "model_keys": 737, "reinitialized_keys": ["decoder.denoising_class_embed.weight", "decoder.enc_score_head.weight", "decoder.enc_score_head.bias", "decoder.dec_score_head.0.weight", "decoder.dec_score_head.0.bias", "decoder.dec_score_head.1.weight", "decoder.dec_score_head.1.bias", "decoder.dec_score_head.2.weight", "decoder.dec_score_head.2.bias", "decoder.dec_score_head.3.weight", "decoder.dec_score_head.3.bias", "decoder.dec_score_head.4.weight", "decoder.dec_score_head.4.bias", "decoder.dec_score_head.5.weight", "decoder.dec_score_head.5.bias", "decoder.static_query.tokens"]}
SQ7 COCO_WEIGHT_LOAD {"matched_keys": 721, "source_keys": 736, "model_keys": 739, "reinitialized_keys": ["decoder.denoising_class_embed.weight", "decoder.enc_score_head.weight", "decoder.enc_score_head.bias", "decoder.dec_score_head.0.weight", "decoder.dec_score_head.0.bias", "decoder.dec_score_head.1.weight", "decoder.dec_score_head.1.bias", "decoder.dec_score_head.2.weight", "decoder.dec_score_head.2.bias", "decoder.dec_score_head.3.weight", "decoder.dec_score_head.3.bias", "decoder.dec_score_head.4.weight", "decoder.dec_score_head.4.bias", "decoder.dec_score_head.5.weight", "decoder.dec_score_head.5.bias", "decoder.static_query.tokens", "decoder.static_query.image_proj.weight", "decoder.static_query.image_proj.bias"]}
```

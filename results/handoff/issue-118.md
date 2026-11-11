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


<!-- issue118_final_factual_archive -->
# 2026-11-12：#118原生与静态查询诊断事实，待最终验收

运行源固定`9eb59133f5cc9f09361d3cb6e11d3c85d9bf044b`；成功组阶段ACK已被原控制器消费，普通失败和smoke跳过项如实保留。新诊断归档`results/rtdetr_vs_yolo26_static_query_followup_errors_2026-11-12`。以下保留原报告全文；旧训练归档、记录、catalog与阶段历史保持。

## #118 最终事实回报（尚待发布验收与队列释放）

A6、SQ4、SQ5 与四个新实验的原正式 best/last 评估如下；均为同一 349 图验证集，不是独立测试集。AP 列均为百分数；六类列为各类 AP50:95。原 best/停止轮来自真实 run_report，不使用训练期 AP 替代。

|运行|权重|AP50:95|AP50|AP75|overlap|porosity|slag|spatter|undercut|weld|best轮|停止轮|停止原因|
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
|A6|best|49.714|71.106|47.156|51.223|14.779|28.316|13.350|94.634|95.978|59|120|max_epochs|
|A6|last|48.721|70.437|45.001|46.610|14.534|26.590|14.136|95.093|95.364|59|120|max_epochs|
|SQ4|best|50.268|70.820|49.511|56.284|14.667|27.958|14.068|94.575|94.055|46|66|early_stopping|
|SQ4|last|50.143|70.602|48.964|54.163|14.665|28.354|13.711|95.312|94.653|46|66|early_stopping|
|SQ5|best|49.900|69.641|49.214|55.230|13.314|27.539|14.190|94.830|94.299|59|79|early_stopping|
|SQ5|last|49.522|69.635|47.639|54.563|13.390|26.536|14.032|94.556|94.051|59|79|early_stopping|
|SQ4Z|best|50.111|70.529|48.930|56.527|14.221|27.337|13.867|94.137|94.577|50|70|early_stopping|
|SQ4Z|last|49.531|70.521|47.413|55.053|14.008|27.479|13.482|93.438|93.729|50|70|early_stopping|
|SQ5Z|best|50.112|70.913|48.870|53.947|13.874|27.732|16.283|94.709|94.123|51|71|early_stopping|
|SQ5Z|last|49.977|70.913|48.994|54.379|14.139|27.559|15.574|94.439|93.769|51|71|early_stopping|
|SQ6|best|50.504|70.495|49.480|57.270|13.515|27.968|14.989|94.096|95.186|63|83|early_stopping|
|SQ6|last|50.303|70.629|49.404|55.591|13.487|27.661|15.517|94.993|94.567|63|83|early_stopping|
|SQ7|best|49.830|70.448|48.545|53.022|14.267|27.459|15.184|94.813|94.237|41|61|early_stopping|
|SQ7|last|49.716|70.215|48.076|52.233|14.155|26.579|15.402|95.025|94.902|41|61|early_stopping|

### 原基线资源测量

|运行|report秒|report秒/轮|native train秒/轮|allocated MiB|reserved MiB|
|---|---|---|---|---|---|
|A6|15974.055|133.117|未记录|16718.884|17854.000|
|SQ4|8562.817|129.740|129.852|16726.279|17858.000|
|SQ5|10250.268|129.750|129.845|16739.636|17886.000|

|运行|scorer事件口径|实际失败次数|恢复事件数|
|---|---|---|---|
|A6|原日志缺失|未知|未知|
|SQ4|train/best/last|0/0/0|0/0/0|
|SQ5|train/best/last|0/0/0|0/0/0|

### 资源、实际 scorer 事件与四组 smoke

命令墙钟含启动与验证；每轮秒为 train 墙钟/实轮数。原 report 内秒另列。整卡显存为名义 5 秒采样，可能漏峰；allocated/reserved 为原分配器指标，均为 MiB。

|运行|train秒|report秒|含smoke总native秒|train秒/轮|allocated|reserved|整卡train/best/last|失败train/best/last|恢复train/best/last|
|---|---|---|---|---|---|---|---|---|---|
|SQ4Z|9094.033|9083.066|9217.322|129.915|16728.746|17860.000|19009/4367/4367|0/0/0|0/0/0|
|SQ5Z|9229.073|9221.500|9345.818|129.987|16740.519|17886.000|19035/4369/4369|0/0/0|0/0/0|
|SQ6|10795.493|10787.917|10914.736|130.066|16733.779|17874.000|19023/4367/4367|0/0/0|0/0/0|
|SQ7|7955.494|7948.120|8073.770|130.418|16731.058|17892.000|19041/4367/4367|0/0/0|0/0/0|

实际失败/恢复原事件与每个命令耗时及来源已完整保存在 evidence；以上是实际事件计数，不是配置的最大重试次数。

|smoke|实轮|fresh key数|native秒|整卡采样MiB|
|---|---|---|---|---|
|SQ4Z|2|19|57.389|18969|
|SQ5Z|2|23|52.322|18977|
|SQ6|2|16|54.345|19001|
|SQ7|2|18|52.375|19025|

原 checks：266 项、skip 1，未重跑检查。
实际 CPUS：`0,1,2,3,4,5,6,7,8,9,10,11,12,13,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31`。排除 CPU14 及同核集合；原 taskset -pc 各阶段快照保存在 evidence。

### best 预测的误差分解

以下每个运行使用其自身 F1 最优阈值（0.05..0.95，步长0.05），同类 IoU≥0.5 贪心匹配。GT 六去向全部保留：检对、低分、合并、定位、错类、完全没框。尺寸召回为此阈值下 TP/GT，不是 COCO AR@100；零 GT 不填 0。weld 为合格焊缝。

|运行|F1最优阈值|F1|
|---|---|---|
|A6|0.50|0.5705|
|SQ4|0.50|0.5709|
|SQ5|0.50|0.5526|
|SQ4Z|0.50|0.5582|
|SQ5Z|0.50|0.5665|
|SQ6|0.50|0.5611|
|SQ7|0.50|0.5709|

|运行|类别|GT|检对%|低分%|合并%|定位%|错类%|完全没框%|
|---|---|---|---|---|---|---|---|---|
|A6|overlap|112|78.571|17.857|0.000|3.571|0.000|0.000|
|A6|porosity|1636|48.655|26.284|2.017|11.491|0.000|11.553|
|A6|slag|453|64.238|29.801|0.662|3.532|0.000|1.766|
|A6|spatter|130|38.462|54.615|2.308|1.538|0.000|3.077|
|A6|undercut|77|97.403|2.597|0.000|0.000|0.000|0.000|
|A6|weld|106|100.000|0.000|0.000|0.000|0.000|0.000|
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
|SQ4Z|overlap|112|83.929|12.500|0.000|1.786|0.000|1.786|
|SQ4Z|porosity|1636|46.333|26.345|2.567|12.531|0.000|12.225|
|SQ4Z|slag|453|61.810|28.698|0.662|5.960|0.000|2.870|
|SQ4Z|spatter|130|36.923|55.385|2.308|1.538|0.000|3.846|
|SQ4Z|undercut|77|96.104|3.896|0.000|0.000|0.000|0.000|
|SQ4Z|weld|106|100.000|0.000|0.000|0.000|0.000|0.000|
|SQ5Z|overlap|112|80.357|19.643|0.000|0.000|0.000|0.000|
|SQ5Z|porosity|1636|47.005|26.895|2.017|11.980|0.000|12.103|
|SQ5Z|slag|453|63.797|28.918|0.662|4.415|0.000|2.208|
|SQ5Z|spatter|130|40.769|52.308|0.769|2.308|0.000|3.846|
|SQ5Z|undercut|77|98.701|1.299|0.000|0.000|0.000|0.000|
|SQ5Z|weld|106|100.000|0.000|0.000|0.000|0.000|0.000|
|SQ6|overlap|112|87.500|8.929|0.000|1.786|0.000|1.786|
|SQ6|porosity|1636|47.249|26.589|2.200|12.469|0.000|11.491|
|SQ6|slag|453|62.252|29.581|0.221|5.519|0.000|2.428|
|SQ6|spatter|130|36.923|55.385|2.308|3.077|0.000|2.308|
|SQ6|undercut|77|98.701|1.299|0.000|0.000|0.000|0.000|
|SQ6|weld|106|100.000|0.000|0.000|0.000|0.000|0.000|
|SQ7|overlap|112|85.714|10.714|0.000|1.786|0.000|1.786|
|SQ7|porosity|1636|46.210|27.628|3.178|10.330|0.000|12.653|
|SQ7|slag|453|61.369|31.126|0.442|4.194|0.000|2.870|
|SQ7|spatter|130|31.538|60.000|2.308|1.538|0.000|4.615|
|SQ7|undercut|77|98.701|1.299|0.000|0.000|0.000|0.000|
|SQ7|weld|106|100.000|0.000|0.000|0.000|0.000|0.000|

porosity / spatter / slag 按目标大小的召回 %（括号为 GT 数；1280 长边下 √面积）：

|运行|类别|<8|8-16|16-32|32-96|>=96|
|---|---|---|---|---|---|---|
|A6|porosity|32.391 (460)|55.949 (933)|50.847 (236)|71.429 (7)|— (GT=0)|
|A6|slag|— (GT=0)|83.333 (6)|62.832 (226)|65.455 (220)|0.000 (1)|
|A6|spatter|— (GT=0)|— (GT=0)|— (GT=0)|41.176 (51)|36.709 (79)|
|SQ4|porosity|28.261 (460)|54.341 (933)|51.695 (236)|42.857 (7)|— (GT=0)|
|SQ4|slag|— (GT=0)|66.667 (6)|65.044 (226)|65.000 (220)|0.000 (1)|
|SQ4|spatter|— (GT=0)|— (GT=0)|— (GT=0)|31.373 (51)|30.380 (79)|
|SQ5|porosity|30.435 (460)|52.733 (933)|47.034 (236)|42.857 (7)|— (GT=0)|
|SQ5|slag|— (GT=0)|83.333 (6)|61.062 (226)|64.091 (220)|0.000 (1)|
|SQ5|spatter|— (GT=0)|— (GT=0)|— (GT=0)|45.098 (51)|31.646 (79)|
|SQ4Z|porosity|30.217 (460)|53.805 (933)|48.729 (236)|28.571 (7)|— (GT=0)|
|SQ4Z|slag|— (GT=0)|83.333 (6)|59.735 (226)|63.182 (220)|100.000 (1)|
|SQ4Z|spatter|— (GT=0)|— (GT=0)|— (GT=0)|41.176 (51)|34.177 (79)|
|SQ5Z|porosity|30.870 (460)|54.234 (933)|49.576 (236)|57.143 (7)|— (GT=0)|
|SQ5Z|slag|— (GT=0)|83.333 (6)|60.619 (226)|66.818 (220)|0.000 (1)|
|SQ5Z|spatter|— (GT=0)|— (GT=0)|— (GT=0)|45.098 (51)|37.975 (79)|
|SQ6|porosity|31.522 (460)|54.448 (933)|49.576 (236)|42.857 (7)|— (GT=0)|
|SQ6|slag|— (GT=0)|83.333 (6)|61.504 (226)|62.727 (220)|0.000 (1)|
|SQ6|spatter|— (GT=0)|— (GT=0)|— (GT=0)|45.098 (51)|31.646 (79)|
|SQ7|porosity|27.609 (460)|54.448 (933)|50.000 (236)|42.857 (7)|— (GT=0)|
|SQ7|slag|— (GT=0)|66.667 (6)|58.407 (226)|64.545 (220)|0.000 (1)|
|SQ7|spatter|— (GT=0)|— (GT=0)|— (GT=0)|33.333 (51)|30.380 (79)|

### 本队列的一次 kernel 查询

UTC 窗口：2026-11-11 05:23:21 UTC → 2026-11-11 19:32:53 UTC。实际 RC=0；reason=None。
成功读取；下列为匹配 mce/machine check/hardware error/segfault 的完整原行，保留原文 CPU 编号；不据此推断因果根因。
成功读取的新时间段内无上述匹配原行。

成功组的阶段归档/回报已各自完成；失败和跳过项按真实记录列示。本报告及最终诊断归档仍待正常 push、官方原件/本地/issue 全文验收，随后才可写最终 ACK 并观察原控制器/诊断进程退出及锁释放。当前不得宣称 #118 已完整交付或放行后续任务。

## A6、SQ4、SQ5 原资源与日志记录

```json
{
  "A6": {
    "resources": {
      "elapsed_seconds": 15974.054736803984,
      "peak_allocated_mib": 16718.8837890625,
      "peak_reserved_mib": 17854.0
    },
    "epochs_completed": 120,
    "report_seconds_per_epoch": 133.11712280669988,
    "scorer_events": null,
    "stage_resources": null,
    "native_train_seconds_per_epoch": null,
    "scope": "Existing original report/log/phase facts only; no reevaluation. Missing events remain unknown."
  },
  "SQ4": {
    "resources": {
      "elapsed_seconds": 8562.816608060995,
      "peak_allocated_mib": 16726.279296875,
      "peak_reserved_mib": 17858.0
    },
    "epochs_completed": 66,
    "report_seconds_per_epoch": 129.73964557668174,
    "scorer_events": {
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
    "scope": "Existing original report/log/phase facts only; no reevaluation. Missing events remain unknown.",
    "phase_facts": {
      "path": "/home/seu/Desktop/detr/.code_sync/issue112_20261109_current_v1/SQ4_phase_facts112.json",
      "sha256": "44da78c1ad169e53cd1b390abcc727789de6b830567e45dcaf415f861f24e62a",
      "bytes": 85755
    }
  },
  "SQ5": {
    "resources": {
      "elapsed_seconds": 10250.26845839998,
      "peak_allocated_mib": 16739.6357421875,
      "peak_reserved_mib": 17886.0
    },
    "epochs_completed": 79,
    "report_seconds_per_epoch": 129.75023365063265,
    "scorer_events": {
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
    "scope": "Existing original report/log/phase facts only; no reevaluation. Missing events remain unknown.",
    "phase_facts": {
      "path": "/home/seu/Desktop/detr/.code_sync/issue112_20261109_current_v1/SQ5_phase_facts112.json",
      "sha256": "c36aced35ee47c3b62ac420a2dc25774f855b02ec5c3edd8f070a02f51de14e2",
      "bytes": 89907
    }
  }
}
```

## 四组 smoke 的原 COCO_WEIGHT_LOAD 行

```text
SQ4Z: COCO_WEIGHT_LOAD {"matched_keys": 721, "source_keys": 736, "model_keys": 740, "reinitialized_keys": ["decoder.denoising_class_embed.weight", "decoder.enc_score_head.weight", "decoder.enc_score_head.bias", "decoder.dec_score_head.0.weight", "decoder.dec_score_head.0.bias", "decoder.dec_score_head.1.weight", "decoder.dec_score_head.1.bias", "decoder.dec_score_head.2.weight", "decoder.dec_score_head.2.bias", "decoder.dec_score_head.3.weight", "decoder.dec_score_head.3.bias", "decoder.dec_score_head.4.weight", "decoder.dec_score_head.4.bias", "decoder.dec_score_head.5.weight", "decoder.dec_score_head.5.bias", "decoder.static_query.gamma", "decoder.static_query.embed.weight", "decoder.static_query.gate.weight", "decoder.static_query.gate.bias"]}
SQ5Z: COCO_WEIGHT_LOAD {"matched_keys": 721, "source_keys": 736, "model_keys": 744, "reinitialized_keys": ["decoder.denoising_class_embed.weight", "decoder.enc_score_head.weight", "decoder.enc_score_head.bias", "decoder.dec_score_head.0.weight", "decoder.dec_score_head.0.bias", "decoder.dec_score_head.1.weight", "decoder.dec_score_head.1.bias", "decoder.dec_score_head.2.weight", "decoder.dec_score_head.2.bias", "decoder.dec_score_head.3.weight", "decoder.dec_score_head.3.bias", "decoder.dec_score_head.4.weight", "decoder.dec_score_head.4.bias", "decoder.dec_score_head.5.weight", "decoder.dec_score_head.5.bias", "decoder.static_query.gamma", "decoder.static_query.embed.weight", "decoder.static_query.gate.weight", "decoder.static_query.gate.bias", "decoder.static_query.attn.in_proj_weight", "decoder.static_query.attn.in_proj_bias", "decoder.static_query.attn.out_proj.weight", "decoder.static_query.attn.out_proj.bias"]}
SQ6: COCO_WEIGHT_LOAD {"matched_keys": 721, "source_keys": 736, "model_keys": 737, "reinitialized_keys": ["decoder.denoising_class_embed.weight", "decoder.enc_score_head.weight", "decoder.enc_score_head.bias", "decoder.dec_score_head.0.weight", "decoder.dec_score_head.0.bias", "decoder.dec_score_head.1.weight", "decoder.dec_score_head.1.bias", "decoder.dec_score_head.2.weight", "decoder.dec_score_head.2.bias", "decoder.dec_score_head.3.weight", "decoder.dec_score_head.3.bias", "decoder.dec_score_head.4.weight", "decoder.dec_score_head.4.bias", "decoder.dec_score_head.5.weight", "decoder.dec_score_head.5.bias", "decoder.static_query.tokens"]}
SQ7: COCO_WEIGHT_LOAD {"matched_keys": 721, "source_keys": 736, "model_keys": 739, "reinitialized_keys": ["decoder.denoising_class_embed.weight", "decoder.enc_score_head.weight", "decoder.enc_score_head.bias", "decoder.dec_score_head.0.weight", "decoder.dec_score_head.0.bias", "decoder.dec_score_head.1.weight", "decoder.dec_score_head.1.bias", "decoder.dec_score_head.2.weight", "decoder.dec_score_head.2.bias", "decoder.dec_score_head.3.weight", "decoder.dec_score_head.3.bias", "decoder.dec_score_head.4.weight", "decoder.dec_score_head.4.bias", "decoder.dec_score_head.5.weight", "decoder.dec_score_head.5.bias", "decoder.static_query.tokens", "decoder.static_query.image_proj.weight", "decoder.static_query.image_proj.bias"]}
```

## 原 taskset 快照及实际 scorer 原事件

```json
{
  "SQ4Z": {
    "taskset_actual": {
      "raw": "pid 2361938 的当前亲和力列表：0-13,16-31\n",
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
        "recovered_events": []
      },
      "best": {
        "actual_failed_attempt_count": 0,
        "failed_attempt_events": [],
        "recovered_events": []
      },
      "last": {
        "actual_failed_attempt_count": 0,
        "failed_attempt_events": [],
        "recovered_events": []
      }
    }
  },
  "SQ5Z": {
    "taskset_actual": {
      "raw": "pid 2361938 的当前亲和力列表：0-13,16-31\n",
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
        "recovered_events": []
      },
      "best": {
        "actual_failed_attempt_count": 0,
        "failed_attempt_events": [],
        "recovered_events": []
      },
      "last": {
        "actual_failed_attempt_count": 0,
        "failed_attempt_events": [],
        "recovered_events": []
      }
    }
  },
  "SQ6": {
    "taskset_actual": {
      "raw": "pid 2361938 的当前亲和力列表：0-13,16-31\n",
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
        "recovered_events": []
      },
      "best": {
        "actual_failed_attempt_count": 0,
        "failed_attempt_events": [],
        "recovered_events": []
      },
      "last": {
        "actual_failed_attempt_count": 0,
        "failed_attempt_events": [],
        "recovered_events": []
      }
    }
  },
  "SQ7": {
    "taskset_actual": {
      "raw": "pid 2361938 的当前亲和力列表：0-13,16-31\n",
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
        "recovered_events": []
      },
      "best": {
        "actual_failed_attempt_count": 0,
        "failed_attempt_events": [],
        "recovered_events": []
      },
      "last": {
        "actual_failed_attempt_count": 0,
        "failed_attempt_events": [],
        "recovered_events": []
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
| SQ4/s42 | 0.50 | 0.5709 |
| SQ5/s42 | 0.50 | 0.5526 |
| SQ4Z/s42 | 0.50 | 0.5582 |
| SQ5Z/s42 | 0.50 | 0.5665 |
| SQ6/s42 | 0.50 | 0.5611 |
| SQ7/s42 | 0.50 | 0.5709 |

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

## SQ4Z（1 个运行）

### 每类 GT 的去向（占该类 GT 的 %）

| 类别 | GT 数 | 检对 | 分数低于阈值 | 被大框合并 | 框不准 | 错类 | 完全没框 |
|---|---|---|---|---|---|---|---|
| overlap | 112 | 83.9 | 12.5 | 0.0 | 1.8 | 0.0 | 1.8 |
| porosity | 1636 | 46.3 | 26.3 | 2.6 | 12.5 | 0.0 | 12.2 |
| slag | 453 | 61.8 | 28.7 | 0.7 | 6.0 | 0.0 | 2.9 |
| spatter | 130 | 36.9 | 55.4 | 2.3 | 1.5 | 0.0 | 3.8 |
| undercut | 77 | 96.1 | 3.9 | 0.0 | 0.0 | 0.0 | 0.0 |
| weld | 106 | 100.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |

### 每类误检的来源（个数）

| 类别 | 检对 | 重复框 | 被大框合并 | 框不准 | 错类 | 背景误检 |
|---|---|---|---|---|---|---|
| overlap | 94 | 0 | 0 | 4 | 0 | 21 |
| porosity | 758 | 6 | 11 | 462 | 0 | 172 |
| slag | 280 | 2 | 0 | 91 | 0 | 136 |
| spatter | 48 | 1 | 4 | 39 | 0 | 46 |
| undercut | 74 | 1 | 0 | 0 | 0 | 0 |
| weld | 106 | 0 | 0 | 0 | 3 | 0 |

### 召回率按目标大小（1280 长边下的 √面积，单元格为召回 % 与 GT 数）

| 类别 | <8 | 8-16 | 16-32 | 32-96 | >=96 |
|---|---|---|---|---|---|
| overlap | — | — | 0 (2) | 85 (94) | 88 (16) |
| porosity | 30 (460) | 54 (933) | 49 (236) | 29 (7) | — |
| slag | — | 83 (6) | 60 (226) | 63 (220) | 100 (1) |
| spatter | — | — | — | 41 (51) | 34 (79) |
| undercut | — | — | — | — | 96 (77) |
| weld | — | — | — | — | 100 (106) |

## SQ5Z（1 个运行）

### 每类 GT 的去向（占该类 GT 的 %）

| 类别 | GT 数 | 检对 | 分数低于阈值 | 被大框合并 | 框不准 | 错类 | 完全没框 |
|---|---|---|---|---|---|---|---|
| overlap | 112 | 80.4 | 19.6 | 0.0 | 0.0 | 0.0 | 0.0 |
| porosity | 1636 | 47.0 | 26.9 | 2.0 | 12.0 | 0.0 | 12.1 |
| slag | 453 | 63.8 | 28.9 | 0.7 | 4.4 | 0.0 | 2.2 |
| spatter | 130 | 40.8 | 52.3 | 0.8 | 2.3 | 0.0 | 3.8 |
| undercut | 77 | 98.7 | 1.3 | 0.0 | 0.0 | 0.0 | 0.0 |
| weld | 106 | 100.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |

### 每类误检的来源（个数）

| 类别 | 检对 | 重复框 | 被大框合并 | 框不准 | 错类 | 背景误检 |
|---|---|---|---|---|---|---|
| overlap | 90 | 0 | 0 | 10 | 0 | 13 |
| porosity | 769 | 13 | 15 | 459 | 0 | 147 |
| slag | 289 | 1 | 1 | 84 | 0 | 142 |
| spatter | 53 | 0 | 8 | 49 | 0 | 41 |
| undercut | 76 | 0 | 0 | 0 | 0 | 0 |
| weld | 106 | 0 | 0 | 0 | 3 | 0 |

### 召回率按目标大小（1280 长边下的 √面积，单元格为召回 % 与 GT 数）

| 类别 | <8 | 8-16 | 16-32 | 32-96 | >=96 |
|---|---|---|---|---|---|
| overlap | — | — | 0 (2) | 81 (94) | 88 (16) |
| porosity | 31 (460) | 54 (933) | 50 (236) | 57 (7) | — |
| slag | — | 83 (6) | 61 (226) | 67 (220) | 0 (1) |
| spatter | — | — | — | 45 (51) | 38 (79) |
| undercut | — | — | — | — | 99 (77) |
| weld | — | — | — | — | 100 (106) |

## SQ6（1 个运行）

### 每类 GT 的去向（占该类 GT 的 %）

| 类别 | GT 数 | 检对 | 分数低于阈值 | 被大框合并 | 框不准 | 错类 | 完全没框 |
|---|---|---|---|---|---|---|---|
| overlap | 112 | 87.5 | 8.9 | 0.0 | 1.8 | 0.0 | 1.8 |
| porosity | 1636 | 47.2 | 26.6 | 2.2 | 12.5 | 0.0 | 11.5 |
| slag | 453 | 62.3 | 29.6 | 0.2 | 5.5 | 0.0 | 2.4 |
| spatter | 130 | 36.9 | 55.4 | 2.3 | 3.1 | 0.0 | 2.3 |
| undercut | 77 | 98.7 | 1.3 | 0.0 | 0.0 | 0.0 | 0.0 |
| weld | 106 | 100.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |

### 每类误检的来源（个数）

| 类别 | 检对 | 重复框 | 被大框合并 | 框不准 | 错类 | 背景误检 |
|---|---|---|---|---|---|---|
| overlap | 98 | 0 | 0 | 4 | 1 | 18 |
| porosity | 773 | 9 | 17 | 479 | 0 | 171 |
| slag | 282 | 0 | 1 | 88 | 0 | 143 |
| spatter | 48 | 3 | 5 | 48 | 0 | 43 |
| undercut | 76 | 1 | 0 | 0 | 0 | 0 |
| weld | 106 | 0 | 0 | 0 | 1 | 1 |

### 召回率按目标大小（1280 长边下的 √面积，单元格为召回 % 与 GT 数）

| 类别 | <8 | 8-16 | 16-32 | 32-96 | >=96 |
|---|---|---|---|---|---|
| overlap | — | — | 0 (2) | 89 (94) | 88 (16) |
| porosity | 32 (460) | 54 (933) | 50 (236) | 43 (7) | — |
| slag | — | 83 (6) | 62 (226) | 63 (220) | 0 (1) |
| spatter | — | — | — | 45 (51) | 32 (79) |
| undercut | — | — | — | — | 99 (77) |
| weld | — | — | — | — | 100 (106) |

## SQ7（1 个运行）

### 每类 GT 的去向（占该类 GT 的 %）

| 类别 | GT 数 | 检对 | 分数低于阈值 | 被大框合并 | 框不准 | 错类 | 完全没框 |
|---|---|---|---|---|---|---|---|
| overlap | 112 | 85.7 | 10.7 | 0.0 | 1.8 | 0.0 | 1.8 |
| porosity | 1636 | 46.2 | 27.6 | 3.2 | 10.3 | 0.0 | 12.7 |
| slag | 453 | 61.4 | 31.1 | 0.4 | 4.2 | 0.0 | 2.9 |
| spatter | 130 | 31.5 | 60.0 | 2.3 | 1.5 | 0.0 | 4.6 |
| undercut | 77 | 98.7 | 1.3 | 0.0 | 0.0 | 0.0 | 0.0 |
| weld | 106 | 100.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |

### 每类误检的来源（个数）

| 类别 | 检对 | 重复框 | 被大框合并 | 框不准 | 错类 | 背景误检 |
|---|---|---|---|---|---|---|
| overlap | 96 | 0 | 0 | 4 | 0 | 22 |
| porosity | 756 | 11 | 18 | 403 | 0 | 138 |
| slag | 278 | 4 | 2 | 80 | 0 | 134 |
| spatter | 41 | 1 | 3 | 25 | 0 | 26 |
| undercut | 76 | 0 | 0 | 0 | 0 | 0 |
| weld | 106 | 0 | 0 | 0 | 2 | 0 |

### 召回率按目标大小（1280 长边下的 √面积，单元格为召回 % 与 GT 数）

| 类别 | <8 | 8-16 | 16-32 | 32-96 | >=96 |
|---|---|---|---|---|---|
| overlap | — | — | 0 (2) | 85 (94) | 100 (16) |
| porosity | 28 (460) | 54 (933) | 50 (236) | 43 (7) | — |
| slag | — | 67 (6) | 58 (226) | 65 (220) | 0 (1) |
| spatter | — | — | — | 33 (51) | 30 (79) |
| undercut | — | — | — | — | 99 (77) |
| weld | — | — | — | — | 100 (106) |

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
- SQ4 / porosity（SQ4/s42）：漏检 874 个，拼图 48 个 [tiles/SQ4/porosity_missed.png](tiles/SQ4/porosity_missed.png)，检对参照 16 个 [tiles/SQ4/porosity_detected.png](tiles/SQ4/porosity_detected.png)
- SQ4 / spatter（SQ4/s42）：漏检 90 个，拼图 48 个 [tiles/SQ4/spatter_missed.png](tiles/SQ4/spatter_missed.png)，检对参照 16 个 [tiles/SQ4/spatter_detected.png](tiles/SQ4/spatter_detected.png)
- SQ4 / slag（SQ4/s42）：漏检 159 个，拼图 48 个 [tiles/SQ4/slag_missed.png](tiles/SQ4/slag_missed.png)，检对参照 16 个 [tiles/SQ4/slag_detected.png](tiles/SQ4/slag_detected.png)
- SQ5 / porosity（SQ5/s42）：漏检 890 个，拼图 48 个 [tiles/SQ5/porosity_missed.png](tiles/SQ5/porosity_missed.png)，检对参照 16 个 [tiles/SQ5/porosity_detected.png](tiles/SQ5/porosity_detected.png)
- SQ5 / spatter（SQ5/s42）：漏检 82 个，拼图 48 个 [tiles/SQ5/spatter_missed.png](tiles/SQ5/spatter_missed.png)，检对参照 16 个 [tiles/SQ5/spatter_detected.png](tiles/SQ5/spatter_detected.png)
- SQ5 / slag（SQ5/s42）：漏检 169 个，拼图 48 个 [tiles/SQ5/slag_missed.png](tiles/SQ5/slag_missed.png)，检对参照 16 个 [tiles/SQ5/slag_detected.png](tiles/SQ5/slag_detected.png)
- SQ4Z / porosity（SQ4Z/s42）：漏检 878 个，拼图 48 个 [tiles/SQ4Z/porosity_missed.png](tiles/SQ4Z/porosity_missed.png)，检对参照 16 个 [tiles/SQ4Z/porosity_detected.png](tiles/SQ4Z/porosity_detected.png)
- SQ4Z / spatter（SQ4Z/s42）：漏检 82 个，拼图 48 个 [tiles/SQ4Z/spatter_missed.png](tiles/SQ4Z/spatter_missed.png)，检对参照 16 个 [tiles/SQ4Z/spatter_detected.png](tiles/SQ4Z/spatter_detected.png)
- SQ4Z / slag（SQ4Z/s42）：漏检 173 个，拼图 48 个 [tiles/SQ4Z/slag_missed.png](tiles/SQ4Z/slag_missed.png)，检对参照 16 个 [tiles/SQ4Z/slag_detected.png](tiles/SQ4Z/slag_detected.png)
- SQ5Z / porosity（SQ5Z/s42）：漏检 867 个，拼图 48 个 [tiles/SQ5Z/porosity_missed.png](tiles/SQ5Z/porosity_missed.png)，检对参照 16 个 [tiles/SQ5Z/porosity_detected.png](tiles/SQ5Z/porosity_detected.png)
- SQ5Z / spatter（SQ5Z/s42）：漏检 77 个，拼图 48 个 [tiles/SQ5Z/spatter_missed.png](tiles/SQ5Z/spatter_missed.png)，检对参照 16 个 [tiles/SQ5Z/spatter_detected.png](tiles/SQ5Z/spatter_detected.png)
- SQ5Z / slag（SQ5Z/s42）：漏检 164 个，拼图 48 个 [tiles/SQ5Z/slag_missed.png](tiles/SQ5Z/slag_missed.png)，检对参照 16 个 [tiles/SQ5Z/slag_detected.png](tiles/SQ5Z/slag_detected.png)
- SQ6 / porosity（SQ6/s42）：漏检 863 个，拼图 48 个 [tiles/SQ6/porosity_missed.png](tiles/SQ6/porosity_missed.png)，检对参照 16 个 [tiles/SQ6/porosity_detected.png](tiles/SQ6/porosity_detected.png)
- SQ6 / spatter（SQ6/s42）：漏检 82 个，拼图 48 个 [tiles/SQ6/spatter_missed.png](tiles/SQ6/spatter_missed.png)，检对参照 16 个 [tiles/SQ6/spatter_detected.png](tiles/SQ6/spatter_detected.png)
- SQ6 / slag（SQ6/s42）：漏检 171 个，拼图 48 个 [tiles/SQ6/slag_missed.png](tiles/SQ6/slag_missed.png)，检对参照 16 个 [tiles/SQ6/slag_detected.png](tiles/SQ6/slag_detected.png)
- SQ7 / porosity（SQ7/s42）：漏检 880 个，拼图 48 个 [tiles/SQ7/porosity_missed.png](tiles/SQ7/porosity_missed.png)，检对参照 16 个 [tiles/SQ7/porosity_detected.png](tiles/SQ7/porosity_detected.png)
- SQ7 / spatter（SQ7/s42）：漏检 89 个，拼图 48 个 [tiles/SQ7/spatter_missed.png](tiles/SQ7/spatter_missed.png)，检对参照 16 个 [tiles/SQ7/spatter_detected.png](tiles/SQ7/spatter_detected.png)
- SQ7 / slag（SQ7/s42）：漏检 175 个，拼图 48 个 [tiles/SQ7/slag_missed.png](tiles/SQ7/slag_missed.png)，检对参照 16 个 [tiles/SQ7/slag_detected.png](tiles/SQ7/slag_detected.png)

全部漏检框（每组第一个运行）列在 missed_boxes.csv，可按文件名回看原图核对标注。


## kernel 查询完整原始 stdout/stderr

```text
2026-11-11T15:02:43+0800 seu-System-Product-Name kernel: wlp0s20f3: authenticate with 7c:00:4d:68:99:a0 (local address=c8:5e:a9:a7:84:24)
2026-11-11T15:02:43+0800 seu-System-Product-Name kernel: wlp0s20f3: send auth to 7c:00:4d:68:99:a0 (try 1/3)
2026-11-11T15:02:43+0800 seu-System-Product-Name kernel: wlp0s20f3: authenticated
2026-11-11T15:02:43+0800 seu-System-Product-Name kernel: wlp0s20f3: associate with 7c:00:4d:68:99:a0 (try 1/3)
2026-11-11T15:02:43+0800 seu-System-Product-Name kernel: wlp0s20f3: RX AssocResp from 7c:00:4d:68:99:a0 (capab=0x1501 status=0 aid=9)
2026-11-11T15:02:43+0800 seu-System-Product-Name kernel: wlp0s20f3: associated
2026-11-11T15:02:43+0800 seu-System-Product-Name kernel: wlp0s20f3: Limiting TX power to 23 (23 - 0) dBm as advertised by 7c:00:4d:68:99:a0
2026-11-11T16:47:50+0800 seu-System-Product-Name kernel: wlp0s20f3: disconnect from AP 7c:00:4d:68:99:a0 for new auth to 7c:00:4d:68:9d:00
2026-11-11T16:47:50+0800 seu-System-Product-Name kernel: wlp0s20f3: authenticate with 7c:00:4d:68:9d:00 (local address=c8:5e:a9:a7:84:24)
2026-11-11T16:47:50+0800 seu-System-Product-Name kernel: wlp0s20f3: send auth to 7c:00:4d:68:9d:00 (try 1/3)
2026-11-11T16:47:50+0800 seu-System-Product-Name kernel: wlp0s20f3: authenticated
2026-11-11T16:47:50+0800 seu-System-Product-Name kernel: wlp0s20f3: associate with 7c:00:4d:68:9d:00 (try 1/3)
2026-11-11T16:47:50+0800 seu-System-Product-Name kernel: wlp0s20f3: RX ReassocResp from 7c:00:4d:68:9d:00 (capab=0x1501 status=0 aid=8)
2026-11-11T16:47:50+0800 seu-System-Product-Name kernel: wlp0s20f3: associated
2026-11-11T16:47:50+0800 seu-System-Product-Name kernel: wlp0s20f3: Limiting TX power to 23 (23 - 0) dBm as advertised by 7c:00:4d:68:9d:00
```


本次准备诊断归档与事实文档的两条本地提交。正常push、官方原字节、本地包、同条issue全文读回、final ACK消费及真实进程退出和锁释放仍待后续完成。原kernel查询以既有真实回执和原文为准；没有在此再次查询。科研解释和台账由Claude负责。

# #108：PKD实验事实交接

## 2026-11-08：PKD18阶段归档

执行源 `884ff0faa41e34eaabf76e7c0b55398b1f246093`，发布基线 `eed6745722e2e4d6e9cf13c91ef58521f54fd680`。原R无Git操作，原HEAD/index、数据和4环境保持。上游新增feature_focus诊断与Claude台账仅保留在独立发布克隆，未用于当前冻结执行源。PKD从完整COCO R18 fresh执行，无resume/非smoke权重；strict A6 EMA、seed42/1280stretch/official/physical6-effective6-accum1/120max-lr100-pat20，feature_loss pkd/weight10/tau1/logit1/general300。训练满120轮，firstglobalbest101、last120；train/best/last及三独立CPU validator均RC0。

|正式权重|epoch|AP50:95 %|AP50 %|AP75 %|
|---|---:|---:|---:|---:|
|best|101|50.575772|70.876591|49.133631|
|last|120|50.316008|70.680420|49.553105|

|六类|best AP50:95 %|last AP50:95 %|
|---|---:|---:|
|overlap|54.339276|53.429831|
|porosity|13.296445|13.285450|
|slag|29.279191|29.089652|
|spatter|15.537242|15.500516|
|undercut|95.574676|95.313167|
|weld|95.427800|95.277432|

weld=合格焊缝、undercut=咬边。正式AP来自独立best/last重载同验证集，训练AP只核选优。349 IDs/104700 detections、六类有限COCO、完整model/EMA/optimizer/scheduler/scaler/RNG、无pending、metrics1..120连续，每轮310batch/1860图已核。best和F1在同验证集选取，seed42单种子，非独立测试；AR100不是固定阈值Recall。

原命令计时秒 {"train": 14486.853746959998, "best": 30.305138272990007, "last": 30.261074607013143}；含自身成功smoke 44.53066492101061 秒共 14591.950624761012<25200。CPU审核/归档/等待不计native。run_report原allocated/reserved/内部秒 {"elapsed_seconds": 14479.452756339, "peak_allocated_mib": 10588.541015625, "peak_reserved_mib": 12058.0}，训练命令均秒/轮 120.72378122466665（含每轮验证和启动），整卡5秒采样峰值MiB {"train": 13208.0, "best": 2881.0, "last": 2881.0}，非连续峰值。scorer真实失败/恢复事件 {"train": {"configured_max_attempts_not_actual": 8, "failed_attempt_events": [], "failed_event_count": 0, "recovered_events": [], "external_native_attempts": 1}, "best": {"configured_max_attempts_not_actual": 8, "failed_attempt_events": [], "failed_event_count": 0, "recovered_events": [], "external_native_attempts": 1}, "last": {"configured_max_attempts_not_actual": 8, "failed_attempt_events": [], "failed_event_count": 0, "recovered_events": [], "external_native_attempts": 1}}；8仅为默认上限。

DISTILL首末和末实际轮打印样本，均值仅对应打印行、注明count/steps：`{"effective_spec": {"teacher": "A6", "teacher_native_config": "benchmarks/weld_only/configs/rtdetr_native.yml", "teacher_weights": "outputs/rtdetr_vs_yolo26/A6_s42/best.pth", "teacher_weights_sha256": "48ae4d391d07ddeb10473d606b721481ddab917df4c8894975e9a29eb7308c28", "feature_weight": 10, "feature_tau": 1.0, "logit_weight": 1, "general_points": 300, "feature_loss": "pkd"}, "teacher_startup": {"teacher": "A6", "path": "/home/seu/Desktop/detr/outputs/rtdetr_vs_yolo26/A6_s42/best.pth", "sha256": "48ae4d391d07ddeb10473d606b721481ddab917df4c8894975e9a29eb7308c28", "epoch": 58, "best_ap": 0.49711823378768444, "parameters": 42739302, "feature_weight": 10.0, "feature_tau": 1.0, "logit_weight": 1.0, "general_points": 300, "feature_loss": "pkd"}, "actual_distill_first": {"loss_kd_feat": 27.46956, "loss_kd_cls": 2.86357, "loss_kd_box": 10.72037, "logged_step": 1}, "actual_distill_last": {"loss_kd_feat": 3.21133, "loss_kd_cls": 0.1929, "loss_kd_box": 2.83593, "logged_step": 37151}, "all_smoke_distill_rows": null, "last_actual_epoch": 120, "last_epoch_logged_step_count": 6, "last_epoch_logged_steps": [36901, 36951, 37001, 37051, 37101, 37151], "last_epoch_logged_step_means": {"loss_kd_feat": 3.2350483333333333}, "sample_scope": "Arithmetic means of actual printed LOG_EVERY50 steps, not full 310 batches", "baseline_architecture_and_COCO_protocol_reference": "Successful104 TQI18 CPU protocol (same R18/config/COCO/teacher architecture; new108 source independently frozen)", "no_new_teacher_load_forward_or_scorer_here": true}`。

三smoke全部原生及CPU核验通过；按108独立门槛，FGDN847.18646/571.04816>230仅跳FGDN正式，PKD27.50167/23.88674通过；FGD仅观察冒烟不正式、不套106双skip、不改参数。FGDN正式末轮统计不可用。原smoke证据：

```json
{
  "passed": true,
  "smokes": {
    "FGDN18": {
      "passed": true,
      "receipt": {
        "sha256": "23c43b66a2d0aa4c8849e95dea84501c9d7529c4a8cab9a6f94c58f30b236919",
        "bytes": 1085
      },
      "validator": {
        "sha256": "c8de47c3ff4d0aa13228603247466f293be92029f46b99dbd6d99f15e49e341d",
        "bytes": 9667
      },
      "seal": {
        "sha256": "f9d98c6f6766e8b96f03a8fab01fc5f0a8bde7b76d6c615239f1757d4a8a1cb1",
        "bytes": 4152
      }
    },
    "PKD18": {
      "passed": true,
      "receipt": {
        "sha256": "d0bcb4a2b30108bfb9c8a753ae546b970a46c2e0c4a26e0d3154786718cba2f7",
        "bytes": 1082
      },
      "validator": {
        "sha256": "50fefec25cbbcb0daa353c774121f0d0de695e1fcb8aaa96071470447efe9a28",
        "bytes": 8679
      },
      "seal": {
        "sha256": "18349eeec410b6d062c139a5414adf1b3383abaa33941f4ba00ac12698130c7c",
        "bytes": 4134
      }
    },
    "FGD18": {
      "passed": true,
      "receipt": {
        "sha256": "40931a077d30e211b29b6c0af48a28c7bd3a153fc560d5144ed14f1328a8192c",
        "bytes": 1084
      },
      "validator": {
        "sha256": "8bc7ee6451b962e5b5600dbfc682cd8a5ea971d9d5d78f6309e249aeda7a408d",
        "bytes": 9507
      },
      "seal": {
        "sha256": "49d0e36733e4e7c10c7feb4b3680f3caa26316339fdc2fce6a870c9a845e8635",
        "bytes": 4133
      }
    }
  },
  "GPU_seconds": {
    "FGDN18": 46.53254736500094,
    "PKD18": 44.53066492101061,
    "FGD18": 43.99025706399698
  },
  "all_three_smoke_DISTILL_raw_rows": {
    "FGDN18": [
      {
        "raw": "DISTILL 1 {\"loss_kd_feat\": 847.18646, \"loss_kd_cls\": 3.01539, \"loss_kd_box\": 8.69811, \"fgd_fg\": 47.03138, \"fgd_bg\": 1041590.6875, \"fgd_att\": 17298.37109, \"fgd_top_cell\": 0.99104}",
        "step": 1,
        "values": {
          "loss_kd_feat": 847.18646,
          "loss_kd_cls": 3.01539,
          "loss_kd_box": 8.69811,
          "fgd_fg": 47.03138,
          "fgd_bg": 1041590.6875,
          "fgd_att": 17298.37109,
          "fgd_top_cell": 0.99104
        }
      },
      {
        "raw": "DISTILL 51 {\"loss_kd_feat\": 571.04816, \"loss_kd_cls\": 3.16299, \"loss_kd_box\": 6.53846, \"fgd_fg\": 447.60861, \"fgd_bg\": 711883.25, \"fgd_att\": 1031.68555, \"fgd_top_cell\": 0.99744}",
        "step": 51,
        "values": {
          "loss_kd_feat": 571.04816,
          "loss_kd_cls": 3.16299,
          "loss_kd_box": 6.53846,
          "fgd_fg": 447.60861,
          "fgd_bg": 711883.25,
          "fgd_att": 1031.68555,
          "fgd_top_cell": 0.99744
        }
      }
    ],
    "PKD18": [
      {
        "raw": "DISTILL 1 {\"loss_kd_feat\": 27.50167, \"loss_kd_cls\": 3.01536, \"loss_kd_box\": 8.69082}",
        "step": 1,
        "values": {
          "loss_kd_feat": 27.50167,
          "loss_kd_cls": 3.01536,
          "loss_kd_box": 8.69082
        }
      },
      {
        "raw": "DISTILL 51 {\"loss_kd_feat\": 23.88674, \"loss_kd_cls\": 2.90525, \"loss_kd_box\": 6.1786}",
        "step": 51,
        "values": {
          "loss_kd_feat": 23.88674,
          "loss_kd_cls": 2.90525,
          "loss_kd_box": 6.1786
        }
      }
    ],
    "FGD18": [
      {
        "raw": "DISTILL 1 {\"loss_kd_feat\": 4385.09424, \"loss_kd_cls\": 3.01546, \"loss_kd_box\": 8.69334, \"fgd_fg\": 0.01219, \"fgd_bg\": 5444529.0, \"fgd_att\": 36839.24609, \"fgd_top_cell\": 0.99982}",
        "step": 1,
        "values": {
          "loss_kd_feat": 4385.09424,
          "loss_kd_cls": 3.01546,
          "loss_kd_box": 8.69334,
          "fgd_fg": 0.01219,
          "fgd_bg": 5444529.0,
          "fgd_att": 36839.24609,
          "fgd_top_cell": 0.99982
        }
      },
      {
        "raw": "DISTILL 51 {\"loss_kd_feat\": 1882.15332, \"loss_kd_cls\": 3.17361, \"loss_kd_box\": 6.66044, \"fgd_fg\": 141.3134, \"fgd_bg\": 2351938.25, \"fgd_att\": 470.95084, \"fgd_top_cell\": 0.99947}",
        "step": 51,
        "values": {
          "loss_kd_feat": 1882.15332,
          "loss_kd_cls": 3.17361,
          "loss_kd_box": 6.66044,
          "fgd_fg": 141.3134,
          "fgd_bg": 2351938.25,
          "fgd_att": 470.95084,
          "fgd_top_cell": 0.99947
        }
      }
    ]
  },
  "individual_formal_gate_violations": {
    "FGDN18": [
      {
        "raw": "DISTILL 1 {\"loss_kd_feat\": 847.18646, \"loss_kd_cls\": 3.01539, \"loss_kd_box\": 8.69811, \"fgd_fg\": 47.03138, \"fgd_bg\": 1041590.6875, \"fgd_att\": 17298.37109, \"fgd_top_cell\": 0.99104}",
        "value": 847.18646
      },
      {
        "raw": "DISTILL 51 {\"loss_kd_feat\": 571.04816, \"loss_kd_cls\": 3.16299, \"loss_kd_box\": 6.53846, \"fgd_fg\": 447.60861, \"fgd_bg\": 711883.25, \"fgd_att\": 1031.68555, \"fgd_top_cell\": 0.99744}",
        "value": 571.04816
      }
    ]
  },
  "FGD18_diagnostic_smoke_never_formal": true,
  "no_parameter_changes": true,
  "at": 1794124255.942468
}
```

inspect complete、errors/warnings空；catalog旧100项和duplicates保持，新增至101。定向归档 results/runs/rtdetr_vs_yolo26/PKD18_s42，日志head200/tail5000，原完整日志/权重/rawpred留服务器，未上传数据/env/凭据。实际normal push、官方原bytes与本地/server包SHA、issue全文回读完成后才写阶段四证ACK。后续五模型十行CPU诊断，气孔/飞溅/夹渣三类六种去向与尺寸召回及最终交付；科研解释台账留Claude。

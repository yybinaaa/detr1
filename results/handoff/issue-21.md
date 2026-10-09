# Issue #21 第二轮诊断

## 执行结论

结果状态：complete；完整性核验：通过；18 阶段中实际完成 18，退出码非零 0。本报告仅记录实测。

直接执行 issue 要求；解释上采用小建议：合并 AP 同时改变类别集合并去重，结合逐 GT 混淆解释，不能把全部提升归因于类别混淆。

## 逐 IoU 与五类结果（last）

| 组 | 六类 AP50:95（百分点） | 去 weld 五类 AP50:95（百分点） |
|---|---|---|
| R50 | 49.3611 ± 0.6292 | 40.2628 ± 0.8388 |
| R18 | 45.4031 ± 0.5263 | 35.8688 ± 0.6426 |
| YOLO26-n | 44.6856 ± 0.6344 | 36.9057 ± 0.4210 |
| YOLO26-l | 39.3202 ± 8.8484 | 33.0108 ± 6.0798 |

三种子固定 42/43/44，样本标准差 ddof=1；全部 349 图，六类宏平均，COCO maxDets=100。五类 AP 去掉合格焊缝 weld。

R50 − YOLO26-n 六类 AP 差（百分点）：{"0.5": 1.0852842030527388, "0.75": 2.228965102924363, "0.9": 10.131655328773107}

| YOLO26-l seed | weld AP95 | undercut AP95 | 合并 AP95 | 合并去重框数 |
|---|---|---|---|---|
| 42 | 85.2660 | 86.5605 | 85.5750 | 76 |
| 43 | 82.6270 | 82.8788 | 83.1211 | 116 |
| 44 | 44.7077 | 46.7954 | 44.4330 | 186 |

l seed44 any：GT weld→undercut=0；GT undercut→weld=2。

l seed44 score>=0.3：GT weld→undercut=0；GT undercut→weld=1。

混淆表对每个 GT 选择 IoU≥0.5 的最高分任意类别检测，允许同一检测匹配多个 GT；不是一对一目标混淆矩阵。默认第二表 score≥0.3。合并另做 IoU≥0.7 去重，合并 AP 不是原六类指标。原始脚本输出的归因措辞应结合此限制阅读。

[逐 IoU 原始表与六类结果](../rtdetr_vs_yolo26_iou_2026-10-09/iou_breakdown.md)

## 后端对照（best，单种子 seed42）

| run | 后端 | 精度 | AP50:95 | AP50 | 纯执行 mean/P95 ms | 引擎 MiB |
|---|---|---|---|---|---|---|
| A6_s42 | onnxruntime | fp32 | 49.7098 | 71.1152 | 18.2857/18.3908 | 162.795 |
| A6_s42 | tensorrt | fp32 | 49.7048 | 71.1175 | 11.2594/11.4198 | 216.166 |
| A6_s42 | tensorrt | fp16 | 49.4015 | 70.8064 | 3.6741/3.7255 | 89.002 |
| A6_s42 | tensorrt | int8 | 49.6394 | 70.9109 | 2.4994/2.5068 | 58.363 |
| diagnostics/A3_b6_e300_s42 | onnxruntime | fp32 | 45.7646 | 69.7587 | 2.7861/3.0105 | 9.790 |
| diagnostics/A3_b6_e300_s42 | tensorrt | fp32 | 45.7773 | 69.7830 | 1.6936/1.8203 | 16.744 |
| diagnostics/A3_b6_e300_s42 | tensorrt | fp16 | 45.6807 | 69.7648 | 0.9666/1.0180 | 8.911 |
| diagnostics/A3_b6_e300_s42 | tensorrt | int8 | 40.1129 | 59.1103 | 0.8501/0.8780 | 8.554 |

TRT FP32 保持默认 TF32 开启；不等于严格关闭 TF32 的算术对照。ORT FP32 和已有 TRT FP16/INT8 为同 best 已有结果，新建 TRT FP32。纯执行预加载设备 I/O，50 warmup/300 同步样本；排除 H2D/D2H、读图、预处理。NVML PID 5ms 采样峰值为下界，详细值见诊断审计和延迟 JSON；队列约1s整卡峰值另见阶段记录。

## 分段计时

| run/backend/precision | read ms/% | decode ms/% | preprocess ms/% | inference ms/% | postprocess ms/% | total ms |
|---|---|---|---|---|---|---|
| A6_s42/onnxruntime/fp32 | 0.6820/0.57% | 57.1520/47.80% | 40.1424/33.58% | 21.2765/17.80% | 0.3050/0.26% | 119.5579 |
| A6_s42/tensorrt/fp32 | 0.7055/0.63% | 58.3564/51.78% | 40.0468/35.53% | 13.2850/11.79% | 0.3069/0.27% | 112.7005 |
| A6_s42/tensorrt/fp16 | 0.6807/0.66% | 56.7441/55.06% | 40.0918/38.90% | 5.2440/5.09% | 0.3059/0.30% | 103.0664 |
| A6_s42/tensorrt/int8 | 0.6866/0.67% | 56.7471/55.76% | 39.9713/39.27% | 4.0646/3.99% | 0.3087/0.30% | 101.7783 |
| diagnostics/A3_b6_e300_s42/onnxruntime/fp32 | 0.5995/0.91% | 52.5845/79.66% | 7.8497/11.89% | 4.8519/7.35% | 0.1244/0.19% | 66.0099 |
| diagnostics/A3_b6_e300_s42/tensorrt/fp32 | 0.6006/0.93% | 52.8856/81.89% | 7.8141/12.10% | 3.1470/4.87% | 0.1329/0.21% | 64.5801 |
| diagnostics/A3_b6_e300_s42/tensorrt/fp16 | 0.5948/0.93% | 53.1372/82.96% | 7.8633/12.28% | 2.3203/3.62% | 0.1326/0.21% | 64.0482 |
| diagnostics/A3_b6_e300_s42/tensorrt/int8 | 0.5931/0.94% | 52.2684/83.11% | 7.6974/12.24% | 2.2185/3.53% | 0.1120/0.18% | 62.8894 |

batch1、单进程串行五段；先50次推理预热，第一遍349图预热页缓存，第二遍349图计量。inference 含 H2D/D2H；total 的文件读取已受热缓存影响。这不是流水线吞吐率。CPU 信息见 IoU 目录 stage_timing_cpu.txt。

## R50 FP32 差距

| seed | variant | ΔAP95 pp | ΔAP50 pp | ΔAR100 pp | 门槛失败项数 | 未配对 ref/cand，score≥0.05 |
|---|---|---|---|---|---|---|
| 43 | recorded | -0.090432 | -0.143946 | -0.019845 | 1 | 280/262 |
| 43 | cuda_default | -0.052873 | -0.090309 | -0.009662 | 0 | 276/256 |
| 43 | cuda_no_tf32 | +0.022402 | -0.030631 | -0.041784 | 0 | 217/216 |
| 43 | cpu | +0.019952 | -0.030664 | -0.044444 | 0 | 218/216 |
| 42 | recorded | -0.003798 | +0.008866 | -0.018544 | 0 | 56/50 |
| 42 | cuda_default | -0.005291 | +0.007873 | -0.018544 | 0 | 53/48 |
| 42 | cuda_no_tf32 | -0.001021 | +0.006290 | -0.044026 | 0 | 53/53 |
| 44 | recorded | +0.010324 | +0.012589 | +0.008773 | 0 | 106/109 |
| 44 | cuda_default | +0.002090 | +0.005824 | +0.033078 | 0 | 106/104 |
| 44 | cuda_no_tf32 | +0.002272 | -0.009938 | +0.045899 | 0 | 65/81 |

seed43/recorded 失败项：overall.ap50: delta -0.0014394578 > tolerance 0.001

seed43 实际 ORT provider use_tf32=0 已确认：True。

seed42 实际 ORT provider use_tf32=0 已确认：True。

seed44 实际 ORT provider use_tf32=0 已确认：True。

框对照使用同图同类、按分数排序的贪心 IoU≥0.9 配对；三个分数阈值0.001/0.05/0.3完整计数在诊断审计 gap_reports 中。门槛保持总体AP0.001、AR0.002、单类0.01比例；所有差值单位为百分点，未改原 fp32_verification.json。

### recorded 对 cuda_default 可重复性

```json
{
  "43": {
    "detections_exact_equal": false,
    "ids_equal": true,
    "metric_deltas": {
      "overall.ap50_95": 0.00037558341257304395,
      "overall.ap50": 0.0005363677244911713,
      "overall.ar100": 0.00010183031610078164,
      "overall.ar50_100": -0.00010187449062748488,
      "overlap.ap50_95": -0.0013171947032244447,
      "overlap.ap50": 6.472534088997062e-05,
      "overlap.ar100": 0.0008928571428570287,
      "overlap.ar50_100": 0.0,
      "porosity.ap50_95": -1.8139194768451716e-05,
      "porosity.ap50": -5.9985190759892504e-05,
      "porosity.ar100": -6.112469437646872e-05,
      "porosity.ar50_100": -0.0006112469437652424,
      "slag.ap50_95": -6.335941401919287e-05,
      "slag.ap50": -2.332574995544956e-05,
      "slag.ar100": -0.00022075055187642523,
      "slag.ar50_100": 0.0,
      "spatter.ap50_95": -3.1059293983948244e-06,
      "spatter.ap50": 2.2184771769795386e-05,
      "spatter.ar100": 0.0,
      "spatter.ar50_100": 0.0,
      "undercut.ap50_95": 0.003655299716849747,
      "undercut.ap50": 0.0032146071750032146,
      "undercut.ar100": 0.0,
      "undercut.ar50_100": 0.0,
      "weld.ap50_95": 0.0,
      "weld.ap50": 0.0,
      "weld.ar100": 0.0,
      "weld.ar50_100": 0.0
    },
    "boxes": [
      {
        "min_score": 0.001,
        "pair_iou": 0.9,
        "reference_boxes": 104700,
        "candidate_boxes": 104700,
        "paired": 102407,
        "abs_score_diff": {
          "mean": 6.209114623721411e-05,
          "p95": 0.0002200603485107422,
          "max": 0.03846520185470581
        },
        "mean_signed_score_diff": -7.211616649320556e-07,
        "pair_iou_mean": 0.9943116026021892,
        "pair_iou_min": 0.9000314501706803,
        "unpaired_reference": 2293,
        "unpaired_candidate": 2293,
        "max_unpaired_reference_score": 0.10951626300811768,
        "max_unpaired_candidate_score": 0.11127465963363647
      },
      {
        "min_score": 0.05,
        "pair_iou": 0.9,
        "reference_boxes": 26433,
        "candidate_boxes": 26431,
        "paired": 26398,
        "abs_score_diff": {
          "mean": 0.00014497293099389582,
          "p95": 0.0004899114370346058,
          "max": 0.03414595127105713
        },
        "mean_signed_score_diff": -2.3896928646048054e-06,
        "pair_iou_mean": 0.9989367895354528,
        "pair_iou_min": 0.9022210244292493,
        "unpaired_reference": 35,
        "unpaired_candidate": 33,
        "max_unpaired_reference_score": 0.10951626300811768,
        "max_unpaired_candidate_score": 0.11127465963363647
      },
      {
        "min_score": 0.3,
        "pair_iou": 0.9,
        "reference_boxes": 5610,
        "candidate_boxes": 5612,
        "paired": 5608,
        "abs_score_diff": {
          "mean": 0.00011212191678658021,
          "p95": 0.00025427043437957757,
          "max": 0.03414595127105713
        },
        "mean_signed_score_diff": -1.3558069156341989e-05,
        "pair_iou_mean": 0.9998308314564464,
        "pair_iou_min": 0.9922885808656069,
        "unpaired_reference": 2,
        "unpaired_candidate": 4,
        "max_unpaired_reference_score": 0.3001324534416199,
        "max_unpaired_candidate_score": 0.3019733428955078
      }
    ]
  },
  "42": {
    "detections_exact_equal": false,
    "ids_equal": true,
    "metric_deltas": {
      "overall.ap50_95": -1.4930191512385615e-05,
      "overall.ap50": -9.938269374343278e-06,
      "overall.ar100": 0.0,
      "overall.ar50_100": 0.0,
      "overlap.ap50_95": -0.0001221243474139877,
      "overlap.ap50": -0.00014441184346825064,
      "overlap.ar100": 0.0,
      "overlap.ar50_100": 0.0,
      "porosity.ap50_95": 1.0198005048478453e-06,
      "porosity.ap50": -1.4580338109915214e-05,
      "porosity.ar100": 0.0,
      "porosity.ar50_100": 0.0,
      "slag.ap50_95": -1.400645485150065e-07,
      "slag.ap50": -6.457026702044733e-05,
      "slag.ar100": 0.0,
      "slag.ar50_100": 0.0,
      "spatter.ap50_95": 4.455763840180427e-05,
      "spatter.ap50": 0.0001639328323519429,
      "spatter.ar100": 0.0,
      "spatter.ar50_100": 0.0,
      "undercut.ap50_95": 1.2215173864627005e-06,
      "undercut.ap50": 0.0,
      "undercut.ar100": 0.0,
      "undercut.ar50_100": 0.0,
      "weld.ap50_95": -1.4115693404592733e-05,
      "weld.ap50": 0.0,
      "weld.ar100": 0.0,
      "weld.ar50_100": 0.0
    },
    "boxes": [
      {
        "min_score": 0.001,
        "pair_iou": 0.9,
        "reference_boxes": 104700,
        "candidate_boxes": 104700,
        "paired": 104517,
        "abs_score_diff": {
          "mean": 2.8676643929276706e-05,
          "p95": 0.0001074075698852539,
          "max": 0.054999589920043945
        },
        "mean_signed_score_diff": 1.0676552183904078e-06,
        "pair_iou_mean": 0.9989923145491052,
        "pair_iou_min": 0.9055599169985603,
        "unpaired_reference": 183,
        "unpaired_candidate": 183,
        "max_unpaired_reference_score": 0.04064607620239258,
        "max_unpaired_candidate_score": 0.038634419441223145
      },
      {
        "min_score": 0.05,
        "pair_iou": 0.9,
        "reference_boxes": 25556,
        "candidate_boxes": 25557,
        "paired": 25549,
        "abs_score_diff": {
          "mean": 8.093748751850883e-05,
          "p95": 0.0002659797668457028,
          "max": 0.054999589920043945
        },
        "mean_signed_score_diff": 3.4382167947404776e-06,
        "pair_iou_mean": 0.9996766290724076,
        "pair_iou_min": 0.9785581550182811,
        "unpaired_reference": 7,
        "unpaired_candidate": 8,
        "max_unpaired_reference_score": 0.050553977489471436,
        "max_unpaired_candidate_score": 0.050162553787231445
      },
      {
        "min_score": 0.3,
        "pair_iou": 0.9,
        "reference_boxes": 5405,
        "candidate_boxes": 5406,
        "paired": 5404,
        "abs_score_diff": {
          "mean": 6.442973121372e-05,
          "p95": 0.0001839011907577511,
          "max": 0.024179816246032715
        },
        "mean_signed_score_diff": 7.061893017004368e-06,
        "pair_iou_mean": 0.9998859566120784,
        "pair_iou_min": 0.9883993771851732,
        "unpaired_reference": 1,
        "unpaired_candidate": 2,
        "max_unpaired_reference_score": 0.30030643939971924,
        "max_unpaired_candidate_score": 0.3546493649482727
      }
    ]
  },
  "44": {
    "detections_exact_equal": false,
    "ids_equal": true,
    "metric_deltas": {
      "overall.ap50_95": -8.23464419433817e-05,
      "overall.ap50": -6.765328407420945e-05,
      "overall.ar100": 0.00024305452603345934,
      "overall.ar50_100": 0.0,
      "overlap.ap50_95": 3.21046888229759e-06,
      "overlap.ap50": -2.4567359797056376e-05,
      "overlap.ar100": 0.0,
      "overlap.ar50_100": 0.0,
      "porosity.ap50_95": -4.922304785845433e-05,
      "porosity.ap50": -0.00017580446394360738,
      "porosity.ar100": -6.112469437646872e-05,
      "porosity.ar50_100": 0.0,
      "slag.ap50_95": -0.0004086600312933064,
      "slag.ap50": -0.00013175620618166572,
      "slag.ar100": 0.0002207505518763142,
      "slag.ar50_100": 0.0,
      "spatter.ap50_95": -3.471392208329038e-05,
      "spatter.ap50": -7.379167452359336e-05,
      "spatter.ar100": 0.0,
      "spatter.ar50_100": 0.0,
      "undercut.ap50_95": 1.1482101110349419e-05,
      "undercut.ap50": 0.0,
      "undercut.ar100": 0.0012987012987012436,
      "undercut.ar50_100": 0.0,
      "weld.ap50_95": -1.61742204179971e-05,
      "weld.ap50": 0.0,
      "weld.ar100": 0.0,
      "weld.ar50_100": 0.0
    },
    "boxes": [
      {
        "min_score": 0.001,
        "pair_iou": 0.9,
        "reference_boxes": 104700,
        "candidate_boxes": 104700,
        "paired": 103363,
        "abs_score_diff": {
          "mean": 8.05232582375722e-05,
          "p95": 0.00030296444892883266,
          "max": 0.054796457290649414
        },
        "mean_signed_score_diff": 2.6877195165757107e-06,
        "pair_iou_mean": 0.9942206153037298,
        "pair_iou_min": 0.9001744602366097,
        "unpaired_reference": 1337,
        "unpaired_candidate": 1337,
        "max_unpaired_reference_score": 0.32484734058380127,
        "max_unpaired_candidate_score": 0.3274964690208435
      },
      {
        "min_score": 0.05,
        "pair_iou": 0.9,
        "reference_boxes": 22374,
        "candidate_boxes": 22369,
        "paired": 22333,
        "abs_score_diff": {
          "mean": 0.0002732342891823785,
          "p95": 0.0009586334228515615,
          "max": 0.054796457290649414
        },
        "mean_signed_score_diff": 1.0859916636451991e-05,
        "pair_iou_mean": 0.9979308454617419,
        "pair_iou_min": 0.9003673990239939,
        "unpaired_reference": 41,
        "unpaired_candidate": 36,
        "max_unpaired_reference_score": 0.32484734058380127,
        "max_unpaired_candidate_score": 0.3274964690208435
      },
      {
        "min_score": 0.3,
        "pair_iou": 0.9,
        "reference_boxes": 5068,
        "candidate_boxes": 5065,
        "paired": 5062,
        "abs_score_diff": {
          "mean": 0.0002513657747545246,
          "p95": 0.0008265495300292967,
          "max": 0.04792517423629761
        },
        "mean_signed_score_diff": 2.6591266393190503e-05,
        "pair_iou_mean": 0.9994388710081868,
        "pair_iou_min": 0.9003673990239939,
        "unpaired_reference": 6,
        "unpaired_candidate": 3,
        "max_unpaired_reference_score": 0.32484734058380127,
        "max_unpaired_candidate_score": 0.3274964690208435
      }
    ]
  }
}
```

FP32 变体只能定位差异对执行设置的敏感性。原脚本关于参考侧 TF32 的 note 是诊断假设；未重跑 PyTorch 参考，因此不能据此确认唯一根因。

## 运行记录与异常

| run | stage | RC | 秒 | 整卡峰值 MiB（约1s，下界） |
|---|---|---|---|---|
| summary | iou-breakdown | 0 | 26.40 | 490 |
| A6_s42 | engine_fp32 | 0 | 59.87 | 1788 |
| A6_s42 | trt_fp32 | 0 | 79.17 | 1740 |
| diagnostics/A3_b6_e300_s42 | engine_fp32 | 0 | 71.02 | 1470 |
| diagnostics/A3_b6_e300_s42 | trt_fp32 | 0 | 47.71 | 1028 |
| summary | quant-table | 0 | 1.02 | 490 |
| A6_s42 | timing_trt_fp32 | 0 | 92.36 | 1740 |
| A6_s42 | timing_trt_fp16 | 0 | 85.27 | 1312 |
| A6_s42 | timing_trt_int8 | 0 | 83.24 | 1222 |
| A6_s42 | timing_ort_fp32 | 0 | 97.78 | 18912 |
| diagnostics/A3_b6_e300_s42 | timing_trt_fp32 | 0 | 56.85 | 1028 |
| diagnostics/A3_b6_e300_s42 | timing_trt_fp16 | 0 | 56.85 | 1040 |
| diagnostics/A3_b6_e300_s42 | timing_trt_int8 | 0 | 56.86 | 966 |
| diagnostics/A3_b6_e300_s42 | timing_ort_fp32 | 0 | 55.94 | 9836 |
| summary | cpu-info | 0 | 1.02 | 490 |
| A6_s43 | fp32-gap | 0 | 496.23 | 18654 |
| A6_s42 | fp32-gap | 0 | 140.37 | 18918 |
| A6_s44 | fp32-gap | 0 | 138.41 | 18910 |

总耗时：27.78 分钟。cwd `/tmp/detr1_issue_diag2`，代码 `1795b1f13a0e129b1322687368dc0e5a076b6442`。

环境覆盖：`DETR_ROOT=/home/seu/Desktop/detr AUTOGIT=0 AUTOGIT_PUSH=0 PYTHONUNBUFFERED=1`。

实际命令：

```bash
bash rtdetr_vs_yolo26/run.sh iou-breakdown --pred R50/s42=A6:42 --pred R50/s43=A6:43 --pred R50/s44=A6:44 --pred R18/s42=A2:42 --pred R18/s43=A2:43 --pred R18/s44=A2:44 --pred YOLO26-n/s42=outputs/rtdetr_vs_yolo26/diagnostics/A3_b6_e300_s42/eval/last_predictions.json --pred YOLO26-n/s43=outputs/rtdetr_vs_yolo26/diagnostics/A3_b6_e300_s43/eval/last_predictions.json --pred YOLO26-n/s44=outputs/rtdetr_vs_yolo26/diagnostics/A3_b6_e300_s44/eval/last_predictions.json --pred YOLO26-l/s42=outputs/rtdetr_vs_yolo26/diagnostics/A4_b6_e300_s42/eval/last_predictions.json --pred YOLO26-l/s43=outputs/rtdetr_vs_yolo26/diagnostics/A4_b6_e300_s43/eval/last_predictions.json --pred YOLO26-l/s44=outputs/rtdetr_vs_yolo26/diagnostics/A4_b6_e300_s44/eval/last_predictions.json --output outputs/rtdetr_vs_yolo26/summary/iou_breakdown
bash rtdetr_vs_yolo26/run.sh engine A6 --run outputs/rtdetr_vs_yolo26/A6_s42 --precision fp32
bash rtdetr_vs_yolo26/run.sh quant-eval A6 --run outputs/rtdetr_vs_yolo26/A6_s42 --backend tensorrt --precision fp32
bash rtdetr_vs_yolo26/run.sh engine A3 --run outputs/rtdetr_vs_yolo26/diagnostics/A3_b6_e300_s42 --precision fp32
bash rtdetr_vs_yolo26/run.sh quant-eval A3 --run outputs/rtdetr_vs_yolo26/diagnostics/A3_b6_e300_s42 --backend tensorrt --precision fp32
bash rtdetr_vs_yolo26/run.sh quant-table A6_s42 diagnostics/A3_b6_e300_s42
bash rtdetr_vs_yolo26/run.sh stage-timing A6 --run outputs/rtdetr_vs_yolo26/A6_s42 --backend tensorrt --precision fp32
bash rtdetr_vs_yolo26/run.sh stage-timing A6 --run outputs/rtdetr_vs_yolo26/A6_s42 --backend tensorrt --precision fp16
bash rtdetr_vs_yolo26/run.sh stage-timing A6 --run outputs/rtdetr_vs_yolo26/A6_s42 --backend tensorrt --precision int8
bash rtdetr_vs_yolo26/run.sh stage-timing A6 --run outputs/rtdetr_vs_yolo26/A6_s42 --backend onnxruntime
bash rtdetr_vs_yolo26/run.sh stage-timing A3 --run outputs/rtdetr_vs_yolo26/diagnostics/A3_b6_e300_s42 --backend tensorrt --precision fp32
bash rtdetr_vs_yolo26/run.sh stage-timing A3 --run outputs/rtdetr_vs_yolo26/diagnostics/A3_b6_e300_s42 --backend tensorrt --precision fp16
bash rtdetr_vs_yolo26/run.sh stage-timing A3 --run outputs/rtdetr_vs_yolo26/diagnostics/A3_b6_e300_s42 --backend tensorrt --precision int8
bash rtdetr_vs_yolo26/run.sh stage-timing A3 --run outputs/rtdetr_vs_yolo26/diagnostics/A3_b6_e300_s42 --backend onnxruntime
bash -c 'lscpu | head -20 > /home/seu/Desktop/detr/outputs/rtdetr_vs_yolo26/summary/stage_timing_cpu.txt'
bash rtdetr_vs_yolo26/run.sh fp32-gap A6 --run outputs/rtdetr_vs_yolo26/A6_s43
bash rtdetr_vs_yolo26/run.sh fp32-gap A6 --run outputs/rtdetr_vs_yolo26/A6_s42 --variants recorded cuda_default cuda_no_tf32
bash rtdetr_vs_yolo26/run.sh fp32-gap A6 --run outputs/rtdetr_vs_yolo26/A6_s44 --variants recorded cuda_default cuda_no_tf32
```

缺失/未通过项：

```json
[]
```

## 完整性、保留历史与发布范围

2810 受保护文件、55 源码、三环境 freeze、1865/349 划分与原500校准图、原 HEAD/status/index/队列锁字节均核验一致。原 quant_table 已原字节备份，新表仅诊断两模型；旧 results/rtdetr_vs_yolo26_quant_* 不改。

原训练仓库三个未推送提交保留，本轮不推送它们及122份旧日志：

- cb2e883595a4e260f8267b387399499e1e98e5ee — exp(quant):归档A2_s42 onnxruntime fp32量化评估结果
- 3c633e4e8b100bae97cd038649f5d131dd2c3f85 — exp(quant):归档量化汇总表
- daf048026372dd27d89f7eb9204411ed501c3ba7 — docs(quant):回报v5引擎成功及评估失败

只发布本轮 md/csv/JSON/CPU说明/交接和 CHANGELOG；不上传模型、ONNX、引擎、预测、数据、环境、凭据或训练日志。RTX4090结果不能直接外推Jetson；同验证集选择best，存在选择偏差；没有新增训练。

本地及远端逐文件 SHA 与实际提交、issue回报链接由发布完成记录提供。

## 诊断发现与结论边界

- R50 与 YOLO26-n 的六类 AP 差在 IoU0.50/0.75/0.90 分别为 +1.0853/+2.2290/+10.1317 百分点，严格 IoU 下差距更明显。
- YOLO26-l seed44 的合并 AP95 为44.4330%，分开 weld/undercut 为44.7077%/46.7954%；score≥0.3 的两方向互混计数为0/1（不限分数为0/2）。合并没有恢复到正常种子水平，本诊断不支持“主要是两类互混”的解释；定位、误检及其它因素仍需另行诊断。
- R50 seed43 的 recorded AP50 相对参考差为−0.143946百分点，原门槛失败；cuda_default 复测差−0.090309百分点，此次复测通过比较；关闭TF32和CPU差为−0.030631/−0.030664百分点。默认复跑与 recorded 的预测及指标不完全一致，说明原失败对执行设置或复跑变化敏感，尚不能确认唯一根因。原失败 gate 保持原字节，不把此次诊断自动视为TRT授权或补齐旧多seed量化结果。
- 实际 ORT CUDA provider 的 use_tf32=0 在三个种子均已确认；TRT FP32 仍保持默认TF32。

## 收尾路径修正

run.sh 的 DETR/quant 子进程实际 cwd 为 `/tmp/detr1_issue_diag2/rtdetr_vs_yolo26`。iou-breakdown 使用相对 Path(output)，输出实际在该目录的 `outputs/rtdetr_vs_yolo26/summary/iou_breakdown/`；其余使用 common.resolve 的量化输出仍在原训练根。初次辅助审计按原根查找而暂报IoU缺失；补充审计按实际路径核对12条原last指标、352行CSV及混淆行计数，已通过。初次 audit.json 原字节保留，audit_final.json 保存完整审计与初次SHA；辅助归档取址修正，实验代码、参数、阈值、原预测与指标均未改。临时输出仅加入克隆 .git/info/exclude，不提交。

## 本轮发布文件清单

- `CHANGELOG.md`
- `results/handoff/issue-21.md`
- `results/rtdetr_vs_yolo26_iou_2026-10-09/iou_breakdown.csv`
- `results/rtdetr_vs_yolo26_iou_2026-10-09/iou_breakdown.json`
- `results/rtdetr_vs_yolo26_iou_2026-10-09/iou_breakdown.md`
- `results/rtdetr_vs_yolo26_iou_2026-10-09/stage_timing_cpu.txt`
- `results/rtdetr_vs_yolo26_quant_trtfp32_2026-10-09/README.md`
- `results/rtdetr_vs_yolo26_quant_trtfp32_2026-10-09/diagnostic_audit.json`
- `results/rtdetr_vs_yolo26_quant_trtfp32_2026-10-09/pre_trtfp32_quant_table.json`
- `results/rtdetr_vs_yolo26_quant_trtfp32_2026-10-09/pre_trtfp32_quant_table.md`
- `results/rtdetr_vs_yolo26_quant_trtfp32_2026-10-09/provenance.json`
- `results/rtdetr_vs_yolo26_quant_trtfp32_2026-10-09/quant_table.json`
- `results/rtdetr_vs_yolo26_quant_trtfp32_2026-10-09/quant_table.md`
- `results/rtdetr_vs_yolo26_quant_trtfp32_2026-10-09/stage_records.json`
- `results/runs/rtdetr_vs_yolo26/A3_b6_e300_s42/quant/fp32_build.json`
- `results/runs/rtdetr_vs_yolo26/A3_b6_e300_s42/quant/fp32_layers.json`
- `results/runs/rtdetr_vs_yolo26/A3_b6_e300_s42/quant/stage_timing_onnxruntime_fp32.json`
- `results/runs/rtdetr_vs_yolo26/A3_b6_e300_s42/quant/stage_timing_tensorrt_fp16.json`
- `results/runs/rtdetr_vs_yolo26/A3_b6_e300_s42/quant/stage_timing_tensorrt_fp32.json`
- `results/runs/rtdetr_vs_yolo26/A3_b6_e300_s42/quant/stage_timing_tensorrt_int8.json`
- `results/runs/rtdetr_vs_yolo26/A3_b6_e300_s42/quant/tensorrt_fp32_latency.json`
- `results/runs/rtdetr_vs_yolo26/A3_b6_e300_s42/quant/tensorrt_fp32_metrics.json`
- `results/runs/rtdetr_vs_yolo26/A6_s42/quant/fp32_build.json`
- `results/runs/rtdetr_vs_yolo26/A6_s42/quant/fp32_gap/cuda_default_metrics.json`
- `results/runs/rtdetr_vs_yolo26/A6_s42/quant/fp32_gap/cuda_no_tf32_metrics.json`
- `results/runs/rtdetr_vs_yolo26/A6_s42/quant/fp32_gap/fp32_gap_report.json`
- `results/runs/rtdetr_vs_yolo26/A6_s42/quant/fp32_gap/fp32_gap_report.md`
- `results/runs/rtdetr_vs_yolo26/A6_s42/quant/fp32_gap/recorded_metrics.json`
- `results/runs/rtdetr_vs_yolo26/A6_s42/quant/fp32_layers.json`
- `results/runs/rtdetr_vs_yolo26/A6_s42/quant/stage_timing_onnxruntime_fp32.json`
- `results/runs/rtdetr_vs_yolo26/A6_s42/quant/stage_timing_tensorrt_fp16.json`
- `results/runs/rtdetr_vs_yolo26/A6_s42/quant/stage_timing_tensorrt_fp32.json`
- `results/runs/rtdetr_vs_yolo26/A6_s42/quant/stage_timing_tensorrt_int8.json`
- `results/runs/rtdetr_vs_yolo26/A6_s42/quant/tensorrt_fp32_latency.json`
- `results/runs/rtdetr_vs_yolo26/A6_s42/quant/tensorrt_fp32_metrics.json`
- `results/runs/rtdetr_vs_yolo26/A6_s43/quant/fp32_gap/cpu_metrics.json`
- `results/runs/rtdetr_vs_yolo26/A6_s43/quant/fp32_gap/cuda_default_metrics.json`
- `results/runs/rtdetr_vs_yolo26/A6_s43/quant/fp32_gap/cuda_no_tf32_metrics.json`
- `results/runs/rtdetr_vs_yolo26/A6_s43/quant/fp32_gap/fp32_gap_report.json`
- `results/runs/rtdetr_vs_yolo26/A6_s43/quant/fp32_gap/fp32_gap_report.md`
- `results/runs/rtdetr_vs_yolo26/A6_s43/quant/fp32_gap/recorded_metrics.json`
- `results/runs/rtdetr_vs_yolo26/A6_s44/quant/fp32_gap/cuda_default_metrics.json`
- `results/runs/rtdetr_vs_yolo26/A6_s44/quant/fp32_gap/cuda_no_tf32_metrics.json`
- `results/runs/rtdetr_vs_yolo26/A6_s44/quant/fp32_gap/fp32_gap_report.json`
- `results/runs/rtdetr_vs_yolo26/A6_s44/quant/fp32_gap/fp32_gap_report.md`
- `results/runs/rtdetr_vs_yolo26/A6_s44/quant/fp32_gap/recorded_metrics.json`

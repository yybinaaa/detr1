# Issue #18 任务交接

评估结论：有建议但已执行。原训练仓库有三条未推送历史提交，按用户授权采用临时克隆执行和定向归档；门槛不变，失败保留并继续其余run。建议针对R50 seed43的ONNX一致性差异另立诊断任务，本轮不重试、不放宽门槛。

结论：部分结果：执行已结束，失败/缺失项目如实保留。完整性核验通过；训练、权重、冻结数据、三环境及原训练仓库历史未改。

实际代码：`e8d96320f1aa8eb01937344abfd8833896153148`（main 含 PR #17）。共 26 个阶段，失败 5 个，执行耗时 41.12 分钟。

## 案例图

[20 张并排图、CSV 与匹配说明](../rtdetr_vs_yolo26_cases_2026-10-09/cases.md)。四组各 5 张，抽查四组首图：坐标与图像尺度一致，框位于对应焊缝/缺陷区域。

349 张验证图：R50 F1阈值 0.55；YOLO26-n 0.2。按逐图 F1：R50 更好 96 张，n 更好 80 张，相同 173 张。阈值在同一验证集选取，案例是定向筛选的说明材料，不能当作总体性能估计。

## ONNX FP32 门槛

| run | 结果 | 错误 |
|---|---|---|
| A6_s42 | passed | — |
| A6_s43 | failed | FP32 metric mismatch: overall.ap50: delta -0.0014394578 > tolerance 0.001 |
| A6_s44 | passed | — |
| diagnostics/A3_b6_e300_s42 | passed | — |
| diagnostics/A3_b6_e300_s43 | passed | — |
| diagnostics/A3_b6_e300_s44 | passed | — |

AP50-95/AP50绝对差≤0.001（0.1百分点），AR100/AR50@100≤0.002，单类指标≤0.01；未放宽门槛。FP32门槛失败会拦截TRT，所得ORT指标仅为未通过核验的候选值。

## 各后端实测

| run | 后端 | RC | AP50-95 % | AP50 % | ΔAP50-95 pp | 纯执行均值/P95 ms | NVML纯执行峰值 MiB | 引擎 MiB | 非INT8/总层 |
|---|---|---|---|---|---|---|---|---|---|
| A6_s42 | onnxruntime/fp32 | 0 | 49.7098 | 71.1152 | -0.0038 | 18.2857/18.3908 | 1516.0000 | 缺失 | —/— |
| A6_s42 | tensorrt/fp16 | 0 | 49.4015 | 70.8064 | -0.3121 | 3.6741/3.7255 | 814.0000 | 89.0015 | —/280 |
| A6_s42 | tensorrt/int8 | 0 | 49.6394 | 70.9109 | -0.0742 | 2.4994/2.5068 | 724.0000 | 58.3628 | 181/286 |
| A6_s43 | onnxruntime/fp32 | 1 | 50.0770 | 70.4151 | -0.0904 | 缺失/缺失 | 缺失 | 缺失 | —/— |
| A6_s44 | onnxruntime/fp32 | 0 | 50.2307 | 70.1794 | +0.0103 | 18.3257/18.3988 | 1516.0000 | 缺失 | —/— |
| A6_s44 | tensorrt/fp16 | 0 | 50.0003 | 70.2814 | -0.2200 | 3.6687/3.7285 | 814.0000 | 89.0749 | —/280 |
| A6_s44 | tensorrt/int8 | 0 | 50.3457 | 70.5981 | +0.1254 | 2.7841/3.1801 | 726.0000 | 58.2890 | 181/286 |
| diagnostics/A3_b6_e300_s42 | onnxruntime/fp32 | 0 | 45.7646 | 69.7587 | -0.0236 | 2.7861/3.0105 | 1016.0000 | 缺失 | —/— |
| diagnostics/A3_b6_e300_s42 | tensorrt/fp16 | 0 | 45.6807 | 69.7648 | -0.1075 | 0.9666/1.0180 | 542.0000 | 8.9106 | —/221 |
| diagnostics/A3_b6_e300_s42 | tensorrt/int8 | 0 | 40.1129 | 59.1103 | -5.6753 | 0.8501/0.8780 | 468.0000 | 8.5538 | 60/206 |
| diagnostics/A3_b6_e300_s43 | onnxruntime/fp32 | 0 | 45.1647 | 69.2199 | -0.0183 | 3.0582/5.1871 | 1016.0000 | 缺失 | —/— |
| diagnostics/A3_b6_e300_s43 | tensorrt/fp16 | 0 | 45.0696 | 69.1643 | -0.1134 | 0.9665/1.0132 | 542.0000 | 8.8428 | —/218 |
| diagnostics/A3_b6_e300_s43 | tensorrt/int8 | 0 | 38.3672 | 58.2125 | -6.8158 | 0.8199/0.8740 | 468.0000 | 8.6905 | 62/208 |
| diagnostics/A3_b6_e300_s44 | onnxruntime/fp32 | 0 | 44.4784 | 69.3174 | +0.0258 | 2.8260/3.0268 | 1016.0000 | 缺失 | —/— |
| diagnostics/A3_b6_e300_s44 | tensorrt/fp16 | 0 | 44.3209 | 69.3538 | -0.1317 | 1.2489/1.2977 | 540.0000 | 8.6754 | —/218 |
| diagnostics/A3_b6_e300_s44 | tensorrt/int8 | 0 | 39.0276 | 62.1087 | -5.4250 | 0.7978/0.8041 | 470.0000 | 8.5680 | 62/208 |

## 三种子 INT8 相对最佳 FP32 的 ΔAP50-95

| 模型 | 成功种子 | n | 均值±样本标准差（百分点） | 三种子完整 |
|---|---|---|---|---|
| R50 | [42, 44] | 2 | 无法给出完整三种子统计；已有值仅见 verification.json | False |
| YOLO26-n | [42, 43, 44] | 3 | -5.9720 ± 0.7414 | True |

完整三种子统计须包含42/43/44，样本标准差ddof=1；seed42仅复用原表13同一best权重的量化实测。缺种子不补造三种子均值/标准差。

## 计时、显存与层统计

- 案例按各模型在同一验证集上选取的F1最优阈值和IoU0.5匹配；定向案例用于解释现象，不是代表性总体性能估计。
- COCO AR@100使用IoU0.50:0.05:0.95，AR50@100使用IoU0.50；候选conf0.001/maxdet300，指标maxDets100。
- best权重在同一验证集选取，没有独立测试集。
- NVML每5ms采样指定PID，峰值是采样下界；runner约1s整卡显存采样另列，包括桌面占用，不能视为进程显存。
- 非INT8层指输入输出张量均无INT8格式，包含形状算子与FP16/FP32回退；不是FLOPs占比或内核覆盖率。
- RTX4090纯执行排除H2D/D2H、解码和预处理；传输加执行与完整端到端计时在quant_table.md另行列出，没有Jetson实测。

- INT8：TensorRT10.13.3.9、FP16+INT8默认标志、IInt8EntropyCalibrator2、同一500张冻结训练图，无QAT/层精度覆盖。
- 50次预热、300次同步测量，mean/P95源样本复算一致。NVML5ms进程采样与runner约1s整卡采样分开记录。
- AR@100与AR50@100是COCO IoU范围上的平均召回，不是固定置信度Recall。GFLOPs未重跑。

## 缺失和失败

- A6_s43: onnxruntime_fp32 latency missing
- A6_s43: tensorrt_fp16 metrics missing
- A6_s43: tensorrt_int8 metrics missing

### A6_s43 / ort_fp32（RC=1）
```text
BACKEND_EVAL 50 349
BACKEND_EVAL 100 349
BACKEND_EVAL 150 349
BACKEND_EVAL 200 349
BACKEND_EVAL 250 349
BACKEND_EVAL 300 349
UNIFIED_COCO {"images": 349, "ap50_95": 0.5007696955853621, "ap50": 0.7041508860505855, "ap75": 0.48921409903674856, "ar100": 0.6270089135533398, "ar50_100": 0.8980310539781629}
Traceback (most recent call last):
  File "/tmp/detr1_issue_cases_quant/rtdetr_vs_yolo26/quant/fp32_verification.py", line 125, in verify_fp32
    raise ValueError('FP32 metric mismatch: ' + '; '.join(failures))
ValueError: FP32 metric mismatch: overall.ap50: delta -0.0014394578 > tolerance 0.001

The above exception was the direct cause of the following exception:

Traceback (most recent call last):
  File "/tmp/detr1_issue_cases_quant/rtdetr_vs_yolo26/quant/evaluate_backend.py", line 269, in <module>
    main()
  File "/tmp/detr1_issue_cases_quant/rtdetr_vs_yolo26/quant/evaluate_backend.py", line 229, in main
    verification = verify_fp32(run, metric_path, engine_path,
                   ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/tmp/detr1_issue_cases_quant/rtdetr_vs_yolo26/quant/fp32_verification.py", line 130, in verify_fp32
    raise ValueError(f'ONNX FP32 verification failed: {error}') from error
ValueError: ONNX FP32 verification failed: FP32 metric mismatch: overall.ap50: delta -0.0014394578 > tolerance 0.001
```

### A6_s43 / engine_fp16（RC=1）
```text
Traceback (most recent call last):
  File "/tmp/detr1_issue_cases_quant/rtdetr_vs_yolo26/quant/build_engine.py", line 184, in <module>
    main()
  File "/tmp/detr1_issue_cases_quant/rtdetr_vs_yolo26/quant/build_engine.py", line 119, in main
    fp32_verification = require_verified_fp32(run, export['onnx'])
                        ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/tmp/detr1_issue_cases_quant/rtdetr_vs_yolo26/quant/fp32_verification.py", line 141, in require_verified_fp32
    raise ValueError('ONNX FP32 verification has not passed for the full validation split')
ValueError: ONNX FP32 verification has not passed for the full validation split
```

### A6_s43 / engine_int8（RC=1）
```text
Traceback (most recent call last):
  File "/tmp/detr1_issue_cases_quant/rtdetr_vs_yolo26/quant/build_engine.py", line 184, in <module>
    main()
  File "/tmp/detr1_issue_cases_quant/rtdetr_vs_yolo26/quant/build_engine.py", line 119, in main
    fp32_verification = require_verified_fp32(run, export['onnx'])
                        ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/tmp/detr1_issue_cases_quant/rtdetr_vs_yolo26/quant/fp32_verification.py", line 141, in require_verified_fp32
    raise ValueError('ONNX FP32 verification has not passed for the full validation split')
ValueError: ONNX FP32 verification has not passed for the full validation split
```

### A6_s43 / trt_fp16（RC=1）
```text
Traceback (most recent call last):
  File "/tmp/detr1_issue_cases_quant/rtdetr_vs_yolo26/quant/evaluate_backend.py", line 269, in <module>
    main()
  File "/tmp/detr1_issue_cases_quant/rtdetr_vs_yolo26/quant/evaluate_backend.py", line 185, in main
    verification = require_verified_engine(run, a.precision)
                   ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/tmp/detr1_issue_cases_quant/rtdetr_vs_yolo26/quant/fp32_verification.py", line 153, in require_verified_engine
    record = require_verified_fp32(run)
             ^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/tmp/detr1_issue_cases_quant/rtdetr_vs_yolo26/quant/fp32_verification.py", line 141, in require_verified_fp32
    raise ValueError('ONNX FP32 verification has not passed for the full validation split')
ValueError: ONNX FP32 verification has not passed for the full validation split
```

### A6_s43 / trt_int8（RC=1）
```text
Traceback (most recent call last):
  File "/tmp/detr1_issue_cases_quant/rtdetr_vs_yolo26/quant/evaluate_backend.py", line 269, in <module>
    main()
  File "/tmp/detr1_issue_cases_quant/rtdetr_vs_yolo26/quant/evaluate_backend.py", line 185, in main
    verification = require_verified_engine(run, a.precision)
                   ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/tmp/detr1_issue_cases_quant/rtdetr_vs_yolo26/quant/fp32_verification.py", line 153, in require_verified_engine
    record = require_verified_fp32(run)
             ^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/tmp/detr1_issue_cases_quant/rtdetr_vs_yolo26/quant/fp32_verification.py", line 141, in require_verified_fp32
    raise ValueError('ONNX FP32 verification has not passed for the full validation split')
ValueError: ONNX FP32 verification has not passed for the full validation split
```

## 全部实际命令与阶段记录

cwd=`/tmp/detr1_issue_cases_quant`；`DETR_ROOT=/home/seu/Desktop/detr AUTOGIT=0 AUTOGIT_PUSH=0 PYTHONUNBUFFERED=1`。

临时克隆的`benchmarks/.venv`、`benchmarks/weld_only/.venv_yolo`、`benchmarks/weld_only/.venv_quant`及`rtdetr_vs_yolo26/split`分别链接到原训练目录同名路径，仅在.git/info/exclude忽略，不提交这些链接。校准列表从原训练目录逐字节复制，SHA一致。原量化表覆盖前原字节备份为quant_table_table13_backup.md/json，并在此归档table13_original.md/json。

| run | stage | RC | 耗时秒 | 整卡显存峰值下界MiB | 命令 |
|---|---|---|---|---|---|
| cases | compare-cases | 0 | 7.097 | 490 | `bash rtdetr_vs_yolo26/run.sh compare-cases --pred R50=outputs/rtdetr_vs_yolo26/A6_s42/eval/last_predictions.json --pred YOLO26-n=outputs/rtdetr_vs_yolo26/diagnostics/A3_b6_e300_s42/eval/last_predictions.json --output outputs/rtdetr_vs_yolo26/summary/cases_A6_vs_A3_s42` |
| A6_s43 | export | 0 | 16.232 | 493 | `bash rtdetr_vs_yolo26/run.sh export A6 --run outputs/rtdetr_vs_yolo26/A6_s43 --weights best` |
| A6_s43 | ort_fp32 | 1 | 79.282 | 10420 | `bash rtdetr_vs_yolo26/run.sh quant-eval A6 --run outputs/rtdetr_vs_yolo26/A6_s43 --backend onnxruntime` |
| A6_s43 | engine_fp16 | 1 | 7.105 | 490 | `bash rtdetr_vs_yolo26/run.sh engine A6 --run outputs/rtdetr_vs_yolo26/A6_s43 --precision fp16` |
| A6_s43 | engine_int8 | 1 | 7.104 | 490 | `bash rtdetr_vs_yolo26/run.sh engine A6 --run outputs/rtdetr_vs_yolo26/A6_s43 --precision int8` |
| A6_s43 | trt_fp16 | 1 | 6.097 | 490 | `bash rtdetr_vs_yolo26/run.sh quant-eval A6 --run outputs/rtdetr_vs_yolo26/A6_s43 --backend tensorrt --precision fp16` |
| A6_s43 | trt_int8 | 1 | 6.088 | 490 | `bash rtdetr_vs_yolo26/run.sh quant-eval A6 --run outputs/rtdetr_vs_yolo26/A6_s43 --backend tensorrt --precision int8` |
| A6_s44 | export | 0 | 14.208 | 493 | `bash rtdetr_vs_yolo26/run.sh export A6 --run outputs/rtdetr_vs_yolo26/A6_s44 --weights best` |
| A6_s44 | ort_fp32 | 0 | 91.536 | 18912 | `bash rtdetr_vs_yolo26/run.sh quant-eval A6 --run outputs/rtdetr_vs_yolo26/A6_s44 --backend onnxruntime` |
| A6_s44 | engine_fp16 | 0 | 141.031 | 1652 | `bash rtdetr_vs_yolo26/run.sh engine A6 --run outputs/rtdetr_vs_yolo26/A6_s44 --precision fp16` |
| A6_s44 | engine_int8 | 0 | 564.147 | 3680 | `bash rtdetr_vs_yolo26/run.sh engine A6 --run outputs/rtdetr_vs_yolo26/A6_s44 --precision int8` |
| A6_s44 | trt_fp16 | 0 | 66.996 | 1312 | `bash rtdetr_vs_yolo26/run.sh quant-eval A6 --run outputs/rtdetr_vs_yolo26/A6_s44 --backend tensorrt --precision fp16` |
| A6_s44 | trt_int8 | 0 | 66.000 | 1224 | `bash rtdetr_vs_yolo26/run.sh quant-eval A6 --run outputs/rtdetr_vs_yolo26/A6_s44 --backend tensorrt --precision int8` |
| diagnostics/A3_b6_e300_s43 | export | 0 | 8.123 | 490 | `bash rtdetr_vs_yolo26/run.sh export A3 --run outputs/rtdetr_vs_yolo26/diagnostics/A3_b6_e300_s43 --weights best` |
| diagnostics/A3_b6_e300_s43 | ort_fp32 | 0 | 50.750 | 3316 | `bash rtdetr_vs_yolo26/run.sh quant-eval A3 --run outputs/rtdetr_vs_yolo26/diagnostics/A3_b6_e300_s43 --backend onnxruntime` |
| diagnostics/A3_b6_e300_s43 | engine_fp16 | 0 | 173.509 | 1546 | `bash rtdetr_vs_yolo26/run.sh engine A3 --run outputs/rtdetr_vs_yolo26/diagnostics/A3_b6_e300_s43 --precision fp16` |
| diagnostics/A3_b6_e300_s43 | engine_int8 | 0 | 373.374 | 3250 | `bash rtdetr_vs_yolo26/run.sh engine A3 --run outputs/rtdetr_vs_yolo26/diagnostics/A3_b6_e300_s43 --precision int8` |
| diagnostics/A3_b6_e300_s43 | trt_fp16 | 0 | 45.696 | 1040 | `bash rtdetr_vs_yolo26/run.sh quant-eval A3 --run outputs/rtdetr_vs_yolo26/diagnostics/A3_b6_e300_s43 --backend tensorrt --precision fp16` |
| diagnostics/A3_b6_e300_s43 | trt_int8 | 0 | 44.698 | 966 | `bash rtdetr_vs_yolo26/run.sh quant-eval A3 --run outputs/rtdetr_vs_yolo26/diagnostics/A3_b6_e300_s43 --backend tensorrt --precision int8` |
| diagnostics/A3_b6_e300_s44 | export | 0 | 8.115 | 490 | `bash rtdetr_vs_yolo26/run.sh export A3 --run outputs/rtdetr_vs_yolo26/diagnostics/A3_b6_e300_s44 --weights best` |
| diagnostics/A3_b6_e300_s44 | ort_fp32 | 0 | 49.981 | 7740 | `bash rtdetr_vs_yolo26/run.sh quant-eval A3 --run outputs/rtdetr_vs_yolo26/diagnostics/A3_b6_e300_s44 --backend onnxruntime` |
| diagnostics/A3_b6_e300_s44 | engine_fp16 | 0 | 177.525 | 1546 | `bash rtdetr_vs_yolo26/run.sh engine A3 --run outputs/rtdetr_vs_yolo26/diagnostics/A3_b6_e300_s44 --precision fp16` |
| diagnostics/A3_b6_e300_s44 | engine_int8 | 0 | 371.353 | 3252 | `bash rtdetr_vs_yolo26/run.sh engine A3 --run outputs/rtdetr_vs_yolo26/diagnostics/A3_b6_e300_s44 --precision int8` |
| diagnostics/A3_b6_e300_s44 | trt_fp16 | 0 | 45.689 | 1038 | `bash rtdetr_vs_yolo26/run.sh quant-eval A3 --run outputs/rtdetr_vs_yolo26/diagnostics/A3_b6_e300_s44 --backend tensorrt --precision fp16` |
| diagnostics/A3_b6_e300_s44 | trt_int8 | 0 | 44.676 | 968 | `bash rtdetr_vs_yolo26/run.sh quant-eval A3 --run outputs/rtdetr_vs_yolo26/diagnostics/A3_b6_e300_s44 --backend tensorrt --precision int8` |
| summary | quant-table | 0 | 1.017 | 490 | `bash rtdetr_vs_yolo26/run.sh quant-table A6_s42 A6_s43 A6_s44 diagnostics/A3_b6_e300_s42 diagnostics/A3_b6_e300_s43 diagnostics/A3_b6_e300_s44` |

## 完整性与保留的历史

981个原文件、52个源码SHA；三环境freeze、1865/349冻结划分、500校准图、最佳权重和已有seed42量化文件全部保持；原HEAD `daf048026372dd27d89f7eb9204411ed501c3ba7` 和工作区/索引字节保持。

- `cb2e883595a4e260f8267b387399499e1e98e5ee` exp(quant):归档A2_s42 onnxruntime fp32量化评估结果
- `3c633e4e8b100bae97cd038649f5d131dd2c3f85` exp(quant):归档量化汇总表
- `daf048026372dd27d89f7eb9204411ed501c3ba7` docs(quant):回报v5引擎成功及评估失败

以上3个未推送提交及122旧日志仍在原训练仓库；未pull/rebase/reset/checkout/push原目录，未纳入此次发布。

## 结果与归档清单

[六run量化表](../rtdetr_vs_yolo26_quant_seeds_2026-10-09/quant_table.md)、[JSON完整表](../rtdetr_vs_yolo26_quant_seeds_2026-10-09/quant_table.json)、[实测后端CSV](../rtdetr_vs_yolo26_quant_seeds_2026-10-09/backend_results.csv)、[核验明细](../rtdetr_vs_yolo26_quant_seeds_2026-10-09/verification.json)、[阶段记录](../rtdetr_vs_yolo26_quant_seeds_2026-10-09/run_records.json)。本轮四run小文件只追加到results/runs/rtdetr_vs_yolo26/<run>/quant/，权重、引擎、ONNX、原始预测留服务器。


发布提交哈希在issue #18回报和本地publication记录提供；逐文件SHA见[file_sha256.json](../rtdetr_vs_yolo26_quant_seeds_2026-10-09/file_sha256.json)，完整清单见本文件。

## 本轮全部待发布文件（99项）

- `CHANGELOG.md`
- `results/handoff/issue-18.md`
- `results/rtdetr_vs_yolo26_cases_2026-10-09/R50_better/01_undercut_IMG_7277.png`
- `results/rtdetr_vs_yolo26_cases_2026-10-09/R50_better/02_spatter_IMG_7124.png`
- `results/rtdetr_vs_yolo26_cases_2026-10-09/R50_better/03_slag_IMG_20251104_155718.png`
- `results/rtdetr_vs_yolo26_cases_2026-10-09/R50_better/04_undercut_IMG_20251104_153006.png`
- `results/rtdetr_vs_yolo26_cases_2026-10-09/R50_better/05_spatter_IMG_7123.png`
- `results/rtdetr_vs_yolo26_cases_2026-10-09/YOLO26-n_better/01_undercut_IMG_7293.png`
- `results/rtdetr_vs_yolo26_cases_2026-10-09/YOLO26-n_better/02_spatter_IMG_6320.png`
- `results/rtdetr_vs_yolo26_cases_2026-10-09/YOLO26-n_better/03_spatter_IMG_6317.png`
- `results/rtdetr_vs_yolo26_cases_2026-10-09/YOLO26-n_better/04_slag_IMG_20251104_163931.png`
- `results/rtdetr_vs_yolo26_cases_2026-10-09/YOLO26-n_better/05_slag_IMG_20251104_163537.png`
- `results/rtdetr_vs_yolo26_cases_2026-10-09/both_bad/01_porosity_IMG_20251104_151907.png`
- `results/rtdetr_vs_yolo26_cases_2026-10-09/both_bad/02_slag_IMG_20251104_155552.png`
- `results/rtdetr_vs_yolo26_cases_2026-10-09/both_bad/03_slag_IMG_20251104_155756.png`
- `results/rtdetr_vs_yolo26_cases_2026-10-09/both_bad/04_undercut_IMG_6450.png`
- `results/rtdetr_vs_yolo26_cases_2026-10-09/both_bad/05_porosity_IMG_20251104_151756.png`
- `results/rtdetr_vs_yolo26_cases_2026-10-09/cases.csv`
- `results/rtdetr_vs_yolo26_cases_2026-10-09/cases.md`
- `results/rtdetr_vs_yolo26_cases_2026-10-09/localization/01_weld_IMG_7020.png`
- `results/rtdetr_vs_yolo26_cases_2026-10-09/localization/02_weld_IMG_20251104_145643.png`
- `results/rtdetr_vs_yolo26_cases_2026-10-09/localization/03_weld_IMG_20251104_163209.png`
- `results/rtdetr_vs_yolo26_cases_2026-10-09/localization/04_undercut_IMG_20251104_152819.png`
- `results/rtdetr_vs_yolo26_cases_2026-10-09/localization/05_weld_IMG_20251104_163344.png`
- `results/rtdetr_vs_yolo26_cases_2026-10-09/provenance.json`
- `results/rtdetr_vs_yolo26_cases_2026-10-09/summary.json`
- `results/rtdetr_vs_yolo26_cases_2026-10-09/visual_review.json`
- `results/rtdetr_vs_yolo26_quant_seeds_2026-10-09/README.md`
- `results/rtdetr_vs_yolo26_quant_seeds_2026-10-09/backend_results.csv`
- `results/rtdetr_vs_yolo26_quant_seeds_2026-10-09/file_sha256.json`
- `results/rtdetr_vs_yolo26_quant_seeds_2026-10-09/quant_table.json`
- `results/rtdetr_vs_yolo26_quant_seeds_2026-10-09/quant_table.md`
- `results/rtdetr_vs_yolo26_quant_seeds_2026-10-09/run_records.json`
- `results/rtdetr_vs_yolo26_quant_seeds_2026-10-09/table13_original.json`
- `results/rtdetr_vs_yolo26_quant_seeds_2026-10-09/table13_original.md`
- `results/rtdetr_vs_yolo26_quant_seeds_2026-10-09/verification.json`
- `results/runs/rtdetr_vs_yolo26/A3_b6_e300_s43/quant/export.json`
- `results/runs/rtdetr_vs_yolo26/A3_b6_e300_s43/quant/fp16_build.json`
- `results/runs/rtdetr_vs_yolo26/A3_b6_e300_s43/quant/fp16_layers.json`
- `results/runs/rtdetr_vs_yolo26/A3_b6_e300_s43/quant/fp32_verification.json`
- `results/runs/rtdetr_vs_yolo26/A3_b6_e300_s43/quant/int8_build.json`
- `results/runs/rtdetr_vs_yolo26/A3_b6_e300_s43/quant/int8_layers.json`
- `results/runs/rtdetr_vs_yolo26/A3_b6_e300_s43/quant/issue18_engine_fp16.log`
- `results/runs/rtdetr_vs_yolo26/A3_b6_e300_s43/quant/issue18_engine_int8.log`
- `results/runs/rtdetr_vs_yolo26/A3_b6_e300_s43/quant/issue18_export.log`
- `results/runs/rtdetr_vs_yolo26/A3_b6_e300_s43/quant/issue18_ort_fp32.log`
- `results/runs/rtdetr_vs_yolo26/A3_b6_e300_s43/quant/issue18_trt_fp16.log`
- `results/runs/rtdetr_vs_yolo26/A3_b6_e300_s43/quant/issue18_trt_int8.log`
- `results/runs/rtdetr_vs_yolo26/A3_b6_e300_s43/quant/onnxruntime_fp32_latency.json`
- `results/runs/rtdetr_vs_yolo26/A3_b6_e300_s43/quant/onnxruntime_fp32_metrics.json`
- `results/runs/rtdetr_vs_yolo26/A3_b6_e300_s43/quant/tensorrt_fp16_latency.json`
- `results/runs/rtdetr_vs_yolo26/A3_b6_e300_s43/quant/tensorrt_fp16_metrics.json`
- `results/runs/rtdetr_vs_yolo26/A3_b6_e300_s43/quant/tensorrt_int8_latency.json`
- `results/runs/rtdetr_vs_yolo26/A3_b6_e300_s43/quant/tensorrt_int8_metrics.json`
- `results/runs/rtdetr_vs_yolo26/A3_b6_e300_s44/quant/export.json`
- `results/runs/rtdetr_vs_yolo26/A3_b6_e300_s44/quant/fp16_build.json`
- `results/runs/rtdetr_vs_yolo26/A3_b6_e300_s44/quant/fp16_layers.json`
- `results/runs/rtdetr_vs_yolo26/A3_b6_e300_s44/quant/fp32_verification.json`
- `results/runs/rtdetr_vs_yolo26/A3_b6_e300_s44/quant/int8_build.json`
- `results/runs/rtdetr_vs_yolo26/A3_b6_e300_s44/quant/int8_layers.json`
- `results/runs/rtdetr_vs_yolo26/A3_b6_e300_s44/quant/issue18_engine_fp16.log`
- `results/runs/rtdetr_vs_yolo26/A3_b6_e300_s44/quant/issue18_engine_int8.log`
- `results/runs/rtdetr_vs_yolo26/A3_b6_e300_s44/quant/issue18_export.log`
- `results/runs/rtdetr_vs_yolo26/A3_b6_e300_s44/quant/issue18_ort_fp32.log`
- `results/runs/rtdetr_vs_yolo26/A3_b6_e300_s44/quant/issue18_trt_fp16.log`
- `results/runs/rtdetr_vs_yolo26/A3_b6_e300_s44/quant/issue18_trt_int8.log`
- `results/runs/rtdetr_vs_yolo26/A3_b6_e300_s44/quant/onnxruntime_fp32_latency.json`
- `results/runs/rtdetr_vs_yolo26/A3_b6_e300_s44/quant/onnxruntime_fp32_metrics.json`
- `results/runs/rtdetr_vs_yolo26/A3_b6_e300_s44/quant/tensorrt_fp16_latency.json`
- `results/runs/rtdetr_vs_yolo26/A3_b6_e300_s44/quant/tensorrt_fp16_metrics.json`
- `results/runs/rtdetr_vs_yolo26/A3_b6_e300_s44/quant/tensorrt_int8_latency.json`
- `results/runs/rtdetr_vs_yolo26/A3_b6_e300_s44/quant/tensorrt_int8_metrics.json`
- `results/runs/rtdetr_vs_yolo26/A6_s43/quant/export.json`
- `results/runs/rtdetr_vs_yolo26/A6_s43/quant/fp32_verification.json`
- `results/runs/rtdetr_vs_yolo26/A6_s43/quant/issue18_engine_fp16.log`
- `results/runs/rtdetr_vs_yolo26/A6_s43/quant/issue18_engine_int8.log`
- `results/runs/rtdetr_vs_yolo26/A6_s43/quant/issue18_export.log`
- `results/runs/rtdetr_vs_yolo26/A6_s43/quant/issue18_ort_fp32.log`
- `results/runs/rtdetr_vs_yolo26/A6_s43/quant/issue18_trt_fp16.log`
- `results/runs/rtdetr_vs_yolo26/A6_s43/quant/issue18_trt_int8.log`
- `results/runs/rtdetr_vs_yolo26/A6_s43/quant/onnxruntime_fp32_metrics.json`
- `results/runs/rtdetr_vs_yolo26/A6_s44/quant/export.json`
- `results/runs/rtdetr_vs_yolo26/A6_s44/quant/fp16_build.json`
- `results/runs/rtdetr_vs_yolo26/A6_s44/quant/fp16_layers.json`
- `results/runs/rtdetr_vs_yolo26/A6_s44/quant/fp32_verification.json`
- `results/runs/rtdetr_vs_yolo26/A6_s44/quant/int8_build.json`
- `results/runs/rtdetr_vs_yolo26/A6_s44/quant/int8_layers.json`
- `results/runs/rtdetr_vs_yolo26/A6_s44/quant/issue18_engine_fp16.log`
- `results/runs/rtdetr_vs_yolo26/A6_s44/quant/issue18_engine_int8.log`
- `results/runs/rtdetr_vs_yolo26/A6_s44/quant/issue18_export.log`
- `results/runs/rtdetr_vs_yolo26/A6_s44/quant/issue18_ort_fp32.log`
- `results/runs/rtdetr_vs_yolo26/A6_s44/quant/issue18_trt_fp16.log`
- `results/runs/rtdetr_vs_yolo26/A6_s44/quant/issue18_trt_int8.log`
- `results/runs/rtdetr_vs_yolo26/A6_s44/quant/onnxruntime_fp32_latency.json`
- `results/runs/rtdetr_vs_yolo26/A6_s44/quant/onnxruntime_fp32_metrics.json`
- `results/runs/rtdetr_vs_yolo26/A6_s44/quant/tensorrt_fp16_latency.json`
- `results/runs/rtdetr_vs_yolo26/A6_s44/quant/tensorrt_fp16_metrics.json`
- `results/runs/rtdetr_vs_yolo26/A6_s44/quant/tensorrt_int8_latency.json`
- `results/runs/rtdetr_vs_yolo26/A6_s44/quant/tensorrt_int8_metrics.json`

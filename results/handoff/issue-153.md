# Issue #153 执行回报

评估结论：有建议但已执行。固定源码 68dc3dcdd78f818a434b2501af83c58c6e53278b。免训练、只读已有best输入、独立探针，不重跑正式评估。

原生汇总：[recheck.md](../rtdetr_vs_yolo26_recheck_2026-11-23/recheck.md)；完整事实：[issue-153-facts.json](issue-153-facts.json)。
原生归档提交：f2f64e749909f6cb16f068b3b68e29739c6c128c。

验证：实际21项recheck + 8项切片共29项全部通过、0skip、COCO实际运行；两个4图冒烟与CPU汇总RC0、SMOKE存在且无提交；正式7条推理及CPU评估全部RC0，349图/运行，7行base自检全部ok。

冻结划分SHA256：87d1a8d99b37c8434e09c168067c674d17db9ab4c0488b6ac79f535d838d80a5。历史文件保护17016项通过；原训练目录未执行Git。只归档summary的JSON/Markdown/manifest；raw.npz、trace.json留服务器。本任务无需recorder。

## 输入与GPU推理耗时

|运行|best权重 SHA256|manifest elapsed_seconds|命令墙钟秒|5秒采样最大显存 MiB|
|---|---|---:|---:|---:|
|KDG18_s42|4e0328ccf5e5f21bf935ebbcdf6de50de39046ea5d23c02a7b8e551ac3af80b1|1648.4|1655.618368|1795.0|
|KDG18_s43|66bdfbf2c0781c0efbfe228b85eea59684d12743c6fcf68ceda44d2c7c7be905|262.5|269.411217|1794.0|
|KDG18_s44|d67f82f4c54cf701975a26c6e1abfdaa122f4e0544437d3e6870845391b42219|273.3|280.414327|1795.0|
|A6_s42|48ae4d391d07ddeb10473d606b721481ddab917df4c8894975e9a29eb7308c28|1338.3|1345.765879|2751.0|
|A6_s43|4507a8586a4fc6be9080698ea835995fc31da4f4c7ffae574763c9043bbfe5b6|367.0|374.054032|2750.0|
|A6_s44|fc3f0399fa89299f2aba39289cd4de97b3d376154559052ac90bebea1f26befe|336.5|343.341300|2751.0|
|A3_s42|571a1b0849d5e40581efebe63b937a3925807cabbcc357fae03e95ae4c63d20a|113.5|120.590360|1320.0|

## base自检

|运行|base AP50:95 %|参考 %|差值 pp|状态|
|---|---:|---:|---:|---|
|KDG18_s42|50.972593|50.971005|+0.001589|ok|
|KDG18_s43|50.234180|50.238807|-0.004627|ok|
|KDG18_s44|50.521090|50.529364|-0.008274|ok|
|A6_s42|49.711726|49.713577|-0.001851|ok|
|A6_s43|50.195698|50.167401|+0.028297|ok|
|A6_s44|50.195958|50.220358|-0.024400|ok|
|A3_s42|43.927808|43.927808|+0.000000|ok|

## A6免训练1600历史核对

|运行|本次 AP50:95 %|历史 %|差值 pp|超过0.1点|
|---|---:|---:|---:|---|
|A6_s42|49.069396|49.07|-0.000604|否|
|A6_s43|49.800737|49.82|-0.019263|否|
|A6_s44|49.529300|49.58|-0.050700|否|

## CPU评估

~~~json
{
  "returncode": 0,
  "native_elapsed_seconds": 439.6,
  "wall_elapsed_seconds": 440.1069734849734,
  "gnu_time_elapsed": "7:19.75",
  "maximum_resident_set_size_kbytes": 788248,
  "cpus": "0,1,2,3,4,5,6,7,8,9,10,11,12,13,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31",
  "excluded_cpus": [
    14,
    15
  ],
  "workers": 8,
  "all_recorded_affinities_passed": true,
  "cuda_visible_devices": "",
  "omp_mkl_openblas_threads": 1,
  "nice": 19
}
~~~
评估任务523个；raw.npz总字节数146117765，未提交。

## 逐运行manifest计时

单位为秒/图或每预设每裁块秒，regions_per_image为每图区域数。计时口径为全集；A/B半集用于效果选择/核对。

### KDG18_s42

~~~json
{
  "base_seconds": 0.0591,
  "s1600_seconds": 0.0722,
  "v4e_seconds": 3.9659,
  "cr": {
    "b018_square": {
      "crops": 1778,
      "seconds_per_crop": 0.0189,
      "regions_per_image": 2.5473
    },
    "b018_mag": {
      "crops": 1778,
      "seconds_per_crop": 0.0327,
      "regions_per_image": 2.5473
    },
    "b050_square": {
      "crops": 1442,
      "seconds_per_crop": 0.0188,
      "regions_per_image": 2.0659
    },
    "b050_mag": {
      "crops": 1442,
      "seconds_per_crop": 0.0327,
      "regions_per_image": 2.0659
    }
  },
  "v4e_views_per_image": 34.5444
}
~~~

### KDG18_s43

~~~json
{
  "base_seconds": 0.0584,
  "s1600_seconds": 0.0711,
  "v4e_seconds": null,
  "cr": {
    "b018_square": {
      "crops": 1768,
      "seconds_per_crop": 0.0185,
      "regions_per_image": 2.533
    },
    "b018_mag": {
      "crops": 1768,
      "seconds_per_crop": 0.0324,
      "regions_per_image": 2.533
    },
    "b050_square": {
      "crops": 1440,
      "seconds_per_crop": 0.0185,
      "regions_per_image": 2.063
    },
    "b050_mag": {
      "crops": 1440,
      "seconds_per_crop": 0.0324,
      "regions_per_image": 2.063
    }
  }
}
~~~

### KDG18_s44

~~~json
{
  "base_seconds": 0.0585,
  "s1600_seconds": 0.0711,
  "v4e_seconds": null,
  "cr": {
    "b018_square": {
      "crops": 1848,
      "seconds_per_crop": 0.0186,
      "regions_per_image": 2.6476
    },
    "b018_mag": {
      "crops": 1848,
      "seconds_per_crop": 0.0324,
      "regions_per_image": 2.6476
    },
    "b050_square": {
      "crops": 1514,
      "seconds_per_crop": 0.0187,
      "regions_per_image": 2.1691
    },
    "b050_mag": {
      "crops": 1514,
      "seconds_per_crop": 0.0325,
      "regions_per_image": 2.1691
    }
  }
}
~~~

### A6_s42

~~~json
{
  "base_seconds": 0.0728,
  "s1600_seconds": 0.094,
  "v4e_seconds": 2.772,
  "cr": {
    "b018_square": {
      "crops": 1860,
      "seconds_per_crop": 0.0326,
      "regions_per_image": 2.6648
    },
    "b018_mag": {
      "crops": 1860,
      "seconds_per_crop": 0.0466,
      "regions_per_image": 2.6648
    },
    "b050_square": {
      "crops": 1514,
      "seconds_per_crop": 0.0325,
      "regions_per_image": 2.1691
    },
    "b050_mag": {
      "crops": 1514,
      "seconds_per_crop": 0.0467,
      "regions_per_image": 2.1691
    }
  },
  "v4e_views_per_image": 34.5444
}
~~~

### A6_s43

~~~json
{
  "base_seconds": 0.0728,
  "s1600_seconds": 0.0935,
  "v4e_seconds": null,
  "cr": {
    "b018_square": {
      "crops": 1788,
      "seconds_per_crop": 0.0326,
      "regions_per_image": 2.5616
    },
    "b018_mag": {
      "crops": 1788,
      "seconds_per_crop": 0.0465,
      "regions_per_image": 2.5616
    },
    "b050_square": {
      "crops": 1536,
      "seconds_per_crop": 0.0325,
      "regions_per_image": 2.2006
    },
    "b050_mag": {
      "crops": 1536,
      "seconds_per_crop": 0.0465,
      "regions_per_image": 2.2006
    }
  }
}
~~~

### A6_s44

~~~json
{
  "base_seconds": 0.0729,
  "s1600_seconds": 0.0938,
  "v4e_seconds": null,
  "cr": {
    "b018_square": {
      "crops": 1584,
      "seconds_per_crop": 0.0326,
      "regions_per_image": 2.2693
    },
    "b018_mag": {
      "crops": 1584,
      "seconds_per_crop": 0.0466,
      "regions_per_image": 2.2693
    },
    "b050_square": {
      "crops": 1418,
      "seconds_per_crop": 0.0326,
      "regions_per_image": 2.0315
    },
    "b050_mag": {
      "crops": 1418,
      "seconds_per_crop": 0.0467,
      "regions_per_image": 2.0315
    }
  }
}
~~~

### A3_s42

~~~json
{
  "base_seconds": 0.0078,
  "s1600_seconds": null,
  "v4e_seconds": 0.2223,
  "v4e_views_per_image": 33.9284
}
~~~

## 关卡 1

- 模型 KDG18，种子 [42, 43, 44]，候选 CR 变体 80 个；A 半选择、B 半核对。
- AP：A 半最优 `cr:b050_mag:append:k2:s01`，A 半 -0.08，B 半 -0.08（门槛 +0.3）→ 未达到；对比 s1600：{"variant": -0.0821631325958047, "s1600": -0.6188501171122122, "variant_seconds": 0.13181337153772685, "s1600_seconds": 0.07146666666666666, "ok": true}
- 召回（porosity）：A 半最优 `cr:b050_mag:append:k2:s01`，A 半 -0.46，B 半 -2.48（门槛 +2.0）→ 未达到；对比 s1600：{"variant": -2.480992396958785, "s1600": 0.2000800320128017, "variant_seconds": 0.13181337153772685, "s1600_seconds": 0.07146666666666666, "ok": false}
- **结论：未通过**
- 规则：pass = (AP effect and AP no worse than s1600 or cheaper) or (recall effect and recall no worse than s1600 or cheaper); effects are seed-mean paired deltas on half B of the variant selected on half A

## 实际命令

~~~bash
cd rtdetr_vs_yolo26 && $PY -m unittest -v tests.test_recheck tests.test_sliced_inference
taskset -c 0,1,2,3,4,5,6,7,8,9,10,11,12,13,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31 bash -c 'set -euo pipefail; source "/home/seu/Desktop/detr/benchmarks/weld_only/env.sh"; unset OMP_NUM_THREADS MKL_NUM_THREADS OPENBLAS_NUM_THREADS NUMEXPR_NUM_THREADS VECLIB_MAXIMUM_THREADS CUDA_VISIBLE_DEVICES; export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 NUMEXPR_NUM_THREADS=4 VECLIB_MAXIMUM_THREADS=4; export SKIP_ENV=1 PYTHONDONTWRITEBYTECODE=1 YOLO_CWD=/home/seu/Desktop/detr/benchmarks/weld_only/.venv_yolo/assets; exec "$@"' issue153_env bash /tmp/detr1_issue153_source_20261123_v1/rtdetr_vs_yolo26/run.sh recheck predict --exp KDG18 --seed 42 --weights best --output /home/seu/Desktop/detr/outputs/rtdetr_vs_yolo26/recheck_smoke_20261123_110011_issue153_v1 --modes base,s1600,cr,v4e --limit 4
taskset -c 0,1,2,3,4,5,6,7,8,9,10,11,12,13,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31 bash -c 'set -euo pipefail; source "/home/seu/Desktop/detr/benchmarks/weld_only/yolo_env.sh"; unset OMP_NUM_THREADS MKL_NUM_THREADS OPENBLAS_NUM_THREADS NUMEXPR_NUM_THREADS VECLIB_MAXIMUM_THREADS CUDA_VISIBLE_DEVICES; export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 NUMEXPR_NUM_THREADS=4 VECLIB_MAXIMUM_THREADS=4; export SKIP_ENV=1 PYTHONDONTWRITEBYTECODE=1 YOLO_CWD=/home/seu/Desktop/detr/benchmarks/weld_only/.venv_yolo/assets; exec "$@"' issue153_env bash /tmp/detr1_issue153_source_20261123_v1/rtdetr_vs_yolo26/run.sh recheck predict --exp A3 --seed 42 --weights best --output /home/seu/Desktop/detr/outputs/rtdetr_vs_yolo26/recheck_smoke_20261123_110011_issue153_v1 --modes base,v4e --limit 4
taskset -c 0,1,2,3,4,5,6,7,8,9,10,11,12,13,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31 bash -c 'set -euo pipefail; source "/home/seu/Desktop/detr/benchmarks/weld_only/env.sh"; unset OMP_NUM_THREADS MKL_NUM_THREADS OPENBLAS_NUM_THREADS NUMEXPR_NUM_THREADS VECLIB_MAXIMUM_THREADS CUDA_VISIBLE_DEVICES; export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 NUMEXPR_NUM_THREADS=4 VECLIB_MAXIMUM_THREADS=4; export SKIP_ENV=1 PYTHONDONTWRITEBYTECODE=1 YOLO_CWD=/home/seu/Desktop/detr/benchmarks/weld_only/.venv_yolo/assets; exec "$@"' issue153_env bash /tmp/detr1_issue153_source_20261123_v1/rtdetr_vs_yolo26/run.sh recheck predict --exp KDG18 --seed 42 --weights best --output /home/seu/Desktop/detr/outputs/rtdetr_vs_yolo26/recheck_probe_20261123_110011_issue153_v1 --modes base,s1600,cr,v4e
taskset -c 0,1,2,3,4,5,6,7,8,9,10,11,12,13,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31 bash -c 'set -euo pipefail; source "/home/seu/Desktop/detr/benchmarks/weld_only/env.sh"; unset OMP_NUM_THREADS MKL_NUM_THREADS OPENBLAS_NUM_THREADS NUMEXPR_NUM_THREADS VECLIB_MAXIMUM_THREADS CUDA_VISIBLE_DEVICES; export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 NUMEXPR_NUM_THREADS=4 VECLIB_MAXIMUM_THREADS=4; export SKIP_ENV=1 PYTHONDONTWRITEBYTECODE=1 YOLO_CWD=/home/seu/Desktop/detr/benchmarks/weld_only/.venv_yolo/assets; exec "$@"' issue153_env bash /tmp/detr1_issue153_source_20261123_v1/rtdetr_vs_yolo26/run.sh recheck predict --exp KDG18 --seed 43 --weights best --output /home/seu/Desktop/detr/outputs/rtdetr_vs_yolo26/recheck_probe_20261123_110011_issue153_v1 --modes base,s1600,cr
taskset -c 0,1,2,3,4,5,6,7,8,9,10,11,12,13,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31 bash -c 'set -euo pipefail; source "/home/seu/Desktop/detr/benchmarks/weld_only/env.sh"; unset OMP_NUM_THREADS MKL_NUM_THREADS OPENBLAS_NUM_THREADS NUMEXPR_NUM_THREADS VECLIB_MAXIMUM_THREADS CUDA_VISIBLE_DEVICES; export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 NUMEXPR_NUM_THREADS=4 VECLIB_MAXIMUM_THREADS=4; export SKIP_ENV=1 PYTHONDONTWRITEBYTECODE=1 YOLO_CWD=/home/seu/Desktop/detr/benchmarks/weld_only/.venv_yolo/assets; exec "$@"' issue153_env bash /tmp/detr1_issue153_source_20261123_v1/rtdetr_vs_yolo26/run.sh recheck predict --exp KDG18 --seed 44 --weights best --output /home/seu/Desktop/detr/outputs/rtdetr_vs_yolo26/recheck_probe_20261123_110011_issue153_v1 --modes base,s1600,cr
taskset -c 0,1,2,3,4,5,6,7,8,9,10,11,12,13,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31 bash -c 'set -euo pipefail; source "/home/seu/Desktop/detr/benchmarks/weld_only/env.sh"; unset OMP_NUM_THREADS MKL_NUM_THREADS OPENBLAS_NUM_THREADS NUMEXPR_NUM_THREADS VECLIB_MAXIMUM_THREADS CUDA_VISIBLE_DEVICES; export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 NUMEXPR_NUM_THREADS=4 VECLIB_MAXIMUM_THREADS=4; export SKIP_ENV=1 PYTHONDONTWRITEBYTECODE=1 YOLO_CWD=/home/seu/Desktop/detr/benchmarks/weld_only/.venv_yolo/assets; exec "$@"' issue153_env bash /tmp/detr1_issue153_source_20261123_v1/rtdetr_vs_yolo26/run.sh recheck predict --exp A6 --seed 42 --weights best --output /home/seu/Desktop/detr/outputs/rtdetr_vs_yolo26/recheck_probe_20261123_110011_issue153_v1 --modes base,s1600,cr,v4e
taskset -c 0,1,2,3,4,5,6,7,8,9,10,11,12,13,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31 bash -c 'set -euo pipefail; source "/home/seu/Desktop/detr/benchmarks/weld_only/env.sh"; unset OMP_NUM_THREADS MKL_NUM_THREADS OPENBLAS_NUM_THREADS NUMEXPR_NUM_THREADS VECLIB_MAXIMUM_THREADS CUDA_VISIBLE_DEVICES; export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 NUMEXPR_NUM_THREADS=4 VECLIB_MAXIMUM_THREADS=4; export SKIP_ENV=1 PYTHONDONTWRITEBYTECODE=1 YOLO_CWD=/home/seu/Desktop/detr/benchmarks/weld_only/.venv_yolo/assets; exec "$@"' issue153_env bash /tmp/detr1_issue153_source_20261123_v1/rtdetr_vs_yolo26/run.sh recheck predict --exp A6 --seed 43 --weights best --output /home/seu/Desktop/detr/outputs/rtdetr_vs_yolo26/recheck_probe_20261123_110011_issue153_v1 --modes base,s1600,cr
taskset -c 0,1,2,3,4,5,6,7,8,9,10,11,12,13,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31 bash -c 'set -euo pipefail; source "/home/seu/Desktop/detr/benchmarks/weld_only/env.sh"; unset OMP_NUM_THREADS MKL_NUM_THREADS OPENBLAS_NUM_THREADS NUMEXPR_NUM_THREADS VECLIB_MAXIMUM_THREADS CUDA_VISIBLE_DEVICES; export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 NUMEXPR_NUM_THREADS=4 VECLIB_MAXIMUM_THREADS=4; export SKIP_ENV=1 PYTHONDONTWRITEBYTECODE=1 YOLO_CWD=/home/seu/Desktop/detr/benchmarks/weld_only/.venv_yolo/assets; exec "$@"' issue153_env bash /tmp/detr1_issue153_source_20261123_v1/rtdetr_vs_yolo26/run.sh recheck predict --exp A6 --seed 44 --weights best --output /home/seu/Desktop/detr/outputs/rtdetr_vs_yolo26/recheck_probe_20261123_110011_issue153_v1 --modes base,s1600,cr
taskset -c 0,1,2,3,4,5,6,7,8,9,10,11,12,13,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31 bash -c 'set -euo pipefail; source "/home/seu/Desktop/detr/benchmarks/weld_only/yolo_env.sh"; unset OMP_NUM_THREADS MKL_NUM_THREADS OPENBLAS_NUM_THREADS NUMEXPR_NUM_THREADS VECLIB_MAXIMUM_THREADS CUDA_VISIBLE_DEVICES; export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 NUMEXPR_NUM_THREADS=4 VECLIB_MAXIMUM_THREADS=4; export SKIP_ENV=1 PYTHONDONTWRITEBYTECODE=1 YOLO_CWD=/home/seu/Desktop/detr/benchmarks/weld_only/.venv_yolo/assets; exec "$@"' issue153_env bash /tmp/detr1_issue153_source_20261123_v1/rtdetr_vs_yolo26/run.sh recheck predict --exp A3 --seed 42 --weights best --output /home/seu/Desktop/detr/outputs/rtdetr_vs_yolo26/recheck_probe_20261123_110011_issue153_v1 --modes base,v4e
taskset -c 0,1,2,3,4,5,6,7,8,9,10,11,12,13,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31 bash -c 'set -euo pipefail; source "/home/seu/Desktop/detr/benchmarks/weld_only/env.sh"; unset OMP_NUM_THREADS MKL_NUM_THREADS OPENBLAS_NUM_THREADS NUMEXPR_NUM_THREADS VECLIB_MAXIMUM_THREADS CUDA_VISIBLE_DEVICES; export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1; export CUDA_VISIBLE_DEVICES=""; export SKIP_ENV=1 PYTHONDONTWRITEBYTECODE=1 YOLO_CWD=/home/seu/Desktop/detr/benchmarks/weld_only/.venv_yolo/assets; exec "$@"' issue153_env /usr/bin/time -v nice -n 19 bash /tmp/detr1_issue153_source_20261123_v1/rtdetr_vs_yolo26/run.sh recheck evaluate --output /home/seu/Desktop/detr/outputs/rtdetr_vs_yolo26/recheck_smoke_20261123_110011_issue153_v1 --workers 4
taskset -c 0,1,2,3,4,5,6,7,8,9,10,11,12,13,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31 bash -c 'set -euo pipefail; source "/home/seu/Desktop/detr/benchmarks/weld_only/env.sh"; unset OMP_NUM_THREADS MKL_NUM_THREADS OPENBLAS_NUM_THREADS NUMEXPR_NUM_THREADS VECLIB_MAXIMUM_THREADS CUDA_VISIBLE_DEVICES; export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1; export CUDA_VISIBLE_DEVICES=""; export SKIP_ENV=1 PYTHONDONTWRITEBYTECODE=1 YOLO_CWD=/home/seu/Desktop/detr/benchmarks/weld_only/.venv_yolo/assets; exec "$@"' issue153_env /usr/bin/time -v nice -n 19 bash /tmp/detr1_issue153_source_20261123_v1/rtdetr_vs_yolo26/run.sh recheck evaluate --output /home/seu/Desktop/detr/outputs/rtdetr_vs_yolo26/recheck_probe_20261123_110011_issue153_v1 --workers 8
~~~

YOLO复用原yolo_env.sh和.venv_yolo，SKIP_ENV=1、YOLO_CWD为原环境assets。原生阶段AUTOGIT=0、AUTOGIT_PUSH=0；手动归档才单独AUTOGIT=1。单条推理5400秒、每次CPU评估10800秒。

## 开始时nvidia-smi

~~~text
Mon Nov 23 11:00:15 2026       
+-----------------------------------------------------------------------------------------+
| NVIDIA-SMI 570.211.01             Driver Version: 570.211.01     CUDA Version: 12.8     |
|-----------------------------------------+------------------------+----------------------+
| GPU  Name                 Persistence-M | Bus-Id          Disp.A | Volatile Uncorr. ECC |
| Fan  Temp   Perf          Pwr:Usage/Cap |           Memory-Usage | GPU-Util  Compute M. |
|                                         |                        |               MIG M. |
|=========================================+========================+======================|
|   0  NVIDIA GeForce RTX 4090        Off |   00000000:01:00.0  On |                  Off |
|  0%   41C    P8             25W /  450W |     399MiB /  24564MiB |      0%      Default |
|                                         |                        |                  N/A |
+-----------------------------------------+------------------------+----------------------+
                                                                                         
+-----------------------------------------------------------------------------------------+
| Processes:                                                                              |
|  GPU   GI   CI              PID   Type   Process name                        GPU Memory |
|        ID   ID                                                               Usage      |
|=========================================================================================|
|    0   N/A  N/A            1433      G   /usr/lib/xorg/Xorg                      255MiB |
|    0   N/A  N/A            2355      G   /usr/bin/gnome-shell                     47MiB |
|    0   N/A  N/A            2586      G   .../sunloginclient --cmd=autorun         19MiB |
|    0   N/A  N/A            2774      G   ...me/58.0.3029.81 Safari/537.36          6MiB |
|    0   N/A  N/A            2819      G   ...D173F3C9A80A7AB83FD9E648508DF          6MiB |
+-----------------------------------------------------------------------------------------+
~~~

## 异常与范围

- 固定源码test_recheck实际21项，切片8项；29项全部实际通过、0skip、COCO实际执行。issue的22项为数量差异。
- 计时沿用原生manifest全集推理均值与每裁块估计；A半选择/B半核对用于效果，不是B半独立重测耗时。
- 5秒采样最大显存为采样峰值。
- 首次及重试fetch各300秒结束并保留回执；以已发布6bab863为显式协商起点后5.488秒恢复。
- 首个操作控制器按22项硬计数失败；独立AST逐个匹配固定源码29个测试ID后续接，复用成功测试，不修改实验源码。

这里只报原生事实及自动关卡；后续科研判读和阶段二由Claude决定。

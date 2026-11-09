# #110：特征蒸馏权重分布诊断事实交付

审核结论：原命令直接执行。冻结执行 `3de25498c086ebd96c8d352776ba73a37ba97ead`，发布基线 `d6985a999844b4dbf72c904ce0d119503024bf1b`；上游Claude PKD台账及生成看板保留，未更新执行源。原R无Git操作，3未推提交/index及数据/模型/环境保持；只读四学生best EMA和冻结A6，不训练、不重评AP、不改源码配置。实际227checks/1skip、五图native/CPU核验、四学生各349图及独立CPU核验、CPU summarize全部RC0；无OOM、无CPU回退或原生重试。

## 五图试跑第一表

| 层 | FGD 注意力最大格占比 %（原始 / 标准化，中位） | 最大/中位 mean\|f\| | 最大格在边缘 % | 最大格在框内 % | CWD 目标在前 1% 格的质量 % | CWD 梯度在离群格 % | PKD 损失在离群格 % | 学生最大格占比 %（中位） | 学生最大格与老师同格 % |
|---|---|---|---|---|---|---|---|---|---|
| stride8 | 100.0 / 100.0 | 92.9 | 100.0 | 0.0 | 85.6 | 51.0 | 20.4 | 99.6 | 100.0 |
| stride16 | 100.0 / 100.0 | 97 | 100.0 | 0.0 | 77.5 | 44.1 | 25.8 | 100.0 | 100.0 |
| stride32 | 100.0 / 98.7 | 39.5 | 100.0 | 0.0 | 78.3 | 45.8 | 26.7 | 75.8 | 80.0 |

try5原目录不归档，本表仅按issue要求在回报中摘录。

## 四学生第一表与stride8三类框内统计

### R18A_s42

| 层 | FGD 注意力最大格占比 %（原始 / 标准化，中位） | 最大/中位 mean\|f\| | 最大格在边缘 % | 最大格在框内 % | CWD 目标在前 1% 格的质量 % | CWD 梯度在离群格 % | PKD 损失在离群格 % | 学生最大格占比 %（中位） | 学生最大格与老师同格 % |
|---|---|---|---|---|---|---|---|---|---|
| stride8 | 100.0 / 100.0 | 80.2 | 100.0 | 0.0 | 80.2 | 61.3 | 20.1 | 90.4 | 93.7 |
| stride16 | 100.0 / 100.0 | 81.2 | 99.4 | 0.0 | 70.9 | 48.9 | 20.1 | 99.1 | 94.0 |
| stride32 | 100.0 / 98.6 | 34.5 | 100.0 | 0.0 | 69.3 | 44.0 | 24.0 | 1.9 | 88.3 |

| 层 | 类别 | 图数 | 框占格子 % | CWD目标质量 % | CWD目标富集 | CWD梯度占比 % | CWD梯度富集 | PKD损失占比 % | PKD损失富集 |
|---|---|---|---|---|---|---|---|---|---|
| stride8 | porosity | 67 | 0.6 | 0.5 | 0.809 | 0.6 | 0.943 | 1.9 | 3.18 |
| stride8 | slag | 63 | 1.1 | 0.6 | 0.5 | 0.7 | 0.653 | 2.1 | 1.93 |
| stride8 | spatter | 40 | 5.7 | 2.0 | 0.374 | 2.7 | 0.51 | 6.6 | 1.3 |

### KDG18_s42

| 层 | FGD 注意力最大格占比 %（原始 / 标准化，中位） | 最大/中位 mean\|f\| | 最大格在边缘 % | 最大格在框内 % | CWD 目标在前 1% 格的质量 % | CWD 梯度在离群格 % | PKD 损失在离群格 % | 学生最大格占比 %（中位） | 学生最大格与老师同格 % |
|---|---|---|---|---|---|---|---|---|---|
| stride8 | 100.0 / 100.0 | 80.2 | 100.0 | 0.0 | 80.2 | 63.2 | 21.6 | 97.4 | 93.7 |
| stride16 | 100.0 / 100.0 | 81.2 | 99.4 | 0.0 | 70.9 | 50.8 | 21.3 | 99.9 | 94.0 |
| stride32 | 100.0 / 98.6 | 34.5 | 100.0 | 0.0 | 69.3 | 45.9 | 25.3 | 7.1 | 92.0 |

| 层 | 类别 | 图数 | 框占格子 % | CWD目标质量 % | CWD目标富集 | CWD梯度占比 % | CWD梯度富集 | PKD损失占比 % | PKD损失富集 |
|---|---|---|---|---|---|---|---|---|---|
| stride8 | porosity | 67 | 0.6 | 0.5 | 0.809 | 0.5 | 0.913 | 2.0 | 3.41 |
| stride8 | slag | 63 | 1.1 | 0.6 | 0.5 | 0.7 | 0.621 | 2.2 | 2 |
| stride8 | spatter | 40 | 5.7 | 2.0 | 0.374 | 2.6 | 0.489 | 7.0 | 1.4 |

### KDGF18_s42

| 层 | FGD 注意力最大格占比 %（原始 / 标准化，中位） | 最大/中位 mean\|f\| | 最大格在边缘 % | 最大格在框内 % | CWD 目标在前 1% 格的质量 % | CWD 梯度在离群格 % | PKD 损失在离群格 % | 学生最大格占比 %（中位） | 学生最大格与老师同格 % |
|---|---|---|---|---|---|---|---|---|---|
| stride8 | 100.0 / 100.0 | 80.2 | 100.0 | 0.0 | 80.2 | 47.9 | 20.4 | 99.1 | 95.7 |
| stride16 | 100.0 / 100.0 | 81.2 | 99.4 | 0.0 | 70.9 | 39.7 | 24.7 | 99.8 | 94.8 |
| stride32 | 100.0 / 98.6 | 34.5 | 100.0 | 0.0 | 69.3 | 40.0 | 24.1 | 71.1 | 93.7 |

| 层 | 类别 | 图数 | 框占格子 % | CWD目标质量 % | CWD目标富集 | CWD梯度占比 % | CWD梯度富集 | PKD损失占比 % | PKD损失富集 |
|---|---|---|---|---|---|---|---|---|---|
| stride8 | porosity | 67 | 0.6 | 0.5 | 0.809 | 0.8 | 1.35 | 2.5 | 4.37 |
| stride8 | slag | 63 | 1.1 | 0.6 | 0.5 | 0.9 | 0.849 | 2.3 | 2.09 |
| stride8 | spatter | 40 | 5.7 | 2.0 | 0.374 | 3.6 | 0.689 | 7.0 | 1.39 |

### PKD18_s42

| 层 | FGD 注意力最大格占比 %（原始 / 标准化，中位） | 最大/中位 mean\|f\| | 最大格在边缘 % | 最大格在框内 % | CWD 目标在前 1% 格的质量 % | CWD 梯度在离群格 % | PKD 损失在离群格 % | 学生最大格占比 %（中位） | 学生最大格与老师同格 % |
|---|---|---|---|---|---|---|---|---|---|
| stride8 | 100.0 / 100.0 | 80.2 | 100.0 | 0.0 | 80.2 | 48.7 | 11.4 | 100.0 | 90.8 |
| stride16 | 100.0 / 100.0 | 81.2 | 99.4 | 0.0 | 70.9 | 41.3 | 19.6 | 100.0 | 93.4 |
| stride32 | 100.0 / 98.6 | 34.5 | 100.0 | 0.0 | 69.3 | 42.1 | 25.6 | 86.5 | 90.0 |

| 层 | 类别 | 图数 | 框占格子 % | CWD目标质量 % | CWD目标富集 | CWD梯度占比 % | CWD梯度富集 | PKD损失占比 % | PKD损失富集 |
|---|---|---|---|---|---|---|---|---|---|
| stride8 | porosity | 67 | 0.6 | 0.5 | 0.809 | 0.8 | 1.38 | 2.8 | 4.91 |
| stride8 | slag | 63 | 1.1 | 0.6 | 0.5 | 1.0 | 0.893 | 2.6 | 2.37 |
| stride8 | spatter | 40 | 5.7 | 2.0 | 0.374 | 3.7 | 0.713 | 7.6 | 1.51 |

## 实际资源与原日志

|学生|图数|原命令总秒|原脚本循环秒|整卡5秒采样最大MiB|native尝试数|
|---|---:|---:|---:|---:|---:|
|R18A_s42|349|79.251868|71.8|2555.0|1|
|KDG18_s42|349|79.272620|71.4|2427.0|1|
|KDGF18_s42|349|79.768839|71.5|2427.0|1|
|PKD18_s42|349|78.694915|71.2|2427.0|1|

整卡是5秒采样最大值，可能漏峰，非连续或PyTorch allocator/reserved峰值；native未输出allocator/reserved，不编造。总秒包含模型构建/加载/输出，脚本seconds只计循环。五图总秒8.574300797001342、循环1.2，短试跑采样627.0MiB同样可能漏峰。

### R18A_s42 原始日志首末和完成行

```text
FEATURE_FOCUS 1 349 0s
FEATURE_FOCUS 326 349 67s
FEATURE_FOCUS_DONE {"stride8": {"fgd_top_cell_median": 1.0, "top_on_border_share": 1.0, "outlier_share": {"cwd": 0.6133121075295446, "pkd": 0.20092408350511404}}, "stride16": {"fgd_top_cell_median": 1.0, "top_on_border_share": 0.994269340974212, "outlier_share": {"cwd": 0.48854260740102534, "pkd": 0.20099462180219613}}, "stride32": {"fgd_top_cell_median": 0.9995562434196472, "top_on_border_share": 1.0, "outlier_share": {"cwd": 0.4398612589455266, "pkd": 0.24019886938625556}}}
```

### KDG18_s42 原始日志首末和完成行

```text
FEATURE_FOCUS 1 349 0s
FEATURE_FOCUS 326 349 66s
FEATURE_FOCUS_DONE {"stride8": {"fgd_top_cell_median": 1.0, "top_on_border_share": 1.0, "outlier_share": {"cwd": 0.6320769458069843, "pkd": 0.21562974987535558}}, "stride16": {"fgd_top_cell_median": 1.0, "top_on_border_share": 0.994269340974212, "outlier_share": {"cwd": 0.5080839785771247, "pkd": 0.21253248005251488}}, "stride32": {"fgd_top_cell_median": 0.9995561242103577, "top_on_border_share": 1.0, "outlier_share": {"cwd": 0.45887698450880954, "pkd": 0.25272578774900695}}}
```

### KDGF18_s42 原始日志首末和完成行

```text
FEATURE_FOCUS 1 349 0s
FEATURE_FOCUS 326 349 66s
FEATURE_FOCUS_DONE {"stride8": {"fgd_top_cell_median": 1.0, "top_on_border_share": 1.0, "outlier_share": {"cwd": 0.4789420742872451, "pkd": 0.2038006745385577}}, "stride16": {"fgd_top_cell_median": 1.0, "top_on_border_share": 0.994269340974212, "outlier_share": {"cwd": 0.3972984710788317, "pkd": 0.24653671545251393}}, "stride32": {"fgd_top_cell_median": 0.9995561242103577, "top_on_border_share": 1.0, "outlier_share": {"cwd": 0.40006987395079907, "pkd": 0.24070970872070183}}}
```

### PKD18_s42 原始日志首末和完成行

```text
FEATURE_FOCUS 1 349 0s
FEATURE_FOCUS 326 349 66s
FEATURE_FOCUS_DONE {"stride8": {"fgd_top_cell_median": 1.0, "top_on_border_share": 1.0, "outlier_share": {"cwd": 0.4873268887784898, "pkd": 0.11405560545046897}}, "stride16": {"fgd_top_cell_median": 1.0, "top_on_border_share": 0.994269340974212, "outlier_share": {"cwd": 0.4127489475047691, "pkd": 0.19608947300594995}}, "stride32": {"fgd_top_cell_median": 0.9995561242103577, "top_on_border_share": 1.0, "outlier_share": {"cwd": 0.42105982286113725, "pkd": 0.2558966029947757}}}
```

## 实际命令与边界

```bash
DETR_ROOT=/home/seu/Desktop/detr AUTOGIT=0 AUTOGIT_PUSH=0 bash rtdetr_vs_yolo26/run.sh checks
taskset -c 0-13,16-31 bash rtdetr_vs_yolo26/run.sh feature-focus --run KDGF18_s42 --output /home/seu/Desktop/detr/outputs/rtdetr_vs_yolo26/feature_focus/try5 --device cuda --max-images 5
taskset -c 0-13,16-31 bash rtdetr_vs_yolo26/run.sh feature-focus --run R18A_s42 --output /home/seu/Desktop/detr/outputs/rtdetr_vs_yolo26/feature_focus/val --device cuda
taskset -c 0-13,16-31 bash rtdetr_vs_yolo26/run.sh feature-focus --run KDG18_s42 --output /home/seu/Desktop/detr/outputs/rtdetr_vs_yolo26/feature_focus/val --device cuda
taskset -c 0-13,16-31 bash rtdetr_vs_yolo26/run.sh feature-focus --run KDGF18_s42 --output /home/seu/Desktop/detr/outputs/rtdetr_vs_yolo26/feature_focus/val --device cuda
taskset -c 0-13,16-31 bash rtdetr_vs_yolo26/run.sh feature-focus --run PKD18_s42 --output /home/seu/Desktop/detr/outputs/rtdetr_vs_yolo26/feature_focus/val --device cuda
bash rtdetr_vs_yolo26/run.sh feature-focus --summarize /home/seu/Desktop/detr/outputs/rtdetr_vs_yolo26/feature_focus/val
```

实际argv、tee原日志、所有RC/CPUcaps/PG亲见记录在证据与服务器回执。排除14/15，GPU命令环境OMP/MKL4并清其它caps，CPU辅助caps2/CUDA空；未将已退出的GPU进程或CPU核验间隔判为失败，未伪造退出进程的environ。root临时sleep:idle覆盖单队列，最终退出另以消费ACK与锁释放证明为准。

该诊断按单张图标准化，训练按batch6；框覆盖可重叠，各类份额不强求和100%。CWD指标为每格Σ|p_s-p_t|梯度代理，不是可为负的逐格KL；三层/六类/有限值/349图/teacher与student SHA、epoch、Markdown重建一致均核验。它是诊断，不生成伪造的训练inspect complete记录；原正式records/catalog101项/duplicates保持。科学解释与台账由Claude负责。

## 准备失败历史与保护

v1/v2只读预检各RC1，均未运行checks或native；v1只修新clone-local known venv exclude，v2只修新aux旧学生保护表遗漏，v3按108已交付输入绑定和官方配置逐SHA补齐。初始新split目录缺失只补新C目录，准备异常RC未捕获写未知；所有旧D/辅助源码/回执/尾日志保留，没有重复训练或评估。当前4helper以v3冻结map为准，server-only源包SHA ed7e2bd8fab1903a8c12aecb1ab25f8964698683fb5e065eda3974d5ff3a8577，1019828101字节，路径和唯一venv链接已核；该包不下载或上传Git。

本队列仅一次只读kernel查询：`{"returncode": 0, "since": "2026-11-08 13:09:13 UTC", "matching_raw_lines": [], "causal_root_cause": null}`，不推断根因。实际正常push、官方commit/tree/base64原blob、本地server确定性包SHA、issue全文与全部原文件/4环境/数据权重/原metadata保护通过后才写四证ACK。

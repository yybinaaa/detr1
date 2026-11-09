# #114：查询选择追踪诊断事实交付

审核结论：直接执行，按用户明确优先序114→112。冻结执行 `c435c596c8a526cae09bff5e5260b260a68c2a45`，独立发布基线 `c435c596c8a526cae09bff5e5260b260a68c2a45`；运行C未更新，原R无Git操作，3未推提交/index保持。只读五模型各自best EMA，不训练、不重评AP、不改源/数据/模型/阈值或安装环境。实际236checks/1skip、A6五图native/CPU核验、五模型各349图及独立CPU核验、CPU summarize全部RC0；无OOM、无CPU回退或原生重试。

## A6五图试跑前两表

| stride 8 | stride 16 | stride 32 | 不在任何框上 | porosity 框上 | spatter 框上 | slag 框上 | overlap 框上 | undercut 框上 | weld 框上 |
|---|---|---|---|---|---|---|---|---|---|
| 59.6 | 3.3 | 37.1 | 76.5 | — | — | — | 23.5 | — | — |

| 类别 | GT | 覆盖 % | 检出 % | 低分 % | 没框 % | 覆盖·低分 | 未覆盖·低分 | 覆盖·没框 | 未覆盖·没框 | 未覆盖·检出 | 每框选中格数（中位） |
|---|---|---|---|---|---|---|---|---|---|---|---|
| porosity | 0 | — | — | — | — | — | — | — | — | — | — |
| spatter | 0 | — | — | — | — | — | — | — | — | — | — |
| slag | 0 | — | — | — | — | — | — | — | — | — | — |
| overlap | 22 | 100.0 | 77.3 | 18.2 | 4.5 | 18.2 | 0.0 | 4.5 | 0.0 | 0.0 | 14 |
| undercut | 0 | — | — | — | — | — | — | — | — | — | — |
| weld | 0 | — | — | — | — | — | — | — | — | — | — |

try5原目录不归档，本表按issue验收在回报摘录。

## 与A6逐框对比整表

| 运行 | 类别 | GT | 少检出 | 覆盖·低分 | 未覆盖·低分 | 覆盖·没框 | 未覆盖·没框 | 多检出 |
|---|---|---|---|---|---|---|---|---|
| KDG18_s42 | porosity | 1636 | 185 | 132 | 0 | 53 | 0 | 97 |
| KDG18_s42 | spatter | 130 | 9 | 9 | 0 | 0 | 0 | 9 |
| KDG18_s42 | slag | 453 | 31 | 30 | 0 | 1 | 0 | 41 |
| KDGF18_s42 | porosity | 1636 | 182 | 145 | 0 | 37 | 0 | 84 |
| KDGF18_s42 | spatter | 130 | 7 | 7 | 0 | 0 | 0 | 12 |
| KDGF18_s42 | slag | 453 | 40 | 40 | 0 | 0 | 0 | 27 |
| PKD18_s42 | porosity | 1636 | 188 | 147 | 0 | 41 | 0 | 91 |
| PKD18_s42 | spatter | 130 | 8 | 8 | 0 | 0 | 0 | 9 |
| PKD18_s42 | slag | 453 | 36 | 34 | 0 | 2 | 0 | 29 |
| R18A_s42 | porosity | 1636 | 174 | 137 | 0 | 37 | 0 | 91 |
| R18A_s42 | spatter | 130 | 14 | 14 | 0 | 0 | 0 | 5 |
| R18A_s42 | slag | 453 | 36 | 34 | 0 | 2 | 0 | 30 |

## 五模型两表中的三小目标行

### A6_s42

每类框的去向：

| 类别 | GT | 覆盖 % | 检出 % | 低分 % | 没框 % | 覆盖·低分 | 未覆盖·低分 | 覆盖·没框 | 未覆盖·没框 | 未覆盖·检出 | 每框选中格数（中位） |
|---|---|---|---|---|---|---|---|---|---|---|---|
| porosity | 1636 | 99.8 | 48.6 | 27.0 | 24.4 | 27.0 | 0.0 | 24.1 | 0.2 | 0.0 | 6 |
| spatter | 130 | 100.0 | 38.5 | 54.6 | 6.9 | 54.6 | 0.0 | 6.9 | 0.0 | 0.0 | 25 |
| slag | 453 | 100.0 | 64.2 | 30.0 | 5.7 | 30.0 | 0.0 | 5.7 | 0.0 | 0.0 | 10 |

检出查询从哪里来：

| 类别 | 有检出查询的框 | stride 8 | stride 16 | stride 32 | 起点在框内 % | 距离 px | 起点 IoU | 低分框的分数 |
|---|---|---|---|---|---|---|---|---|
| porosity | 1237 | 90.3 | 0.0 | 9.7 | 99.1 | 3.4 | 0.62 | 0.352 |
| spatter | 121 | 0.0 | 0.0 | 100.0 | 98.3 | 19.4 | 0.66 | 0.323 |
| slag | 427 | 35.1 | 0.0 | 64.9 | 99.8 | 7.9 | 0.69 | 0.297 |

### R18A_s42

每类框的去向：

| 类别 | GT | 覆盖 % | 检出 % | 低分 % | 没框 % | 覆盖·低分 | 未覆盖·低分 | 覆盖·没框 | 未覆盖·没框 | 未覆盖·检出 | 每框选中格数（中位） |
|---|---|---|---|---|---|---|---|---|---|---|---|
| porosity | 1636 | 99.6 | 43.5 | 33.1 | 23.4 | 33.1 | 0.0 | 23.0 | 0.4 | 0.0 | 6 |
| spatter | 130 | 100.0 | 31.5 | 60.8 | 7.7 | 60.8 | 0.0 | 7.7 | 0.0 | 0.0 | 32 |
| slag | 453 | 100.0 | 62.9 | 32.0 | 5.1 | 32.0 | 0.0 | 5.1 | 0.0 | 0.0 | 9 |

检出查询从哪里来：

| 类别 | 有检出查询的框 | stride 8 | stride 16 | stride 32 | 起点在框内 % | 距离 px | 起点 IoU | 低分框的分数 |
|---|---|---|---|---|---|---|---|---|
| porosity | 1253 | 79.4 | 20.4 | 0.2 | 99.4 | 3.4 | 0.62 | 0.332 |
| spatter | 120 | 0.0 | 40.8 | 59.2 | 100.0 | 18.0 | 0.65 | 0.316 |
| slag | 430 | 13.5 | 85.3 | 1.2 | 99.8 | 6.3 | 0.71 | 0.277 |

### KDG18_s42

每类框的去向：

| 类别 | GT | 覆盖 % | 检出 % | 低分 % | 没框 % | 覆盖·低分 | 未覆盖·低分 | 覆盖·没框 | 未覆盖·没框 | 未覆盖·检出 | 每框选中格数（中位） |
|---|---|---|---|---|---|---|---|---|---|---|---|
| porosity | 1636 | 99.6 | 43.2 | 31.1 | 25.7 | 31.1 | 0.0 | 25.4 | 0.4 | 0.0 | 6 |
| spatter | 130 | 100.0 | 38.5 | 55.4 | 6.2 | 55.4 | 0.0 | 6.2 | 0.0 | 0.0 | 26 |
| slag | 453 | 100.0 | 66.4 | 30.7 | 2.9 | 30.7 | 0.0 | 2.9 | 0.0 | 0.0 | 11 |

检出查询从哪里来：

| 类别 | 有检出查询的框 | stride 8 | stride 16 | stride 32 | 起点在框内 % | 距离 px | 起点 IoU | 低分框的分数 |
|---|---|---|---|---|---|---|---|---|
| porosity | 1215 | 90.7 | 0.0 | 9.3 | 99.8 | 3.3 | 0.63 | 0.350 |
| spatter | 122 | 0.0 | 0.0 | 100.0 | 100.0 | 19.8 | 0.69 | 0.276 |
| slag | 440 | 27.7 | 0.0 | 72.3 | 100.0 | 9.0 | 0.70 | 0.241 |

### KDGF18_s42

每类框的去向：

| 类别 | GT | 覆盖 % | 检出 % | 低分 % | 没框 % | 覆盖·低分 | 未覆盖·低分 | 覆盖·没框 | 未覆盖·没框 | 未覆盖·检出 | 每框选中格数（中位） |
|---|---|---|---|---|---|---|---|---|---|---|---|
| porosity | 1636 | 99.6 | 42.6 | 32.3 | 25.1 | 32.3 | 0.0 | 24.7 | 0.4 | 0.0 | 6 |
| spatter | 130 | 100.0 | 42.3 | 51.5 | 6.2 | 51.5 | 0.0 | 6.2 | 0.0 | 0.0 | 25 |
| slag | 453 | 100.0 | 61.4 | 36.4 | 2.2 | 36.4 | 0.0 | 2.2 | 0.0 | 0.0 | 12 |

检出查询从哪里来：

| 类别 | 有检出查询的框 | stride 8 | stride 16 | stride 32 | 起点在框内 % | 距离 px | 起点 IoU | 低分框的分数 |
|---|---|---|---|---|---|---|---|---|
| porosity | 1226 | 90.8 | 0.0 | 9.2 | 99.6 | 3.3 | 0.62 | 0.350 |
| spatter | 122 | 0.8 | 0.0 | 99.2 | 100.0 | 20.7 | 0.68 | 0.301 |
| slag | 443 | 29.1 | 0.0 | 70.9 | 100.0 | 8.7 | 0.70 | 0.262 |

### PKD18_s42

每类框的去向：

| 类别 | GT | 覆盖 % | 检出 % | 低分 % | 没框 % | 覆盖·低分 | 未覆盖·低分 | 覆盖·没框 | 未覆盖·没框 | 未覆盖·检出 | 每框选中格数（中位） |
|---|---|---|---|---|---|---|---|---|---|---|---|
| porosity | 1636 | 99.6 | 42.7 | 31.5 | 25.8 | 31.5 | 0.0 | 25.4 | 0.4 | 0.0 | 6 |
| spatter | 130 | 100.0 | 39.2 | 53.1 | 7.7 | 53.1 | 0.0 | 7.7 | 0.0 | 0.0 | 26 |
| slag | 453 | 100.0 | 62.7 | 33.6 | 3.8 | 33.6 | 0.0 | 3.8 | 0.0 | 0.0 | 12 |

检出查询从哪里来：

| 类别 | 有检出查询的框 | stride 8 | stride 16 | stride 32 | 起点在框内 % | 距离 px | 起点 IoU | 低分框的分数 |
|---|---|---|---|---|---|---|---|---|
| porosity | 1214 | 91.4 | 0.0 | 8.6 | 99.6 | 3.3 | 0.62 | 0.366 |
| spatter | 120 | 0.0 | 0.0 | 100.0 | 99.2 | 19.0 | 0.69 | 0.292 |
| slag | 436 | 33.3 | 0.0 | 66.7 | 100.0 | 8.5 | 0.69 | 0.276 |

## 真实资源与原日志

|模型|图数|原命令总秒|原脚本循环秒|整卡5秒采样最大MiB|native尝试数|
|---|---:|---:|---:|---:|---:|
|A6_s42|349|52.976586|46.0|2189.0|1|
|R18A_s42|349|46.923241|40.3|1627.0|1|
|KDG18_s42|349|48.421221|41.2|1627.0|1|
|KDGF18_s42|349|48.414643|40.9|1627.0|1|
|PKD18_s42|349|48.413543|40.9|1627.0|1|

整卡为5秒采样最大值，可能漏峰，非连续或PyTorch allocator/reserved峰值；原native未输出allocator/reserved，不编造。原命令总秒包括构建/加载/输出，script seconds为循环及写输出前的原计时口径。五图总秒8.074255247003748，循环1.0，短试跑采样630.0MiB同样可能漏峰。

### A6_s42 原始首末与完成行

```text
QUERY_TRACE 1 349 0s
QUERY_TRACE 326 349 42s
QUERY_TRACE_DONE {"porosity": {"covered": 99.8, "hit": 48.6, "low": 27.0, "none": 24.4}, "spatter": {"covered": 100.0, "hit": 38.5, "low": 54.6, "none": 6.9}, "slag": {"covered": 100.0, "hit": 64.2, "low": 30.0, "none": 5.7}}
```

### R18A_s42 原始首末与完成行

```text
QUERY_TRACE 1 349 0s
QUERY_TRACE 326 349 37s
QUERY_TRACE_DONE {"porosity": {"covered": 99.6, "hit": 43.5, "low": 33.1, "none": 23.4}, "spatter": {"covered": 100.0, "hit": 31.5, "low": 60.8, "none": 7.7}, "slag": {"covered": 100.0, "hit": 62.9, "low": 32.0, "none": 5.1}}
```

### KDG18_s42 原始首末与完成行

```text
QUERY_TRACE 1 349 0s
QUERY_TRACE 326 349 38s
QUERY_TRACE_DONE {"porosity": {"covered": 99.6, "hit": 43.2, "low": 31.1, "none": 25.7}, "spatter": {"covered": 100.0, "hit": 38.5, "low": 55.4, "none": 6.2}, "slag": {"covered": 100.0, "hit": 66.4, "low": 30.7, "none": 2.9}}
```

### KDGF18_s42 原始首末与完成行

```text
QUERY_TRACE 1 349 0s
QUERY_TRACE 326 349 38s
QUERY_TRACE_DONE {"porosity": {"covered": 99.6, "hit": 42.6, "low": 32.3, "none": 25.1}, "spatter": {"covered": 100.0, "hit": 42.3, "low": 51.5, "none": 6.2}, "slag": {"covered": 100.0, "hit": 61.4, "low": 36.4, "none": 2.2}}
```

### PKD18_s42 原始首末与完成行

```text
QUERY_TRACE 1 349 0s
QUERY_TRACE 326 349 38s
QUERY_TRACE_DONE {"porosity": {"covered": 99.6, "hit": 42.7, "low": 31.5, "none": 25.8}, "spatter": {"covered": 100.0, "hit": 39.2, "low": 53.1, "none": 7.7}, "slag": {"covered": 100.0, "hit": 62.7, "low": 33.6, "none": 3.8}}
```

## 实际命令与核验

```bash
export DETR_ROOT=/home/seu/Desktop/detr AUTOGIT=0 AUTOGIT_PUSH=0 PYTHONUNBUFFERED=1
bash rtdetr_vs_yolo26/run.sh checks
taskset -c 0-13,16-31 bash rtdetr_vs_yolo26/run.sh query-trace --run A6_s42 --output /home/seu/Desktop/detr/outputs/rtdetr_vs_yolo26/query_trace/try5 --device cuda --max-images 5
taskset -c 0-13,16-31 bash rtdetr_vs_yolo26/run.sh query-trace --run A6_s42 --output /home/seu/Desktop/detr/outputs/rtdetr_vs_yolo26/query_trace/val --device cuda
taskset -c 0-13,16-31 bash rtdetr_vs_yolo26/run.sh query-trace --run R18A_s42 --output /home/seu/Desktop/detr/outputs/rtdetr_vs_yolo26/query_trace/val --device cuda
taskset -c 0-13,16-31 bash rtdetr_vs_yolo26/run.sh query-trace --run KDG18_s42 --output /home/seu/Desktop/detr/outputs/rtdetr_vs_yolo26/query_trace/val --device cuda
taskset -c 0-13,16-31 bash rtdetr_vs_yolo26/run.sh query-trace --run KDGF18_s42 --output /home/seu/Desktop/detr/outputs/rtdetr_vs_yolo26/query_trace/val --device cuda
taskset -c 0-13,16-31 bash rtdetr_vs_yolo26/run.sh query-trace --run PKD18_s42 --output /home/seu/Desktop/detr/outputs/rtdetr_vs_yolo26/query_trace/val --device cuda
bash rtdetr_vs_yolo26/run.sh query-trace --summarize /home/seu/Desktop/detr/outputs/rtdetr_vs_yolo26/query_trace/val
```

正式命令以pipefail+tee保存R/logs/rtdetr_vs_yolo26/query_trace_<RUN>.log，并与D原命令日志逐SHA相等；实际argv/RC/PG/affinity与白名单环境见服务器回执及证据。CPU辅助caps2/CUDA空，GPU OMP/MKL4且其它caps/CUDA限制不泄漏，CPU14/15排除，root临时sleep:idle覆盖单队列。native结束与CPU核验间隔不判失败。

五模型均349图/2514逐GT唯一键，六类GT为overlap112、porosity1636、slag453、spatter130、undercut77、weld106；weld为合格焊缝，undercut为咬边。每图重算query选择并与decoder实际输入logits逐元素相等，五模型无不匹配。CPU只读核验best SHA/epoch/seed42/split、六类计数、尺寸档含零、覆盖和三去向账、A6逐框键/类别/尺寸相同、JSON有限值及Markdown再生成一致，不加载模型或重新forward。

口径：固定threshold0.5，原始300queries逐GT选择，无一对一匹配、先于后处理跨query×class top300；本结果不可冒充108的AP/六种misskind。覆盖可重叠，类份额不强凑100%，空尺寸档保留。同验证集best和seed42边界保留，科研解释台账由Claude负责。诊断不伪造训练inspect complete；catalog101项/旧records/duplicates实跑核对字节保持。

准备与观察记录：["Ordinary-user proc environ read denied in a startup observer; root read-only whitelist confirmed healthy same process, no native restart.", "New local publication review auxiliary initially used trailing-slash repository API endpoint and returned actual RC1/HTTP404; fixed endpoint before writes, no native or repository mutation."]。源恢复包实际SHA f321fb03573b8ca5b30a5ec249762dff7bf096d1d5c56fb08b7710a48ab1efb9，1020533286字节，路径和唯一known venv链接已核，server-only不下载/上传Git。

本队列kernel仅一次只读查询：`{"returncode": 0, "since": "2026-11-08 14:50:16 UTC", "matching_raw_lines": [], "causal_root_cause": null}`，不推断根因。归档后正常push/官方原bytes/本地server确定性包SHA/issue全文/原文件保护通过才ACK；控制器退出及三锁free另以实际消费回执为准，不提前声称释放。112必须在114完整释放后且PR111合并才执行。

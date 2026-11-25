# KDG18 漏检、部署与条件续训（#158）

从合入实现的仓库根目录运行，沿用 [#158](https://github.com/yybinaaa/detr1/issues/158) 已预检的数据、历史工作区和队列。首次领取记录 `git rev-parse HEAD`。四个入口均使用新目录；完整预测、原图、探针和逐帧原件留服务器。

```bash
RUN="$(pwd)/rtdetr_vs_yolo26/run.sh"
ROOT="${DETR_ROOT:-/home/seu/Desktop/detr}"
OUT="$(mktemp -d "$ROOT/reports/kdg158-XXXXXXXX")"
P="$ROOT/outputs/rtdetr_vs_yolo26"
```

## A　逐 GT 得失

```bash
bash "$RUN" kdg158-attribution --output "$OUT/A" --fill-missing-traces
```

优先读取已有 trace，缺失时才对相应权重做一次前向。归档输入含 #156 的 `checks/commands.json`、`native/best.json`，以及原 KDG18 s42 的 `quant/fp32_verification.json` 和 2026-11-08 查询追踪目录；完整检出中已有这些文件。三份正式 best 的得失、原因、代表图和共丢 GT 清单均在 A 目录，`summary.json` 给出 D 的第一个判定。原始 s42 的正式 AP 为 50.97100451%，#156 热启动零步的 50.97350706% 单独留档，实际比较读取绑定的未舍入值。

## B　同一 INT8 引擎的两组解码对照

```bash
bash "$RUN" kdg158-deploy --run "$P/KDG18_s42" --output "$OUT/B"
```

RTX 4090 独占测速；将 A、C 或其他批量 CPU/GPU 作业错开。每对交替进行四轮 AB/BA，分别保存逐图延迟和总体 P95。对照结果、两折工作点和验收状态见 `B/summary.json` 与各对照子目录。若有独立工件，可在同一次调用追加 `--field-coco /绝对路径/清单.json --field-images /绝对路径/图片目录`。带标签验证还需 `--workpieces /绝对路径/工件映射.json`，其 `train`、`val`、`field` 三个对象分别将文件名映射到工件 ID。仅测速的现场清单提供 COCO 格式的 images，省略 annotations 字段。

## C　新旧 ORT 探针

```bash
for source in 155 156; do
  rc=0
  bash "$RUN" kdg158-replay "$source" --output "$OUT/C$source" || rc=$?
  echo "ORT source=$source rc=$rc"
done
```

#155 在 CPU 上分析保留的 60 图证据。#156 需要原 ORT GPU provider，对 3 张捕获的真实输入做同一 session 三次及三个独立进程各一次重放。逐序容差沿用原值。RC 0 表示严格比较通过，RC 1 表示诊断已完成且出现逐序不一致，RC 2 表示输入或执行错误。分别保存退出码和 `summary.json`；未生成完整回执的作业按错误回报。新进程回执、配对后检出变化和历史失败均独立保留。

## D　按门槛串行训练（仅 seed 42）

```bash
bash "$RUN" kdg158-d b0 --attribution "$OUT/A/summary.json" --output "$OUT/D-b0" --train-if-eligible
bash "$RUN" kdg158-d g2 --attribution "$OUT/A/summary.json" --output "$OUT/D-g2" --train-if-eligible
bash "$RUN" kdg158-d candidate --attribution "$OUT/A/summary.json" --output "$OUT/D-candidate"
```

前一条成功后再执行下一条。省略 `--train-if-eligible` 只生成门槛回执。第一步复算 A 的交并集，第二步使用新 B0 正式 best 判定 G2，第三步比较候选与低学习率 B0、旧 G2 及原模型。每个 `decision.json` 的 `eligible` 记录对应决策；父门未通过时不会读取未产生的子项权重。已触发的组由原生 train/evaluate 入口归档 best、last 和达到时的 6000 步 EMA。中断恢复沿用原训练器的 resume 机制，回执重查使用新的输出目录。

回报列出 A、B、C、D 各自的 SHA、命令、RC、资源、未通过或未触发项。轻量表格及 manifest 汇入新的 `results/rtdetr_vs_yolo26_kdg18_followup_<日期>/`；训练作业按仓库要求运行 recorder，回报到原 issue。

# Issue #62：已有 best 预测的分数排序

评估结论：有建议但已执行。统计采用 PR #61 合并后的 main `c68a6d9a5487b532f5d13e8092bf97841a9bad4f`，只读取 #57 的五份既有 best 预测。五份 EMA、checkpoint 轮次 40/32/59/76/114、349 唯一图像 ID、原始预测 SHA 均通过核对。

## 实际执行

CPU 解释器 `/home/seu/Desktop/detr/benchmarks/.venv/bin/python`；CUDA_VISIBLE_DEVICES 为空，OMP/MKL/OPENBLAS/NUMEXPR/VECLIB 线程上限均为 2，SKIP_ENV=1、AUTOGIT=0、AUTOGIT_PUSH=0。辅助进程先设置 nice=19、ionice idle，子命令 `nice -n 0` 继承 nice=19。stdout/stderr 直接写入新日志，捕获实际子进程返回码，避免管道掩盖错误。

```bash
cd /tmp/detr1_issue62
nice -n 0 bash rtdetr_vs_yolo26/run.sh score-ranking --pred D2/s42=outputs/dfine_weld/D2_s42/eval/best_predictions.json --pred D1/s42=outputs/dfine_weld/D1_s42/eval/best_predictions.json --pred R50/s42=outputs/rtdetr_vs_yolo26/A6_s42/eval/best_predictions.json --pred R50/s43=outputs/rtdetr_vs_yolo26/A6_s43/eval/best_predictions.json --pred R50/s44=outputs/rtdetr_vs_yolo26/A6_s44/eval/best_predictions.json --output /home/seu/Desktop/detr/outputs/dfine_weld/summary/score_ranking_best
```

完整环境、命令及时间见 `provenance/execution.json`。统计实际 RC=0，打印 SCORE_RANKING_DONE；墙钟 16.816840 秒，CPU user/system=15.242535/1.652026 秒，子进程最大 RSS 257236 KiB。运行前后 GPU compute apps 均为空。

## 验收

- 与 #57 原始逐 IoU 结果的 15 个 AP50 比例逐项满足严格绝对差 <1e-9；脚本内部 COCO 曲线核对也通过。
- CSV 为 11095 条数据行（另加表头）：(气孔1636+夹渣453+飞溅130)×5。issue 约9000行是估计；实际三输出文件 1335231 字节，仍低于2 MB。原日志 476 字节。
- TP/FP计数、CSV逐GT唯一键与匹配数一致；60个输入/指标/权重/锁/参考文件、原Git元数据、冻结数据和2146个执行克隆已有tracked文件前后SHA均一致。原训练根目录没有执行Git。#37健康logger仍存活。
- 没有产生新的训练/评估运行，按 issue 要求不运行 record_experiment.py inspect；核对记录为 provenance/validation.json，passed=true。
- 只读统计不改写原有模型指标文件；去掉某类FP后的AP是保留检测集合中的诊断量，不代表可直接获得的模型收益。共同GT排名仅描述五组均检对的子集；不作单seed/三seed的显著性解释。

## 文件

`score_ranking/score_ranking.md` 为完整九表；同目录 JSON 保存未舍入比例，gt_ranks.csv 保存逐GT排名。score_ranking.log 为原命令输出；provenance 为输入、执行、严格15项校验和源码SHA。

首次辅助预检因 git ls-files 默认转义中文路径而在统计启动前退出；旧助手/真实错误日志已保存在独立交付包。改为 NUL 分隔读取后一次正式统计成功，没有修改仓库源码或历史结果。

Issue：https://github.com/yybinaaa/detr1/issues/62

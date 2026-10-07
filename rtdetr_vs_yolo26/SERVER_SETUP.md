# SEU 服务器集成

代码位置：`/home/seu/Desktop/detr/rtdetr_vs_yolo26`。
GitHub 来源见 `UPSTREAM.json`，修补文件摘要见 `INTEGRATION.json`。
新增目录在服务器有独立的本地 Git 记录，`upstream-023c48f` 标签保存原始新增代码。
同步使用 GitHub API 获取并校验的文件；Git HTTPS fetch 在本地被连接重置。GitHub 修补提交使用原分支 `claude/yolo-detr-comparison-8ug0tc`。服务器的独立模块提交与 GitHub 仓库提交的 ID 分别记录。

## 复用资源

| 内容 | 路径 |
|---|---|
| 六类焊缝数据 | `/home/seu/Desktop/detr/data/weld_only` |
| DETR 环境 | `/home/seu/Desktop/detr/benchmarks/.venv` |
| YOLO 环境 | `/home/seu/Desktop/detr/benchmarks/weld_only/.venv_yolo` |
| RT-DETR 模型源码 | `/home/seu/Desktop/detr/rtdetr_pytorch` |
| 完整 COCO 权重 | `weights/` 和 YOLO 环境的 `assets/` |
| 新实验输出 | `/home/seu/Desktop/detr/outputs/rtdetr_vs_yolo26` |
| 本次验证报告 | `/home/seu/Desktop/detr/reports/rtdetr_vs_yolo26_setup` |

所有入口在 `/home/seu/Desktop/detr` 执行，`run.sh` 自动选择现有环境。

```bash
bash rtdetr_vs_yolo26/run.sh preflight
bash rtdetr_vs_yolo26/run.sh checks
bash rtdetr_vs_yolo26/run.sh split
bash rtdetr_vs_yolo26/run.sh selfcheck
bash rtdetr_vs_yolo26/download_weights.sh
bash rtdetr_vs_yolo26/run.sh plan --stage 1
```

单次训练与评估可使用：

```bash
bash rtdetr_vs_yolo26/run.sh train A1 --seed 42
bash rtdetr_vs_yolo26/run.sh evaluate A1 --seed 42
bash rtdetr_vs_yolo26/run.sh summarize
```

## 修补后的结果口径

- 总体与六类均输出 `ap50_95`、`ap50`、`ar100`、`ar50_100`；AR100 是 IoU 0.50:0.95 的平均召回，AR50_100 是 IoU 0.50 的召回，均采用 COCO `area=all,maxDets=100`。
- `recall_at_p90` 单独表示精确率不低于 0.9 时的召回，与 COCO AR 区分。
- JSON 的单次指标是 0～1；汇总 CSV/Markdown 是百分比。记录每个 seed 与跨 seed 均值、样本标准差、有效样本数，缺失不填零。
- `partial_gflops` 是卷积、矩阵乘与注意力乘加的算子计数；`gflops` 保留兼容别名，`total_gflops` 为 null。grid_sample、归一化及其他逐元素算子未纳入。
- 延迟记录 batch、精度、预热次数、测量次数、同步方法、均值、P95、FPS；区分模型执行、数据传输及含读图前后处理流程。
- 显存区分模型加载阶段和推理阶段、PyTorch allocated/reserved 峰值和 NVML 本进程采样峰值；NVML 采样峰值是下界，缺少 NVML 或使用 CPU 时写 null 和原因。
- 错误 seed、实验、数据、预训练权重或模型配置的断点会在写入运行文件前失败。恢复时保留有效 batch；显式延长轮次且 LR 降点尚未到达时才允许移动未来降点。
- 训练、预测、完整评估、导出、校准和构建均检查冻结数据的图片内容与标注哈希。
- 标注框使用容差内的一对一匹配，避免浮点排序误报；本服务器的 EXIF=0 已核对 PIL/OpenCV 解码逐像素一致，按未指定方向处理，实际旋转/镜像方向仍会拒绝。
- 训练在保存第一个断点前崩溃时，可用原命令（不加 `--resume`）直接重跑：只含本实验同一 seed 元数据、没有任何断点或结果的目录会被整体移入 `.aborted_<n>/` 后重新开始，不删除任何文件；目录里一旦有 checkpoint、metrics.jsonl、weights/、results.csv 等训练状态，仍必须用 `--resume` 或新目录。
- 每个运行和预测文件记录 `split_manifest_sha256`（冻结清单保留在服务器、不进 git），以及运行时实算的代码哈希 `code_sha256`；`INTEGRATION.json` 只记录版本标签和当前代码是否仍与其中的哈希一致。
- 新训练入口使用输出目录之外的 launcher 锁，并检查原训练器 `.run.lock`；YOLO 跨进程替换仍保留锁，活跃训练的元数据不会被第二个入口改写。
- TensorRT 构建与评估要求完整 ONNX FP32 指标核对通过，绑定 checkpoint、ONNX、预测、数据和指标文件；默认容差总体 `1e-3`（0.1 个百分点）、单类 `1e-2`（1 个百分点），可用 `--fp32-tolerance` / `--fp32-class-tolerance` 调整，上限 `2e-2`；每项实际差值都记入 `fp32_verification.json`。子集试跑不能授权构建。

## 训练协议

保留新增代码的实验设计：1280 输入、有效 batch 6、完整 COCO 初始化；RT-DETR 120 轮、YOLO 200 轮、关闭早停；主报告采用最后一轮 EMA，best 作为参考。这与既有 120 轮、20 轮无提升早停、最佳权重实验分别记录。

新代码的 GPU 训练、ONNX 和 TensorRT 的实际实测状态请以本次验证报告为准。CPU 自检及测试通过不代表量化引擎已实测。TensorRT/ONNX Runtime 是部署阶段依赖，分别使用 `QUANT_PYTHON` 或现有 YOLO 环境。

## 串行对比实验队列

`run_experiment_queue.py` 顺序执行 9 个 seed 42 配置，然后按 seed 42 的完整验证集 last-EMA AP50:95 选定 RT-DETR-R50/R18、YOLO26-l/x 的方案，增加 seed 43、44，共 17 次。YOLO26-n 仅为单种子规模参照；主表保留第二阶段选定的方案，并标明种子数量。

```bash
cd /home/seu/Desktop/detr
source benchmarks/weld_only/env.sh
benchmarks/.venv/bin/python -u rtdetr_vs_yolo26/run_experiment_queue.py \
  --batch-plan reports/rtdetr_vs_yolo26/batch_plan.json --check
# 正式运行省略 --check；继续已保存的队列加 --resume。
tail -f logs/rtdetr_vs_yolo26/queue.log
tail -f logs/rtdetr_vs_yolo26/A1_s42_training.log
```

每次训练完成后，队列检查实际检查点身份、完整轮数和实际批量，随后统一评估 last/best，再用真实 last EMA 权重独立实测 FP32 推理性能，最后更新结果汇总。任何步骤失败都会停止，保留检查点与日志。队列状态写入 `reports/rtdetr_vs_yolo26/queue_status.json`。

YOLO 比较入口固定梯度累积为 `6 / physical_batch`，保留原学习率与动量预热；显存不足时直接停止。YOLO 原生最后一个不足批量的 batch 保留，因此这里的有效 batch 6 是名义目标。实际批量、累积次数及显存写入逐轮资源记录。

真实权重性能报告为 `<run>/performance/last_fp32.json`；独立总表为 `outputs/rtdetr_vs_yolo26/summary/performance_summary.json` 和 `.csv`。固定 batch 1、FP32、20 次预热、100 次测量，关闭 TF32，记录纯模型前向及包含 CPU 预处理、H2D、前向、D2H、原图坐标后处理的管线；管线从内存中的已解码图片开始，不包含读盘和解码。记录 PyTorch allocated/reserved 与 NVML 本进程显存峰值。性能测量要求 GPU 没有其他计算进程。

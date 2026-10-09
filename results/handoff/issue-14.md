# issue #14 任务交接

评估结论：有路径修正建议并执行；GPU空闲，无重大异议。只诊断，未重训。

## 结论

两类结论中更接近训练所得检查点表现较差：本次BN重估未将seed44恢复到40%以上或seed43健康水平。BN影响需按实测增减如实列出，不能说完全没有BN影响，也不能把整个低分归为已修复的BN统计量问题。具体训练机制未由本任务证明。

三个检查点×三个变体共9次完整验证集评估，命令RC=0，耗时8.29分钟。418个受保护文件、原训练仓库HEAD/工作区、三环境及冻结数据核验通过；原诊断脚本SHA未变。

## 总体与重点类别指标

全部单位为%；AP50-95与AP50分开列出，delta为相对本检查点原FP32的AP50-95百分点变化。

| 检查点 | 变体 | AP50-95 | AP50 | delta | undercut AP50-95 | undercut AP50 | weld AP50-95 | weld AP50 | 秒 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 44 last | fp32 | 29.1258 | 62.2925 | +0.0000 | 46.7954 | 81.8519 | 44.7077 | 85.3816 | 47.1 |
| 44 last | fp16 | 29.1084 | 62.3027 | -0.0174 | 46.5513 | 81.7721 | 44.5967 | 85.2990 | 44.0 |
| 44 last | bn_recal | 31.4868 | 66.2513 | +2.3610 | 51.9928 | 90.1866 | 43.9332 | 88.1243 | 71.4 |
| 44 best | fp32 | 29.4700 | 61.0778 | +0.0000 | 46.2048 | 81.4321 | 46.9618 | 83.9117 | 46.7 |
| 44 best | fp16 | 29.4000 | 61.0451 | -0.0700 | 46.1779 | 81.3743 | 46.8529 | 83.8739 | 44.8 |
| 44 best | bn_recal | 31.2959 | 65.9929 | +1.8260 | 50.9580 | 90.6590 | 45.5724 | 87.9337 | 71.8 |
| 43 last | fp32 | 43.8258 | 67.5041 | +0.0000 | 82.8788 | 98.4689 | 82.6270 | 98.9591 | 47.4 |
| 43 last | fp16 | 43.8099 | 67.5164 | -0.0159 | 82.8437 | 98.4868 | 82.7393 | 98.9429 | 45.3 |
| 43 last | bn_recal | 41.3988 | 68.2429 | -2.4270 | 75.4579 | 96.8596 | 75.4038 | 99.1857 | 71.8 |

seed44 BN重估变化：last +2.3610、best +1.8260百分点；seed43健康对照 -2.4270百分点。

## step1 检查点统计

| 检查点 | inf/NaN值数 | inf/NaN张量数 | BN层数 | BN最大running_var | BN最大abs(running_mean) | abs(value)>1e4张量数 |
|---|---:|---:|---:|---:|---:|---:|
| 44 last | 0 | 0 | 178 | 6712.0 | 3072.0 | 0 |
| 44 best | 0 | 0 | 178 | 6804.0 | 2436.0 | 0 |
| 43 last | 0 | 0 | 178 | 6164.0 | 2314.0 | 0 |

没有存储inf/NaN不等于排除BN漂移；BN最大值本身也不是经过验证的异常阈值。因果判断依赖相同检查点的受控变体评估与seed43对照。原脚本以BN提升>2百分点作启发式判读，diagnosis.json/md保留该判读原字节；这不等同于已经恢复至健康水平。本报告同时报告幅度和剩余差距。

## 协议与限制

- 原检查点只读，BN重估在内存中进行，不写回last.pt/best.pt，不替换issue #13结果。
- 冻结训练1865张/验证349张，同一标注及图像；所有9次评估覆盖全部349张、六类，六类AP/AR宏平均与总体一致，原FP32逐一精确复现issue #13。
- 输入1280正方形letterbox，conf0.001、候选max_det300、batch1；COCO AP与AR使用maxDets100。AR100为IoU0.50:0.05:0.95，AR50_100为IoU0.50最大召回率，非固定置信度Recall。
- BN重估：冻结训练集200张，seed0、batch6、无增强、累计平均、无梯度，随后FP32推理；沿用历史脚本默认设置。不能推广为所有BN重估方法均无效。
- 原脚本best的native列读取results.csv末轮，而非best所在轮；该列不用于因果判断，源文件与原报告保留。
- best仍由同一验证集选出；本任务不评估独立测试集，不证明低分的具体训练机制。
- 整卡显存约每1秒采样，峰值观测下界为6026 MiB，包括桌面占用，非PyTorch或5ms NVML峰值。

## 实际执行

评估结论：有路径修正建议并执行。issue所写diagnostics/...包含斜杠，脚本直接按当前YOLO assets cwd解析，会找不到检查点；改为绝对RUN路径，实验参数及代码未变。

```bash
cd /tmp/detr1_issue14_20261009
export DETR_ROOT=/home/seu/Desktop/detr AUTOGIT=0 AUTOGIT_PUSH=0 PYTHONUNBUFFERED=1
bash rtdetr_vs_yolo26/run.sh diagnose-bn --checkpoints /home/seu/Desktop/detr/outputs/rtdetr_vs_yolo26/diagnostics/A4_b6_e300_s44:last /home/seu/Desktop/detr/outputs/rtdetr_vs_yolo26/diagnostics/A4_b6_e300_s44:best /home/seu/Desktop/detr/outputs/rtdetr_vs_yolo26/diagnostics/A4_b6_e300_s43:last --output outputs/rtdetr_vs_yolo26/diagnostics/yolo_bn_issue14
```

代码commit：`0e23f15bd26b11013ab9352b396ffbc3a58c5adc`。3个环境/split软链接指向原路径，仅.git/info/exclude忽略，不提交。99检查通过。命令完成RC0；无失败末30行。9次评估各自耗时见上表，命令和环境见provenance/verification.json。

## 结果位置

- [原诊断JSON](../yolo_diagnostics_2026-10-09/diagnosis.json)、[原诊断MD](../yolo_diagnostics_2026-10-09/diagnosis.md)：保留脚本输出字节。
- 每个检查点目录下有fp32/fp16/bn_recal_metrics.json，包含六类完整AP50-95/AP50/AR100/AR50_100。
- [来源核验](../yolo_diagnostics_2026-10-09/provenance/verification.json)、[9次运行记录](../yolo_diagnostics_2026-10-09/provenance/run_records.json)、[归档文件SHA](../yolo_diagnostics_2026-10-09/provenance/file_sha256.json)。
- 不上传权重、预测、数据、日志、环境或凭据；完整新日志仅本地交付。

## 原训练仓库保持

原HEAD为`daf048026372dd27d89f7eb9204411ed501c3ba7`，工作区及受保护字节保持；原3个本地提交不动，未pull/rebase/reset/checkout/push。

- `daf048026372dd27d89f7eb9204411ed501c3ba7` docs(quant): 回报v5引擎成功及评估失败
- `3c633e4e8b100bae97cd038649f5d131dd2c3f85` exp(quant): 归档量化汇总表
- `cb2e883595a4e260f8267b387399499e1e98e5ee` exp(quant): 归档 A2_s42 onnxruntime fp32 量化评估结果

## 发布清单

实际正常push提交哈希随后写在issue回报及本地publication.json，避免循环自引用。结果路径：`results/yolo_diagnostics_2026-10-09`。

- `CHANGELOG.md`
- `results/handoff/issue-14.md`
- `results/yolo_diagnostics_2026-10-09/A4_b6_e300_s43/last/bn_recal_metrics.json`
- `results/yolo_diagnostics_2026-10-09/A4_b6_e300_s43/last/fp16_metrics.json`
- `results/yolo_diagnostics_2026-10-09/A4_b6_e300_s43/last/fp32_metrics.json`
- `results/yolo_diagnostics_2026-10-09/A4_b6_e300_s44/best/bn_recal_metrics.json`
- `results/yolo_diagnostics_2026-10-09/A4_b6_e300_s44/best/fp16_metrics.json`
- `results/yolo_diagnostics_2026-10-09/A4_b6_e300_s44/best/fp32_metrics.json`
- `results/yolo_diagnostics_2026-10-09/A4_b6_e300_s44/last/bn_recal_metrics.json`
- `results/yolo_diagnostics_2026-10-09/A4_b6_e300_s44/last/fp16_metrics.json`
- `results/yolo_diagnostics_2026-10-09/A4_b6_e300_s44/last/fp32_metrics.json`
- `results/yolo_diagnostics_2026-10-09/README.md`
- `results/yolo_diagnostics_2026-10-09/diagnosis.json`
- `results/yolo_diagnostics_2026-10-09/diagnosis.md`
- `results/yolo_diagnostics_2026-10-09/provenance/file_sha256.json`
- `results/yolo_diagnostics_2026-10-09/provenance/run_records.json`
- `results/yolo_diagnostics_2026-10-09/provenance/verification.json`

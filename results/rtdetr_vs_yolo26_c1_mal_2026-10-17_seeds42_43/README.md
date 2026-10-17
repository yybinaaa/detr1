# C1（RT-DETR-R50 + MAL）seed 42、43 结果

用户于北京时间2026-10-17要求暂停后续训练，仅上传这两个已完成种子的结果。两组均完成120轮及best/last统一评估。此目录属于阶段性交付，issue #34尚未完成三种子实验；没有归档seed44结果，也未补跑三种子误差/IoU比较。

## 最佳权重正式评估

| Seed | 最佳轮次 | mAP50–95 | mAP50 | AR@100 | AR50@100 |
|---|---:|---:|---:|---:|---:|
| 42 | 65 | 50.4083% | 71.0233% | 63.0222% | 91.2815% |
| 43 | 82 | 49.9740% | 70.3205% | 62.3615% | 91.0417% |

## 文件与口径

- [overall.csv](overall.csv)：两个种子的best/last四行总体指标、AP75、1280面积口径AP_S、耗时和训练显存。
- [per_class.csv](per_class.csv)：两个种子、两种权重、六类共24行AP50–95、AP50、AR@100、AR50@100。数值以0–1比例保存。
- [training_vs_official.csv](training_vs_official.csv)：训练时best/last验证值与独立正式评估值并列，保留实际微小差异。best由训练曲线首次最大AP50–95选择，不据独立评估重新选轮次。
- [execution.json](execution.json)、[validation.json](validation.json)、[checkpoint_hashes.json](checkpoint_hashes.json)：实际命令、来源、验证、权重哈希与资源记录。模型权重和原始预测仍留在服务器。
- 完整单次产物位于 [seed42](../runs/rtdetr_vs_yolo26/C1_s42/) 和 [seed43](../runs/rtdetr_vs_yolo26/C1_s43/)，含配置、120轮曲线、运行报告及归档终端日志。

仅六类焊缝：overlap、porosity、slag、spatter、undercut、weld；1865训练/349验证。weld表示合格焊缝，undercut表示咬边。AR@100为IoU0.50:0.05:0.95的COCO平均召回率，AR50@100为IoU0.50；均使用maxDets100，非固定置信度Recall。推理候选conf0.001、每图最多300候选，再按COCO口径评估。

## 训练与来源

实际代码提交：`802aad62b0d7f01c01ae2fd5997756f675f324f1`。1280 stretch、官方增强、physical/effective batch6、AMP/EMA、120轮、第100轮降学习率；AdamW主学习率1e-4、骨干1e-5。相对A6仅将VFL分类损失替换为MAL gamma1.5。seed43从原完整COCO权重独立初始化；seed42从其自身第5轮完整断点恢复，原COCO来源与配置保持。初始权重SHA256为`dfaafa5a3d29958a360c35f1fad553a6f287bfae9967e8ee007e65cff21ddf45`。

seed42运行报告耗时仅覆盖恢复段，原段约700秒另列，不能把暂停等待时长计入GPU训练时间。显存为训练显存；整卡样本峰值与PyTorch allocated/reserved分别列出。本次没有额外运行推理延迟/FPS基准，不提供推测值。中断恢复会重建DataLoader workers，未验证与不中断训练逐位一致。

## 验证与范围

107项检查通过，MAL四项实际执行。两组120轮曲线连续、best首次最大轮次、last第120轮、四份正式评估与对应权重SHA和同349图验证集绑定均通过；六类指标宏平均与总体一致。213个执行文件、冻结数据完整内容指纹、原Git HEAD/index核验一致，未对原训练仓库执行Git命令。日志按仓库规则最多保留开头200行及最后5000行，原日志保留；测量JSON/JSONL按原字节归档。

只有两个完成种子，不替代原定三种子均值±样本标准差及有效提升判定。训练/验证划分和同验证集选best的限制保持。

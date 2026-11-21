# Issue #147：KDG18 与 SQ1-R18 两两预测融合及误差分解

评估结论：已按任务执行。两个命令只在 CPU 上读取已有 best 预测和指标，共核对 10 个运行。没有模型前向或正式 best/last 评估重跑。
执行源码为 main 的 5e4c643c1c72975a77efe508b9bdf803b5c99031。首次启动缺少未入库的冻结划分清单，融合在读取输入数据前退出。第二次使用字节一致的只读副本，清单 SHA256 为 87d1a8d99b37c8434e09c168067c674d17db9ab4c0488b6ac79f535d838d80a5。

## 验证与资源

- 18 项测试通过，其中 2 项 COCO 测试实际运行，0 跳过。验证集 349 张图，13 组融合各有 3 个变体。
- CPU：0,1,2,3,4,5,6,7,8,9,10,11,12,13,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31，排除 14 及同核逻辑 CPU 15，诊断为 nice 19，CUDA_VISIBLE_DEVICES 为空。
- 两两融合：3:41.90，最大 RSS 634196 KiB。
- 误差分解：0:27.90，最大 RSS 1274876 KiB。
- 10 份预测和 10 份指标首尾 SHA256 一致，划分和标注核对通过。原训练目录未运行 Git，非对象 Git 元数据首尾相同。#146 驱动和控制器前后 PID 均为 2071547, 2071548，#147 没有向它们发信号。
- 7 组 AP 由原生 ensemble-ap 核对，另 3 组 R18A 使用同一 COCO 口径对已有预测做独立核对。10 个 official_check.status 均为 ok。

## 各运行 AP50:95 与输入 SHA256

| 运行 | AP50:95 (%) | 核对 | best_predictions.json SHA256 |
|---|---:|---|---|
| R18A:42 | 49.64045508 | ok | `e1e1433123b2c0d473c69c18e3a4c326069b858e4fcc2cd88259a0db29375159` |
| R18A:43 | 49.78504720 | ok | `27d4b1ff33a5afbdbeafdde405e197ba859559d2d1732830905c1b310aa180fd` |
| R18A:44 | 49.49950763 | ok | `7584d78ac612ad474ead998c3eece09ea69dac3021bb5e13b2daa500e71f048d` |
| KDG18:42 | 50.97100451 | ok | `1494c370daa6ca132a7f35194b2ef3fb091777706e0b4dfd1fb64e78855e6f4a` |
| KDG18:43 | 50.23880722 | ok | `4220a520a9b55253531e660cffc9de2d9cc0e894fc13541dae7c033ded37a92b` |
| KDG18:44 | 50.52936403 | ok | `4f2efac0d516c522bafccc009875aaa97394d1fb26951c6a6f67ec5954323440` |
| SQ1-R18:42 | 50.24853153 | ok | `3b7413dfab4bbf9148617a181c28a09118729709838f6205d3d89c8ba3bafdfe` |
| SQ1-R18:43 | 49.79143412 | ok | `8423132b195d548098ecbbd2105ed5838aae73925930d75402595ccc9ec09f4d` |
| SQ1-R18:44 | 50.14339095 | ok | `1979e9cd613fdfa1bc4b09be0ae3b901dde6d470ad6e7cc4ed0cc98ae161a57b` |
| KDG18-SQ1:42 | 50.52344853 | ok | `05b5e27b13d169e8c13027372de504ad86982270c8fa75e6e691a21eac64c7f5` |

[指标 SHA256、COCO 核对与原始精度统计](issue-147.evidence.json)

## 融合结果

| 组 | X | Y | X AP | Y AP | wbf（增益） | box_avg（增益） | box_avg_r（增益） |
|---|---|---|---|---|---|---|---|
| KDs42+KDs43（对照） | KDG18:42 | KDG18:43 | 50.97 | 50.24 | 50.10（-0.87） | 50.89（-0.08） | 50.30（-0.67） |
| KDs42+KDs44（对照） | KDG18:42 | KDG18:44 | 50.97 | 50.53 | 50.40（-0.57） | 50.88（-0.09） | 50.64（-0.33） |
| KDs43+KDs44（对照） | KDG18:43 | KDG18:44 | 50.24 | 50.53 | 49.48（-1.05） | 50.31（-0.22） | 50.66（+0.13） |
| SQs42+SQs43 | SQ1-R18:42 | SQ1-R18:43 | 50.25 | 49.79 | 50.66（+0.41） | 50.34（+0.09） | 49.94（-0.31） |
| SQs42+SQs44 | SQ1-R18:42 | SQ1-R18:44 | 50.25 | 50.14 | 50.76（+0.51） | 50.33（+0.08） | 50.20（-0.05） |
| SQs43+SQs44 | SQ1-R18:43 | SQ1-R18:44 | 49.79 | 50.14 | 50.55（+0.40） | 49.99（-0.15） | 50.29（+0.15） |
| KD+SQ_s42 | KDG18:42 | SQ1-R18:42 | 50.97 | 50.25 | 50.98（+0.01） | 50.98（+0.01） | 50.27（-0.70） |
| KD+SQ_s43 | KDG18:43 | SQ1-R18:43 | 50.24 | 49.79 | 50.12（-0.12） | 50.35（+0.11） | 49.97（-0.27） |
| KD+SQ_s44 | KDG18:44 | SQ1-R18:44 | 50.53 | 50.14 | 50.36（-0.17） | 50.70（+0.17） | 50.31（-0.22） |
| KD42+SQ43 | KDG18:42 | SQ1-R18:43 | 50.97 | 49.79 | 51.01（+0.04） | 51.11（+0.14） | 49.95（-1.02） |
| KD43+SQ44 | KDG18:43 | SQ1-R18:44 | 50.24 | 50.14 | 50.32（+0.08） | 50.20（-0.04） | 50.19（-0.05） |
| KD44+SQ42 | KDG18:44 | SQ1-R18:42 | 50.53 | 50.25 | 50.66（+0.13） | 50.65（+0.12） | 50.31（-0.22） |
| KD+KDSQ_s42 | KDG18:42 | KDG18-SQ1:42 | 50.97 | 50.52 | 50.61（-0.36） | 51.03（+0.06） | 50.74（-0.23） |

对照组：KDs42+KDs43、KDs42+KDs44、KDs43+KDs44；各变体对照增益的最大值：wbf -0.57，box_avg -0.08，box_avg_r +0.13。

| 组 | wbf 超出对照 | box_avg 超出对照 | box_avg_r 超出对照 |
|---|---|---|---|
| SQs42+SQs43 | +0.98 | +0.17 | -0.44 |
| SQs42+SQs44 | +1.08 | +0.16 | -0.19 |
| SQs43+SQs44 | +0.97 | -0.07 | +0.02 |
| KD+SQ_s42 | +0.58 | +0.09 | -0.83 |
| KD+SQ_s43 | +0.45 | +0.19 | -0.40 |
| KD+SQ_s44 | +0.40 | +0.25 | -0.35 |
| KD42+SQ43 | +0.61 | +0.22 | -1.15 |
| KD43+SQ44 | +0.65 | +0.04 | -0.18 |
| KD44+SQ42 | +0.70 | +0.20 | -0.35 |
| KD+KDSQ_s42 | +0.21 | +0.14 | -0.37 |

同种子 KD+SQ 的 WBF 增益依 seed 42/43/44 为 +0.008698、-0.120800、-0.172585 个百分点，均值 -0.094895。种子对照最大增益 R=-0.568948，E=+0.474052 个百分点。这里仅回报预定算式的结果。

[原生融合报告](../rtdetr_vs_yolo26_ensemble_ap_kd_sq_2026-11-21/ensemble_ap.md)

## 按类别的误差变化

[各组原生误差类型表、样本标准差和拼图](../rtdetr_vs_yolo26_kd_sq_errors_2026-11-21/error_breakdown.md)

每格为 KDG18 / SQ1-R18 各自相对 R18A 的三种子平均个数变化。前四列按 GT 归类，背景误检按预测归类。各运行取各自的 F1 最佳阈值。

| 类别 | 完全没框 | 低分 | 定位 | 错类 | 背景误检 |
|---|---:|---:|---:|---:|---:|
| overlap | -0.67 / +0.67 | +6.67 / +2.67 | +0.00 / +0.67 | +0.00 / +0.00 | -4.00 / +0.33 |
| porosity | -0.33 / -4.00 | -24.33 / -8.67 | +24.00 / -3.67 | +0.00 / +0.00 | -19.67 / +15.67 |
| slag | -1.00 / -2.00 | +1.67 / +5.67 | -4.00 / -2.33 | +0.00 / +0.00 | -7.00 / -4.00 |
| spatter | -2.00 / -0.33 | -5.00 / -6.00 | -1.67 / +0.00 | +0.00 / +0.00 | -8.00 / -4.33 |
| undercut | +0.00 / +0.00 | -0.67 / -1.00 | +0.00 / +0.00 | +0.00 / +0.00 | +0.00 / +0.00 |
| weld | +0.00 / +0.00 | +0.33 / +0.00 | +0.00 / +0.00 | +0.00 / +0.00 | -1.33 / -0.33 |

## 实际命令

在临时克隆中运行，使用服务器现有 venv、只读冻结划分和新输出目录。两步诊断均使用一小时超时。

~~~bash
export DETR_ROOT=/home/seu/Desktop/detr AUTOGIT=0 AUTOGIT_PUSH=0 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 CUDA_VISIBLE_DEVICES=
PY=$DETR_ROOT/benchmarks/.venv/bin/python
CPUS=0,1,2,3,4,5,6,7,8,9,10,11,12,13,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31
OUT_E=/home/seu/Desktop/detr/outputs/rtdetr_vs_yolo26/ensemble_ap_kd_sq_20261121_103500
OUT_B=/home/seu/Desktop/detr/outputs/rtdetr_vs_yolo26/summary/error_breakdown_kd_sq_20261121_103500
( cd rtdetr_vs_yolo26 && taskset -c "$CPUS" nice -n 19 "$PY" -m unittest -v tests.test_ensemble_ap tests.test_error_breakdown )
/usr/bin/time -v timeout --kill-after=15s 1h taskset -c "$CPUS" nice -n 19 bash rtdetr_vs_yolo26/run.sh ensemble-ap \
  --pair KDs42+KDs43=KDG18:42+KDG18:43 --pair KDs42+KDs44=KDG18:42+KDG18:44 --pair KDs43+KDs44=KDG18:43+KDG18:44 \
  --control KDs42+KDs43 --control KDs42+KDs44 --control KDs43+KDs44 \
  --pair SQs42+SQs43=SQ1-R18:42+SQ1-R18:43 --pair SQs42+SQs44=SQ1-R18:42+SQ1-R18:44 --pair SQs43+SQs44=SQ1-R18:43+SQ1-R18:44 \
  --pair KD+SQ_s42=KDG18:42+SQ1-R18:42 --pair KD+SQ_s43=KDG18:43+SQ1-R18:43 --pair KD+SQ_s44=KDG18:44+SQ1-R18:44 \
  --pair KD42+SQ43=KDG18:42+SQ1-R18:43 --pair KD43+SQ44=KDG18:43+SQ1-R18:44 --pair KD44+SQ42=KDG18:44+SQ1-R18:42 \
  --pair KD+KDSQ_s42=KDG18:42+KDG18-SQ1:42 --variants wbf box_avg box_avg_r --weights best --output "$OUT_E"
/usr/bin/time -v timeout --kill-after=15s 1h taskset -c "$CPUS" nice -n 19 bash rtdetr_vs_yolo26/run.sh error-breakdown \
  --pred R18A/s42=R18A:42 --pred R18A/s43=R18A:43 --pred R18A/s44=R18A:44 \
  --pred KDG18/s42=KDG18:42 --pred KDG18/s43=KDG18:43 --pred KDG18/s44=KDG18:44 \
  --pred SQ1-R18/s42=SQ1-R18:42 --pred SQ1-R18/s43=SQ1-R18:43 --pred SQ1-R18/s44=SQ1-R18:44 \
  --pred KDG18-SQ1/s42=KDG18-SQ1:42 --weights best --tile-classes spatter --tile-max 32 --tile-tp 8 --output "$OUT_B"
~~~

## 归档

- 融合：results/rtdetr_vs_yolo26_ensemble_ap_kd_sq_2026-11-21，归档提交 4c8a8e33bf2a5883cbe66f4b7ea3a3728a093131。
- 误差分解：results/rtdetr_vs_yolo26_kd_sq_errors_2026-11-21，归档提交 32504540bb6ca7a6d6a9484e2426cadfce7ec8f7。原生统计表和 8 张拼图均已归档。
- 归档提交不含原始预测、权重或源码改动。此任务仅对已有预测做诊断，没有新增训练运行可登记。

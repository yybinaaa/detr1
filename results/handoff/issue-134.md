# Issue #134：U1 两两预测融合执行回报

评估结论：已按更新后的任务直接执行。Claude在评论6936442281选择按来源最高分计分，#135已合并；同源0.8/0.6且另一来源为空的预期明确为0.4。执行侧未更改源码、配方或阈值。

冻结执行代码：`9bef52fe624648fab2501351d5eb22f066e56e40`。仅对既有best预测作CPU融合诊断，没有训练、模型前向或正式best/last推理重跑。各运行自身AP是对既有预测的COCO口径核对。

## 运行与核验

14项原生测试RC0，2项CocoTests实际运行，0跳过；测试墙钟0.164441577秒。融合原生命令RC0，出现ENSEMBLE_AP_DONE；349图、8运行、10对、每对5种变体齐全。

命令墙钟248.022483467秒（含包装和控制器轮询粒度），结果自报247.4秒；/usr/bin/time -v Maximum resident set size为695460 kbytes。CPUS=`0-13,16-31`，排除CPU14及同核15，原生Python快照nice19、1线程。

调用环境OMP/MKL/OPENBLAS/NUMEXPR/VECLIB设1，CUDA_VISIBLE_DEVICES为空。原生run.sh source的env.sh把OMP/MKL设回4；Python进程快照实际仍1线程，另外三项保持1，CUDA为空。入口及环境未改动；覆盖调用上限的事实如实报告，没有因此重跑。

861个保护文件的dev/ino/size/mtime_ns/nlink首尾一致，16输入预测/指标完整SHA、split和标注SHA核验通过。原目录26个非objects Git元数据文件集合及SHA一致，未在原目录执行Git。源克隆干净，执行码未变，进程退出且锁释放，核验时GPU无计算进程。

此CPU诊断没有新训练run，训练档案recorder inspect/catalog不适用；采用本任务的official_check与融合文件完整性核验，不生成训练complete记录。

## 八组自身AP与正式指标核对

| 运行 | AP50:95 % | status | max_abs_diff |
|---|---:|---|---:|
| A6:42 | 49.71357677 | ok | 0.0 |
| A6:43 | 50.16740135 | ok | 0.0 |
| A6:44 | 50.22035755 | ok | 0.0 |
| SQ1:42 | 50.66049388 | ok | 0.0 |
| SQ9:42 | 50.30310964 | ok | 0.0 |
| SQ9-ClsOnly:42 | 50.32779841 | ok | 0.0 |
| SQ9-OwnE:42 | 50.20512474 | ok | 0.0 |
| V3K:42 | 50.62877279 | ok | 0.0 |

## 预测文件SHA256

| 运行 | best_predictions.json SHA256 |
|---|---|
| A6:42 | `c98c8f2ae89b16c986fc03aedad4f4d80997c5cf3f107cf8133cee08156f22e9` |
| A6:43 | `b7e22bc8ecb4fc1ac8fb0358125302d905c75cb08d46a8267dd7a8ca466df27d` |
| A6:44 | `e0482fc78f783cd146c301b49c4c43eac74d01ef4f39b375923cf0e4f06bdbb1` |
| SQ1:42 | `413487ad48e017db2e30da49a096266cf1c790f2138f8c984ca01c164864c414` |
| SQ9:42 | `983d49044a4f6494b02759dd30004c6d6240ed04b58a5e7af0ff9338f0849309` |
| SQ9-ClsOnly:42 | `723754332912c4e0cc97f33dc1a880501718a82903213bada90e78fabe80ed4d` |
| SQ9-OwnE:42 | `02cae82e467a494e465b8c7133ec930b0356765e212106d8bbd604869e93e6a0` |
| V3K:42 | `2a91bf48d7cb2a682a4c53603c53175a6b1a39b966993c0be02d8841f1f6699b` |

## AP50:95 与增益（百分点）

| 组 | X | Y | X AP | Y AP | wbf（增益） | score_avg（增益） | score_avg_r（增益） | box_avg（增益） | box_avg_r（增益） |
|---|---|---|---|---|---|---|---|---|---|
| A6s42+A6s43（对照） | A6:42 | A6:43 | 49.71 | 50.17 | 50.65（+0.49） | 46.87（-3.29） | 46.52（-3.65） | 49.88（-0.29） | 50.06（-0.11） |
| A6s42+A6s44（对照） | A6:42 | A6:44 | 49.71 | 50.22 | 50.76（+0.54） | 47.15（-3.07） | 47.41（-2.81） | 49.93（-0.29） | 50.13（-0.09） |
| A6s43+A6s44（对照） | A6:43 | A6:44 | 50.17 | 50.22 | 50.81（+0.58） | 47.55（-2.67） | 48.33（-1.89） | 50.39（+0.17） | 50.40（+0.18） |
| SQ1+SQ9 | SQ1:42 | SQ9:42 | 50.66 | 50.30 | 51.03（+0.37） | 46.60（-4.06） | 48.45（-2.21） | 50.70（+0.04） | 50.33（-0.33） |
| SQ1+ClsOnly | SQ1:42 | SQ9-ClsOnly:42 | 50.66 | 50.33 | 50.87（+0.21） | 45.63（-5.03） | 47.78（-2.88） | 50.88（+0.22） | 50.63（-0.03） |
| SQ1+OwnE | SQ1:42 | SQ9-OwnE:42 | 50.66 | 50.21 | 50.85（+0.19） | 46.85（-3.81） | 48.04（-2.62） | 50.71（+0.04） | 50.08（-0.58） |
| SQ1+A6s42 | SQ1:42 | A6:42 | 50.66 | 49.71 | 50.96（+0.30） | 46.11（-4.55） | 46.99（-3.67） | 50.87（+0.21） | 50.09（-0.57） |
| SQ1+A6s43 | SQ1:42 | A6:43 | 50.66 | 50.17 | 51.07（+0.41） | 47.53（-3.13） | 48.82（-1.84） | 50.77（+0.11） | 50.22（-0.44） |
| SQ1+A6s44 | SQ1:42 | A6:44 | 50.66 | 50.22 | 51.32（+0.66） | 47.73（-2.93） | 49.53（-1.13） | 51.01（+0.35） | 50.52（-0.15） |
| SQ1+V3K | SQ1:42 | V3K:42 | 50.66 | 50.63 | 51.40（+0.74） | 48.07（-2.59） | 48.98（-1.68） | 50.93（+0.27） | 50.56（-0.10） |

对照组：A6s42+A6s43、A6s42+A6s44、A6s43+A6s44；各变体对照增益的最大值：wbf +0.58，score_avg -2.67，score_avg_r -1.89，box_avg +0.17，box_avg_r +0.18。

| 组 | wbf 超出对照 | score_avg 超出对照 | score_avg_r 超出对照 | box_avg 超出对照 | box_avg_r 超出对照 |
|---|---|---|---|---|---|
| SQ1+SQ9 | -0.21 | -1.40 | -0.32 | -0.13 | -0.51 |
| SQ1+ClsOnly | -0.37 | -2.37 | -0.99 | +0.05 | -0.22 |
| SQ1+OwnE | -0.40 | -1.14 | -0.73 | -0.13 | -0.76 |
| SQ1+A6s42 | -0.28 | -1.88 | -1.78 | +0.04 | -0.75 |
| SQ1+A6s43 | -0.17 | -0.46 | +0.05 | -0.06 | -0.63 |
| SQ1+A6s44 | +0.08 | -0.26 | +0.76 | +0.18 | -0.33 |
| SQ1+V3K | +0.16 | +0.08 | +0.21 | +0.09 | -0.28 |

主判据算术事实：G(SQ1+SQ9,wbf)=+0.374093863 pp，R(wbf)=+0.584955523 pp，E=-0.210861660 pp。科学判读、台账及下一步方案由Claude负责。

## 实际命令

独立执行克隆，既有venv；DETR_ROOT、AUTOGIT=0、AUTOGIT_PUSH=0及调用环境按任务设置。

```bash
CPUS=0,1,2,3,4,5,6,7,8,9,10,11,12,13,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 CUDA_VISIBLE_DEVICES=
( cd rtdetr_vs_yolo26 && taskset -c "$CPUS" nice -n 19 "$DETR_ROOT/benchmarks/.venv/bin/python" -m unittest -v tests.test_ensemble_ap )
/usr/bin/time -v taskset -c 0,1,2,3,4,5,6,7,8,9,10,11,12,13,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31 nice -n 19 bash rtdetr_vs_yolo26/run.sh ensemble-ap --pair A6s42+A6s43=A6:42+A6:43 --pair A6s42+A6s44=A6:42+A6:44 --pair A6s43+A6s44=A6:43+A6:44 --pair SQ1+SQ9=SQ1:42+SQ9:42 --pair SQ1+ClsOnly=SQ1:42+SQ9-ClsOnly:42 --pair SQ1+OwnE=SQ1:42+SQ9-OwnE:42 --pair SQ1+A6s42=SQ1:42+A6:42 --pair SQ1+A6s43=SQ1:42+A6:43 --pair SQ1+A6s44=SQ1:42+A6:44 --pair SQ1+V3K=SQ1:42+V3K:42 --control A6s42+A6s43 --control A6s42+A6s44 --control A6s43+A6s44 --weights best --output /home/seu/Desktop/detr/outputs/rtdetr_vs_yolo26/ensemble_ap_20261117_111116
```

独立发布克隆用原生autogit，AUTOGIT=1、AUTOGIT_PUSH=0：

```bash
python3 scripts/autogit.py publish --dest results/rtdetr_vs_yolo26_ensemble_ap_2026-11-17 --source /home/seu/Desktop/detr/outputs/rtdetr_vs_yolo26/ensemble_ap_20261117_111116 --message 'exp(results): 归档 SQ1 与 SQ9 等两两预测融合后的 AP（U1）'
```

## 归档与提交

结果提交：`bcd6cb266d87e3d6ee9ce5fb12330da44051a9cb`。归档目录：`results/rtdetr_vs_yolo26_ensemble_ap_2026-11-17`。git show --stat已核对，结果提交只有ensemble_ap.json、ensemble_ap.md、autogit_manifest.json；不含权重、预测、数据、环境。manifest.code_commit为执行源码，与归档和回报提交分别记录。

[完整原生Markdown](https://github.com/yybinaaa/detr1/blob/bcd6cb266d87e3d6ee9ce5fb12330da44051a9cb/results/rtdetr_vs_yolo26_ensemble_ap_2026-11-17/ensemble_ap.md)

| 文件 | SHA256 |
|---|---|
| ensemble_ap.json | `76b88682ff1f41930f33bef384f83aba7bb1f84f43a3fb35094e3e5924c23609` |
| ensemble_ap.md | `fbb9e1f5fe2e4bd7a181e389149f68dfab0052aeb44b9af77da56d66d0278bf2` |
| autogit_manifest.json | `1f71db67b30fbc826d18ec64d76046e17261b98eb9afd712cf576f65227c7d9a` |

测试日志SHA256：`709b4710f6b55efc3ea7d01c0c3be0ea49bb95a53bd56a051538612cb6bf47d9`。完整原生日志SHA256：`e2231cae5ec8da49badebdd60c58c288eac483e891487483bb108ac998c5743e`。运维回执留执行侧，不发布机器连接或进程身份。

异常：首次HTTPS fetch因交互凭据缺失RC128，实验未启动；沿用既有GitHub SSH通道成功获取冻结代码。原生env.sh覆盖OMP/MKL调用上限的差异已单列。没有改源码/安装环境或挑选另一轮运行；两次前向融合仅为该诊断参考，不代表单模型部署性能。

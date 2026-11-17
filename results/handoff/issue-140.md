# Issue #140：SQ1高分误检核查材料执行回报

评估结论：有建议但已执行。PR #139已合并，冻结执行源码为b03968709d703aa3dab48d9a1507fd6d4247d7dd。只读SQ1/s42已有best预测、验证标注与图像；未训练、未重跑正式评估、未改标注或划分。

## 原生检查与执行

test_fp_review五项真实通过，test_render实际运行、0跳过；相关test_error_breakdown四项真实通过、0跳过，编译及bash语法检查通过。同一冻结源码的这些成功测试未因补齐忽略清单而重跑。

首次原生调用因新克隆未包含服务器本地冻结split_manifest.json，真实RC1，0.113989914秒且未创建输出目录。随后逐字节复制既有冻结清单到执行克隆的被忽略split目录，SHA256为87d1a8d99b37c8434e09c168067c674d17db9ab4c0488b6ac79f535d838d80a5；未执行run.sh split、未生成新划分。旧失败日志/退出回执保留，新审计尝试中原生verify_split和完整生成通过。

首次取源曾超时，仅恢复失败取源；未重复执行已成功的测试或诊断。运行器、运行日志与原生产物在独立新目录保留。

## 原生命令与资源

实际CPU亲和性：0,1,2,3,4,5,6,7,8,9,10,11,12,13,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31；排除CPU14及同核CPU15。现有env.sh加载后将OMP/MKL/OPENBLAS/NUMEXPR/VECLIB线程上限设1、CUDA_VISIBLE_DEVICES清空、AUTOGIT=0 AUTOGIT_PUSH=0，使用nice19。

~~~bash
(cd <冻结执行克隆>/rtdetr_vs_yolo26 && $PY -m unittest -v tests.test_fp_review)
(cd <冻结执行克隆>/rtdetr_vs_yolo26 && $PY -m unittest -v tests.test_error_breakdown)
taskset -c 0,1,2,3,4,5,6,7,8,9,10,11,12,13,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31 nice -n 19 bash rtdetr_vs_yolo26/run.sh fp-review --pred SQ1=SQ1:42 --classes spatter slag porosity --conf 0.5 --max 96 --weights best --output /home/seu/Desktop/detr/outputs/rtdetr_vs_yolo26/fp_review_20261117_233249
~~~

成功原生命令真实RC0，FP_REVIEW_DONE已验证；外层/usr/bin/time采集峰值RSS。墙钟28.975242秒，Maximum resident set size 636592 kbytes。首次失败耗时单列，不混作成功生成时间。

SQ1 best预测SHA256：413487ad48e017db2e30da49a096266cf1c790f2138f8c984ca01c164864c414；验证标注SHA256：d0d14670a74b0e5f8b3e63bc00acc8a37f6275c1ba706734f557c6641e5a11d9；349张验证图。

## 三类核查材料

| 类别 | conf≥0.5误检总数 | 编号小图数 | PNG路径 | 文件字节数 | 像素尺寸 |
|---|---:|---:|---|---:|---|
|spatter|69|69|results/rtdetr_vs_yolo26_fp_review_2026-11-17/tiles/SQ1/spatter_fp.png|2958758|1560×3480|
|slag|201|96|results/rtdetr_vs_yolo26_fp_review_2026-11-17/tiles/SQ1/slag_fp.png|4450998|1560×4640|
|porosity|624|96|results/rtdetr_vs_yolo26_fp_review_2026-11-17/tiles/SQ1/porosity_fp.png|4022782|1560×4640|

原生spatter误差标签计数：{"loc": 28, "bg": 35, "grouped": 4, "dup": 2}。

原生slag误差标签计数：{"loc": 73, "bg": 124, "grouped": 2, "dup": 2}。

原生porosity误差标签计数：{"loc": 454, "grouped": 13, "bg": 149, "dup": 8}。

每类一张256色PNG拼图，上表编号小图数与PNG文件张数区分。全部文件小于20MiB，没有autogit跳过或减半重跑。气孔/夹渣若总数超过96，只展示最高分前96个，不能把样本归类比例直接外推为全部误检比例。

飞溅与既有69个误检（dup2/grouped4/loc28/bg35）的逐项一致性：True。CSV共261行，review与note全部为空；分类留给Claude和用户复核。

## 完整性与解释边界

原生六个文件及原生autogit_manifest已逐字节核对，没有权重、原始预测、数据集或整张原图文件。17149个既有outputs/weights/data/split文件stat、26个原Git元数据的集合/stat/SHA，以及三项输入SHA首尾一致；原目录未执行任何Git。冻结源码与操作器保护通过。

这是既有预测的核查材料生成任务，没有新训练或正式评估运行，不伪造训练recorder记录或新的AP；任务事实核对见同目录issue-140-validation.json，passed=true。

A/B是人工复核标签，当前未填写、未计算其占比，也未判定漏标。后续A/B占比仅描述指定conf和抽样范围内的核查结果，不能直接等同为AP损失百分比或提升幅度。研究判读、论文措辞和是否进一步核查由Claude及用户决定。

执行SOURCE：b03968709d703aa3dab48d9a1507fd6d4247d7dd；原生结果归档提交：d8d3756dcaab223db94ddac970aba6ff0a74fa8b；归档目录：results/rtdetr_vs_yolo26_fp_review_2026-11-17。发布HEAD由完成回报另列，与执行代码版本区分。

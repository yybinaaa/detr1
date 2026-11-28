# #165 QAT18 三组九运行执行回报

按修订 #169/#170 执行；运行代码 87a0819ae2585b016dab96cb9e854a09f1be8603。每组固定3000次成功更新，端点 step_003000.pth EMA。18项QAT实机测试无跳过，三组冒烟与KS部署链已通过；初次控制指纹抄录被守卫拒绝并保留，仅修正执行层后继续。最终索引首轮控制回执重名导致执行器RC2，生成命令退出码未观测；原件与日志保留，幂等CPU复核RC0且catalog字节不变，已有成功数据检查复用。原r2 failed ORT原件保留，按#170对QAT导出记录skipped及原因，实际核对导出和显式Q/DQ引擎哈希。

所有评估均349张验证图；AP显示乘100，原始JSON为0–1。执行事实如下，科研判读交Claude。

| 运行 | 第0步INT8 | 第1500步INT8 | 第3000步INT8 | 第0步关闭量化 | 第3000步关闭量化 | PyTorch custom | TRT INT8 |
|---|---:|---:|---:|---:|---:|---:|---:|
| QAT18-KS_s42 | 50.752726 | 50.642342 | 50.358282 | 50.966508 | 50.542801 | 50.463470 | 50.373736 |
| QAT18-K_s42 | 50.737263 | 50.326643 | 50.223325 | 50.973028 | 50.327286 | 50.183818 | 49.992055 |
| QAT18-RT_s42 | 49.251560 | 49.458721 | 49.282898 | 49.631364 | 49.374784 | 49.272630 | 48.977115 |
| QAT18-KS_s43 | 49.837230 | 49.881312 | 49.834468 | 50.236918 | 49.856155 | 49.655681 | 49.821272 |
| QAT18-K_s43 | 49.877173 | 49.573921 | 49.444501 | 50.236628 | 49.773926 | 49.425335 | 49.393137 |
| QAT18-RT_s43 | 49.797821 | 49.391061 | 48.549085 | 49.745646 | 48.324723 | 48.495289 | 48.342960 |
| QAT18-KS_s44 | 50.510354 | 50.502535 | 50.362244 | 50.524151 | 50.289544 | 50.340170 | 50.246681 |
| QAT18-K_s44 | 50.565016 | 50.234866 | 49.850823 | 50.525606 | 49.844847 | 49.851122 | 49.750814 |
| QAT18-RT_s44 | 49.311815 | 49.458539 | 48.771485 | 49.492118 | 48.675726 | 48.865532 | 48.594407 |

| 运行 | 训练秒 | AMP跳过 | peak_allocated_mib | 引擎MiB | INT8层/总层 | 结果提交 |
|---|---:|---:|---:|---:|---:|---|
| QAT18-KS_s42 | 913.066 | 10 | 11440.023 | 34.187473 | 181/364 | [8018f0f](https://github.com/yybinaaa/detr1/commit/8018f0f3a6f6a197f69ee929220fc8ed1f60288a) |
| QAT18-K_s42 | 695.708 | 9 | 9399.010 | 33.637333 | 179/364 | [a7f88fa](https://github.com/yybinaaa/detr1/commit/a7f88faefaef7fbcd42904ad434a4cc4ce7efa0f) |
| QAT18-RT_s42 | 1205.235 | 9 | 12679.264 | 33.956516 | 181/364 | [d318e52](https://github.com/yybinaaa/detr1/commit/d318e52b5da4df139e19aeded7834ee309857cd6) |
| QAT18-KS_s43 | 913.592 | 10 | 11440.021 | 33.697193 | 181/364 | [42da2dd](https://github.com/yybinaaa/detr1/commit/42da2dd95ea501286e8cfe05820363de26416d2f) |
| QAT18-K_s43 | 695.017 | 9 | 9399.012 | 33.975529 | 181/364 | [bbbd073](https://github.com/yybinaaa/detr1/commit/bbbd07384a90d2d03747b673a705b5f09cfa3032) |
| QAT18-RT_s43 | 1206.572 | 9 | 12679.266 | 33.813129 | 181/364 | [6e870c4](https://github.com/yybinaaa/detr1/commit/6e870c412afd25bfacb622bf45cb0109d261c7f3) |
| QAT18-KS_s44 | 916.256 | 9 | 11437.361 | 33.748501 | 181/364 | [b97083e](https://github.com/yybinaaa/detr1/commit/b97083ec11013c13972257ea8e93d6613663572e) |
| QAT18-K_s44 | 696.303 | 9 | 9390.599 | 33.665379 | 181/364 | [46eff71](https://github.com/yybinaaa/detr1/commit/46eff7169d8f797813011b3508c9a637e23069ad) |
| QAT18-RT_s44 | 1205.456 | 9 | 12679.500 | 33.737568 | 181/364 | [8193979](https://github.com/yybinaaa/detr1/commit/8193979b5cd2d122ed22e5d254b7f397327af665) |

九运行五步命令 train → evaluate → export → engine → quant-eval tensorrt int8 均原生RC0；第0步对同起点PTQ的停止门通过，未出现NaN，AMP跳过均≤100。引擎全部explicit_qdq、没有校准器；未按验证结果挑步骤或补跑best/last。步骤评估与重载custom评估原值分别保留。

实际输出前缀 outputs/rtdetr_vs_yolo26/qat169_formal_r1/<EXP>_s<seed> 已由#165修订评论确认；入口只隔离HERE/LOGS两行，科学Python不改，native命令CPU排除14/15、线程上限1、nice19。原训练目录无Git、包不变；原生autogit.collect/copy_file/commit在独立发布克隆只提交本任务小文件，权重/预测/ONNX/engine留服务器。

每运行原生inspect已提交 research_index/records/<EXP>_s<seed>.json，状态partial且errors为空：当前recorder用逐轮metrics及best/last判断完整性，QAT固定更新预算只有custom端点；按issue允许如实保留，没有伪造缺失证明。全九后原生catalog实际RC0，全库无invalid；counts={"complete": 128, "partial": 32}，records=160。九条QAT均被收录；没有改写既有原始档案或单运行记录。

原smoke70件及新增部署6件、既有输入/历史和各完成正式运行全文件stat/SHA持续保护；全队结束后再次核全部冻结数据字节指纹。原始执行/退出/发布回执与哈希保留在执行控制目录；本回报不对性能作最终科研解释。

# #194 · 逐图对比度归一化

CPU 测试 13 项通过，服务器墙钟耗时 6.44 小时。
复核 730 项既有输入。artifact_manifest.json 给出结果和服务器二进制的 SHA-256。

## FP32 门槛


| 模型 | 种子 | 最大相对误差 | 原图 ORT val AP | 改写后 ORT val AP | AP 差（百分点） | 状态 |
| --- | --- | --- | --- | --- | --- | --- |
| NEU-KDG18 | 42 | 1.75e-05 | 49.1473 | 49.1335 | -0.0139 | 通过 |
| NEU-R18A | 42 | 2.68e-05 | 46.8168 | 46.8222 | 0.0054 | 通过 |

NEU-KDG18 seed 42 的 stemnorm-iib 冒烟引擎已建成。完整 TensorRT 层类型和张量数据格式见层报告。


| 涉及改写的层 | 层类型 | 输出数据格式 |
| --- | --- | --- |
| stemnorm__b3 | Constant | Int8 |
| stemnorm__d3 | Constant | Int8 |
| stemnorm__b2 | Constant | Int8 |
| stemnorm__d2 | Constant | Int8 |
| stemnorm__s1 | Constant | Float |
| stemnorm__d1 | Constant | Int8 |
| PWN(stemnorm__x2) | PointWiseV2 | Float |
| stemnorm__ex2 | Reduce | Float |
| stemnorm__x_pad | Padding | Float |
| stemnorm__mu_img | Reduce | Float |
| PWN(stemnorm__mu_s1) | PointWiseV2 | Float |
| stemnorm__b1 + stemnorm__b1_shift | Scale | Float |
| PWN(PWN(PWN(PWN(stemnorm__mu2), PWN(stemnorm__var)), PWN(stemnorm__eps2, PWN(stemnorm__var_floor))), PWN(stemnorm__sigma)) | PointWiseV2 | Float |
| Reformatting CopyNode for Output Tensor 0 to PWN(PWN(PWN(PWN(stemnorm__mu2), PWN(stemnorm__var)), PWN(stemnorm__eps2, PWN(stemnorm__var_floor))), PWN(stemnorm__sigma)) | Reformat | Int8 |
| Reformatting CopyNode for Input Tensor 2 to PWN(PWN(stemnorm__x_centered), PWN(stemnorm__x_norm)) | Reformat | Float |
| PWN(PWN(stemnorm__x_centered), PWN(stemnorm__x_norm)) | PointWiseV2 | Float |
| Reformatting CopyNode for Input Tensor 0 to /model/backbone/conv1/conv1_1/conv/Conv | Reformat | Int8 |
| Reformatting CopyNode for Input Tensor 0 to PWN(PWN(PWN(stemnorm__c1), PWN(stemnorm__c1_corrected)), PWN(/model/backbone/conv1/conv1_1/conv/Conv_output_0 + /model/backbone/conv1/conv1_1/act/Relu)) | Reformat | Int8 |
| Reformatting CopyNode for Input Tensor 2 to PWN(PWN(PWN(stemnorm__c1), PWN(stemnorm__c1_corrected)), PWN(/model/backbone/conv1/conv1_1/conv/Conv_output_0 + /model/backbone/conv1/conv1_1/act/Relu)) | Reformat | Int8 |
| PWN(PWN(PWN(stemnorm__c1), PWN(stemnorm__c1_corrected)), PWN(/model/backbone/conv1/conv1_1/conv/Conv_output_0 + /model/backbone/conv1/conv1_1/act/Relu)) | PointWiseV2 | Int8 |
| Reformatting CopyNode for Input Tensor 0 to PWN(PWN(PWN(stemnorm__c2), PWN(stemnorm__c2_corrected)), PWN(/model/backbone/conv1/conv1_2/conv/Conv_output_0 + /model/backbone/conv1/conv1_2/act/Relu)) | Reformat | Int8 |
| Reformatting CopyNode for Input Tensor 2 to PWN(PWN(PWN(stemnorm__c2), PWN(stemnorm__c2_corrected)), PWN(/model/backbone/conv1/conv1_2/conv/Conv_output_0 + /model/backbone/conv1/conv1_2/act/Relu)) | Reformat | Int8 |
| PWN(PWN(PWN(stemnorm__c2), PWN(stemnorm__c2_corrected)), PWN(/model/backbone/conv1/conv1_2/conv/Conv_output_0 + /model/backbone/conv1/conv1_2/act/Relu)) | PointWiseV2 | Int8 |
| Reformatting CopyNode for Input Tensor 0 to PWN(PWN(PWN(stemnorm__c3), PWN(stemnorm__c3_corrected)), PWN(/model/backbone/conv1/conv1_3/conv/Conv_output_0 + /model/backbone/conv1/conv1_3/act/Relu)) | Reformat | Int8 |
| Reformatting CopyNode for Input Tensor 2 to PWN(PWN(PWN(stemnorm__c3), PWN(stemnorm__c3_corrected)), PWN(/model/backbone/conv1/conv1_3/conv/Conv_output_0 + /model/backbone/conv1/conv1_3/act/Relu)) | Reformat | Int8 |
| PWN(PWN(PWN(stemnorm__c3), PWN(stemnorm__c3_corrected)), PWN(/model/backbone/conv1/conv1_3/conv/Conv_output_0 + /model/backbone/conv1/conv1_3/act/Relu)) | PointWiseV2 | Int8 |
| PWN(/model/backbone/MaxPool_output_0) | PointWiseV2 | Int8 |

补充 CPU 对照仅用于定位 GPU 等价失败。单独的诊断文件记录实际矩阵中同模型的 6 张校准图。

## M · 同对比度

AP50:95 以百分数表示。L 以百分点表示，R 以比例表示。延迟取预加载 I/O 单图执行样本的中位数。

| 模型 | 种子 | 变体 | FP16 AP | 普通 INT8 AP | 偏差修正 AP | 变体 INT8 AP | L | R | 普通引擎 MiB | 变体引擎 MiB | 普通延迟 ms | 变体延迟 ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| NEU-R18A | 42 | stemnorm-iib | 42.5866 | 41.3803 | 41.9463 | 40.5249 | 2.0617 | -0.7091 | 30.0300 | 30.2533 | 0.8520 | 1.0221 |
| NEU-R18A | 42 | stemnorm-ii | 42.5866 | 41.3803 | 41.9463 | 41.1170 | 1.4697 | -0.2183 | 30.0300 | 30.2303 | 0.8520 | 1.0278 |
| NEU-R18A | 42 | stemnorm-ssb | 42.5866 | 41.3803 | 41.9463 | 42.0903 | 0.4964 | 0.5885 | 30.0300 | 29.8743 | 0.8520 | 0.9347 |
| NEU-R18A | 43 | stemnorm-iib | 43.7229 | 42.6493 | 43.6268 | 42.4477 | 1.2752 | -0.1878 | 30.0887 | 30.4269 | 0.8537 | 1.0268 |
| NEU-R18A | 43 | stemnorm-ii | 43.7229 | 42.6493 | 43.6268 | 42.6209 | 1.1021 | -0.0265 | 30.0887 | 30.3008 | 0.8537 | 0.9977 |
| NEU-R18A | 43 | stemnorm-ssb | 43.7229 | 42.6493 | 43.6268 | 42.1277 | 1.5953 | -0.4859 | 30.0887 | 30.5043 | 0.8537 | 0.9377 |
| NEU-R18A | 44 | stemnorm-iib | 43.6513 | 41.3234 | 42.7897 | 42.7492 | 0.9020 | 0.6125 | 30.0266 | 29.9231 | 0.8542 | 1.0257 |
| NEU-R18A | 44 | stemnorm-ii | 43.6513 | 41.3234 | 42.7897 | 42.3129 | 1.3383 | 0.4251 | 30.0266 | 30.0879 | 0.8542 | 1.0226 |
| NEU-R18A | 44 | stemnorm-ssb | 43.6513 | 41.3234 | 42.7897 | 43.2660 | 0.3853 | 0.8345 | 30.0266 | 30.4675 | 0.8542 | 0.9360 |
| NEU-KDG18 | 42 | stemnorm-iib | 44.1011 | 42.8992 | 43.8821 | 43.5463 | 0.5547 | 0.5384 | 29.8275 | 30.2070 | 0.8516 | 0.9891 |
| NEU-KDG18 | 42 | stemnorm-ii | 44.1011 | 42.8992 | 43.8821 | 43.2891 | 0.8119 | 0.3244 | 29.8275 | 30.0690 | 0.8516 | 1.0268 |
| NEU-KDG18 | 42 | stemnorm-ssb | 44.1011 | 42.8992 | 43.8821 | 43.7387 | 0.3624 | 0.6985 | 29.8275 | 30.3474 | 0.8516 | 0.9394 |
| NEU-KDG18 | 43 | stemnorm-iib | 45.5373 | 43.6466 | 45.2570 | 42.8471 | 2.6902 | -0.4229 | 29.6372 | 30.4317 | 0.8497 | 1.0365 |
| NEU-KDG18 | 43 | stemnorm-ii | 45.5373 | 43.6466 | 45.2570 | 42.9120 | 2.6253 | -0.3886 | 29.6372 | 30.2439 | 0.8497 | 1.0197 |
| NEU-KDG18 | 43 | stemnorm-ssb | 45.5373 | 43.6466 | 45.2570 | 43.9973 | 1.5400 | 0.1855 | 29.6372 | 30.2824 | 0.8497 | 0.9284 |
| NEU-KDG18 | 44 | stemnorm-iib | 45.6075 | 43.7081 | 44.6727 | 44.4490 | 1.1585 | 0.3901 | 29.6794 | 29.9943 | 0.8527 | 1.0231 |
| NEU-KDG18 | 44 | stemnorm-ii | 45.6075 | 43.7081 | 44.6727 | 43.4191 | 2.1883 | -0.1521 | 29.6794 | 30.1522 | 0.8527 | 1.0281 |
| NEU-KDG18 | 44 | stemnorm-ssb | 45.6075 | 43.7081 | 44.6727 | 45.3409 | 0.2665 | 0.8597 | 29.6794 | 30.0503 | 0.8527 | 0.9309 |
| NEU-R18A | 45 | stemnorm-iib | 44.3108 | 42.1974 | 43.6142 | 42.6467 | 1.6641 | 0.2126 | 29.9226 | 30.4110 | 0.8518 | 1.0256 |
| NEU-R18A | 45 | stemnorm-ii | 44.3108 | 42.1974 | 43.6142 | 41.8615 | 2.4492 | -0.1589 | 29.9226 | 30.1438 | 0.8518 | 1.0231 |
| NEU-R18A | 45 | stemnorm-ssb | 44.3108 | 42.1974 | 43.6142 | 43.3042 | 1.0066 | 0.5237 | 29.9226 | 30.0925 | 0.8518 | 0.9325 |
| NEU-R18A | 46 | stemnorm-iib | 44.3481 | 43.4155 | 43.6350 | 42.7697 | 1.5784 | -0.6924 | 29.6842 | 30.1984 | 0.8487 | 1.0233 |
| NEU-R18A | 46 | stemnorm-ii | 44.3481 | 43.4155 | 43.6350 | 42.5503 | 1.7978 | -0.9277 | 29.6842 | 30.1652 | 0.8487 | 0.9762 |
| NEU-R18A | 46 | stemnorm-ssb | 44.3481 | 43.4155 | 43.6350 | 44.1602 | 0.1879 | 0.7985 | 29.6842 | 30.1087 | 0.8487 | 0.9319 |
| NEUC050-R18A | 42 | stemnorm-iib | 43.9239 | 39.0325 | 42.0640 | 42.0857 | 1.8382 | 0.6242 | 29.5978 | 30.3077 | 0.8482 | 1.0199 |
| NEUC050-R18A | 42 | stemnorm-ii | 43.9239 | 39.0325 | 42.0640 | 41.3847 | 2.5392 | 0.4809 | 29.5978 | 30.2234 | 0.8482 | 1.0237 |
| NEUC050-R18A | 42 | stemnorm-ssb | 43.9239 | 39.0325 | 42.0640 | 43.1945 | 0.7294 | 0.8509 | 29.5978 | 29.9606 | 0.8482 | 0.9319 |
| NEUC050-R18A | 43 | stemnorm-iib | 42.6006 | 39.5845 | 41.3588 | 40.7416 | 1.8590 | 0.3836 | 29.7734 | 30.0929 | 0.8483 | 1.0226 |
| NEUC050-R18A | 43 | stemnorm-ii | 42.6006 | 39.5845 | 41.3588 | 40.2293 | 2.3712 | 0.2138 | 29.7734 | 30.5059 | 0.8483 | 1.0235 |
| NEUC050-R18A | 43 | stemnorm-ssb | 42.6006 | 39.5845 | 41.3588 | 42.2231 | 0.3775 | 0.8749 | 29.7734 | 30.1440 | 0.8483 | 0.9368 |
| NEUC050-R18A | 44 | stemnorm-iib | 43.5819 | 40.4640 | 42.4525 | 41.5726 | 2.0093 | 0.3556 | 29.5282 | 30.3399 | 0.8475 | 1.0228 |
| NEUC050-R18A | 44 | stemnorm-ii | 43.5819 | 40.4640 | 42.4525 | 41.6999 | 1.8820 | 0.3964 | 29.5282 | 30.2830 | 0.8475 | 1.0282 |
| NEUC050-R18A | 44 | stemnorm-ssb | 43.5819 | 40.4640 | 42.4525 | 42.8837 | 0.6981 | 0.7761 | 29.5282 | 30.2077 | 0.8475 | 0.9290 |
| NEUC050-R18A | 45 | stemnorm-iib | 43.8863 | 39.7296 | 41.9611 | 41.1098 | 2.7765 | 0.3320 | 29.6629 | 30.1983 | 0.8463 | 1.0244 |
| NEUC050-R18A | 45 | stemnorm-ii | 43.8863 | 39.7296 | 41.9611 | 41.0117 | 2.8746 | 0.3084 | 29.6629 | 30.2453 | 0.8463 | 1.0267 |
| NEUC050-R18A | 45 | stemnorm-ssb | 43.8863 | 39.7296 | 41.9611 | 42.3793 | 1.5070 | 0.6374 | 29.6629 | 30.0351 | 0.8463 | 0.9317 |
| NEUC050-R18A | 46 | stemnorm-iib | 43.9900 | 39.0451 | 42.0901 | 41.6492 | 2.3407 | 0.5266 | 29.7593 | 30.2102 | 0.8495 | 1.0307 |
| NEUC050-R18A | 46 | stemnorm-ii | 43.9900 | 39.0451 | 42.0901 | 41.8223 | 2.1676 | 0.5616 | 29.7593 | 30.0470 | 0.8495 | 1.0207 |
| NEUC050-R18A | 46 | stemnorm-ssb | 43.9900 | 39.0451 | 42.0901 | 42.6757 | 1.3143 | 0.7342 | 29.7593 | 30.2247 | 0.8495 | 0.9299 |

## D · 对比度剂量

各档 L 采用 stemnorm-iib 的 test AP，并给出均值 ± 样本标准差。

| 模型 | 训练和测试档 | test 像素标准差 | 种子数 | L（百分点） |
| --- | --- | --- | --- | --- |
| LW-R18A | lohi_weld | 48.3198 | 5 | 0.2446 ± 0.1094 |
| LWC030-R18A | lohi_weld_c030 | 14.5143 | 5 | 0.3994 ± 0.2139 |
| NEU-R18A | neu_det | 26.4495 | 5 | 1.4963 ± 0.4349 |
| NEUC050-R18A | neu_det_c050 | 13.2374 | 5 | 2.1647 ± 0.3967 |
| NEUC075-R18A | neu_det_c075 | 19.8541 | 5 | 1.5615 ± 0.7233 |
| NEUC150-R18A | neu_det_c150 | 37.8661 | 5 | 1.3084 ± 0.4079 |
| NEUS-R18A | neu_det_stretch | 58.2434 | 5 | 1.1274 ± 0.1863 |


| 模型 | 种子 | stemnorm-iib AP | L |
| --- | --- | --- | --- |
| LW-R18A | 42 | 27.3217 | 0.4064 |
| LW-R18A | 43 | 27.5459 | 0.1334 |
| LW-R18A | 44 | 27.2035 | 0.2898 |
| NEUS-R18A | 42 | 42.0354 | 1.1406 |
| NEUS-R18A | 43 | 42.1694 | 0.9162 |
| NEUS-R18A | 44 | 41.5947 | 1.4178 |
| LW-R18A | 45 | 27.9437 | 0.1597 |
| LW-R18A | 46 | 27.4793 | 0.2338 |
| NEUS-R18A | 45 | 42.0358 | 1.0290 |
| NEUS-R18A | 46 | 42.0073 | 1.1336 |
| LWC030-R18A | 42 | 27.2382 | 0.3213 |
| LWC030-R18A | 43 | 27.2304 | 0.6555 |
| LWC030-R18A | 44 | 27.4348 | 0.2498 |
| LWC030-R18A | 45 | 27.0427 | 0.5956 |
| LWC030-R18A | 46 | 27.7256 | 0.1749 |
| NEUC075-R18A | 42 | 42.1031 | 0.7034 |
| NEUC075-R18A | 43 | 41.1029 | 1.6001 |
| NEUC075-R18A | 44 | 41.9313 | 1.2822 |
| NEUC075-R18A | 45 | 42.5389 | 1.5310 |
| NEUC075-R18A | 46 | 41.3283 | 2.6910 |
| NEUC150-R18A | 42 | 43.1542 | 0.7528 |
| NEUC150-R18A | 43 | 42.2890 | 1.1676 |
| NEUC150-R18A | 44 | 42.8503 | 1.3909 |
| NEUC150-R18A | 45 | 41.4372 | 1.8817 |
| NEUC150-R18A | 46 | 42.3084 | 1.3492 |

## X · 对比度错配

FP16 和普通 INT8 对照取自 #191。普通 INT8 表中同时列出自身档校准和测试档校准。

| 模型 | 种子 | 测试档 | 变体 | FP16 AP | 自身档校准普通 INT8 AP | 测试档校准普通 INT8 AP | 变体 INT8 AP | 变体 L |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| NEU-R18A | 42 | neu_det_c050 | biascorr-stem | 40.5110 | 38.3375 | 38.2704 | 37.8063 | 2.7047 |
| NEU-R18A | 42 | neu_det_c050 | stemnorm-ssb | 40.5110 | 38.3375 | 38.2704 | 38.9093 | 1.6018 |
| NEU-R18A | 42 | neu_det_c050 | stemnorm-iib | 40.5110 | 38.3375 | 38.2704 | 37.3547 | 3.1563 |
| NEU-R18A | 43 | neu_det_c050 | biascorr-stem | 41.8880 | 39.1884 | 38.8636 | 39.8996 | 1.9883 |
| NEU-R18A | 43 | neu_det_c050 | stemnorm-ssb | 41.8880 | 39.1884 | 38.8636 | 39.5126 | 2.3754 |
| NEU-R18A | 43 | neu_det_c050 | stemnorm-iib | 41.8880 | 39.1884 | 38.8636 | 40.2126 | 1.6753 |
| NEU-R18A | 44 | neu_det_c050 | biascorr-stem | 42.7647 | 36.9924 | 37.7958 | 39.9131 | 2.8516 |
| NEU-R18A | 44 | neu_det_c050 | stemnorm-ssb | 42.7647 | 36.9924 | 37.7958 | 41.1483 | 1.6164 |
| NEU-R18A | 44 | neu_det_c050 | stemnorm-iib | 42.7647 | 36.9924 | 37.7958 | 41.5566 | 1.2081 |
| NEU-R18A | 45 | neu_det_c050 | biascorr-stem | 41.7978 | 39.0698 | 39.0013 | 40.1655 | 1.6323 |
| NEU-R18A | 45 | neu_det_c050 | stemnorm-ssb | 41.7978 | 39.0698 | 39.0013 | 41.4912 | 0.3066 |
| NEU-R18A | 45 | neu_det_c050 | stemnorm-iib | 41.7978 | 39.0698 | 39.0013 | 39.5534 | 2.2443 |
| NEU-R18A | 46 | neu_det_c050 | biascorr-stem | 42.3565 | 39.4084 | 40.1984 | 40.5407 | 1.8158 |
| NEU-R18A | 46 | neu_det_c050 | stemnorm-ssb | 42.3565 | 39.4084 | 40.1984 | 39.9808 | 2.3757 |
| NEU-R18A | 46 | neu_det_c050 | stemnorm-iib | 42.3565 | 39.4084 | 40.1984 | 40.5710 | 1.7855 |
| NEUC050-R18A | 42 | neu_det | biascorr-stem | 41.9251 | 40.8789 | 40.5235 | 42.3563 | -0.4312 |
| NEUC050-R18A | 42 | neu_det | stemnorm-ssb | 41.9251 | 40.8789 | 40.5235 | 42.1246 | -0.1995 |
| NEUC050-R18A | 42 | neu_det | stemnorm-iib | 41.9251 | 40.8789 | 40.5235 | 41.1990 | 0.7261 |
| NEUC050-R18A | 43 | neu_det | biascorr-stem | 40.9299 | 39.3111 | 39.1248 | 41.2468 | -0.3168 |
| NEUC050-R18A | 43 | neu_det | stemnorm-ssb | 40.9299 | 39.3111 | 39.1248 | 41.1582 | -0.2283 |
| NEUC050-R18A | 43 | neu_det | stemnorm-iib | 40.9299 | 39.3111 | 39.1248 | 39.0856 | 1.8443 |
| NEUC050-R18A | 44 | neu_det | biascorr-stem | 42.6553 | 41.7542 | 41.6255 | 42.9227 | -0.2674 |
| NEUC050-R18A | 44 | neu_det | stemnorm-ssb | 42.6553 | 41.7542 | 41.6255 | 42.5123 | 0.1430 |
| NEUC050-R18A | 44 | neu_det | stemnorm-iib | 42.6553 | 41.7542 | 41.6255 | 41.1405 | 1.5148 |
| NEUC050-R18A | 45 | neu_det | biascorr-stem | 42.5765 | 40.8724 | 40.1288 | 42.1028 | 0.4737 |
| NEUC050-R18A | 45 | neu_det | stemnorm-ssb | 42.5765 | 40.8724 | 40.1288 | 41.9334 | 0.6431 |
| NEUC050-R18A | 45 | neu_det | stemnorm-iib | 42.5765 | 40.8724 | 40.1288 | 41.2974 | 1.2790 |
| NEUC050-R18A | 46 | neu_det | biascorr-stem | 41.7257 | 40.4172 | 39.8422 | 42.2782 | -0.5524 |
| NEUC050-R18A | 46 | neu_det | stemnorm-ssb | 41.7257 | 40.4172 | 39.8422 | 41.7843 | -0.0585 |
| NEUC050-R18A | 46 | neu_det | stemnorm-iib | 41.7257 | 40.4172 | 39.8422 | 41.2694 | 0.4563 |

## LW-KDG18 · 副作用检查


| 种子 | 普通 INT8 AP | stemnorm-iib AP | 变化（百分点） |
| --- | --- | --- | --- |
| 42 | 28.1870 | 28.0279 | -0.1591 |
| 43 | 28.3465 | 28.3301 | -0.0164 |
| 44 | 28.3903 | 28.0083 | -0.3820 |

## 预注册判据

- P1 · NEU-KDG18 的 R 增量 -0.5573，门槛 0.10。未达标。
- P1 · NEU-R18A 的 R 增量 -0.7359，门槛 0.10。未达标。
- P2 · NEU 五档 L 的跨度 1.0373 个百分点，门槛 ≤ 1.2。达标。
- P3 · NEU-R18A 错配组 AP 增量 0.1846、L 2.0139 个百分点。门槛分别为 ≥ 0.5 和 ≤ 1.52。未达标。
- P4 · NEU-R18A 的 AP 增量 — 个百分点，门槛 ≥ 0.3。数据不足。
- P4 · NEUC050-R18A 的 AP 增量 — 个百分点，门槛 ≥ 0.3。数据不足。
- P5 · LW-KDG18 的 AP 变化 -0.1858 个百分点，门槛 ≥ −0.2。达标。

记录 36 项执行异常，详见 failed_steps.json。

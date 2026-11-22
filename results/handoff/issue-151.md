# Issue #151：修订后执行事实

SOURCE a82b3bbd69d222fee79d8c251a02f2421a5139c5；原停止证据保留，CPU检查复用，不训练。新版一致性门PASS，r1=0.5097380115779672，r2=0.5097391554249223，L3/Q300=0.5097216590040632，容差=0.0001（比例）。

原生扫描结束=True；裁剪成功 54/54；失败原生命令 0。所有真实RC、耗时、日志尾部、七运行FP32门与四张完整事实表见新目录；失败项不填写推测值。

- [四张表与说明](../rtdetr_vs_yolo26_deploy_2026-11-22/resume-v2/README.md)
- [完整事实JSON](../rtdetr_vs_yolo26_deploy_2026-11-22/resume-v2/facts.json)
- [recorder状态](../rtdetr_vs_yolo26_deploy_2026-11-22/resume-v2/recorder_status151.json)

CPUS=0,1,2,3,4,5,6,7,8,9,10,11,12,13,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31，固定排除14/15；未安装升级环境，未重新生成校准清单，原历史best/last与权重均保护。PyTorch计时只测seed42的eager前向，其他种子不补造；分段计时和精度通过相同INT8引擎SHA绑定。

原生autogit按issue重建七运行发布manifest，旧manifest和允许替换的A6重试JSON已备份；训练源码仍以comparison_run环境记录为准，本次部署SOURCE单列。此前停止目录的全部已有blob保持不变。

recorder原生检查已完成，具体complete/partial见记录；不代表每个部署后端都通过。

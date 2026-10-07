# detr 训练项目

项目位置：/home/seu/Desktop/detr

## 数据
- 训练：data/weld/images/train，2065 张。
- 验证：data/weld/images/val，517 张；沿用原 val 划分，没有独立测试集。
- 原 YOLO 标注保存在 data/weld/labels；COCO 标注位于 data/weld/annotations。
- 类别 0..6：overlap、porosity、slag、spatter、undercut、weld、luoshuan。
- 数据从桌面 coding/dataset_weld_yolo 迁入，原 images/train、images/val、labels/train、labels/val 位置保留符号链接。
- reports/migration.json 记录迁移；reports/dataset_audit.json 记录全图解码与标注统计。
- 训练标注排除 42 个零面积框，验证标注排除 8 个；原始 txt 保留。
- reports/excluded_boxes.json 列出全部排除项。9 个轻微越界框在生成 COCO 时裁剪到图像范围。

## 模型与环境
- 原版 RT-DETR-R50，复制自桌面 RT-DETR/rtdetr_pytorch。
- 使用上游 COCO 预训练权重，7 类预测层重新初始化，其余可匹配权重用于微调。
- 独立虚拟环境：.venv；依赖安装完成后锁定在 requirements-lock.txt。
- 1280×1280 固定分辨率，训练 batch size 6、验证 batch size 4，AMP 混合精度，EMA。
- 训练 DataLoader 8 个 worker，验证 4 个，启用 pinned memory 和预取。
- AdamW：学习率 0.0001，骨干 0.00001，weight decay 0.0001，梯度裁剪 0.1。
- 120 轮，第 100 轮后学习率乘以 0.1；默认种子 42。
- 先缩放图片，再做颜色与水平翻转增强；取消随机大尺寸和裁剪以控制内存并保留小目标框。
- 7 类一起训练和验证。weld/luoshuan 是原始标签名称，不把它们重新映射为缺陷类别。

## 使用
在服务器终端执行：
```bash
cd /home/seu/Desktop/detr
./train.sh
```

单轮完整试跑：
```bash
./smoke_test.sh --output outputs/smoke_new
```

断点续训：
```bash
./train.sh --resume outputs/rtdetr_r50_weld_1280_120ep/checkpoint.pth
```

评估：
```bash
./train.sh --eval-only --resume outputs/rtdetr_r50_weld_1280_120ep/best.pth --output outputs/evaluation
```

若默认目录已有已完成训练日志，启动脚本会要求使用 --resume 或 --output 新目录，避免误覆盖。

## 输出
- 正式训练：outputs/rtdetr_r50_weld_1280_120ep；单轮试跑：outputs/smoke_r50_weld_1280。
- checkpoint.pth：最近一轮完整状态；best.pth：验证 COCO AP 最佳状态；每 10 轮额外保存检查点。
- log.txt：逐轮训练损失和验证指标；resolved_config.yml：实际配置。
- run_report.json：CUDA、耗时和显存峰值；resources.json：GPU 和数据读取 worker 的采样记录。
- 试跑只能验证环境与流程，不能用来代表最终模型精度。

## 本地适配
- 新增焊接数据配置、COCO 转换、启动及资源监测脚本。
- 在复制的 src/solver/det_solver.py 中增加 best.pth 保存。
- 原桌面 RT-DETR 代码保留。

## 已验证结果

1280×1280、训练 batch 6、验证 batch 4，已完成 344 个训练 batch 和全部 517 张验证图像，共 146.39 秒。
PyTorch 峰值保留显存 17.45 GiB；整卡占用采样峰值 18.43 GiB；GPU 利用率峰值 100%。
观测到 8 个数据读取 worker，模型已通过严格重新加载，参数和评估指标均为有限值。
完整记录见 reports/配置与试跑结果.md、reports/final_validation.json。

## 分辨率与显存

默认 configs/weld/rtdetr_r50_weld.yml 引用 configs/weld/rtdetr_r50_weld_1280_120ep.yml，后者继承 configs/weld/rtdetr_r50_weld_1280.yml（均位于 rtdetr_pytorch 下）。
训练、验证的 Resize，以及编码器、解码器的 eval_spatial_size 均为 1280×1280。
关闭 cudnn_benchmark，避免首批卷积算法搜索引起的临时显存高峰。
相比 960×960，输入像素数增加到约 1.78 倍；相比 640×640，增加到 4 倍。最终精度需要完成训练后判断。

原 640、960 配置和试跑结果均保留。需要切回 960 时：

~~bash
./train.sh --config /home/seu/Desktop/detr/rtdetr_pytorch/configs/weld/rtdetr_r50_weld_960.yml --output outputs/rtdetr_r50_weld_960
~~

## 评估兼容适配

一次试跑在 pycocotools 的 precision envelope 列表循环中出现浮点数下标异常，原始错误保存在 outputs/smoke_r50_weld_1280_b6/run_report.json。
项目内 stable_coco_eval.py 使用等价的反向累计最大值计算，规避该循环；没有修改环境中安装的 pycocotools。
全部 517 张验证图像以及空预测、单个预测、重复预测和 crowd 等案例，precision、recall、scores 和 12 项指标与原算法逐项完全一致；见 reports/coco_compat_validation.json。
原异常在 5 次独立重放中没有复现，根本原因尚未确定；适配后的完整试跑已通过。
COCO 源码许可保存在 rtdetr_pytorch/src/data/coco/COCOAPI_LICENSE.txt。

独立环境的 NVRTC 库链接和 train.sh 中的 CUDA 库搜索路径均保留。已于 2026-09-29 01:33:18（北京时间）启动 120 轮正式训练，启动 PID 为 95644。实时状态以 logs/train_120ep.log 和训练进程为准。

## 120 轮正式训练启动记录

训练配置：rtdetr_pytorch/configs/weld/rtdetr_r50_weld_1280_120ep.yml。
后台运行，断开 SSH 不会中断；启动信息位于 logs/train_120ep_launch.json。
完整日志位于 logs/train_120ep.log，PID 文件为 logs/train_120ep.pid。

查看进度：

~~~bash
cd /home/seu/Desktop/detr
tail -f logs/train_120ep.log
~~~

模型每轮保存 checkpoint.pth，验证集 COCO AP 刷新最佳时保存 best.pth，每 10 轮额外保留检查点。预计约 5 小时，实际以运行日志为准。

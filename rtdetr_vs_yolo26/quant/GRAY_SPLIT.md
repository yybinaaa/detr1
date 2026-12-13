# 重复灰度通道的首层权重重分配

## 设计

适用场景是 RT-DETR 的三通道输入逐像素相等。每个输出通道的等效核为三个输入通道权重之和。先把等效核映射到 −381 到 381 的整数网格，再分给三个有符号 8 位通道。取整时约束每个输出通道的直流响应，余量分给有空间的通道，保留原 FP32 等效核。转换保留输入形状、卷积数量和拓扑。对彩色输入该等价关系不成立。

`gray-split` 只改第一层权重。`gray-split-bc` 还使用 #193 的 200 张训练图输入均值，按新权重重算 stem 的偏差修正。后者会改变偏置。两种变体各自用固定清单中的 500 张训练图校准，构建时要求三个 stem 卷积的实际权重均为 Int8，逐层输入输出格式另外记录。代表激活格式的 INT8 计数不能证明权重也是 INT8。

## 复现

在服务器仓库根目录操作。先在独立目录准备每个种子的已验证 PTQ 导出和两组对照文件。原始模型、验证集和校准清单要保持可访问，FP32 验证会重查文件哈希。

- `$ROOT/<实验名>_s<种子>/quant/` 中放 `export.json`、`fp32_verification.json`，以及 `int8`、`int8_biascorr-stem` 各自的 `.engine`、`_build.json`、`_layers.json`。可使用指向原文件的只读链接。
- `$BC/<实验名>_s<种子>/quant/biascorr-stem.json` 指向对应的 #193 输入均值记录。
- 部署脚本运行前取得服务器共享 GPU 队列锁，确认无其他计算任务。使用新的输出目录，避免改写已有的测试回执。

```bash
set -euo pipefail
: "${ROOT:?absolute path to new runs}" "${BC:?absolute path to bias-correction runs}"
run=rtdetr_vs_yolo26/run.sh
for e in NEUC050-R18A NEU-KDG18; do
  for s in 42 43 44; do
    name="${e}_s${s}"
    args=("$e" --seed "$s" --run "$ROOT/$name")
    bash "$run" gray-split "${args[@]}"
    bash "$run" gray-split "${args[@]}" --bias-reference "$BC/$name/quant/biascorr-stem.json"
    for variant in gray-split gray-split-bc; do
      bash "$run" engine "${args[@]}" --precision int8 --onnx-variant "$variant"
    done
    variants=(plain biascorr-stem gray-split gray-split-bc)
    for i in 0 1 2 3; do
      variant=${variants[$(((i+s-42)%4))]}
      extra=()
      if [[ "$variant" != plain ]]; then extra=(--engine-variant "$variant"); fi
      bash "$run" quant-eval "${args[@]}" --backend tensorrt --precision int8 --split test "${extra[@]}"
    done
  done
  DETR_DATASET=$(python rtdetr_vs_yolo26/common.py dataset "$e") \
    python rtdetr_vs_yolo26/quant/gray_report.py --exp "$e" --root "$ROOT" --out "$ROOT/$e.json"
done
```

## 判读

报告在每个数据集内按相同种子配对，分别比较重分配与普通 PTQ、组合方法与单独偏差修正、组合方法与普通 PTQ。AP50–95 以百分点表示。延迟取每个引擎预加载输入后纯执行时间的中位数，再在种子间取算术平均。只比较同一测试集、相同预处理、同一校准清单和匹配的引擎哈希。引擎权重精度由 TensorRT 的层信息验证，不能据此推断整张图的所有运算都使用 INT8。

# #187 修订版 SQNR 冒烟

使用 033063944f4bfbce72f2e71f76f1ba5ea1bd022a 的量化实现。执行提交 5f1d2584d055fed80665c9d1ec4a6c83be82b225 补齐新增单测图的两个输出形状。25 项 CPU 测试通过。真实 NEU-KDG18 seed 42 原 ONNX 的 a 和 wa 四处 DQ 消费边计数均为 1、1、1、2，MaxPool 至 res2 两条边均已改接。两张变体图都通过 ONNX checker。

使用原 Entropy2 缓存及前 200 张原校准图，CUDA 上执行下列命令。运行目录为隔离副本。

    bash rtdetr_vs_yolo26/run.sh stem-fakequant NEU-KDG18 --seed 42 --run <隔离运行目录> --calib-list <原校准清单>

| 输出 | w (dB) | a (dB) | wa (dB) |
| --- | ---: | ---: | ---: |
| Stem | 21.119356 | 18.247839 | 16.271206 |
| 全模型 | 4.483059 | 4.514191 | 4.497247 |

原生命令退出码为 0。按 Issue 对两种输出检查顺序时，stem 通过，全模型输出中的 wa 高于 w。执行停在 seed 42，等待明确顺序要求是否只针对 stem。保留 1 份 SQNR，ORT 精度评估尚未启动。核对原 ONNX、缓存、校准清单等 17 个原始输入文件哈希一致。

[Issue #187](https://github.com/yybinaaa/detr1/issues/187)

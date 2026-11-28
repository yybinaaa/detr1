# #177 不依赖 torch 的 TensorRT 进程显存

评估结论：测试修订后可执行，已按正文12组合完成。#176实现不变；Claude修订测试c4d9c28后，原生8项CPU测试通过、0跳过、RC0；Bash语法和内存compile通过。执行源码 c4d9c2892f2c579a590e5a211ce8dc1cba414886。

实际入口在独立冻结检出，沿用既有原生量化环境，原运行目录未执行Git：

~~~bash
python -m unittest rtdetr_vs_yolo26.tests.test_memory_probe -v
bash rtdetr_vs_yolo26/run.sh memory-probe --runs KDG18_s42 PR18-K50_s42 --runtimes torch ctypes --loading inherit --output outputs/rtdetr_vs_yolo26/memory_probe/r2_ctypes
~~~

原生probe **RC0，9.938546秒**；默认warmup20、repeats100、NVML采样5ms。2运行×3精度×torch/ctypes×inherit，共 **12条完整唯一记录**：{"measured": 10, "no engine": 2}。torch对照是本单明确要求的同场重新测量；新12组合只执行一次，没有重跑成功阶段。K50缺FP32的两行记no engine；libcudart缺失若发生，按原生状态libcudart not found记录，不填造数值。

环境：Python 3.11.11，torch 2.1.2+cu121，TensorRT 10.13.3.9，Torch CUDA 12.1，驱动 570.211.01。继承原生量化环境的模块加载设置；实际值保留在probe.json。ctypes实现直接加载libcudart，原生记录的库路径如下：

| 运行 | 精度 | 状态 | libcudart |
|---|---|---|---|
| KDG18_s42 | int8 | measured | /home/seu/Desktop/detr/benchmarks/weld_only/.venv_quant/lib/python3.11/site-packages/nvidia/cuda_runtime/lib/libcudart.so.12 |
| KDG18_s42 | fp16 | measured | /home/seu/Desktop/detr/benchmarks/weld_only/.venv_quant/lib/python3.11/site-packages/nvidia/cuda_runtime/lib/libcudart.so.12 |
| KDG18_s42 | fp32 | measured | /home/seu/Desktop/detr/benchmarks/weld_only/.venv_quant/lib/python3.11/site-packages/nvidia/cuda_runtime/lib/libcudart.so.12 |
| PR18-K50_s42 | int8 | measured | /home/seu/Desktop/detr/benchmarks/weld_only/.venv_quant/lib/python3.11/site-packages/nvidia/cuda_runtime/lib/libcudart.so.12 |
| PR18-K50_s42 | fp16 | measured | /home/seu/Desktop/detr/benchmarks/weld_only/.venv_quant/lib/python3.11/site-packages/nvidia/cuda_runtime/lib/libcudart.so.12 |
| PR18-K50_s42 | fp32 | no engine | 未加载 |

原始probe.json、memory.csv字节SHA匹配执行端，两份文件的行、状态与全部数值核对一致；原8个引擎及build文件、#174 r1和更早历史保护检查通过。没有改实现、配方、包或引擎，没有训练、精度评估或引擎构建。结束后GPU计算进程为空，runner/queue锁已释放。

这是免训练部署诊断，训练recorder的逐轮曲线、best/last、正式AP等字段不适用，未伪造记录或新增训练catalog条目；实际核对为verification.json的validated_custom_diagnostic。历史INTEGRATION旧快照差异保留，实际源码按execution_code_commit与原生code_sha256标识。原1ef版本的7项测试失败证据保留；这次仅在Claude已合并修订后重新验证CPU前置，之前没有启动正式GPU组合。

单位MiB：阶段列为本进程NVML累计值，d_列为顺序相减的增量；engine_device_memory_mib是TRT报告值，io_mib是分配的张量字节换算。以下是原生CSV全表，科研判读交Claude：

~~~csv
run,precision,runtime,loading,status,cuda_context,trt_runtime,engine,context,io_buffers,inference,d_cuda_context,d_trt_runtime,d_engine,d_context,d_io_buffers,d_inference,engine_file_mib,engine_device_memory_mib,io_mib
KDG18_s42,int8,torch,inherit,measured,386.0,386.0,416.0,618.0,658.0,658.0,386.0,0.0,30.0,202.0,40.0,0.0,33.46074295043945,138.84765625,18.758010864257812
KDG18_s42,int8,ctypes,inherit,measured,384.0,384.0,414.0,616.0,636.0,636.0,384.0,0.0,30.0,202.0,20.0,0.0,33.46074295043945,138.84765625,18.758010864257812
KDG18_s42,fp16,torch,inherit,measured,386.0,386.0,490.0,684.0,724.0,724.0,386.0,0.0,104.0,194.0,40.0,0.0,45.78010940551758,191.1376953125,18.758010864257812
KDG18_s42,fp16,ctypes,inherit,measured,384.0,384.0,488.0,682.0,702.0,702.0,384.0,0.0,104.0,194.0,20.0,0.0,45.78010940551758,191.1376953125,18.758010864257812
KDG18_s42,fp32,torch,inherit,measured,386.0,386.0,506.0,904.0,1004.0,1004.0,386.0,0.0,120.0,398.0,100.0,0.0,117.87573623657227,391.1376953125,18.758010864257812
KDG18_s42,fp32,ctypes,inherit,measured,384.0,384.0,504.0,902.0,922.0,922.0,384.0,0.0,120.0,398.0,20.0,0.0,117.87573623657227,391.1376953125,18.758010864257812
PR18-K50_s42,int8,torch,inherit,measured,386.0,386.0,410.0,612.0,652.0,652.0,386.0,0.0,24.0,202.0,40.0,0.0,25.982379913330078,138.84765625,18.758010864257812
PR18-K50_s42,int8,ctypes,inherit,measured,384.0,384.0,408.0,610.0,630.0,630.0,384.0,0.0,24.0,202.0,20.0,0.0,25.982379913330078,138.84765625,18.758010864257812
PR18-K50_s42,fp16,torch,inherit,measured,386.0,386.0,478.0,670.0,710.0,710.0,386.0,0.0,92.0,192.0,40.0,0.0,32.89901351928711,190.3564453125,18.758010864257812
PR18-K50_s42,fp16,ctypes,inherit,measured,384.0,384.0,476.0,668.0,688.0,688.0,384.0,0.0,92.0,192.0,20.0,0.0,32.89901351928711,190.3564453125,18.758010864257812
PR18-K50_s42,fp32,torch,inherit,no engine,,,,,,,,,,,,,,,
PR18-K50_s42,fp32,ctypes,inherit,no engine,,,,,,,,,,,,,,,
~~~

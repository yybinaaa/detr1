# #174 TensorRT 部署显存拆分执行回报

评估结论：修复后可执行，已按原组合完成。PR #175 与测试跟进已合并；运行源码 56267454745fab1c66aa45045c1072806bbc9ed2。五项 CPU 原生单测通过、0 跳过、RC0；Bash 语法与内存编译通过。

实际入口（在独立冻结检出执行，使用既有原生量化环境；原运行目录未执行 Git）：

~~~bash
python -m unittest rtdetr_vs_yolo26.tests.test_memory_probe -v
bash rtdetr_vs_yolo26/run.sh memory-probe --runs KDG18_s42 PR18-K50_s42 R18A_s42 --output outputs/rtdetr_vs_yolo26/memory_probe/r1
~~~

原生 probe **RC0，39.688000 秒**。默认 warmup20、repeats100、NVML轮询5ms；三运行×三精度×两运行时×三加载方式共 **54行**，其中 **24 measured、24 cuda-python not installed、6 no engine**。24个实际测量子进程成功。PR18-K50_s42 FP32不存在，两个运行时/三加载方式全部记no engine；其余24个cudart组合因未安装cuda-python按预期跳过，没有安装包或构建引擎。没有训练、准确率评估或成功阶段重跑。

环境：Python 3.11.11；torch 2.1.2+cu121；TensorRT 10.13.3.9；Torch CUDA 12.1；驱动 570.211.01。inherit实际继承原生量化环境的CUDA_MODULE_LOADING=LAZY；显式LAZY/EAGER分别记录，未更改配方。

单位均MiB。六阶段字段为本进程NVML累计值；d_字段为按阶段顺序相减所得增量；engine_device_memory_mib为TensorRT引擎报告的设备内存大小，io_mib为I/O张量字节数换算。原始 probe.json 保留 samples、实际加载方式和环境；memory.csv包含全部累计、增量及引擎/I/O字段。

54个组合唯一且完整；JSON与CSV每行身份、状态及全部数值一致，原始文件SHA256与执行端一致。8个既有engine及其build记录共16个输入文件stat/SHA保持；前后历史保护检查通过。执行结束后GPU计算进程为空，runner/queue锁已释放。

本端点不是训练运行，训练recorder的metrics.jsonl、best/last、逐轮配置及正式AP字段不适用，未伪造记录或添加训练catalog条目。核对状态为verification.json中的validated_custom_diagnostic；历史INTEGRATION.json仍是旧快照，其差异原样保留，当前实际源码以执行commit和probe.json的code_sha256为准。

科研判读交Claude。下表为原生CSV全表，不填补预期跳过行的缺失测量：

~~~csv
run,precision,runtime,loading,status,cuda_context,trt_runtime,engine,context,io_buffers,inference,d_cuda_context,d_trt_runtime,d_engine,d_context,d_io_buffers,d_inference,engine_file_mib,engine_device_memory_mib,io_mib
KDG18_s42,int8,torch,inherit,measured,386.0,386.0,416.0,618.0,658.0,658.0,386.0,0.0,30.0,202.0,40.0,0.0,33.46074295043945,138.84765625,18.758010864257812
KDG18_s42,int8,torch,LAZY,measured,386.0,386.0,416.0,618.0,658.0,658.0,386.0,0.0,30.0,202.0,40.0,0.0,33.46074295043945,138.84765625,18.758010864257812
KDG18_s42,int8,torch,EAGER,measured,990.0,1052.0,1080.0,1224.0,1264.0,1264.0,990.0,62.0,28.0,144.0,40.0,0.0,33.46074295043945,138.84765625,18.758010864257812
KDG18_s42,int8,cudart,inherit,cuda-python not installed,,,,,,,,,,,,,,,
KDG18_s42,int8,cudart,LAZY,cuda-python not installed,,,,,,,,,,,,,,,
KDG18_s42,int8,cudart,EAGER,cuda-python not installed,,,,,,,,,,,,,,,
KDG18_s42,fp16,torch,inherit,measured,386.0,386.0,490.0,684.0,724.0,724.0,386.0,0.0,104.0,194.0,40.0,0.0,45.78010940551758,191.1376953125,18.758010864257812
KDG18_s42,fp16,torch,LAZY,measured,386.0,386.0,490.0,684.0,724.0,724.0,386.0,0.0,104.0,194.0,40.0,0.0,45.78010940551758,191.1376953125,18.758010864257812
KDG18_s42,fp16,torch,EAGER,measured,988.0,1052.0,1096.0,1290.0,1330.0,1330.0,988.0,64.0,44.0,194.0,40.0,0.0,45.78010940551758,191.1376953125,18.758010864257812
KDG18_s42,fp16,cudart,inherit,cuda-python not installed,,,,,,,,,,,,,,,
KDG18_s42,fp16,cudart,LAZY,cuda-python not installed,,,,,,,,,,,,,,,
KDG18_s42,fp16,cudart,EAGER,cuda-python not installed,,,,,,,,,,,,,,,
KDG18_s42,fp32,torch,inherit,measured,386.0,386.0,506.0,904.0,1004.0,1004.0,386.0,0.0,120.0,398.0,100.0,0.0,117.87573623657227,391.1376953125,18.758010864257812
KDG18_s42,fp32,torch,LAZY,measured,386.0,386.0,506.0,904.0,1004.0,1004.0,386.0,0.0,120.0,398.0,100.0,0.0,117.87573623657227,391.1376953125,18.758010864257812
KDG18_s42,fp32,torch,EAGER,measured,988.0,1052.0,1170.0,1568.0,1608.0,1608.0,988.0,64.0,118.0,398.0,40.0,0.0,117.87573623657227,391.1376953125,18.758010864257812
KDG18_s42,fp32,cudart,inherit,cuda-python not installed,,,,,,,,,,,,,,,
KDG18_s42,fp32,cudart,LAZY,cuda-python not installed,,,,,,,,,,,,,,,
KDG18_s42,fp32,cudart,EAGER,cuda-python not installed,,,,,,,,,,,,,,,
PR18-K50_s42,int8,torch,inherit,measured,386.0,386.0,410.0,612.0,652.0,652.0,386.0,0.0,24.0,202.0,40.0,0.0,25.982379913330078,138.84765625,18.758010864257812
PR18-K50_s42,int8,torch,LAZY,measured,386.0,386.0,410.0,612.0,652.0,652.0,386.0,0.0,24.0,202.0,40.0,0.0,25.982379913330078,138.84765625,18.758010864257812
PR18-K50_s42,int8,torch,EAGER,measured,988.0,1052.0,1074.0,1218.0,1258.0,1258.0,988.0,64.0,22.0,144.0,40.0,0.0,25.982379913330078,138.84765625,18.758010864257812
PR18-K50_s42,int8,cudart,inherit,cuda-python not installed,,,,,,,,,,,,,,,
PR18-K50_s42,int8,cudart,LAZY,cuda-python not installed,,,,,,,,,,,,,,,
PR18-K50_s42,int8,cudart,EAGER,cuda-python not installed,,,,,,,,,,,,,,,
PR18-K50_s42,fp16,torch,inherit,measured,386.0,386.0,478.0,670.0,710.0,710.0,386.0,0.0,92.0,192.0,40.0,0.0,32.89901351928711,190.3564453125,18.758010864257812
PR18-K50_s42,fp16,torch,LAZY,measured,386.0,386.0,478.0,670.0,710.0,710.0,386.0,0.0,92.0,192.0,40.0,0.0,32.89901351928711,190.3564453125,18.758010864257812
PR18-K50_s42,fp16,torch,EAGER,measured,988.0,1052.0,1082.0,1276.0,1316.0,1316.0,988.0,64.0,30.0,194.0,40.0,0.0,32.89901351928711,190.3564453125,18.758010864257812
PR18-K50_s42,fp16,cudart,inherit,cuda-python not installed,,,,,,,,,,,,,,,
PR18-K50_s42,fp16,cudart,LAZY,cuda-python not installed,,,,,,,,,,,,,,,
PR18-K50_s42,fp16,cudart,EAGER,cuda-python not installed,,,,,,,,,,,,,,,
PR18-K50_s42,fp32,torch,inherit,no engine,,,,,,,,,,,,,,,
PR18-K50_s42,fp32,torch,LAZY,no engine,,,,,,,,,,,,,,,
PR18-K50_s42,fp32,torch,EAGER,no engine,,,,,,,,,,,,,,,
PR18-K50_s42,fp32,cudart,inherit,no engine,,,,,,,,,,,,,,,
PR18-K50_s42,fp32,cudart,LAZY,no engine,,,,,,,,,,,,,,,
PR18-K50_s42,fp32,cudart,EAGER,no engine,,,,,,,,,,,,,,,
R18A_s42,int8,torch,inherit,measured,386.0,386.0,416.0,618.0,658.0,658.0,386.0,0.0,30.0,202.0,40.0,0.0,32.78108596801758,138.84765625,18.758010864257812
R18A_s42,int8,torch,LAZY,measured,386.0,386.0,416.0,618.0,658.0,658.0,386.0,0.0,30.0,202.0,40.0,0.0,32.78108596801758,138.84765625,18.758010864257812
R18A_s42,int8,torch,EAGER,measured,988.0,1052.0,1080.0,1224.0,1264.0,1264.0,988.0,64.0,28.0,144.0,40.0,0.0,32.78108596801758,138.84765625,18.758010864257812
R18A_s42,int8,cudart,inherit,cuda-python not installed,,,,,,,,,,,,,,,
R18A_s42,int8,cudart,LAZY,cuda-python not installed,,,,,,,,,,,,,,,
R18A_s42,int8,cudart,EAGER,cuda-python not installed,,,,,,,,,,,,,,,
R18A_s42,fp16,torch,inherit,measured,386.0,386.0,490.0,684.0,724.0,724.0,386.0,0.0,104.0,194.0,40.0,0.0,46.13679885864258,191.1376953125,18.758010864257812
R18A_s42,fp16,torch,LAZY,measured,386.0,386.0,490.0,684.0,724.0,724.0,386.0,0.0,104.0,194.0,40.0,0.0,46.13679885864258,191.1376953125,18.758010864257812
R18A_s42,fp16,torch,EAGER,measured,988.0,1052.0,1096.0,1290.0,1330.0,1330.0,988.0,64.0,44.0,194.0,40.0,0.0,46.13679885864258,191.1376953125,18.758010864257812
R18A_s42,fp16,cudart,inherit,cuda-python not installed,,,,,,,,,,,,,,,
R18A_s42,fp16,cudart,LAZY,cuda-python not installed,,,,,,,,,,,,,,,
R18A_s42,fp16,cudart,EAGER,cuda-python not installed,,,,,,,,,,,,,,,
R18A_s42,fp32,torch,inherit,measured,386.0,386.0,506.0,904.0,1004.0,1004.0,386.0,0.0,120.0,398.0,100.0,0.0,117.93270492553711,391.1376953125,18.758010864257812
R18A_s42,fp32,torch,LAZY,measured,386.0,386.0,506.0,904.0,1004.0,1004.0,386.0,0.0,120.0,398.0,100.0,0.0,117.93270492553711,391.1376953125,18.758010864257812
R18A_s42,fp32,torch,EAGER,measured,988.0,1052.0,1170.0,1568.0,1608.0,1608.0,988.0,64.0,118.0,398.0,40.0,0.0,117.93270492553711,391.1376953125,18.758010864257812
R18A_s42,fp32,cudart,inherit,cuda-python not installed,,,,,,,,,,,,,,,
R18A_s42,fp32,cudart,LAZY,cuda-python not installed,,,,,,,,,,,,,,,
R18A_s42,fp32,cudart,EAGER,cuda-python not installed,,,,,,,,,,,,,,,
~~~

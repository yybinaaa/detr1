# Issue #155 执行回报

评估结论：有建议但已执行。全部适用作业已执行，实验2 ORT FP32重放验证失败；未宣称全部验证通过。三方法s43门均未通过，42/44与draw1/2未触发；没有训练或修改配方。

运行源码：2607649f85e00cf72f01c580931315c304727591；归档提交：dcd4ea1752e357dbc3fefcef2bcd443dbc111060。
结果目录：results/rtdetr_vs_yolo26_ptq155_2026-11-23；README包含实验1–10状态、三种子/三方法及P95表。

50项CPU测试通过、0skip。六原模型recorder均complete，解析内容与现有记录一致；catalog RC0，内容未变。派生PTQ臂不注册为新训练模型。

## 耗时、资源与异常

首轮五臂原生命令 2115.046177 秒；首构建357.123858秒。新输出文件总字节数 311223309；原生作业时间跨度 4578.099840 秒，含并发、排队和身份核查，不作为GPU计费时长。
单4090、GPU串行、CPU并发上限2；P95时批量CPU已结束。采样最大显存 10257 MiB；采样值非连续硬件峰值，首构建没有独立完整峰值序列。

实验2失败尾部（原生RC1，首次完整日志/NPZ保留）：

~~~text
ValueError: Replayed outputs disagree with their historical COCO detections; see replay.json
~~~

TRT FP16/INT8在60张探针上均逐框bit-exact；ORT FP32 0/60通过。已核图像、冻结#151预处理、ONNX、引擎/预测及运行库身份；历史输入张量dump缺失，当前重建张量不能当成历史张量直接比较。失败原因未确定，排序和容差保持原值；四组独立TRT测速在身份核查后续接，原partial及RC1凭证保留。

## recorder引用

|原模型|记录|状态|与已有内容一致|
|---|---|---|---|
|R18A_s42|research_index/records/R18A_s42.json|complete|True|
|R18A_s43|research_index/records/R18A_s43.json|complete|True|
|R18A_s44|research_index/records/R18A_s44.json|complete|True|
|KDG18_s42|research_index/records/KDG18_s42.json|complete|True|
|KDG18_s43|research_index/records/KDG18_s43.json|complete|True|
|KDG18_s44|research_index/records/KDG18_s44.json|complete|True|

catalog：research_index/experiment_catalog.json；不改原训练档案、best/last或旧research_index记录。

## 实际命令与退出码

以下命令均使用固定源码；服务器绝对路径对应真实输入，环境和控制脚本保留私有审计。原训练目录未执行Git。完整参数及日志SHA见结果目录native_commands.json。

~~~bash
bash /tmp/detr1_issue155_source_20261123_v1/rtdetr_vs_yolo26/run.sh ptq-cohort --baseline-list /home/seu/Desktop/detr/rtdetr_vs_yolo26/quant/calib_images.txt --baseline-build /home/seu/Desktop/detr/outputs/rtdetr_vs_yolo26/KDG18_s43/quant/int8_build.json --split-manifest /home/seu/Desktop/detr/outputs/rtdetr_vs_yolo26/kdg18_ptq_parallel_issue155_t1cq7jpz/split_with_hashes.json --seed 0 --output /home/seu/Desktop/detr/outputs/rtdetr_vs_yolo26/kdg18_ptq_parallel_issue155_t1cq7jpz/cohort_0
~~~
RC=0；墙钟=0.073384秒。

~~~bash
bash /tmp/detr1_issue155_source_20261123_v1/rtdetr_vs_yolo26/run.sh ptq-cohort --baseline-list /home/seu/Desktop/detr/rtdetr_vs_yolo26/quant/calib_images.txt --baseline-build /home/seu/Desktop/detr/outputs/rtdetr_vs_yolo26/KDG18_s43/quant/int8_build.json --split-manifest /home/seu/Desktop/detr/outputs/rtdetr_vs_yolo26/kdg18_ptq_parallel_issue155_t1cq7jpz/split_with_hashes.json --seed 1 --output /home/seu/Desktop/detr/outputs/rtdetr_vs_yolo26/kdg18_ptq_parallel_issue155_t1cq7jpz/cohort_1
~~~
RC=0；墙钟=0.072511秒。

~~~bash
bash /tmp/detr1_issue155_source_20261123_v1/rtdetr_vs_yolo26/run.sh ptq-cohort --baseline-list /home/seu/Desktop/detr/rtdetr_vs_yolo26/quant/calib_images.txt --baseline-build /home/seu/Desktop/detr/outputs/rtdetr_vs_yolo26/KDG18_s43/quant/int8_build.json --split-manifest /home/seu/Desktop/detr/outputs/rtdetr_vs_yolo26/kdg18_ptq_parallel_issue155_t1cq7jpz/split_with_hashes.json --seed 2 --output /home/seu/Desktop/detr/outputs/rtdetr_vs_yolo26/kdg18_ptq_parallel_issue155_t1cq7jpz/cohort_2
~~~
RC=0；墙钟=0.157131秒。

~~~bash
/home/seu/Desktop/detr/benchmarks/.venv/bin/python /home/seu/Desktop/detr/.code_sync/issue155_20261123_v1/audit_cpu155.py
~~~
RC=0；墙钟=0.573340秒。

~~~bash
/home/seu/Desktop/detr/benchmarks/.venv/bin/python -m unittest -v rtdetr_vs_yolo26.tests.test_calib_cohort rtdetr_vs_yolo26.tests.test_paired_int8_errors rtdetr_vs_yolo26.tests.test_paired_replay rtdetr_vs_yolo26.tests.test_paired_timing rtdetr_vs_yolo26.tests.test_ptq_distillation rtdetr_vs_yolo26.tests.test_ptq_output_swap rtdetr_vs_yolo26.tests.test_ptq_threshold_transfer rtdetr_vs_yolo26.tests.test_ptq_trial rtdetr_vs_yolo26.tests.test_oracle_ap
~~~
RC=0；墙钟=0.372634秒。

~~~bash
/home/seu/Desktop/detr/benchmarks/.venv/bin/python /tmp/detr1_issue155_source_20261123_v1/rtdetr_vs_yolo26/quant/ptq_distillation.py --output /home/seu/Desktop/detr/outputs/rtdetr_vs_yolo26/kdg18_ptq_parallel_issue155_t1cq7jpz/distillation_precision.json
~~~
RC=0；墙钟=0.040196秒。

~~~bash
bash /tmp/detr1_issue155_source_20261123_v1/rtdetr_vs_yolo26/run.sh ptq-errors --annotations /home/seu/Desktop/detr/data/weld_only/annotations/instances_val.json --fp16 /home/seu/Desktop/detr/outputs/rtdetr_vs_yolo26/KDG18_s42/quant/tensorrt_fp16_predictions.json --int8 /home/seu/Desktop/detr/outputs/rtdetr_vs_yolo26/KDG18_s42/quant/tensorrt_int8_predictions.json --score 0.5 --fp-per-image 1 --iou 0.50 --output /home/seu/Desktop/detr/outputs/rtdetr_vs_yolo26/kdg18_ptq_parallel_issue155_t1cq7jpz/errors_KDG18_s42_0.50 --max-probes 64 --fp16-engine-sha256 1d029023ce169bd3672e23dbd573f6dca058bf3b32fed43aec37ccd3ba6515dc --int8-engine-sha256 1954528c229b208619b4ee26659f489d8c0647396d6d3dd8b5b85ed52386a578
~~~
RC=0；墙钟=0.824204秒。

~~~bash
bash /tmp/detr1_issue155_source_20261123_v1/rtdetr_vs_yolo26/run.sh ptq-errors --annotations /home/seu/Desktop/detr/data/weld_only/annotations/instances_val.json --fp16 /home/seu/Desktop/detr/outputs/rtdetr_vs_yolo26/KDG18_s42/quant/tensorrt_fp16_predictions.json --int8 /home/seu/Desktop/detr/outputs/rtdetr_vs_yolo26/KDG18_s42/quant/tensorrt_int8_predictions.json --score 0.5 --fp-per-image 1 --iou 0.75 --output /home/seu/Desktop/detr/outputs/rtdetr_vs_yolo26/kdg18_ptq_parallel_issue155_t1cq7jpz/errors_KDG18_s42_0.75 --max-probes 64 --fp16-engine-sha256 1d029023ce169bd3672e23dbd573f6dca058bf3b32fed43aec37ccd3ba6515dc --int8-engine-sha256 1954528c229b208619b4ee26659f489d8c0647396d6d3dd8b5b85ed52386a578
~~~
RC=0；墙钟=0.930450秒。

~~~bash
bash /tmp/detr1_issue155_source_20261123_v1/rtdetr_vs_yolo26/run.sh ptq-errors --annotations /home/seu/Desktop/detr/data/weld_only/annotations/instances_val.json --fp16 /home/seu/Desktop/detr/outputs/rtdetr_vs_yolo26/KDG18_s43/quant/tensorrt_fp16_predictions.json --int8 /home/seu/Desktop/detr/outputs/rtdetr_vs_yolo26/KDG18_s43/quant/tensorrt_int8_predictions.json --score 0.5 --fp-per-image 1 --iou 0.50 --output /home/seu/Desktop/detr/outputs/rtdetr_vs_yolo26/kdg18_ptq_parallel_issue155_t1cq7jpz/errors_KDG18_s43_0.50 --max-probes 64 --fp16-engine-sha256 a9e3bc2401977c34e6d26d82bb7b7326268942d0447b4524ed58613af6f227ad --int8-engine-sha256 382de443f1bcba1da9d2cf80c1798cb794abe5e62d878704d497e5ebec105363
~~~
RC=0；墙钟=0.773631秒。

~~~bash
bash /tmp/detr1_issue155_source_20261123_v1/rtdetr_vs_yolo26/run.sh ptq-errors --annotations /home/seu/Desktop/detr/data/weld_only/annotations/instances_val.json --fp16 /home/seu/Desktop/detr/outputs/rtdetr_vs_yolo26/KDG18_s43/quant/tensorrt_fp16_predictions.json --int8 /home/seu/Desktop/detr/outputs/rtdetr_vs_yolo26/KDG18_s43/quant/tensorrt_int8_predictions.json --score 0.5 --fp-per-image 1 --iou 0.75 --output /home/seu/Desktop/detr/outputs/rtdetr_vs_yolo26/kdg18_ptq_parallel_issue155_t1cq7jpz/errors_KDG18_s43_0.75 --max-probes 64 --fp16-engine-sha256 a9e3bc2401977c34e6d26d82bb7b7326268942d0447b4524ed58613af6f227ad --int8-engine-sha256 382de443f1bcba1da9d2cf80c1798cb794abe5e62d878704d497e5ebec105363
~~~
RC=0；墙钟=0.924665秒。

~~~bash
bash /tmp/detr1_issue155_source_20261123_v1/rtdetr_vs_yolo26/run.sh ptq-errors --annotations /home/seu/Desktop/detr/data/weld_only/annotations/instances_val.json --fp16 /home/seu/Desktop/detr/outputs/rtdetr_vs_yolo26/KDG18_s44/quant/tensorrt_fp16_predictions.json --int8 /home/seu/Desktop/detr/outputs/rtdetr_vs_yolo26/KDG18_s44/quant/tensorrt_int8_predictions.json --score 0.5 --fp-per-image 1 --iou 0.50 --output /home/seu/Desktop/detr/outputs/rtdetr_vs_yolo26/kdg18_ptq_parallel_issue155_t1cq7jpz/errors_KDG18_s44_0.50 --max-probes 64 --fp16-engine-sha256 db486a5ce9127836bb44e937d2d08a2b51f57fd649e2edf398edde90549eb705 --int8-engine-sha256 d6b11f524b658d28d2d3d37cbae7b5344a4b4e8b9e4afc7356366a98fefc24b9
~~~
RC=0；墙钟=0.786712秒。

~~~bash
bash /tmp/detr1_issue155_source_20261123_v1/rtdetr_vs_yolo26/run.sh ptq-errors --annotations /home/seu/Desktop/detr/data/weld_only/annotations/instances_val.json --fp16 /home/seu/Desktop/detr/outputs/rtdetr_vs_yolo26/KDG18_s44/quant/tensorrt_fp16_predictions.json --int8 /home/seu/Desktop/detr/outputs/rtdetr_vs_yolo26/KDG18_s44/quant/tensorrt_int8_predictions.json --score 0.5 --fp-per-image 1 --iou 0.75 --output /home/seu/Desktop/detr/outputs/rtdetr_vs_yolo26/kdg18_ptq_parallel_issue155_t1cq7jpz/errors_KDG18_s44_0.75 --max-probes 64 --fp16-engine-sha256 db486a5ce9127836bb44e937d2d08a2b51f57fd649e2edf398edde90549eb705 --int8-engine-sha256 d6b11f524b658d28d2d3d37cbae7b5344a4b4e8b9e4afc7356366a98fefc24b9
~~~
RC=0；墙钟=0.924740秒。

~~~bash
bash /tmp/detr1_issue155_source_20261123_v1/rtdetr_vs_yolo26/run.sh ptq-errors --annotations /home/seu/Desktop/detr/data/weld_only/annotations/instances_val.json --fp16 /home/seu/Desktop/detr/outputs/rtdetr_vs_yolo26/R18A_s43/quant/tensorrt_fp16_predictions.json --int8 /home/seu/Desktop/detr/outputs/rtdetr_vs_yolo26/R18A_s43/quant/tensorrt_int8_predictions.json --score 0.5 --fp-per-image 1 --iou 0.50 --output /home/seu/Desktop/detr/outputs/rtdetr_vs_yolo26/kdg18_ptq_parallel_issue155_t1cq7jpz/errors_R18A_s43_0.50 --max-probes 64 --fp16-engine-sha256 194d7fda93a427a8cd77cc48066afa36eb4772e8879cca99ebea9e3a3930f6d8 --int8-engine-sha256 6748dce11e8c2bae24801c9daeeced63c908c09bc6561df90dd362ba5d6897cf
~~~
RC=0；墙钟=0.774791秒。

~~~bash
bash /tmp/detr1_issue155_source_20261123_v1/rtdetr_vs_yolo26/run.sh ptq-errors --annotations /home/seu/Desktop/detr/data/weld_only/annotations/instances_val.json --fp16 /home/seu/Desktop/detr/outputs/rtdetr_vs_yolo26/R18A_s43/quant/tensorrt_fp16_predictions.json --int8 /home/seu/Desktop/detr/outputs/rtdetr_vs_yolo26/R18A_s43/quant/tensorrt_int8_predictions.json --score 0.5 --fp-per-image 1 --iou 0.75 --output /home/seu/Desktop/detr/outputs/rtdetr_vs_yolo26/kdg18_ptq_parallel_issue155_t1cq7jpz/errors_R18A_s43_0.75 --max-probes 64 --fp16-engine-sha256 194d7fda93a427a8cd77cc48066afa36eb4772e8879cca99ebea9e3a3930f6d8 --int8-engine-sha256 6748dce11e8c2bae24801c9daeeced63c908c09bc6561df90dd362ba5d6897cf
~~~
RC=0；墙钟=0.924642秒。

~~~bash
bash /tmp/detr1_issue155_source_20261123_v1/rtdetr_vs_yolo26/run.sh ptq-errors --annotations /home/seu/Desktop/detr/data/weld_only/annotations/instances_val.json --fp16 /home/seu/Desktop/detr/outputs/rtdetr_vs_yolo26/KDG18_s43/quant/tensorrt_fp16_predictions.json --int8 /home/seu/Desktop/detr/outputs/rtdetr_vs_yolo26/kdg18_ptq_parallel_issue155_t1cq7jpz/s43/baseline/quant/tensorrt_int8_predictions.json --score 0.5 --fp-per-image 1 --iou 0.50 --output /home/seu/Desktop/detr/outputs/rtdetr_vs_yolo26/kdg18_ptq_parallel_issue155_t1cq7jpz/errors_s43_baseline
~~~
RC=0；墙钟=0.773431秒。

~~~bash
bash /tmp/detr1_issue155_source_20261123_v1/rtdetr_vs_yolo26/run.sh ptq-errors --annotations /home/seu/Desktop/detr/data/weld_only/annotations/instances_val.json --fp16 /home/seu/Desktop/detr/outputs/rtdetr_vs_yolo26/KDG18_s43/quant/tensorrt_fp16_predictions.json --int8 /home/seu/Desktop/detr/outputs/rtdetr_vs_yolo26/kdg18_ptq_parallel_issue155_t1cq7jpz/s43/cohort/quant/tensorrt_int8_predictions.json --score 0.5 --fp-per-image 1 --iou 0.50 --output /home/seu/Desktop/detr/outputs/rtdetr_vs_yolo26/kdg18_ptq_parallel_issue155_t1cq7jpz/errors_s43_cohort
~~~
RC=0；墙钟=0.774168秒。

~~~bash
bash /tmp/detr1_issue155_source_20261123_v1/rtdetr_vs_yolo26/run.sh ptq-errors --annotations /home/seu/Desktop/detr/data/weld_only/annotations/instances_val.json --fp16 /home/seu/Desktop/detr/outputs/rtdetr_vs_yolo26/KDG18_s43/quant/tensorrt_fp16_predictions.json --int8 /home/seu/Desktop/detr/outputs/rtdetr_vs_yolo26/kdg18_ptq_parallel_issue155_t1cq7jpz/s43/minmax_cohort/quant/tensorrt_int8_predictions.json --score 0.5 --fp-per-image 1 --iou 0.50 --output /home/seu/Desktop/detr/outputs/rtdetr_vs_yolo26/kdg18_ptq_parallel_issue155_t1cq7jpz/errors_s43_minmax_cohort
~~~
RC=0；墙钟=0.874079秒。

~~~bash
bash /tmp/detr1_issue155_source_20261123_v1/rtdetr_vs_yolo26/run.sh ptq-errors --annotations /home/seu/Desktop/detr/data/weld_only/annotations/instances_val.json --fp16 /home/seu/Desktop/detr/outputs/rtdetr_vs_yolo26/KDG18_s43/quant/tensorrt_fp16_predictions.json --int8 /home/seu/Desktop/detr/outputs/rtdetr_vs_yolo26/kdg18_ptq_parallel_issue155_t1cq7jpz/s43/minmax/quant/tensorrt_int8_predictions.json --score 0.5 --fp-per-image 1 --iou 0.50 --output /home/seu/Desktop/detr/outputs/rtdetr_vs_yolo26/kdg18_ptq_parallel_issue155_t1cq7jpz/errors_s43_minmax
~~~
RC=0；墙钟=0.887900秒。

~~~bash
bash /tmp/detr1_issue155_source_20261123_v1/rtdetr_vs_yolo26/run.sh ptq-errors --annotations /home/seu/Desktop/detr/data/weld_only/annotations/instances_val.json --fp16 /home/seu/Desktop/detr/outputs/rtdetr_vs_yolo26/KDG18_s43/quant/tensorrt_fp16_predictions.json --int8 /home/seu/Desktop/detr/outputs/rtdetr_vs_yolo26/kdg18_ptq_parallel_issue155_t1cq7jpz/s43/repeat_baseline/quant/tensorrt_int8_predictions.json --score 0.5 --fp-per-image 1 --iou 0.50 --output /home/seu/Desktop/detr/outputs/rtdetr_vs_yolo26/kdg18_ptq_parallel_issue155_t1cq7jpz/errors_s43_repeat_baseline
~~~
RC=0；墙钟=0.823613秒。

~~~bash
/home/seu/Desktop/detr/benchmarks/weld_only/.venv_quant/bin/python -c 'import tensorrt as t,torch,onnxruntime as o,json; print(json.dumps(dict(tensorrt=t.__version__,torch=torch.__version__,onnxruntime=o.__version__))); assert t.__version__=="10.13.3.9"'
~~~
RC=0；墙钟=0.701767秒。

~~~bash
/home/seu/Desktop/detr/benchmarks/.venv/bin/python /tmp/detr1_issue155_source_20261123_v1/.agents/skills/paper-experiment-recorder/scripts/record_experiment.py inspect results/runs/rtdetr_vs_yolo26/KDG18_s42 --repo-root /tmp/detr1_issue155_publish_20261123_v1
~~~
RC=0；墙钟=0.072698秒。

~~~bash
/home/seu/Desktop/detr/benchmarks/.venv/bin/python /tmp/detr1_issue155_source_20261123_v1/.agents/skills/paper-experiment-recorder/scripts/record_experiment.py inspect results/runs/rtdetr_vs_yolo26/KDG18_s43 --repo-root /tmp/detr1_issue155_publish_20261123_v1
~~~
RC=0；墙钟=0.072342秒。

~~~bash
/home/seu/Desktop/detr/benchmarks/.venv/bin/python /tmp/detr1_issue155_source_20261123_v1/.agents/skills/paper-experiment-recorder/scripts/record_experiment.py inspect results/runs/rtdetr_vs_yolo26/KDG18_s44 --repo-root /tmp/detr1_issue155_publish_20261123_v1
~~~
RC=0；墙钟=0.040035秒。

~~~bash
/home/seu/Desktop/detr/benchmarks/.venv/bin/python /tmp/detr1_issue155_source_20261123_v1/.agents/skills/paper-experiment-recorder/scripts/record_experiment.py inspect results/runs/rtdetr_vs_yolo26/R18A_s42 --repo-root /tmp/detr1_issue155_publish_20261123_v1
~~~
RC=0；墙钟=0.072749秒。

~~~bash
/home/seu/Desktop/detr/benchmarks/.venv/bin/python /tmp/detr1_issue155_source_20261123_v1/.agents/skills/paper-experiment-recorder/scripts/record_experiment.py inspect results/runs/rtdetr_vs_yolo26/R18A_s43 --repo-root /tmp/detr1_issue155_publish_20261123_v1
~~~
RC=0；墙钟=0.072647秒。

~~~bash
/home/seu/Desktop/detr/benchmarks/.venv/bin/python /tmp/detr1_issue155_source_20261123_v1/.agents/skills/paper-experiment-recorder/scripts/record_experiment.py inspect results/runs/rtdetr_vs_yolo26/R18A_s44 --repo-root /tmp/detr1_issue155_publish_20261123_v1
~~~
RC=0；墙钟=0.072672秒。

~~~bash
/home/seu/Desktop/detr/benchmarks/weld_only/.venv_quant/bin/python -c 'import sys,json,hashlib,pathlib
R=pathlib.Path('"'"'/home/seu/Desktop/detr'"'"');D=R/'"'"'.code_sync/issue155_20261123_v1'"'"'
C=pathlib.Path('"'"'/tmp/detr1_issue155_source_20261123_v1'"'"');OLD=pathlib.Path('"'"'/tmp/detr1_issue151_source_20261122_v1'"'"')
sys.path.insert(0,str(D));from common155 import sha,read,save,emit,frozen
frozen(full=True)
cfg=read(D/'"'"'config155.json'"'"');OUT=pathlib.Path(cfg['"'"'output'"'"']);r=read(OUT/'"'"'replay_s43/replay.json'"'"')
for b,info in r['"'"'backends'"'"'].items():
 assert sha(info['"'"'engine_path'"'"'])==info['"'"'engine_sha256'"'"']
 path=R/'"'"'outputs/rtdetr_vs_yolo26/KDG18_s43/quant'"'"'/('"'"'onnxruntime_fp32_predictions.json'"'"' if b=='"'"'fp32'"'"' else '"'"'tensorrt_'"'"'+b+'"'"'_predictions.json'"'"')
 assert sha(path)==info['"'"'predictions_sha256'"'"']
for n in ['"'"'pipeline.py'"'"','"'"'evaluate_backend.py'"'"']:
 assert sha(C/'"'"'rtdetr_vs_yolo26/quant'"'"'/n)==sha(OLD/'"'"'rtdetr_vs_yolo26/quant'"'"'/n),n
sys.path.insert(0,str(OLD/'"'"'rtdetr_vs_yolo26'"'"'))
from quant import pipeline
verified=[]
for row in r['"'"'images'"'"']:
 p=R/'"'"'data/weld_only/images/val'"'"'/row['"'"'file_name'"'"'];raw=p.read_bytes()
 x,transform,wh=pipeline.transform_rtdetr(pipeline.decode_rtdetr(raw))
 assert hashlib.sha256(raw).hexdigest()==row['"'"'source_image_sha256'"'"']
 assert hashlib.sha256(x).hexdigest()==row['"'"'input_sha256'"'"']
 assert list(wh)==row['"'"'original_wh'"'"'] and list(x.shape)==row['"'"'input_shape'"'"'] and str(x.dtype)==row['"'"'input_dtype'"'"']
 verified.append(row['"'"'image_id'"'"'])
import onnxruntime,torch,tensorrt
old_env=read(R/'"'"'outputs/rtdetr_vs_yolo26/KDG18_s43/quant/onnxruntime_fp32_latency.json'"'"')['"'"'environment'"'"']
old_versions={k:old_env.get(k) for k in ['"'"'python'"'"','"'"'torch'"'"','"'"'onnxruntime'"'"','"'"'tensorrt'"'"','"'"'cuda'"'"']}
new_versions=dict(torch=torch.__version__,onnxruntime=onnxruntime.__version__,tensorrt=tensorrt.__version__)
summary={}
for b in r['"'"'backends'"'"']:
 checks=[row['"'"'checks'"'"'][b] for row in r['"'"'images'"'"']]
 summary[b]=dict(total=len(checks),passed=sum(c['"'"'passed'"'"'] for c in checks),count_mismatches=sum(c['"'"'count'"'"']!=c['"'"'stored_count'"'"'] for c in checks),max_score_abs_diff=max(c['"'"'max_score_abs_diff'"'"'] for c in checks),max_bbox_abs_diff_px=max(c['"'"'max_bbox_abs_diff_px'"'"'] for c in checks))
assert summary['"'"'fp16'"'"']['"'"'passed'"'"']==summary['"'"'int8'"'"']['"'"'passed'"'"']==60
assert summary['"'"'fp16'"'"']['"'"'max_score_abs_diff'"'"']==summary['"'"'fp16'"'"']['"'"'max_bbox_abs_diff_px'"'"']==summary['"'"'int8'"'"']['"'"'max_score_abs_diff'"'"']==summary['"'"'int8'"'"']['"'"'max_bbox_abs_diff_px'"'"']==0
proof=dict(input_identity_verified=True,images_verified=len(verified),image_ids=verified,engine_onnx_prediction_identity_verified=True,original151_input_tensors_byte_identical=True,original151_pipeline_and_backend_source_bytes_identical=True,historical_runtime_versions=old_versions,current_runtime_versions=new_versions,backend_checks=summary,replay_rc=1,score_atol_unchanged=1e-5,box_atol_original_px_unchanged=.001,ort_mismatch_cause='"'"'not established; no threshold/ordering/code changes made'"'"',trt_pair_checks_bit_exact=True,at=__import__('"'"'time'"'"').time())
save(D/'"'"'replay_identity155_verified.json'"'"',proof);emit('"'"'IDENT155'"'"',proof)
'
~~~
RC=0；墙钟=13.023277秒。

~~~bash
bash /tmp/detr1_issue155_source_20261123_v1/rtdetr_vs_yolo26/run.sh ptq-replay --run /home/seu/Desktop/detr/outputs/rtdetr_vs_yolo26/KDG18_s43 --probe /home/seu/Desktop/detr/outputs/rtdetr_vs_yolo26/kdg18_ptq_parallel_issue155_t1cq7jpz/errors_KDG18_s43_0.50/probe_images.json --include-ort --output /home/seu/Desktop/detr/outputs/rtdetr_vs_yolo26/kdg18_ptq_parallel_issue155_t1cq7jpz/replay_s43
~~~
RC=1；墙钟=32.717227秒。

~~~bash
bash /tmp/detr1_issue155_source_20261123_v1/rtdetr_vs_yolo26/run.sh split --check
~~~
RC=0；墙钟=5.673040秒。

~~~bash
bash /tmp/detr1_issue155_source_20261123_v1/rtdetr_vs_yolo26/run.sh split --output /home/seu/Desktop/detr/outputs/rtdetr_vs_yolo26/kdg18_ptq_parallel_issue155_t1cq7jpz/split_with_hashes.json
~~~
RC=0；墙钟=11.574283秒。

~~~bash
bash /tmp/detr1_issue155_source_20261123_v1/rtdetr_vs_yolo26/run.sh ptq-output-swap --run /home/seu/Desktop/detr/outputs/rtdetr_vs_yolo26/KDG18_s43 --annotations /home/seu/Desktop/detr/data/weld_only/annotations/instances_val.json --match-iou 0.50 --output /home/seu/Desktop/detr/outputs/rtdetr_vs_yolo26/kdg18_ptq_parallel_issue155_t1cq7jpz/swap_KDG18_s43_0.50
~~~
RC=0；墙钟=9.781869秒。

~~~bash
bash /tmp/detr1_issue155_source_20261123_v1/rtdetr_vs_yolo26/run.sh ptq-output-swap --run /home/seu/Desktop/detr/outputs/rtdetr_vs_yolo26/KDG18_s43 --annotations /home/seu/Desktop/detr/data/weld_only/annotations/instances_val.json --match-iou 0.75 --output /home/seu/Desktop/detr/outputs/rtdetr_vs_yolo26/kdg18_ptq_parallel_issue155_t1cq7jpz/swap_KDG18_s43_0.75
~~~
RC=0；墙钟=9.786729秒。

~~~bash
bash /tmp/detr1_issue155_source_20261123_v1/rtdetr_vs_yolo26/run.sh ptq-output-swap --run /home/seu/Desktop/detr/outputs/rtdetr_vs_yolo26/R18A_s43 --annotations /home/seu/Desktop/detr/data/weld_only/annotations/instances_val.json --match-iou 0.50 --output /home/seu/Desktop/detr/outputs/rtdetr_vs_yolo26/kdg18_ptq_parallel_issue155_t1cq7jpz/swap_R18A_s43_0.50
~~~
RC=0；墙钟=9.793250秒。

~~~bash
bash /tmp/detr1_issue155_source_20261123_v1/rtdetr_vs_yolo26/run.sh ptq-output-swap --run /home/seu/Desktop/detr/outputs/rtdetr_vs_yolo26/R18A_s43 --annotations /home/seu/Desktop/detr/data/weld_only/annotations/instances_val.json --match-iou 0.75 --output /home/seu/Desktop/detr/outputs/rtdetr_vs_yolo26/kdg18_ptq_parallel_issue155_t1cq7jpz/swap_R18A_s43_0.75
~~~
RC=0；墙钟=9.745953秒。

~~~bash
bash /tmp/detr1_issue155_source_20261123_v1/rtdetr_vs_yolo26/run.sh ptq-threshold-transfer --run /home/seu/Desktop/detr/outputs/rtdetr_vs_yolo26/KDG18_s42 --annotations /home/seu/Desktop/detr/data/weld_only/annotations/instances_val.json --split-manifest /home/seu/Desktop/detr/outputs/rtdetr_vs_yolo26/kdg18_ptq_parallel_issue155_t1cq7jpz/split_with_hashes.json --budgets 0.1 0.5 1 --seed 151 --iou 0.50 --output /home/seu/Desktop/detr/outputs/rtdetr_vs_yolo26/kdg18_ptq_parallel_issue155_t1cq7jpz/threshold_KDG18_s42
~~~
RC=0；墙钟=0.773932秒。

~~~bash
bash /tmp/detr1_issue155_source_20261123_v1/rtdetr_vs_yolo26/run.sh ptq-threshold-transfer --run /home/seu/Desktop/detr/outputs/rtdetr_vs_yolo26/KDG18_s43 --annotations /home/seu/Desktop/detr/data/weld_only/annotations/instances_val.json --split-manifest /home/seu/Desktop/detr/outputs/rtdetr_vs_yolo26/kdg18_ptq_parallel_issue155_t1cq7jpz/split_with_hashes.json --budgets 0.1 0.5 1 --seed 151 --iou 0.50 --output /home/seu/Desktop/detr/outputs/rtdetr_vs_yolo26/kdg18_ptq_parallel_issue155_t1cq7jpz/threshold_KDG18_s43
~~~
RC=0；墙钟=0.774443秒。

~~~bash
bash /tmp/detr1_issue155_source_20261123_v1/rtdetr_vs_yolo26/run.sh ptq-threshold-transfer --run /home/seu/Desktop/detr/outputs/rtdetr_vs_yolo26/KDG18_s44 --annotations /home/seu/Desktop/detr/data/weld_only/annotations/instances_val.json --split-manifest /home/seu/Desktop/detr/outputs/rtdetr_vs_yolo26/kdg18_ptq_parallel_issue155_t1cq7jpz/split_with_hashes.json --budgets 0.1 0.5 1 --seed 151 --iou 0.50 --output /home/seu/Desktop/detr/outputs/rtdetr_vs_yolo26/kdg18_ptq_parallel_issue155_t1cq7jpz/threshold_KDG18_s44
~~~
RC=0；墙钟=0.834734秒。

~~~bash
bash /tmp/detr1_issue155_source_20261123_v1/rtdetr_vs_yolo26/run.sh ptq-threshold-transfer --run /home/seu/Desktop/detr/outputs/rtdetr_vs_yolo26/R18A_s43 --annotations /home/seu/Desktop/detr/data/weld_only/annotations/instances_val.json --split-manifest /home/seu/Desktop/detr/outputs/rtdetr_vs_yolo26/kdg18_ptq_parallel_issue155_t1cq7jpz/split_with_hashes.json --budgets 0.1 0.5 1 --seed 151 --iou 0.50 --output /home/seu/Desktop/detr/outputs/rtdetr_vs_yolo26/kdg18_ptq_parallel_issue155_t1cq7jpz/threshold_R18A_s43
~~~
RC=0；墙钟=0.824012秒。

~~~bash
bash /tmp/detr1_issue155_source_20261123_v1/rtdetr_vs_yolo26/run.sh ptq-timing --fp16-run /home/seu/Desktop/detr/outputs/rtdetr_vs_yolo26/KDG18_s43 --int8-run /home/seu/Desktop/detr/outputs/rtdetr_vs_yolo26/kdg18_ptq_parallel_issue155_t1cq7jpz/s43/baseline --rounds 4 --cycles 1 --executions 1000 --warmup 50 --output /home/seu/Desktop/detr/outputs/rtdetr_vs_yolo26/kdg18_ptq_parallel_issue155_t1cq7jpz/timing_s43_baseline
~~~
RC=0；墙钟=377.315321秒。

~~~bash
bash /tmp/detr1_issue155_source_20261123_v1/rtdetr_vs_yolo26/run.sh ptq-timing --fp16-run /home/seu/Desktop/detr/outputs/rtdetr_vs_yolo26/KDG18_s43 --int8-run /home/seu/Desktop/detr/outputs/rtdetr_vs_yolo26/kdg18_ptq_parallel_issue155_t1cq7jpz/s43/cohort --rounds 4 --cycles 1 --executions 1000 --warmup 50 --output /home/seu/Desktop/detr/outputs/rtdetr_vs_yolo26/kdg18_ptq_parallel_issue155_t1cq7jpz/timing_s43_cohort
~~~
RC=0；墙钟=379.630807秒。

~~~bash
bash /tmp/detr1_issue155_source_20261123_v1/rtdetr_vs_yolo26/run.sh ptq-timing --fp16-run /home/seu/Desktop/detr/outputs/rtdetr_vs_yolo26/KDG18_s43 --int8-run /home/seu/Desktop/detr/outputs/rtdetr_vs_yolo26/kdg18_ptq_parallel_issue155_t1cq7jpz/s43/minmax_cohort --rounds 4 --cycles 1 --executions 1000 --warmup 50 --output /home/seu/Desktop/detr/outputs/rtdetr_vs_yolo26/kdg18_ptq_parallel_issue155_t1cq7jpz/timing_s43_minmax_cohort
~~~
RC=0；墙钟=378.080307秒。

~~~bash
bash /tmp/detr1_issue155_source_20261123_v1/rtdetr_vs_yolo26/run.sh ptq-timing --fp16-run /home/seu/Desktop/detr/outputs/rtdetr_vs_yolo26/KDG18_s43 --int8-run /home/seu/Desktop/detr/outputs/rtdetr_vs_yolo26/kdg18_ptq_parallel_issue155_t1cq7jpz/s43/minmax --rounds 4 --cycles 1 --executions 1000 --warmup 50 --output /home/seu/Desktop/detr/outputs/rtdetr_vs_yolo26/kdg18_ptq_parallel_issue155_t1cq7jpz/timing_s43_minmax
~~~
RC=0；墙钟=377.423900秒。

~~~bash
bash /tmp/detr1_issue155_source_20261123_v1/rtdetr_vs_yolo26/run.sh ptq-trial --run /home/seu/Desktop/detr/outputs/rtdetr_vs_yolo26/KDG18_s43 --baseline-list /home/seu/Desktop/detr/outputs/rtdetr_vs_yolo26/kdg18_ptq_parallel_issue155_t1cq7jpz/cohort_0/original.txt --arms repeat_baseline minmax cohort minmax_cohort --output /home/seu/Desktop/detr/outputs/rtdetr_vs_yolo26/kdg18_ptq_parallel_issue155_t1cq7jpz/s43 --cohort-list /home/seu/Desktop/detr/outputs/rtdetr_vs_yolo26/kdg18_ptq_parallel_issue155_t1cq7jpz/cohort_0/stratified.txt
~~~
RC=0；墙钟=2115.046177秒。

未触发作业行的召回差均引用父s43门数值；42/44和draw1/2没有新增实测AP或召回。

## 结果事实

### KDG18 INT8 量化诊断与校准对照

固定执行源码 2607649f85e00cf72f01c580931315c304727591；#154 squash 合并版本。原 #151 best 权重、ONNX 与冻结 349 张验证图；输入1280、batch 1、default预处理、TensorRT 10.13.3.9。本轮未训练。

50项规定CPU测试全部通过，0skip；六个原模型recorder检查均complete，解析后的JSON结构与现有记录一致，原记录文件保留。

## 重放失败与执行范围

实验2原生RC1：60张探针的TRT FP16、INT8均与历史输出逐框完全一致；ORT FP32为0/60通过，计数均为300。ORT最大分数绝对差0.009919822216033936，按历史顺序最大框坐标绝对差4328.510877227784原图像素；该按序差不等于已证实的物理位移。原因尚未确定，原比较顺序、1e-5分数和0.001像素坐标容差均未修改，首次失败JSON、NPZ及完整日志留服务器。

已核查原图、冻结预处理源码、ONNX、引擎、预测哈希及版本；使用冻结#151预处理重建的当前张量与本次重放一致。#151没有保留输入张量dump，故不能声称直接比较过历史张量。身份核查后独立完成四组TRT测速。此次适用执行范围已完成，但全部验证通过为false。证据见 [replay.json](../rtdetr_vs_yolo26_ptq155_2026-11-23/native/replay_s43/replay.json) 与 [身份核查范围](../rtdetr_vs_yolo26_ptq155_2026-11-23/checks/replay_identity_scope.json)。

## 实验状态

| 实验 | 状态 | 内容 |
| --- | --- | --- |
| 1 | 完成 | 8份历史预测逐GT诊断，48个类/IoU单元 |
| 2 | 失败 | 60图：TRT FP16/INT8逐框完全一致；ORT FP32 0/60通过，原生RC1，原因未确定 |
| 3 | 完成 | s43原配方、独立重复及三个候选五臂 |
| 4 | 测速完成；跨种子未触发 | 4组P95；跨种子方法 [] |
| 5 | 完成 | 12个归档单元，3个模型种子 |
| 6 | 完成 | 4份五控制COCO评估与逐类覆盖 |
| 7 | 完成 | 4运行、2折、3预算，72个类/预算单元 |
| 8 | 完成 | 2x2总体和六类AP交互 |
| 9 | 完成 | baseline Δ 0.021645pp；repeat Δ -0.034868pp |
| 10 | 未触发 | 重抽样方法 []；父门见对应JSON |

## 预设门槛与候选

s43：相对同次baseline，AP提升至少0.10pp，overlap/porosity/slag/spatter四类在固定0.5分数阈值下的召回下降分别不超过1pp。所有过线方法均确认42、44；主要候选仅用于预先排序。

| 方法 | s43 ΔAP / pp | 四类固定阈值召回差 / pp | s43过线 |
| --- | --- | --- | --- |
| MinMax | -29.168518 | {"overlap": -48.214285714285715, "porosity": -12.713936430317851, "slag": -33.33333333333333, "spatter": -38.46153846153847} | False |
| Entropy2＋分层 | -0.077052 | {"overlap": 0.0, "porosity": 0.12224938875305402, "slag": -1.103752759381893, "spatter": -0.769230769230772} | False |
| MinMax＋分层 | -30.409026 | {"overlap": -48.214285714285715, "porosity": -11.430317848410759, "slag": -32.450331125827816, "spatter": -38.46153846153847} | False |

PASS43=[]；主要候选=None；PASS_DRAW=[]。

跨种子和重抽样父门实测值见 [cross_seed155.json](../rtdetr_vs_yolo26_ptq155_2026-11-23/checks/cross_seed155.json)、[selection_draw155.json](../rtdetr_vs_yolo26_ptq155_2026-11-23/checks/selection_draw155.json) 与 [resampling.csv](../rtdetr_vs_yolo26_ptq155_2026-11-23/resampling.csv)。未触发的从属作业在表内保留父门数值。

## AP与召回对照

AP使用0–100百分数，差值为百分点；固定阈值召回与COCO AP、AR分别记账。raw AP、逐类数值与未触发原因见 [accuracy_recall.csv](../rtdetr_vs_yolo26_ptq155_2026-11-23/accuracy_recall.csv)。

| 作业 | seed | 方法 | 状态 | AP / % | 同次baseline Δ / pp | 同权重TRT FP16 AP / % | PyTorch FP32 AP / % | 关键类固定召回差 / pp |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| s43 | 43 | 原配方重建 | 完成 | 49.7919 | 0.0000 | 50.1001 | 50.2388 | overlap: 0.0000 / porosity: 0.0000 / slag: 0.0000 / spatter: 0.0000 |
| s43 | 43 | 原配方独立重复 | 完成 | 49.7570 | -0.0349 | 50.1001 | 50.2388 | overlap: 0.0000 / porosity: 0.1222 / slag: 0.0000 / spatter: 0.0000 |
| s43 | 43 | MinMax | 完成 | 20.6234 | -29.1685 | 50.1001 | 50.2388 | overlap: -48.2143 / porosity: -12.7139 / slag: -33.3333 / spatter: -38.4615 |
| s43 | 43 | Entropy2＋分层 | 完成 | 49.7149 | -0.0771 | 50.1001 | 50.2388 | overlap: 0.0000 / porosity: 0.1222 / slag: -1.1038 / spatter: -0.7692 |
| s43 | 43 | MinMax＋分层 | 完成 | 19.3829 | -30.4090 | 50.1001 | 50.2388 | overlap: -48.2143 / porosity: -11.4303 / slag: -32.4503 / spatter: -38.4615 |
| s42 | 42 | MinMax | 未触发 | — | — | — | — | overlap: -48.2143 / porosity: -12.7139 / slag: -33.3333 / spatter: -38.4615 |
| s42 | 42 | Entropy2＋分层 | 未触发 | — | — | — | — | overlap: 0.0000 / porosity: 0.1222 / slag: -1.1038 / spatter: -0.7692 |
| s42 | 42 | MinMax＋分层 | 未触发 | — | — | — | — | overlap: -48.2143 / porosity: -11.4303 / slag: -32.4503 / spatter: -38.4615 |
| s44 | 44 | MinMax | 未触发 | — | — | — | — | overlap: -48.2143 / porosity: -12.7139 / slag: -33.3333 / spatter: -38.4615 |
| s44 | 44 | Entropy2＋分层 | 未触发 | — | — | — | — | overlap: 0.0000 / porosity: 0.1222 / slag: -1.1038 / spatter: -0.7692 |
| s44 | 44 | MinMax＋分层 | 未触发 | — | — | — | — | overlap: -48.2143 / porosity: -11.4303 / slag: -32.4503 / spatter: -38.4615 |

## 独占配对P95

同卡、相同功率上限与应用时钟设置。每组4轮FP16→INT8 / INT8→FP16交替，warmup50；每引擎4000次纯执行样本、1396帧端到端样本。原生逐轮样本保留在native/timing_s43_*/paired_timing.json。构建后全量评估的附带时延只作日志，正式速度表使用本节独占测量。

| 方法 | FP16纯P95 / ms | INT8纯P50 / ms | INT8纯P95 / ms | FP16端到端P95 / ms | INT8端到端P50 / ms | INT8端到端P95 / ms | 相对新INT8 baseline端到端P95变化 / % |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 原配方重建 | 2.0037 | 1.4278 | 1.5511 | 149.1010 | 84.5906 | 147.6596 | 0.0000 |
| MinMax | 2.0046 | 1.4233 | 1.5457 | 149.4939 | 84.5780 | 149.1490 | 1.0087 |
| Entropy2＋分层 | 2.0060 | 1.4244 | 1.5472 | 149.7544 | 84.7317 | 147.3623 | -0.2014 |
| MinMax＋分层 | 2.0032 | 1.4200 | 1.5455 | 149.9717 | 84.2742 | 148.3601 | 0.4744 |

纯执行P95相对FP16、端到端P95相对同次INT8 baseline的5%门及逐轮值见 [paired_p95.csv](../rtdetr_vs_yolo26_ptq155_2026-11-23/paired_p95.csv)。

## 独立诊断与交互

逐目标诊断8份、48个类/IoU单元；分数/框交换4份，每份5个COCO控制及逐类覆盖率；两折阈值迁移4份、72个类/预算单元。GT、lost/gained、TP/FN/FP和全部349张图的分母已独立核对；阈值迁移按留出计数汇总，实际FP/image可超过拟合预算。

蒸馏×精度：12个归档单元、3个种子；六类总体交互 -0.044175pp。总体与六类交互、分数/框覆盖及阈值明细见 [cpu_tables.json](../rtdetr_vs_yolo26_ptq155_2026-11-23/cpu_tables.json) 和native中的原生summary。

s43校准2×2交互、独立重建漂移见 [原生矩阵summary](../rtdetr_vs_yolo26_ptq155_2026-11-23/native/s43/summary.json)、[baseline_check](../rtdetr_vs_yolo26_ptq155_2026-11-23/native/s43/baseline_check.json)、[repeat_baseline_check](../rtdetr_vs_yolo26_ptq155_2026-11-23/native/s43/repeat_baseline_check.json)。三份500图清单的SHA、独立图像哈希数和重叠见 [cohorts.json](../rtdetr_vs_yolo26_ptq155_2026-11-23/cohorts.json)。

## 运行与归档

新INT8构建 5 次；CPU批量作业最多2个，单4090 GPU串行，CPU排除14/15、线程上限1。正式P95未与已记录的批量CPU或GPU作业重叠。构建耗时/大小见 [builds.csv](../rtdetr_vs_yolo26_ptq155_2026-11-23/builds.csv)；命令、起止、RC与日志SHA见 [native_commands.json](../rtdetr_vs_yolo26_ptq155_2026-11-23/native_commands.json)。

GPU显存为全卡已用显存的采样最大值，非连续硬件峰值；首构建未独立保留完整显存峰值序列。资源记录见 [resources.json](../rtdetr_vs_yolo26_ptq155_2026-11-23/resources.json)。引擎、cache、权重、完整逐框预测、NPZ和完整日志保留服务器，未纳入Git。

当前结果覆盖同一冻结验证集；独立工件验收尚未进行。预设门判断和原生负结果均如实保留，科研判读由Claude跟进。


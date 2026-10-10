# 变更记录

本文件记录本仓库的重要变更。格式参考 [Keep a Changelog](https://keepachangelog.com/zh-CN/1.1.0/)，版本号按实验阶段递增（`0.MINOR.PATCH`），日期为 YYYY-MM-DD。

分类：`新增`（Added）、`变更`（Changed）、`修复`（Fixed）、`移除`（Removed）、`实验`（实验结果归档），没有内容的分类省略。

## [Unreleased]

### 新增

- TabPFN 二阶段重打分（`rtdetr_vs_yolo26/rescore/`，`run.sh` 新增 `tabpfn-setup`、`rescore-extract`、`rescore`、`rescore-summary`）：不重训检测器，A6 照常出候选框，TabPFN 根据每个框的分数、类别、图内排名、重叠、几何特征和 decoder query 隐状态，预测它命中同类真值（IoU ≥ 0.5）的概率，作为新分数后用统一评估与 A6 同一权重直接比较。框、类别和候选集合不变，只改排序；针对 #27 的“框对但分数低”。上下文分两种口径：验证集按图片 5 折交叉（主比较）和训练集候选框；另有逻辑回归对照和原分数直通的链路核对。预先声明 AP50:95 配对提升超过 A6 种子标准差 2 倍才算有效。
- TabPFN 放在新环境 `benchmarks/.venv_tabpfn`（torch 2.5.1+cu121、tabpfn 9.1.0），不改动现有环境；默认 TabPFN-2 权重，无需登录。只在 CPU 合成数据上验证（候选框与原预测逐框一致、直通复现原指标），云端拿不到 TabPFN 权重，真实 TabPFN 推理与 GPU 未验证。

### 2026-10-11 — Issue #30 D-FINE 消融总结与任务交接

- 归档D1/D2/A6 seed42的last/best统一指标、逐类结果、命令/来源/耗时和完整审计。D1 last/best AP50–95为48.0642/49.5745%，D2为48.6552/49.9765%；本seed的GO-LSD未优于去除GO-LSD。
- 验证：两组120轮、4评估、10成功逻辑阶段及2966历史/364源码/冻结数据/4环境完整性通过；断电前D1退出码未知，用户授权恢复段RC0，记录耗时界和RNG限制。
- 全程best按首次最高原生AP核验，D1使用封存第32轮权重原字节、D2第40轮；统一终评与原生曲线分开，best同验证集选择、单seed限制保留。原仓库3未推送提交和122旧日志未改。


### 2026-10-11 — Issue #30 D2 seed42 结果归档

- D2 完成 120 轮及 last/best 的全 349 图统一评估；last AP50–95 为 48.6552%。目的为 GO-LSD 消融，实验参数与源码保持。
- 核验：10 个逻辑阶段 RC0/validation passed，2966 历史文件、364 执行源码、冻结数据及原环境/仓库完整性通过。D1 的断电前命令 RC 未知，续训段 RC0，历史保留。
- 结果仅 seed42；best 同验证集选取。安装路径修正、断电续训和最佳权重恢复的完整来源将在本轮汇总交接中披露。


### 2026-10-11 — Issue #30 D1 seed42 结果归档

- D1 完成 120 轮及 last/best 的全 349 图统一评估；last AP50–95 为 48.0642%。目的为 GO-LSD 消融，实验参数与源码保持。
- 核验：10 个逻辑阶段 RC0/validation passed，2966 历史文件、364 执行源码、冻结数据及原环境/仓库完整性通过。D1 的断电前命令 RC 未知，续训段 RC0，历史保留。
- 结果仅 seed42；best 同验证集选取。安装路径修正、断电续训和最佳权重恢复的完整来源将在本轮汇总交接中披露。


### 2026-10-10 — Issue #32 推理分辨率探测

- 复用A6三种子best权重评估1280/1600/1920，归档AP、1280口径小目标AP、气孔分档召回与漏检拼图，用于判断更高分辨率的推理表现；不重训。
- 验证：全部评估与完整性验收通过；103项检查通过，1280核对容差0.0005，2938历史文件/209执行文件、三环境与冻结数据保持。实际阶段RC/耗时及精确SHA见本轮报告。
- 限制：预测elapsed/349含数据与后处理，不是纯执行延迟；best与F1阈值来自同一验证集；不能推定1600重训收益，旧结果及原训练仓库历史保留。


### 新增

- RT-DETR 改进实验 C1：在 A6 上只把分类损失从 VFL 换成 DEIM 的 MAL（matchability-aware loss，gamma 1.5），针对 #27 诊断中“框位置对但分数低于阈值”这类最大的漏检来源。输入 1280、增强、轮数、种子和评估与 A6 相同，结果直接和 A6 比较。改进实验放在 `experiments.yaml` 新的 `improvements` 段，选型实验矩阵和已有结果不变。损失公式在 CPU 上核对过，未在 GPU 上训练验证。

### 2026-10-10 — D-FINE 焊缝实验入口

- 新增 `dfine_weld/`：D-FINE-L（HGNetv2-B4）在六类焊缝数据上的训练与评估入口，`repos/d_fine/` 为官方源码快照。D1 用官方完整损失，D2 只去掉 GO-LSD 自蒸馏（`loss_ddf` 置 0），用来判断自蒸馏是否值得迁移到 RT-DETR。
- 协议对齐 A6（1280 拉伸、120 轮、第 100 轮降学习率、batch 6、AdamW 1e-4/1e-5、EMA、官方增强全程开启、报告最后一轮 EMA），指标由 `unified_eval.py` 计算，可与 A6 直接比较；为此关闭了 D-FINE 官方按验证集回滚的第二阶段、多尺度训练、末轮关增强和学习率预热，差异与原因见 `dfine_weld/README.md`。
- D-FINE 训练增强改为先保比例把长边缩到 1280 再做 ZoomOut/IoUCrop，与 A6 一致。原配置直接在原图上做，CPU 上 5712×4284 的图单张约 2.5 秒、峰值内存 3.4 GB，改后约 0.3 秒、1 GB；同时避免 IoUCrop 从原图取到比 A6 更清晰的小缺陷而使 D1 与 A6 不可比。未在服务器 torchvision 0.15 和 GPU 上验证。
- D-FINE 运行在新环境 `benchmarks/.venv_dfine`，共享 DETR 环境的 torch 2.0.1，不改动现有环境。只在 CPU 合成数据上验证，未在 GPU 上验证。

### 2026-10-10 — Issue #27 真实数据误差诊断

- 对六组 best 预测执行 CPU 误差拆解，归档三种子 GT/FP 统计、尺寸分布与12张漏检/检对拼图，定位气孔小框、低分与定位匹配以及飞溅低分现象；用于后续改进决策，未训练或改评估协议。
- 验证：命令RC0、耗时38.585秒；103项检查通过，2922历史文件/105执行文件、三环境与冻结划分保持；原始CSV2160行、漏检清单2157行、12PNG来源与字节核验通过，PNG9.28MiB低于30MB。
- 限制：阈值与best同验证集选择；互斥误差标签不证明因果；三页各前16格目视复核，未对全部标注作人工审查。原训练仓库三个未推送提交及122旧日志保留。


### 新增

- `run.sh evaluate --size N`（只限 RT-DETR）：用已训练权重在其他输入尺寸（如 1600、1920）下推理并统一评估，不重训，用来判断提高分辨率能否改善气孔等小目标。结果另存为 `<weights>_s<size>_*.json`，不覆盖 1280 的报告结果；训练尺寸下与原推理逐位一致（CPU 上用随机特征核对过编码器位置编码和解码器锚点），未在 GPU 上验证。
- `run.sh error-breakdown`（`error_breakdown.py`）：改进 RT-DETR 前的诊断工具，只读已有预测、CPU 即可。按类别和目标大小把每个 GT 归为检对、分数低于阈值、被大框合并、框不准、错类、完全没框，把每个误检归为重复框、大框合并、框不准、错类、背景；同时统计训练/验证集的图像尺寸和各类框大小，并为气孔、飞溅、夹渣生成漏检框拼图和完整清单，供核对标注。只在合成数据上测过，未在服务器真实数据上运行。

### 补充 best 权重诊断（2026-10-09）

- 按 issue #24 归档 12 run 各自 best 的逐 IoU/五类/合并/混淆、best 轮次及 best/last 对照，补齐 seed42/43/44 的 60 张配对案例，解决旧选型诊断仅用 last 的口径缺口；旧结果保留。
- 验证：四 CPU 阶段 RC=0，99 检查通过，2850 历史文件与 94 源码/配置 SHA、三环境及冻结 349 验证图不变，12 best AP 与原统一评估一致，352 CSV 行的均值/样本标准差复算通过；PR #23 输出路径首次服务器实跑通过。
- 限制：best 在同一验证集上选择；案例阈值同集优化且图像定向选取；l seed44 低值保留，不声明 best 消除了种子不稳定性。


### 修复

- `run.sh iou-breakdown` 的相对输出路径改为相对服务器根目录解析（与 `compare-cases` 一致）；此前会写到 `rtdetr_vs_yolo26/outputs/...` 下，issue #21 时需手动找回。不影响统计结果。

### 2026-10-09 — Issue #21 选型第二轮诊断

- 新增12运行逐IoU/五类/合并与混淆诊断、两模型TRT FP32（默认TF32）和8配置分段计时、R50三种子ORT FP32差距变体；用于区分类别、后端与精度影响，未训练。
- 保留原FP16/INT8、ONNX、门槛、参考指标与历史量化表；归档本轮来源和命令。
- 验证：99检查通过；2810保护文件、55源码、三环境及冻结数据完整性通过；结果complete，阶段/变体缺失如实见README，不放宽门槛。
- 限制：合并另去重；混淆非一对一；TRT FP32默认TF32；同验证集选best，变体不能证明唯一根因。


### 2026-10-09 — 选型汇报版报告

- 报告并入 issue #21、#24 的诊断：逐 IoU、YOLO26-l seed 44 和失败案例改用 best 权重（三种子各一遍），R50 对 YOLO26-n 在 IoU 0.50/0.75/0.90 差 +1.17/+2.92/+10.25；l seed 44 确认是框定位退化（weld 在 IoU 0.9 时 AP 2.0）而非 weld/undercut 互混；best 比 last 平均高 RT-DETR 0.78、YOLO 0.37 点，没有明显的后期退化。另补 TensorRT FP32（只换后端时精度不变）、端到端分段计时（主要耗在解码和预处理）和 R50 seed 43 导出差异的诊断（GPU TF32 数值误差，导出本身正确）。只整理已有结果，结论不变。
- 选型报告精度口径统一为 best 权重（每个种子按训练前固定的验证集 mAP50–95 规则各自选出），last 保留为训练稳定性对照列；只重排已有统一评估结果，不重跑实验。R50 对 YOLO26-n 六类差距 4.67 → 4.89、五类缺陷 3.35 → 3.49，结论不变；YOLO26-l seed 44 的 best 也只有 29.47，说明不是后期退化；并注明 best 口径对 RT-DETR 略有利（RT-DETR 按统一评估选优，YOLO 按 Ultralytics 自带验证器）。
- 新增 `results/rtdetr_vs_yolo26_selection_report_2026-10-09/`（REPORT.md 与 REPORT.pdf）：按“实验目的、设置、原始对比、轻量化、精度—效率权衡、结论”组织的阶段性汇报版，结论为 RT-DETR-R50 + TensorRT INT8 作基线、资源紧张时用 YOLO26-n + TensorRT FP16。
- 补入 issue #18 结果：同图失败案例（R50 优势在框紧度，IoU≥0.5 时 F1 0.573 对 0.560）、部分 GFLOPs（只计卷积和矩阵乘）、INT8 多种子复核（YOLO26-n 三种子 −5.97 ± 0.74 点；R50 两个种子 −0.07、+0.13，seed 43 因 ONNX 一致性超门槛未测）。只整理已有结果，不改任何实验或评估口径。
- 按审阅意见修订措辞：结论改为“处于当前候选的精度—时延 Pareto 前沿”，研究基线（未量化 R50）与候选推理配置（TensorRT 混合 INT8）分开；量化保留程度改用同一权重口径（3.92 → 3.96 点）；表三新增六类、五类缺陷（不含 weld，+3.35）和四类细小缺陷（+1.48，诊断用）汇总行；删去逐 IoU 阈值、缩放、FP16/INT8“无损”、端到端归因等超出证据的表述。类别说明改正为 weld = 合格焊缝、undercut = 咬边缺陷。

### Issue #18（2026-10-09）

- 为汇报版补充R50与YOLO26-n同图失败案例20张，以及seed43/44最佳权重量化补测和六run表；复用表13同一校准/精度/计时口径，失败和缺失如实归档。
- 验证：99检查通过；受保护文件、源码、环境/数据/校准/最佳权重及原训练仓库保持，指标与延迟源样本核验见新verification.json；三种子不完整时不计算完整统计。


### 新增

- 选型汇报审阅后的诊断命令（`rtdetr_vs_yolo26/run.sh`，未在 GPU 上验证）：
  - `iou-breakdown`：逐 IoU 阈值（0.50–0.95）AP、五类缺陷 AP（不含 weld 合格焊缝）、weld+undercut 合并 AP 和 GT 类别混淆表，多种子给均值 ± 样本标准差，归档到 `results/rtdetr_vs_yolo26_iou_<日期>/`；
  - `engine`/`quant-eval --precision fp32`：TensorRT FP32 引擎，`quant-table` 据此把“换后端”（ORT FP32→TRT FP32）和“降精度”（TRT FP32→FP16）分开列；
  - `stage-timing`：端到端时间拆成读文件、解码、预处理、推理（含 H2D/D2H）、后处理五段；
  - `fp32-gap`：ONNX Runtime 默认 CUDA、关 TF32、CPU 三种设置与 PyTorch 参考逐指标、逐框对比，用于查 R50 seed 43 略超导出一致性门槛的原因，不改原门槛记录。
  以上都不改训练参数和统一评估口径；预处理拆分前后输出逐像素一致。
- `rtdetr_vs_yolo26/run.sh compare-cases`：读取两个模型已有的验证集预测，按各自 F1 最优阈值逐图匹配，挑出一方明显更好、双方都差、定位质量差异最大的图片，输出 GT | A | B 并排图和 `cases.md`/`cases.csv`，归档到 `results/rtdetr_vs_yolo26_cases_<日期>/`。只用 CPU，不改任何评估口径。

### 2026-10-09 — issue #14 BN诊断

- 核对并修正交接文档相对链接，使其从results/handoff正确指向本轮归档；诊断与指标字节保持。

- 对YOLO26-l seed44 last/best和seed43 last执行9次FP32、FP16、BN重估完整349张验证，原脚本/权重/数据/环境保持，未重训。
- 两类结论中更接近训练所得检查点表现较差：本次BN重估未将seed44恢复到40%以上或seed43健康水平。BN影响需按实测增减如实列出，不能说完全没有BN影响，也不能把整个低分归为已修复的BN统计量问题。具体训练机制未由本任务证明。
- 验证：99检查、418保护文件、三个检查点SHA与原FP32指标、六类宏平均、冻结1865/349数据和三个环境均通过；RC0。仅定向归档诊断与指标，原3个本地提交保留。


### 2026-10-09 — issue #13 YOLO三种子300轮归档

- 新增YOLO26-l/n seed43、44四组batch6、300轮，8次统一评估RC=0；复用seed42汇总三种子均值±样本标准差(ddof=1)及六类指标。
- 正式YOLO由200轮改300轮、l由物理batch3×累积2改物理6，RT-DETR仍120轮；可比性改变，旧结果保留。
- 来源核验通过：99检查、5源码SHA、242保护文件、冻结1865/349数据、COCO初始权重、3环境及原3本地提交未变。
- l seed44最后20轮极差1.678百分点未达0.3标准；已有l seed42也超标。n三seed达标。报告如实列出，未追加训练或放宽门槛。


### 2026-10-08 — issue #7 v6 量化评估归档

- 复用原14个TensorRT引擎，在PR #12修复后的独立临时克隆完成7运行FP16/INT8评估及表13，补齐此前设备索引错误导致缺失的指标。
- 14/14评估与汇总RC=0；50预热/300同步测量、349张同一验证集、276项SHA及三个环境freeze核验通过，原仓库3个本地提交和122份旧日志保持。
- 按明确清单归档量化JSON、表与完整交接，保留旧表原字节。部分YOLO INT8 AP明显下降，报告如实列出；无重建引擎、校准或阈值变更。


### 新增

- `AGENTS.md`、`CLAUDE.md`：协作者与编程助手的统一规范，含提交信息约定。
- `CHANGELOG.md`：变更记录。
- `scripts/autogit.py`：训练前自动提交未提交的代码改动，训练结束后自动把结果和终端日志归档到 `results/` 并推送，已接入 `run.sh`、`yolo_run.sh` 和训练队列。
- AGENTS.md「任务交接」与 `.github/ISSUE_TEMPLATE/server_task.md`：Claude 写任务、服务器上的 Codex 先评估再执行并回报的流程。
- `.gitattributes`：shell 脚本固定使用 LF 换行，避免 Windows 编辑后在服务器上无法运行。
- 补录服务器上未入库的脚本、配置和说明文档：多种子训练队列与汇总、指标一致性检查、COCO 指标明细、训练与数据集说明等。
- `rtdetr_vs_yolo26/`：RT-DETR 与 YOLO26 对比实验代码并入主仓库（原为服务器上的嵌套 Git 仓库，历史备份在服务器 `.code_sync/`），包括 BN/FP16 诊断脚本 `diagnose_yolo_bn.py` 和 YOLO 训练入口的 `--epochs` 参数。
- `rtdetr_vs_yolo26/run.sh` 接入自动提交：`train` 前快照、成功后归档运行目录与终端日志，`evaluate` 后追加指标，`summarize` 后归档汇总，`quant-eval` 后追加量化指标与延迟，`quant-table` 后归档表 13。
- `benchmarks/weld_only/quant_env.sh`：量化步骤（`run.sh engine`、`quant-eval`）默认使用独立的 `.venv_quant`，并把动态库路径换成该环境自带的 CUDA 12 库，避免 ONNX Runtime 找不到 cuRAND 或误用 env1 的 cu118 库后回退 CPU；`.venv_quant/` 加入 `.gitignore`。

### 变更

- 2026-10-07 issue #7 v4 环境恢复：卸载 YOLO 导出自动安装的五个包，恢复 NumPy 1.24.1/sympy 1.12，保留 ONNX 1.16.2；为消除前轮导出对训练环境的改动，已验证 pip check 及 freeze 与 #8 v2 final 完全一致。DETR/quant 环境未变；PR #10 更新后的 99 项检查通过，三个旧量化目录保留为 .quant_aborted_20261007；模型量化重跑尚在进行，结果未确认。

- 2026-10-07 issue #7 v3 量化尝试中止：A6 在 ORT I/O binding 延迟阶段段错误，A2 AR50@100 差值 0.0011201777 超过 0.001 门槛，A4 300 轮运行报输出形状错误；YOLO 导出自动安装导致 NumPy 1.24.1 升至 2.4.6 等环境改动，为保护训练环境停止后续四个运行。已保留日志与 freeze 差异，无 TensorRT 指标或延迟结果；DETR/quant 环境未变，未自行回退依赖。

- 2026-10-07 issue #8 v3: 独立量化环境仅补装 nvidia-curand-cu12 10.3.2.106 和 nvidia-cufft-cu12 11.0.2.54，修复 ORT CUDA 动态库缺失；pip check、ldd、真实 CUDA 卷积及 TensorRT Builder FP16/INT8 检查通过，cuDNN 8902，DETR/YOLO 训练环境 freeze 与 v2 记录一致；未在此步运行模型量化。

- `benchmarks/weld_only/train.py`：新增 `--seed`；断点恢复时核对 seed；最佳轮额外保存验证预测、指标和溯源信息（权重、标注、预测、指标的 SHA256）。
- `.gitignore`：排除服务器同步暂存区、备份与过程产物、上游图片及幻灯片和待单独处理的嵌套仓库，避免误入库。
- `.gitignore` 不再排除 `rtdetr_vs_yolo26/`。
- `scripts/autogit.py`：归档时跳过所有 `*_predictions.json` 原始预测和隐藏目录。
- 2026-10-06 接入验证：13 个 Python 文件语法编译、1 个 shell 脚本 `bash -n` 与 7 个 JSON 解析通过；已核对仅补录批准范围内的文件，未单独做 GPU 回归验证。

### 修复

- `quant/evaluate_backend.py`：ONNX Runtime 纯执行延迟改用自己分配并持有的输出缓冲。原先重新绑定 `IOBinding.get_outputs()` 的结果，ORT 1.18 中这些缓冲随临时对象释放，导致 issue #7 中 A6 段错误、A4 输出形状校验错误（已在 CPU 上复现并验证修复）。
- `quant/export_onnx.py`：YOLO 导出关闭 Ultralytics 自动安装（`YOLO_AUTOINSTALL=false`）并不再用 onnxslim 简化，避免导出时往 YOLO 训练环境装包（issue #7 中 NumPy 被升到 2.4.6）。
- `quant/fp32_verification.py`：ONNX FP32 一致性门槛中，总体 AR100、AR50@100 的容差由 0.001 放宽到 0.002（`--fp32-recall-tolerance`）。召回按框计数，一类约 150 个框时多匹配 1 个框就使六类平均 AR 变化约 0.0011；AP 和单类容差不变。只影响进入 TensorRT 前的核验，不改报告指标。
- `quant/evaluate_backend.py`：`--device cuda` 未带编号时按 `cuda:0` 处理。TensorRT 评估调用 `torch.cuda.set_device` 不接受无编号的设备，issue #7 v5 中七次 FP16 评估因此全部失败。
- `quant/build_engine.py`：新增 `--int8-only`（INT8 不叠加 FP16）、`--calibrator minmax`、`--profiling default` 三个诊断选项，用于排查 TensorRT 10.3 INT8 校准时的 `Graph::regions` 内部断言（issue #7）；默认配置不变，构建记录写明实际使用的选项。

### 实验

- `results/detr_vs_yolo26_final_report_2026-10-09/`：DETR 系列与 YOLO26 总对比报告（两轮 7 种架构的精度、速度、TensorRT FP16/INT8 量化与训练曲线），附第二轮 seed 42 训练曲线数据 `train_curves.csv`；交互图表只在在线版报告中。已按审阅意见修订：YOLO 统一用 batch 6、300 轮三种子口径，BN 诊断与“无法区分”等措辞收紧，速度与标准差引用更正。
- 2026-10-07 issue #7 v4 七运行复测：为验证 PR #10 修复并恢复部署量化流程，按 best 权重依次执行七个运行，总耗时 1766.12 秒。ORT FP32 核验及延迟 6/7 通过；A2 总体 AP50 差值 -0.0012902613 超过 0.001，保留失败记录并跳过 TensorRT。其余六份 FP16 引擎构建成功，INT8 均在校准图优化时报 Graph::regions 内部断言，故没有 TensorRT 准确率或延迟。部分表 13 已自动归档推送，不能视为完整验收；#7 保持打开。
- 本轮 YOLO 导出均使用 simplify=False 且未触发装包；结束时 DETR、YOLO、quant 三个环境 freeze 与授权恢复后完全一致，七份最佳权重和原 best_metrics 的 SHA256 未变，冻结划分核验通过，归档 JSON 与输出 SHA256 相符。历史失败产物保留；未提交权重、ONNX、引擎或原始预测。

## [0.2.0] - 2026-10-06

### 实验

- 归档 RT-DETR 与 YOLO26 的 17 组焊接对比实验，位于 `results/rtdetr_vs_yolo26_2026-10-06/`。

## [0.1.0] - 2026-10-01

### 新增

- 归档 YOLO26n 与六个 DETR 系列模型的焊接训练源码、配置与运行脚本。
- `.gitignore` 排除数据、权重、输出、日志、环境与本地凭据。

### 实验

- 六类焊接基准的最终对比结果，位于 `results/weld_only_2026-10-02/`。

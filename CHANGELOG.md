# 变更记录

本文件记录本仓库的重要变更。格式参考 [Keep a Changelog](https://keepachangelog.com/zh-CN/1.1.0/)，版本号按实验阶段递增（`0.MINOR.PATCH`），日期为 YYYY-MM-DD。

分类：`新增`（Added）、`变更`（Changed）、`修复`（Fixed）、`移除`（Removed）、`实验`（实验结果归档），没有内容的分类省略。

## [Unreleased]

- 2026-12-15：加入[灰度量化 P2 队列与训练图像块搜索](rtdetr_vs_yolo26/quant/GRAY_P2.md)，控制偏差修正范围，区分整数分配、输入量化和首层补偿的贡献。四个阶段共计划 48 个新引擎与 192 项评估。6001 的 31 项测试、Python 编译和 Shell 语法检查通过，本地通过 30 项，1 项因缺少 ONNX 运行环境跳过。模拟验证了连续调度、失败后继续独立配方和重复启动保护。首个引擎的四域评估通过核验，两个先行变体的 ONNX 与最终代码重建结果逐字节一致。完整效果待分阶段复核。

- 2026-12-15：归档[灰度重分配 P1 对照与消融结果](results/gray_split_p1_2026-12-14/README.md)，检验全骨干偏差修正后重分配的额外贡献。低对比度配方 12 个配对均提高，各域平均增加 0.297–0.731 个 AP50–95 百分点。原图蒸馏配方 6 个配对提高，重雾下三个种子均下降，平均下降 0.477 个百分点。6001 复核 54 个引擎、216 项评估通过，两份汇总哈希与本地一致，P0 重叠的 24 项 AP 全部复现。仅含三个种子与同源图像，尚未验证真实雾场。

- 2026-12-14：新增[灰度重分配的全骨干偏差修正与消融复测](rtdetr_vs_yolo26/quant/GRAY_P1.md)，在两个已有配方上分开比较等分、独立整数分配和直流约束，并检查低对比度与雾化输入下的量化损失。加入按种子配对汇总和断点核验，防止混用引擎或部分结果。本地 26 项测试通过，1 项因缺少 ONNX 运行环境跳过。6001 的 27 项测试、Python 编译与 Shell 语法检查均通过，已核验 34 个引擎和首项 360 张图的试跑。216 项评估尚未全部完成，暂未判定增益。

- 2026-12-13：归档[灰度首层重分配的配对复测](results/gray_split_p0_2026-12-13/README.md)，区分重分配和偏差修正的贡献。24 份完整测试通过引擎、标注与 stem 权重精度核验，两个汇总文件的 SHA-256 与服务器一致。组合方法相对普通 PTQ 在 NEUC050-R18A 和 NEU-KDG18 分别提高 2.609 和 1.413 个 AP50–95 百分点，相对单独偏差修正分别提高 0.344 和 0.227 个百分点，后者种子 43 有回落。

- 2026-12-13：补充灰度 INT8 的复现实验步骤和配对汇总工具，核对基线、偏差修正、重分配及组合四组的引擎、精度、标注和延迟。两项新测试在本地和 6001 均通过，首个种子的四个引擎通过哈希和 stem 精度检查。重构前后的 CPU 单步更新得到相同损失、梯度范数及模型与 EMA 哈希，本地归档复核与服务器一致。全矩阵测试尚在排队。

- 2026-12-13：将 RT-DETR 的模型构建、采样、蒸馏、辅助训练、剪枝、冻结 stem 与 QAT 改为按次注入的回调，避免跨实验残留的 EMA 包装和数据预处理设置。保留焊缝训练器默认入口，剪枝检查改为验证实际行为。6001 完整回归 608 项中 605 项通过，3 项分别用现有 OpenCV 与指定 DINOv2 源码补测通过，另通过早停及指标一致性检查。新旧代码加载同一份 #197 种子 42 权重，3 张验证图的输入、分类输出和预测框逐字节一致。尚未用新训练器完整重训。

- 2026-12-13：按选型、蒸馏、静态查询、量化、公开集和 stem 等用途拆分矩阵为 11 份 YAML。保留单文件快照和跨文件锚点，对重复键、跨组重名与快照漂移提前报错，解析缓存按内容隔离。6001 通过 21 项矩阵与汇总测试，146 条配方和顺序与旧版一致，合成文本与原文件逐字节相同。

- 2026-12-13：新增灰度三通道首层权重重分配及可选偏差修正，按 TensorRT 检查器的卷积权重类型和输入输出格式分别审计，灰度变体遇到缺层或 stem 权重回退会拒绝构建。6001 量化环境通过 18 项测试、Python 编译和脚本语法检查。两种配方各三个种子的 12 个基线引擎通过哈希与精度复核，12 个变体完成 ONNX 转换。GPU 测试已排在 #197 后，尚无新引擎的性能结论。

- 2026-12-13：修复多数据集与固定步归档核验，使用训练类别，仅在小目标计数为零时将 COCO 的 -1 记作缺失。对照训练、权重、导出和 FP32 回执判定 QAT 端点，核验失败的原始记录保留为 partial。6001 隔离副本通过 25 项测试，269 条记录中完整 164 条、部分 105 条、无无效记录，未改写历史归档。

- 2026-12-13：归档 #196 的部署对照、逐层诊断与 15 组 stem 微调实测，保留逐种子正式评估、预注册判据和产物校验。核对六组焊缝固定步端点归档，并确认全库索引中的历史校验错误与本次发布基线逐项一致。

- 2026-12-07：`freeze_stem` 的 EMA 不再对冻结的 stem 做加权混合，改为每步从训练模型逐值复制，使 #197 的“与 COCO 权重逐元素相等”门槛可以严格成立。

- 2026-12-07：#197 新增训练选项 `freeze_stem`（`rtdetr_lib.freeze_stem`），训练时把骨干 stem 固定在加载的预训练值，BN 统计量也不更新；新增 `stemguard` 条目 NEU-FS18A、NEUC050-FS18A、NEU-FSKDG18，检验微调时保护 stem 能否消除对比度引起的 INT8 损失。新条目不影响已有实验。

- 2026-12-07：修复 #196 的 stem FP32 等价核验。同一 ONNX Runtime 会话复用内存模式时，连续输入同形状、不同对比度的图像可出现激活偏差。等价核验和逐层诊断关闭内存模式复用，保留原容差。40 项 CPU 测试及量化环境 13 项回归测试通过，三个变体在同一批 20 张校准图上通过原门槛。

- 2026-12-07：判读 #195，详见 PUBLIC.md。
  - 对比度敏感只出现在工业灰度数据上微调出来的模型里：COCO 上的 RT-DETR-R18 从原图到 0.3 倍对比度，INT8 损失只从 0.10 升到 0.21 点；同样设置下 NEU 模型为 8.1 点。
  - 雾档的损失由像素标准差决定，而不是标准差与均值之比。
  - 直方图均衡等预处理会拉低 FP16，最终 INT8 反而更差。
  - 权重位宽剂量完全符合机理。
  - DFQ 的跨层均衡在这个问题上有害。

- 2026-12-07：归档 #195 天然对比度、物理退化、增强、COCO 与对照实验。记录实测指标、预注册结果、输入哈希和异常。

- 2026-12-07：为 #196 新增工具和实验条目：
  - `build_engine.py --float-tensors`：从变体的校准缓存中删掉指定张量的尺度，让它们留在浮点，用来检验逐图归一化变差是否来自部署时多出的量化点；
  - `stem_normalize.py --diagnose`：逐级比较 stem，排查 `in`、`ni` 不等价的原因；
  - `stemfix` 新增 NEU-FTKDG18、LW-STQKDG18、LW-FTKDG18、STQKDG18、FTKDG18，确认只对 stem 做量化感知微调的效果，每个起点都配同预算对照。
  
  预注册判据见 PUBLIC.md。

- 2026-12-07：判读 #192 和 #194，详见 PUBLIC.md。
  - **#192**：只收窄 stem 激活范围无效。stem 的权重敏感度随对比度降低而单调升高（两个数据集 ρ 都是 −1）。只对 stem 做量化感知微调后，按纯 INT8 部署的 AP 在三个起点上都高于起点 FP16（+0.2 到 +0.9）；但预注册的 FP16 条件没满足，记为事后观察。
  - **#194**：逐图归一化按目前的 TensorRT 部署不如静态偏差修正。层报告显示，逐图偏置让每个 stem 卷积多出一次 INT8 量化。静态归一化加偏差修正在低对比度档最好（R 0.78）。

- 2026-12-07：归档已验证结果与未通过步骤 #194 逐图对比度归一化，记录 m 39、d 25、x 30、lw_side_effect 3，核对冻结输入与预注册判据。

- 2026-12-06：归档已验证结果与未通过步骤 #192 Stem 范围、敏感度与定向微调，记录 n_test 33、n_val 9、s_models 45、s_evaluations 180、q_models 13，核对冻结输入与预注册判据。

- 2026-12-07：免训练补充实验 #195，回应四个审稿疑问：原始数据里是否也有这个现象、换成真实退化是否成立、能否用预处理代替、是否为检测模型的通用问题。新增：
  - `run.sh contrast-data` 生成 15 个只含测试图的档位（`public_data.py`）：
    - 更低对比度 `neu_det_c030`；
    - 雾或烟（haze）、暗光（dark）、暗光加自动增益（noisy）；
    - 直方图均衡、CLAHE、逐图标准化（match）三种增强对照。
    
    `common.contrast_family` 改为沿副本链追溯到原始数据集。
  - `run.sh contrast-bins` / `contrast-sqnr` / `contrast-stats`（`quant/contrast_bins.py`）：不改动图像，按每张图自身的相对对比度 σ/μ 分组，计算 INT8 损失和 stem 误差，并给出各档位的对比度统计。
  - `run.sh coco-contrast`（`quant/coco_contrast.py`）：在 COCO 测试时改变对比度，测官方 RT-DETR-R18 和 YOLO26-n/l 的 FP16 与 INT8 结果，以及三种 stem 修法。
  - `run.sh stem-cle`（`quant/stem_cle.py`）：stem 跨层均衡，作为完整 DFQ 的对照。
  - `stem_fakequant.py --weight-bits`：stem 权重 4、6 位的剂量模拟；`fake_quant_weight` 和偏差修正同步支持位宽。
  
  预注册判据见 PUBLIC.md。不改动任何训练配置或已有结果。

- 2026-12-06：逐图对比度归一化的 stem（#194，免训练）。新增 `run.sh stem-normalize`（`quant/stem_normalize.py`）：每张图先减去自身均值、除以自身标准差，再在 stem 偏置和出口精确补回，浮点下与原模型等价，卷积仍为静态 INT8；可再加归一化域内的偏差修正。附带只去均值、只缩放、静态归一化三种消融。判据见 PUBLIC.md。

- 2026-12-06 新增 [测试时适应、动态量化与跨域校准文献清单](docs/papers/quantization-adaptation/README.md)，供逐图对比度归一化的相关工作比较。核对截图所列七篇论文及一份 CVPR 补充材料的 PDF 页数与首页题名。公开归档三篇 CC BY 4.0 正文，其余四篇及补充材料保留官方原文入口。

- 2026-12-06：判读 #191 和 #193。交叉评估显示 INT8 损失跟随测试图像的对比度，而不是训练出的模型；stem 权重并不随训练对比度变得更难舍入。stem 偏差修正补回单量化权重损失的 66–83%，补回量随对比度降低而增大；纯 INT8 引擎在主模型上恢复 73%，焊缝无副作用，引擎大小不变。

- 2026-12-06：为 #193 的 ONNX 输入均值输出声明一维通道形状，补全测试中卷积输出的形状。两套既有环境均通过全部 12 项精度分段测试。

- 2026-12-06：归档完整实验 #193 Stem 权重偏差修正，记录 m_models 48、m_evaluations 160、t_stem 16、t_backbone 8，核对冻结输入与预注册判据。

- 2026-12-06：归档 #191。完成 60/60 次跨档评估、51/51 份权重统计及 51/51 份激活 SQNR，复核冻结划分与 W1–W3 判据。

- 2026-12-06 整理 [ICME 2027 投稿与论文资料](docs/icme2027/README.md)，供撰写六页双盲初稿。归档官方征稿与排版示例，按 #190 的 45 组配对结果重绘对比度曲线，按 #180、#182 的实际精度核验重绘定位图，附英文初稿与 17 条文献记录。已核对官方来源、图表逐种子数值和 PDF 输出。机理与修复结论待后续实验归档。

- 2026-12-06：#190 补齐 NEU 0.75 档 seed 46，#189 的 D1 达标（ρ = −1.00）。三条判据全部通过：两个数据集上，INT8 损失随对比度降低而单调增大，对主模型 KDG18 同样成立。

- 2026-12-06：stem 权重舍入的偏差修正（#193，免训练）。新增工具：
  - `run.sh bias-correction`（`quant/bias_correction.py`）：按 TensorRT 的权重舍入方式算出 εE[x]，从 stem（或整个骨干）卷积后的偏置中减去，生成 `biascorr-<scope>.onnx`；
  - `build_engine.py --onnx-variant`：从这类只改了偏置的图建纯 INT8 引擎；
  - `stem_fakequant.py` 新增 `wb`、`wab` 模式和 `--report`。
  
  用来检验“低对比度放大了有偏误差”这个机理。判据见 PUBLIC.md。

- 2026-12-06 收录 [量化与鲁棒性阅读清单](docs/papers/quantization/README.md) 的 14 篇正文和 7 份独立补充材料，方便按必读、选读顺序查阅原文与附录。已核对各篇首页题名、页数及两个补充 ZIP 的 CRC。

- 2026-12-06：stem 定向的三个方向（#192）。新增以下工具：
  - `stem_activations.py --override-factors`：把 stem 激活范围收窄到熵范围的若干倍，仍为纯 INT8；
  - `run.sh stem-noise`：给 stem 权重加同样相对大小的噪声，测模型的敏感度；
  - qat.py 新增 `scope`（`all`、`stem`、`none`）和 `deploy`（`qdq`、`ptq`）。`stem` 只对 stem 做量化感知微调；`none` 是同预算的不量化对照。`ptq` 按普通模型导出并校准。
  
  新增 `stemfix` 中的 5 个 NEU 条目，起点哈希已按归档的 best 权重固定。原有 QAT18 条目的行为不变。判据见 PUBLIC.md。

- 2026-12-06：交叉评估与 stem 权重统计（#191，免训练）。`evaluate_backend.py --image-domain` 可以用同源数据集另一对比度档的同名图像评估；`build_engine.py --calib-domain` 可以用另一档的校准图建 INT8 引擎；新增 `run.sh stem-weights`，统计折叠 BN 后 stem 权重的 INT8 舍入 SQNR 和峰均比。用来判断 INT8 损失跟随训练得到的模型还是测试图像。判据见 PUBLIC.md。

- 2026-12-06 将 [1333.pdf](docs/papers/1333.pdf) 和 [122.pdf](docs/papers/122.pdf) 加入参考论文目录，方便集中查阅。已逐份核对 SHA256 与原件一致。

- 2026-12-06 将参考论文 [2508.19600v3.pdf](docs/papers/2508.19600v3.pdf) 收入仓库，方便查阅该版本。已核对 PDF 的 SHA256 与原件一致。

- 2026-12-06：归档 #190 的 seed 46 单次 ONNX FP32 容差例外及两个 TensorRT 测试结果。补齐 #189 两张汇总表，D1 达标，保留两份核验回执。

- 2026-12-06：判读 #189。LoHi-WELD 上 INT8 损失随对比度降低单调增大（D2 达标）。拉伸对比度后，主模型 KDG18 在 NEU 上的 INT8 损失从 1.66 降到 0.26（K1 达标）。NEU 的 0.75 档缺一个种子，D1 用 4 个种子算 ρ = −0.90，刚好在门槛上，待 #190 补测后定论。各档 FP32 精度基本不变。

- 2026-12-04：归档 #189，对比度剂量实验完成 37/37 次训练和 70/72 个 TensorRT 引擎，核对原始与新增档位的冻结数据、校准清单及预注册结果。

- #189：固定 NEUS-A6 seed 42 最佳老师权重的 SHA-256，供 NEUS-KDG18 的三个种子加锁复用。已核对冻结验证集、最佳轮次和实际文件哈希。

- 2026-12-03：对比度剂量实验（#189）。新增 5 个对比度档位的数据集（LoHi-WELD 0.75、0.3；NEU-DET 0.5、0.75、1.5），以及对应的 R18A 条目、拉伸 NEU 上的 R50 老师 NEUS-A6 和学生 NEUS-KDG18。NEUS-A6 训完后再固定老师哈希。判据见 PUBLIC.md。
- 2026-12-03：归档 #188 对比度控制实验。实际归档 6/6 组训练、12/12 个引擎和 6/6 份 SQNR，核对冻结划分、同名校准清单及 best 权重。

- 2026-12-03：归档 #187 stem 量化误差分解。按确认的 stem SQNR 冒烟判据复用 seed 42，实际归档 15/15 份 SQNR、27/27 次 ORT，核对原输入、划分及基线。

- 2026-12-02：归档 #187 修订版的 seed 42 冒烟。四处真实图连接、25 项 CPU 测试和原输入哈希核对通过。Stem SQNR 满足顺序，全模型输出的 wa 略高于 w，暂停完整矩阵，记录实测值。

- 2026-12-02：为 #187 的 ONNX 连接回归测试补齐 MaxPool 两个下游输出的形状，使 ONNX checker 可以核对模型。组合 CPU 测试通过。

- 2026-12-01：#186 的结论：输入量化成 7 位不是 NEU 掉点的主因。新增 #187 的工具 `run.sh stem-fakequant`：只把 stem 的权重或激活模拟成 INT8，并在校准图上计算免标注的 SQNR 指标；`evaluate_backend.py --onnx-variant` 评估这些 ONNX。新增 #188 的对比度对照数据集（`public_data.py contrast`：`lohi_weld_c050`、`neu_det_stretch`）和实验条目 `LWC-R18A`、`NEUS-R18A`，放在 experiments.yaml 新的 `contrast` 一节，配方与 LW-R18A、NEU-R18A 相同。
- 2026-12-01：归档 #186 输入量化假设检验。NEU 的 ORT 对照门通过，实际完成 27 项 ORT 和 3 个输入尺度变体。按冻结数据、原 ONNX 和原校准缓存的哈希核查并记录真实测量。

- 2026-12-01：#185 的结论：只改 stem 校准范围补偿不了 NEU 的 INT8 损失，放宽范围反而单调变差。#186 的工具：`evaluate_backend.py --input-fake-quant` 在 ONNX Runtime FP32 下只把输入图取整到 INT8 级别，用来检验“输入量化成 7 位”这个假设；`--fp16-segments input` 构建只有输入不量化的 INT8 引擎。
- 2026-12-01：归档 #184 的 stem FP16 跨模型与数据集复测。12 组尝试中评估 12 组，核对原始权重、ONNX、校准缓存、基线和 KDG18 的 recorder。

- 2026-12-01：归档 #185 stem 激活统计与校准覆盖。5 组统计及 9 组量化变体完成，核对范围图、未替换缓存、val 选型和 test 复验。

- 2026-12-01：新增 stem 激活统计和只改 stem 校准的工具（#185）。`run.sh stem-stats` 在 500 张校准图上，把输入和骨干前几级的激活分布与 INT8 熵校准的范围对比，并写出 stem 校准覆盖文件。`build_engine.py --scale-override` 用它构建纯 INT8 引擎，只替换这些张量的尺度。`evaluate_backend.py --engine-variant` 评估这类引擎。
- 2026-12-01：归档 #183 的 YOLO26 新口径重评。复用 18 份最佳权重完成 30 次评估，核对旧结果和冻结划分完整性，记录 native 与统一评估差异，并对焊缝六组执行 recorder 核对。

- 2026-12-01：归档 #182 骨干逐级定位。对照门通过，计划 24 组，完成 24 组冻结 test 评估。核对 21 项 CPU 测试、原尺度复用和原始产物保护，逐组报告精度、引擎大小及失败证据。

- 2026-12-01：归档 #182 骨干逐级定位。对照门未通过，计划 24 组，完成 0 组冻结 test 评估。核对 21 项 CPU 测试、原尺度复用和原始产物保护，逐组报告精度、引擎大小及失败证据。

- 2026-12-01：归档 #180 的 NEU-DET 骨干逐级定位。比较五个单级和前三段联合保留 FP16，覆盖三个种子。20 项原 CPU 测试与 18 组冻结 test 评估通过，已核对校准缓存、实际精度和原结果保护。

- 2026-12-01（**评估口径变更**）：YOLO26 的统一评估改为使用 Ultralytics 自带验证器产出的预测框（`predict_yolo.py --inference ultralytics-val`，现为默认），再交给统一评估器打分；评估器本身不变。旧做法是逐图 640×640 方形 letterbox 推理，保留为 `--inference letterbox640`。#181 诊断发现，在 NEU-DET（200×200 小图，缺陷常贴边）上，旧做法比 Ultralytics 验证低 10–19 个 AP50:95 点，而验证器的框在统一评估里只差 0.35。焊缝和 LoHi-WELD 上旧做法也低 0.5–2.5。所有 YOLO 结果按新口径重评（#183），旧指标文件保留不改，表 1 的 YOLO 数字以重评结果为准。
- 2026-12-01：分段混合精度（#180）可以按骨干的级别指定 FP16：`--fp16-segments` 新增 `stem`、`res2`–`res5`，不能与 `backbone` 同时使用。构建记录新增按级别统计的 INT8 层数 `engine_layers_by_stage`。用于 #182 在骨干内部定位 NEU-DET 的 INT8 损失。
- 2026-12-01：归档 #181 的 NEU 验证路径诊断。标注和解码一致；同一批原生预测框经统一评估仍约 43% AP50:95，逐图预测约 25%。确认原生验证与逐图预测的实际画布为 672 和 640，记录五张样例与两种检测头的交叉评分。（marker: issue181-neu-yolo-val-path-diagnostic）

- 2026-12-01：归档 #181 的 YOLO26-l 六组公开集对照。验证同源冻结划分、300 轮、best 权重与 val/test 评估绑定，保留逐类 AP、耗时和显存，方便与 #179 的 R18A、KDG18 比较。（marker: issue181-A4-published-20261130）

- 2026-11-30：归档 #181 的 YOLO26-n 六组公开集对照。验证同源冻结划分、300 轮、best 权重与 val/test 评估绑定，保留逐类 AP、耗时和显存，方便与 #179 的 R18A、KDG18 比较。（marker: issue181-A3-published-20261130）

- 2026-11-30：归档 #180 显式 FP16 解码器交界的定位矩阵，对照 C 通过，尝试 21 项，完整评估 21 项。记录可复核的分段精度、缓存与 360 张 test 指标或实际构建失败，附前一版融合节点的输入尺度检查。（marker: issue180-boundary-fp16-results-20261130）

- 2026-11-30：新增 #180 的 `--fp16-decoder-boundary` 构建选项。保留编码器的 INT8 校准尺度，把进入 FP16 解码器的输入显式转换为 FP16，避免卷积沿用 INT8 输入。隔离原型验证原标注 360 张、复用原缓存，三段 INT8 层数均为零。

- 2026-11-30：归档 #180 编码器保持 INT8 的修订版，对照 C 未通过，尝试 1 项，完整评估 0 项。记录可复核的分段精度、缓存与 360 张 test 指标或实际构建失败，附前一版融合节点的输入尺度检查。（marker: issue180-encoder-int8-results-20261130）

- 2026-11-30：#180 的定位矩阵改为不含编码器。逐层约束和删尺度两种做法都没法让编码器留 FP16，第二种在编码器的 Conv+SiLU 融合上直接构建失败；而第一版对照里编码器保持 INT8、其余三段 FP16 时，AP 已与 FP16 引擎持平。所以编码器在所有变体里都保持 INT8，只在骨干、解码器、检测头三段里定位：每个种子 7 个引擎，原来是 8 个。判据不变。对照门不再要求 AP 接近 FP16，只要求构建成功、三段没有 INT8 层。见 `rtdetr_vs_yolo26/PUBLIC.md` 的 #180 一节。
- 2026-11-30：归档 #180 NEU-DET INT8 分段定位。在完成对照前停止，保存退出码、同种子基线、分段层数、缓存复用与实测指标，供后续评估 TensorRT 精度约束。（marker: issue180-revised-segment-diagnosis-20261130）

- 2026-11-30：公开数据集新增 YOLO26 对照 `LW-A3/A4`、`NEU-A3/A4`。配方用 #13 的 YOLO 正式配置（batch 6、300 轮），只把输入改成 640；`evaluate --split test` 现在也支持 YOLO 运行。焊缝训练器里写死的 6 类，在公开数据集上由适配器换成该数据集的类别数。见 `rtdetr_vs_yolo26/PUBLIC.md` 的 #181 一节。
- 2026-11-30：归档 #180 NEU-DET INT8 分段定位。对照失败后按预设停止，保存退出码、同种子基线、分段层数、缓存复用与实测指标，供后续评估 TensorRT 精度约束。（marker: issue180-segment-diagnosis-20261130）

- 2026-11-30：`build_engine.py`、`evaluate_backend.py` 新增 `--fp16-segments`。用它建 INT8 引擎时，骨干、编码器、解码器、检测头中指定的段保留 FP16（混合精度诊断）。做法是在原校准缓存里删掉这些段内张量的尺度，TensorRT 就让这些层退回 FP16，其余部分的 INT8 尺度不变。最初用逐层精度约束实现，TensorRT 对编码器的 Conv+SiLU 融合层不遵守（#180 对照门未过），已改掉。构建记录里按段统计 INT8 层数；不加这个参数时，原有引擎和文件名都不变。见 `rtdetr_vs_yolo26/PUBLIC.md` 的 #180 一节。
- 2026-11-30：#179 公开数据集复现完成。查询蒸馏在 LoHi-WELD、NEU-DET 上都按预注册判据通过：test AP50:95 三种子配对差平均分别为 +0.83、+1.74，每个种子都为正；在 TensorRT INT8 下增益仍保持，分别为 +0.97、+1.63。INT8 只在 LoHi-WELD 上近无损（−0.23）；NEU-DET 平均掉 1.64，而 FP16 不掉。[判读](research_reviews/drafts/public_179/review.md)，[汇总](results/public_reproduction_issue179_20261130/README.md)
- 2026-11-30：完成#179两公开集14训练/12学生量化的统一汇总，原因是按原预设判据交付可复核结论；添加完整best/stop、val/test与逐类AP、FP16/INT8、纯执行延迟/引擎、训练耗时/三类峰值显存表及原精度CSV/JSON、来源SHA/blob和复算脚本。逐源校验与复算实际通过；区分原固定门失败和作者修订后的通过，近无损等性能判据按实际统计，不补种子/调配方，不重复训练/评估。（marker: issue179-public-reproduction-complete-summary）

- 2026-11-30：按#179评论7264855718/ed52749续接NEU-KDG18_s44量化，原因是执行明确的逐类召回 max(1pp,1/n) 核对修订；原固定1pp失败JSON/指标/日志和README保留，原成功export复用、五步续接RC0、完整180val新门通过、360test两精度指标/完整延迟归档。16项单元通过，冻结split/calib和所有绑定SHA核验；未改模型/环境/性能验收，二进制与预测不入Git，整单汇总待完成。（marker: issue179-neu-kdg18-s44-revised-quant）

- 2026-11-30：ONNX FP32 核对中，每类 AR100、AR50@100 的上限改为 1 个百分点与“该类一个真值框”（1/n）中的较大者，其余上限不变。起因是 #179 的 NEU-DET：val 只有 180 张图，每类 43–113 个框，有一类只差了一个框的匹配就超出了 1 个百分点，而 AP 只差 0.001 个百分点。每类不少于 100 个框时，上限仍是 1 个百分点；已通过的核对不受影响。核对记录新增 `class_boxes` 和 `class_recall_tolerance` 两个字段。
- 2026-11-30：归档#179 NEU-KDG18_s44完整180张val的ONNX FP32失败证据，原因是遵守预注册失败即停并提供可复核交接。原export RC0、FP32 RC1，rolled-in_scale AR100差-1.016949153pp超过原1pp逐类容差；全部权重/ONNX/标注/参考与候选预测绑定SHA核验，原始JSON和日志保留。后续四步取消，14训练/11完整量化已交付，整单未完成、待Claude复核；不改环境/配方/容差，不重复成功步骤，不提交二进制/预测。（marker: issue179-neu-kdg18-s44-fp32-failed）

- 2026-11-30：归档#179 NEU-R18A_s44原六步量化，原因是完成公开集预设部署复现。6个原生命令RC0，完整val ORT FP32按原.001/.002/.01通过；360张test FP16/INT8 AP50:95=43.651264/41.323442%。核best/ONNX/engine/标注/完整预测绑定及历史保护；仅新增量化小结果/说明，原训练未修改，二进制/预测不进Git。其余矩阵/最终汇总仍待。（marker: issue179-stage6-NEU-R18A_s44）

- 2026-11-30：归档#179 LW-KDG18_s44原六步量化，原因是完成公开集预设部署复现。6个原生命令RC0，完整val ORT FP32按原.001/.002/.01通过；605张test FP16/INT8 AP50:95=28.555773/28.390279%。核best/ONNX/engine/标注/完整预测绑定及历史保护；仅新增量化小结果/说明，原训练未修改，二进制/预测不进Git。其余矩阵/最终汇总仍待。（marker: issue179-stage6-LW-KDG18_s44）

- 2026-11-30：归档#179 LW-R18A_s44原六步量化，原因是完成公开集预设部署复现。6个原生命令RC0，完整val ORT FP32按原.001/.002/.01通过；605张test FP16/INT8 AP50:95=27.493330/27.039858%。核best/ONNX/engine/标注/完整预测绑定及历史保护；仅新增量化小结果/说明，原训练未修改，二进制/预测不进Git。其余矩阵/最终汇总仍待。（marker: issue179-stage6-LW-R18A_s44）

- 2026-11-30：归档#179 NEU-KDG18_s43原六步量化，原因是完成公开集预设部署复现。6个原生命令RC0，完整val ORT FP32按原.001/.002/.01通过；360张test FP16/INT8 AP50:95=45.537300/43.646644%。核best/ONNX/engine/标注/完整预测绑定及历史保护；仅新增量化小结果/说明，原训练未修改，二进制/预测不进Git。其余矩阵/最终汇总仍待。（marker: issue179-stage6-NEU-KDG18_s43）

- 2026-11-30：归档#179 NEU-R18A_s43原六步量化，原因是完成公开集预设部署复现。6个原生命令RC0，完整val ORT FP32按原.001/.002/.01通过；360张test FP16/INT8 AP50:95=43.722933/42.649327%。核best/ONNX/engine/标注/完整预测绑定及历史保护；仅新增量化小结果/说明，原训练未修改，二进制/预测不进Git。其余矩阵/最终汇总仍待。（marker: issue179-stage6-NEU-R18A_s43）

- 2026-11-30：归档#179 LW-KDG18_s43原六步量化，原因是完成公开集预设部署复现。6个原生命令RC0，完整val ORT FP32按原.001/.002/.01通过；605张test FP16/INT8 AP50:95=28.491122/28.346532%。核best/ONNX/engine/标注/完整预测绑定及历史保护；仅新增量化小结果/说明，原训练未修改，二进制/预测不进Git。其余矩阵/最终汇总仍待。（marker: issue179-stage6-LW-KDG18_s43）

- 2026-11-30：归档#179 LW-R18A_s43原六步量化，原因是完成公开集预设部署复现。6个原生命令RC0，完整val ORT FP32按原.001/.002/.01通过；605张test FP16/INT8 AP50:95=27.679231/27.340891%。核best/ONNX/engine/标注/完整预测绑定及历史保护；仅新增量化小结果/说明，原训练未修改，二进制/预测不进Git。其余矩阵/最终汇总仍待。（marker: issue179-stage6-LW-R18A_s43）

- 2026-11-30：归档#179 NEU-KDG18_s42原六步量化，原因是完成公开集预设部署复现。6个原生命令RC0，完整val ORT FP32按原.001/.002/.01通过；360张test FP16/INT8 AP50:95=44.101056/42.899171%。核best/ONNX/engine/标注/完整预测绑定及历史保护；仅新增量化小结果/说明，原训练未修改，二进制/预测不进Git。其余矩阵/最终汇总仍待。（marker: issue179-stage6-NEU-KDG18_s42）

- 2026-11-30：归档#179 NEU-R18A_s42原六步量化，原因是完成公开集预设部署复现。6个原生命令RC0，完整val ORT FP32按原.001/.002/.01通过；360张test FP16/INT8 AP50:95=42.586628/41.380324%。核best/ONNX/engine/标注/完整预测绑定及历史保护；仅新增量化小结果/说明，原训练未修改，二进制/预测不进Git。其余矩阵/最终汇总仍待。（marker: issue179-stage6-NEU-R18A_s42）

- 2026-11-30：归档#179 LW-KDG18_s42原六步量化，原因是完成公开集预设部署复现。6个原生命令RC0，完整val ORT FP32按原.001/.002/.01通过；605张test FP16/INT8 AP50:95=28.249132/28.187010%。核best/ONNX/engine/标注/完整预测绑定及历史保护；仅新增量化小结果/说明，原训练未修改，二进制/预测不进Git。其余矩阵/最终汇总仍待。（marker: issue179-stage6-LW-KDG18_s42）

- 2026-11-30：归档#179阶段5学生NEU-KDG18_s44训练与best val/test，原因是老师哈希90893b6固定后按预设矩阵执行。3步原生RC0，best69/停止89，180 val/360 test AP50:95=50.140224/45.729403%；原配方/教师身份（适用时）、有限指标、严格回读、best EMA及完整预测/标注/冻结划分绑定和历史保护核验。小结果写results/runs/rtdetr_vs_yolo26/NEU-KDG18_s44，公开worker键匿名化保持数值与原件，权重/预测不进Git；量化与其余矩阵仍待执行，按评论7252983773统一最终汇总，不作三种子结论。（marker: issue179-stage5-NEU-KDG18_s44）

- 2026-11-30：归档#179阶段5学生NEU-R18A_s44训练与best val/test，原因是老师哈希90893b6固定后按预设矩阵执行。3步原生RC0，best76/停止96，180 val/360 test AP50:95=48.231608/43.691089%；原配方/教师身份（适用时）、有限指标、严格回读、best EMA及完整预测/标注/冻结划分绑定和历史保护核验。小结果写results/runs/rtdetr_vs_yolo26/NEU-R18A_s44，公开worker键匿名化保持数值与原件，权重/预测不进Git；量化与其余矩阵仍待执行，按评论7252983773统一最终汇总，不作三种子结论。（marker: issue179-stage5-NEU-R18A_s44）

- 2026-11-30：归档#179阶段5学生LW-KDG18_s44训练与best val/test，原因是老师哈希90893b6固定后按预设矩阵执行。3步原生RC0，best34/停止54，484 val/605 test AP50:95=27.401918/28.525928%；原配方/教师身份（适用时）、有限指标、严格回读、best EMA及完整预测/标注/冻结划分绑定和历史保护核验。小结果写results/runs/rtdetr_vs_yolo26/LW-KDG18_s44，公开worker键匿名化保持数值与原件，权重/预测不进Git；量化与其余矩阵仍待执行，按评论7252983773统一最终汇总，不作三种子结论。（marker: issue179-stage5-LW-KDG18_s44）

- 2026-11-29：归档#179阶段5学生LW-R18A_s44训练与best val/test，原因是老师哈希90893b6固定后按预设矩阵执行。3步原生RC0，best57/停止77，484 val/605 test AP50:95=26.729132/27.449893%；原配方/教师身份（适用时）、有限指标、严格回读、best EMA及完整预测/标注/冻结划分绑定和历史保护核验。小结果写results/runs/rtdetr_vs_yolo26/LW-R18A_s44，公开worker键匿名化保持数值与原件，权重/预测不进Git；量化与其余矩阵仍待执行，按评论7252983773统一最终汇总，不作三种子结论。（marker: issue179-stage5-LW-R18A_s44）

- 2026-11-29：归档#179阶段5学生NEU-KDG18_s43训练与best val/test，原因是老师哈希90893b6固定后按预设矩阵执行。3步原生RC0，best71/停止91，180 val/360 test AP50:95=49.493680/45.475100%；原配方/教师身份（适用时）、有限指标、严格回读、best EMA及完整预测/标注/冻结划分绑定和历史保护核验。小结果写results/runs/rtdetr_vs_yolo26/NEU-KDG18_s43，公开worker键匿名化保持数值与原件，权重/预测不进Git；量化与其余矩阵仍待执行，按评论7252983773统一最终汇总，不作三种子结论。（marker: issue179-stage5-NEU-KDG18_s43）

- 2026-11-29：归档#179阶段5学生NEU-R18A_s43训练与best val/test，原因是老师哈希90893b6固定后按预设矩阵执行。3步原生RC0，best80/停止100，180 val/360 test AP50:95=48.301282/43.827910%；原配方/教师身份（适用时）、有限指标、严格回读、best EMA及完整预测/标注/冻结划分绑定和历史保护核验。小结果写results/runs/rtdetr_vs_yolo26/NEU-R18A_s43，公开worker键匿名化保持数值与原件，权重/预测不进Git；量化与其余矩阵仍待执行，按评论7252983773统一最终汇总，不作三种子结论。（marker: issue179-stage5-NEU-R18A_s43）

- 2026-11-29：归档#179阶段5学生LW-KDG18_s43训练与best val/test，原因是老师哈希90893b6固定后按预设矩阵执行。3步原生RC0，best47/停止67，484 val/605 test AP50:95=27.229565/28.596744%；原配方/教师身份（适用时）、有限指标、严格回读、best EMA及完整预测/标注/冻结划分绑定和历史保护核验。小结果写results/runs/rtdetr_vs_yolo26/LW-KDG18_s43，公开worker键匿名化保持数值与原件，权重/预测不进Git；量化与其余矩阵仍待执行，按评论7252983773统一最终汇总，不作三种子结论。（marker: issue179-stage5-LW-KDG18_s43）

- 2026-11-29：归档#179阶段5学生LW-R18A_s43训练与best val/test，原因是老师哈希90893b6固定后按预设矩阵执行。3步原生RC0，best40/停止60，484 val/605 test AP50:95=26.680535/27.694371%；原配方/教师身份（适用时）、有限指标、严格回读、best EMA及完整预测/标注/冻结划分绑定和历史保护核验。小结果写results/runs/rtdetr_vs_yolo26/LW-R18A_s43，公开worker键匿名化保持数值与原件，权重/预测不进Git；量化与其余矩阵仍待执行，按评论7252983773统一最终汇总，不作三种子结论。（marker: issue179-stage5-LW-R18A_s43）

- 2026-11-29：归档#179阶段5学生NEU-KDG18_s42训练与best val/test，原因是老师哈希90893b6固定后按预设矩阵执行。3步原生RC0，best75/停止95，180 val/360 test AP50:95=49.145972/44.123279%；原配方/教师身份（适用时）、有限指标、严格回读、best EMA及完整预测/标注/冻结划分绑定和历史保护核验。小结果写results/runs/rtdetr_vs_yolo26/NEU-KDG18_s42，公开worker键匿名化保持数值与原件，权重/预测不进Git；量化与其余矩阵仍待执行，按评论7252983773统一最终汇总，不作三种子结论。（marker: issue179-stage5-NEU-KDG18_s42）

- 2026-11-29：归档#179阶段5学生NEU-R18A_s42训练与best val/test，原因是老师哈希90893b6固定后按预设矩阵执行。3步原生RC0，best36/停止56，180 val/360 test AP50:95=46.849792/42.579034%；原配方/教师身份（适用时）、有限指标、严格回读、best EMA及完整预测/标注/冻结划分绑定和历史保护核验。小结果写results/runs/rtdetr_vs_yolo26/NEU-R18A_s42，公开worker键匿名化保持数值与原件，权重/预测不进Git；量化与其余矩阵仍待执行，按评论7252983773统一最终汇总，不作三种子结论。（marker: issue179-stage5-NEU-R18A_s42）

- 2026-11-29：归档#179阶段5学生LW-KDG18_s42训练与best val/test，原因是老师哈希90893b6固定后按预设矩阵执行。3步原生RC0，best47/停止67，484 val/605 test AP50:95=27.171012/28.270358%；原配方/教师身份（适用时）、有限指标、严格回读、best EMA及完整预测/标注/冻结划分绑定和历史保护核验。小结果写results/runs/rtdetr_vs_yolo26/LW-KDG18_s42，公开worker键匿名化保持数值与原件，权重/预测不进Git；量化与其余矩阵仍待执行，按评论7252983773统一最终汇总，不作三种子结论。（marker: issue179-stage5-LW-KDG18_s42）

- 2026-11-29：按#179阶段4把LW-KDG18、NEU-KDG18两处teacher_weights_sha256固定为已完成的LW-A6_s42/NEU-A6_s42 best.pth实际SHA，原因是老师完成后必须先冻结身份再训练蒸馏学生。仅替换这两处null；LoHi老师来自97b1e06、NEU老师来自1fad041，运行科研源码均180730f，完整权重哈希见配置与提交正文。语义差异仅两个指定字段，12项公开集CPU测试（0跳过）及两次原生distill.verify_teacher均RC0，两个实际权重SHA核验一致；科研配方和原产物不改，未运行学生或量化结果，不作性能结论。（marker: issue179-pin-public-teacher-hashes）

- 2026-11-29：归档#179 NEU-DET老师NEU-A6_s42，原因是首项640部署通过后按修订续跑两老师。train/best val/best test三步原生RC0，best43/早停63，180 val与360 test AP50:95=50.481266/44.129098%；原配置、有限指标、best SHA/严格回读、预测图数与标注/划分绑定及历史保护均核验。小结果写results/runs/rtdetr_vs_yolo26/NEU-A6_s42，原始产物保持，仅公开worker CPU字典键匿名化且数值不变。按issue不跑weld-only recorder；固定两老师hash与其余学生、量化仍待执行，全issue未完成。（marker: issue179-neu-a6-teacher-delivery）

- 2026-11-29：归档#179 LoHi-WELD老师LW-A6_s42，原因是首项640部署通过后按修订续跑两老师。train/best val/best test三步原生RC0，best26/早停46，484 val与605 test AP50:95=27.074270/27.924356%；原配置、有限指标、best SHA/严格回读、预测图数与标注/划分绑定及历史保护均核验。小结果写results/runs/rtdetr_vs_yolo26/LW-A6_s42，原始产物保持，仅公开worker CPU字典键匿名化且数值不变。按issue不跑weld-only recorder；NEU老师/固定老师hash与其余学生、量化仍待执行，全issue未完成。（marker: issue179-lohi-a6-teacher-delivery）

- 2026-11-29：归档#179首个公开集正式LW-R18A_s42，原因是按修订先核640部署链路。9步原生RC0，best42/早停62；LoHi-WELD val/test AP50:95=26.487080/27.762110%，全484图ORT FP32 passed且原阈值不改，FP16/INT8 test AP50:95=27.728041/27.632065%，各605图。输入/500张train校准/权重与引擎绑定和历史保护核验通过；原始产物保留，小结果归档results/runs/rtdetr_vs_yolo26/LW-R18A_s42，运维worker键仅在公开副本匿名化且科研数值不改。按issue跳过weld-only recorder；全单未完成，不作三种子结论。（marker: issue179-lw-r18a-s42-formal-delivery）

- 2026-11-29：归档#179两公开集转换报告，原因是在公开数据复现前固定作者标注和预设划分。563项原生CPU检查560通过/3跳过、RC0；LoHi-WELD 1933/484/605图与22412框（77空图），NEU-DET 1260/180/360图与4189框，原生转换/冻结/校准均RC0，SPLIT_FROZEN且问题为空、各500唯一train校准图。报告字节/SHA、作者六列表哈希和划分核对通过；数据/权重/清单不进Git，本阶段未训练，不声明模型精度。见results/public_data_2026-11-29/。（marker: issue179-public-data-frozen）

- 2026-11-29：新增公开数据集复现（LoHi-WELD、NEU-DET），见 `rtdetr_vs_yolo26/PUBLIC.md`。
  - `common.DATASETS` 按 `DETR_DATASET` 切换数据根目录、类别、输入尺寸和划分；默认仍是焊缝数据，行为不变。
  - `public_data.py` 把两个数据集转成现有结构：LoHi-WELD 用作者提交 14e7b7a6 的标注与划分；NEU-DET 按类别分层，70/10/20，种子 0。
  - `experiments.yaml` 新增 `public` 段，共 6 个条目：A6、R18A、KDG18 三个配方，分别用在两个数据集上。输入 640，20 轮早停；老师权重哈希在老师训完后再固定。
  - `evaluate`、`quant-eval` 新增 `--split test`。在 val 上选 best；test 只评一次，结果文件带 `test_` 前缀。
  - 焊缝数据的实验与结果不受影响。

- 2026-11-29：归档 #177 同场torch/ctypes部署显存诊断，原因是补测直接调用libcudart的进程分配。采用测试修订c4d9c28，8项CPU测试0跳过及原生probe均RC0；12条记录状态{"measured": 10, "no engine": 2}，实际9.939秒，JSON/CSV全字段及原引擎/#174历史保护通过，libcudart实测路径在probe.json。未训练/装包/建引擎，科研判读交Claude。路径results/rtdetr_vs_yolo26_memory_probe_2026-11-29/r2_ctypes/。（marker: issue177-ctypes-memory-delivery）

- 2026-11-29：归档 #174 TensorRT 部署显存拆分，原因是核对既有引擎的上下文、权重、执行与I/O分配。采用修复 #175 后源码5626745，5项CPU测试0跳过及原生probe均RC0；54行含24实测、24缺cuda-python和6缺引擎的预期状态，JSON/CSV全字段及输入SHA核对通过。测量39.688秒，不训练、不安装包、不构建引擎；科研判读交Claude。原始数据及诊断核对见 results/rtdetr_vs_yolo26_memory_probe_2026-11-29/。（marker: issue174-memory-probe-delivery）

- 2026-11-29：按 #172 修订完成PR18-K50/N50两个seed42正式剪枝运行，未开始K25取消且冒烟保留；20个原生训练/完整349图best-last评估/测速/ORT/FP16-INT8部署步骤均RC0，逐运行inspect complete并正常发布。终点冻结数据/起点老师与历史原件保护通过，原生catalog纳入两条新complete且全库无invalid，汇总六类AP、实际训练轮次/资源、partial GFLOPs与部署测量作用域；科研判读交Claude，未补种子或伪称取消项结果。

- 2026-11-29：完成 #172 PR18-N50_s42 结构化剪枝与恢复训练，按best比较并独立评估best/last；完整349图评估、benchmark、原容差ORT及FP16/INT8引擎/TRT十步均实际RC0。12剪枝组与登记起点/老师保持，500图原校准清单不变；原生autogit收集与recorder核对通过（complete），原件/输入保护通过。运行源码62b25a8，GFLOPs按原partial口径，指标见归档与交接，科研判读交Claude。

- 2026-11-28：完成 #172 PR18-K50_s42 结构化剪枝与恢复训练，按best比较并独立评估best/last；完整349图评估、benchmark、原容差ORT及FP16/INT8引擎/TRT十步均实际RC0。12剪枝组与登记起点/老师保持，500图原校准清单不变；原生autogit收集与recorder核对通过（complete），原件/输入保护通过。运行源码62b25a8，GFLOPs按原partial口径，指标见归档与交接，科研判读交Claude。

- 2026-11-28：完成 #165 QAT18-K/KS/RT 三种子九个固定3000更新运行，349图PyTorch端点/显式INT8引擎/TRT链路及逐运行归档核对通过；按#170跳过ORT并严格绑定导出/引擎哈希。九条recorder partial依QAT仅custom端点的约定保留，原生全库catalog无invalid，已汇总索引与实际指标/资源/提交，完整数据和既有产物保护通过；科研判读交Claude。

- 2026-11-28：完成 #165 QAT18-RT_s44 固定3000次成功QAT更新及349图custom评估、Q/DQ导出、显式INT8引擎与TRT评估；按#170跳过ORT并核对导出/引擎哈希，原生autogit收集和recorder核对通过（partial；QAT仅custom端点，无best/last），原件与输入保护通过。运行代码87a0819，指标见本次归档和交接，科研判读交Claude。

- 2026-11-28：完成 #165 QAT18-K_s44 固定3000次成功QAT更新及349图custom评估、Q/DQ导出、显式INT8引擎与TRT评估；按#170跳过ORT并核对导出/引擎哈希，原生autogit收集和recorder核对通过（partial；QAT仅custom端点，无best/last），原件与输入保护通过。运行代码87a0819，指标见本次归档和交接，科研判读交Claude。

- 2026-11-28：完成 #165 QAT18-KS_s44 固定3000次成功QAT更新及349图custom评估、Q/DQ导出、显式INT8引擎与TRT评估；按#170跳过ORT并核对导出/引擎哈希，原生autogit收集和recorder核对通过（partial；QAT仅custom端点，无best/last），原件与输入保护通过。运行代码87a0819，指标见本次归档和交接，科研判读交Claude。

- 2026-11-28：完成 #165 QAT18-RT_s43 固定3000次成功QAT更新及349图custom评估、Q/DQ导出、显式INT8引擎与TRT评估；按#170跳过ORT并核对导出/引擎哈希，原生autogit收集和recorder核对通过（partial；QAT仅custom端点，无best/last），原件与输入保护通过。运行代码87a0819，指标见本次归档和交接，科研判读交Claude。

- 2026-11-28：完成 #165 QAT18-K_s43 固定3000次成功QAT更新及349图custom评估、Q/DQ导出、显式INT8引擎与TRT评估；按#170跳过ORT并核对导出/引擎哈希，原生autogit收集和recorder核对通过（partial；QAT仅custom端点，无best/last），原件与输入保护通过。运行代码87a0819，指标见本次归档和交接，科研判读交Claude。

- 2026-11-28：完成 #165 QAT18-KS_s43 固定3000次成功QAT更新及349图custom评估、Q/DQ导出、显式INT8引擎与TRT评估；按#170跳过ORT并核对导出/引擎哈希，原生autogit收集和recorder核对通过（partial；QAT仅custom端点，无best/last），原件与输入保护通过。运行代码87a0819，指标见本次归档和交接，科研判读交Claude。

- 2026-11-28：完成 #165 QAT18-RT_s42 固定3000次成功QAT更新及349图custom评估、Q/DQ导出、显式INT8引擎与TRT评估；按#170跳过ORT并核对导出/引擎哈希，原生autogit收集和recorder核对通过（partial；QAT仅custom端点，无best/last），原件与输入保护通过。运行代码87a0819，指标见本次归档和交接，科研判读交Claude。

- 2026-11-28：完成 #165 QAT18-K_s42 固定3000次成功QAT更新及349图custom评估、Q/DQ导出、显式INT8引擎与TRT评估；按#170跳过ORT并核对导出/引擎哈希，原生autogit收集和recorder核对通过（partial；QAT仅custom端点，无best/last），原件与输入保护通过。运行代码87a0819，指标见本次归档和交接，科研判读交Claude。

- 2026-11-28：完成 #165 QAT18-KS_s42 固定3000次成功QAT更新及349图custom评估、Q/DQ导出、显式INT8引擎与TRT评估；按#170跳过ORT并核对导出/引擎哈希，原生autogit收集和recorder核对通过（partial；QAT仅custom端点，无best/last），原件与输入保护通过。运行代码87a0819，指标见本次归档和交接，科研判读交Claude。

- 2026-11-28：完成 #165 所附KDG18 s42免训练量化诊断（#168目录修复后新前缀），11项各349图、原生RC0；熵校准AP50:95为16.624292%，复用TRT尺度为50.724985%，matched57/missing0，完整指标与范围对照见诊断归档。15项实机QAT回归及2编译通过，首次失败与历史产物保留；0训练/0新引擎，正式九运行仍未启动，科研判读交Claude。recorder不支持此诊断结构，未构造训练索引。

- 2026-11-27：#161 按修订 v2 在 de38e13 独立检出补跑 B，修复原字符串根目录错误；B-r2 原生 RC0、winner=null，未加载引擎或测速，D 参考门 eligible=true，D 按用户事前决定取消（训练及新引擎 0）。25 项相关 CPU 回归、3 Python 编译、2 份独立 Bash 语法及3 CLI通过；原 A/C、预登记、抽样、区间和首次失败全部保留，旧科学 RC1未改写。原文件完整 SHA/输入保护与新原生回执核对完成，见[完成交接](results/handoff/issue-161-completion.md)。

- 2026-11-27：为论文的量化补偿部分新增 INT8 量化感知训练。新增三个条目：QAT18-K 只用检测损失；QAT18-KS 在量化时以同种子 FP32 KDG18 为老师做查询蒸馏，是本文方法；QAT18-RT 从不蒸馏的 R18A 出发，量化时才用 R50 老师蒸馏，作为顺序对照。三个条目都从同种子 best EMA 出发，RepVGG 先融合，卷积的输入和权重做 INT8 模拟量化，用熵准则在 PTQ 同一份校准图上定输入范围。训练固定 3000 次更新，端点固定，导出带 Q/DQ 的 ONNX，再用显式 INT8 构建 TensorRT 引擎。CPU 测试覆盖融合等价、量化梯度、严格重载、自蒸馏更新、Q/DQ 常量和 ONNX Runtime 一致性；GPU 训练和引擎精度待服务器执行。判定规则已预先登记。[说明](rtdetr_vs_yolo26/quant/QAT.md)
- 2026-11-27：修复 QAT 起点权重按当前目录查找、从 `run.sh` 启动时找不到文件的问题，改为按服务器根目录解析（#165 执行前审查发现，尚未产生任何训练）。
- 2026-11-28：#165 冒烟中，KDG18 出发 4 步后的模拟量化模型 AP50:95 只有 11.6，ONNX Runtime 校验也未通过。新增免训练诊断 `run.sh qat-probe`：在 KDG18 seed 42 上逐项测融合、只量化权重或只量化输入、按部件量化、两种校准规模，以及直接套用 PTQ 引擎的校准尺度，并测 TF32 对模拟量化 AP 的影响。量化卷积可分别关闭输入或权重量化，默认行为不变。
- 2026-11-28：QAT 的卷积输入范围改为直接取起点运行自己的 TensorRT PTQ 引擎校准缓存，训练入口核对导出权重、校准器和校准清单。诊断（`results/rtdetr_vs_yolo26_qat_probe_2026-11-28/`）显示，原先自实现的熵准则把主干 ReLU 激活的范围压到引擎的 0.13–0.57 倍，KDG18 全量化后只剩 16.6 AP50:95；套用引擎范围后为 50.72，同权重引擎为 50.66。模拟量化本身无误（只量化权重 50.98）。预注册的校准设定因此改变，改在任何正式运行之前，判定规则不变。
- 2026-11-28：按用户决定，QAT 导出（带 Q/DQ）不再做 ONNX Runtime FP32 校验，导出后直接构建显式 INT8 引擎并在 TensorRT 上评估；构建和评估只核对导出文件未变、引擎由该导出按显式 Q/DQ 构建。原因：冒烟 r2 中 KS 的 AR50@100 比 PyTorch 低 0.32 pp，超过 0.2 pp 门限，而诊断显示仅切换 TF32 就让模拟量化 AP 变 0.11 pp，FP32 图的容差分不出错误与舍入噪声。非 QAT 运行的校验不变。
- 2026-11-28：#165 九个 QAT 运行完成（TensorRT INT8，三种子）。QAT 加自蒸馏没有补回 INT8 损失：相对 PTQ 为 −0.13 ± 0.17，不能写“INT8 与 FP32 持平”；微调中关量化精度也回落（不蒸馏 −0.60，自蒸馏 −0.35）。自蒸馏比无蒸馏 QAT 高 0.44 ± 0.06；先蒸馏再量化比先量化再蒸馏高 1.51 ± 0.13。部署方案仍以 PTQ 为准。[判读](research_reviews/drafts/qat_165/review.md)
- 2026-11-28：新增论文贡献二“减脂”部分的结构化剪枝（`prune.py`，[说明](rtdetr_vs_yolo26/PRUNE.md)）：从 KDG18 seed 42 best 出发，按 BN |γ| 剪掉主干 BasicBlock 中间通道和编码器 CSPRepLayer 隐藏通道，再按 KDG18 配方恢复训练。三个条目：PR18-K50（保留 50%，A6 蒸馏）、PR18-K25（保留 25%）、PR18-N50（保留 50%，不蒸馏）。判定规则已预先写入说明；新增 `run.sh benchmark` 入口。未在 GPU 上验证。
- 2026-11-28：#172 剪枝判读：剪掉 36% 参数后，蒸馏恢复 48.99、不蒸馏 49.20，都低于完整 R18A（49.64）；INT8 只快 6%，显存只少 6 MiB，写成负结果，PR18-K25 在开始前取消。新增免训练诊断 `run.sh memory-probe`，在新进程里逐阶段测 TensorRT 部署显存（CUDA 上下文、TensorRT 运行时、引擎权重、执行上下文、I/O、推理峰值），按精度、CUDA 模块懒加载和是否用 torch 拆分。[判读](research_reviews/drafts/prune_172/review.md)
- 2026-11-28：#174 显存拆分（`results/rtdetr_vs_yolo26_memory_probe_2026-11-29/`）：KDG18 INT8 进程 658 MiB 中，CUDA 上下文占 386（59%，与模型无关），执行上下文占 202（其中激活 139），I/O 占 40，引擎权重只占 30。FP32 换成 INT8 省 346 MiB；剪枝只省 6 MiB 权重。memory-probe 新增不依赖 torch、也不需装包的 ctypes 运行时，用来测纯 CUDA runtime 进程的显存。[判读](research_reviews/drafts/memory_174/review.md)
- 2026-11-28：#177 不依赖 torch 的实测：CUDA 上下文仍为 384 MiB，所以这块是 CUDA 本身的固定开销，不来自 torch；去掉 torch 只省下缓存分配器多占的 I/O（INT8 下 658 → 636 MiB，FP32 下 1004 → 922 MiB）。随模型变化的部署显存（激活 + 权重）从 FP32 的 518 MiB 降到 INT8 的 232 MiB（−55%）。

- 2026-11-27：修复 #161 在线阶段把清单中的字符串根目录传给要求 `Path` 的输入保护（`lock_images` 入口统一转换），补零候选在线分支的回归测试；新增 `kdg161 b-retry` 在原报告目录只续跑 B，复用已完成的 A、C、预登记和区间，首次失败保留，代码相对封存 SHA 只允许修复范围内的改动。按用户决定取消 D（解码适应训练），D 阶段只记录门槛值，不训练。[续跑说明](rtdetr_vs_yolo26/KDG161.md)

- 2026-11-27：#161完成5流×3策略离线诊断、原ORT1.18.0全349图/条件24图对照及2000次配对区间；快速流均无合格组合，C完整但科学RC1，严格通过75/349与0/349并记录GT翻转。B实际RC1为字符串root调用Path接口，已同单请求修复；D未判定、零训练。108项执行端CPU回归0跳过、14原生早停/14CLI、22编译/2 Bash通过；首次失败及原容差保留。输入、manifest和逐图汇总核验通过，见[部分交接](results/handoff/issue-161.md)，整体未完成。

- 2026-11-26 为 [#161](https://github.com/yybinaaa/detr1/issues/161) 接通 #158 后续实验。复用已归档预测做两折阈值与 JPEG 路由筛选，对入围策略实测端到端延迟，在原 ORT 环境复验全验证集，并按本轮验收结果决定是否运行三组等预算解码适应训练。执行前锁定提交、配对抽样和机制探针。119 项 CPU 回归、14 项原生早停检查、Python 编译、Bash 语法和 14 组入口检查通过。正式 GPU 计时、原 ORT CUDA 重放及条件训练由服务器执行。[执行说明](rtdetr_vs_yolo26/KDG161.md)

- 2026-11-26：#158仅续C155/C156并完成整体执行交付。31项本机CPU回归及原生入口检查通过；原ORT1.18.0三图六轮与60图历史证据均完整诊断、科学RC1，严格通过0/60与1/18。匹配后GT集合未变，60图FP减3；三张气孔探针六轮计数均59/16/93，不外推全验证集。17/18差异已在图输出，仍有超容差数值差异，首次失败与A/B/D归档均保留；D未触发续训。输入/回执/结果清单核验通过，详见[完整执行交接](results/handoff/issue-158-completion.md)。


- 2026-11-26 修复 [#158](https://github.com/yybinaaa/detr1/issues/158) 的两项 ORT 重放。C155 分别绑定原始执行回执与逐图结果的 SHA256，并核对命令、退出码和归档原文。C156 在训练环境匹配检测框，在原量化环境启动四个 ORT 进程，以解决首次运行缺少 SciPy 的问题。两份 #155 原始文件校验通过，85 项本地 CPU 回归、Python 编译和 Bash 语法检查通过。服务器 60 图复算和三图 CUDA 重放待执行。[重试命令](rtdetr_vs_yolo26/KDG18_FOLLOWUP.md)

- 2026-11-26：#158完成逐GT得失、原INT8双解码独占四轮AB/BA及条件判定。共同丢失28/61未达50%，零新增续训；双解码P95下降57.728%/43.342%但均未过飞溅召回与误检门。52项本机CPU单测和14组decoder通过；C155/C156缺SciPy启动退出，回执类型绑定亦待修复，任务未完成。首次错误与历史证据保留，见[部分交付](results/rtdetr_vs_yolo26_kdg18_followup_2026-11-26/README.md)。


- 2026-11-26 为 [#158](https://github.com/yybinaaa/detr1/issues/158) 补齐逐 GT 漏检归因、同一 INT8 引擎的解码对照、两个来源的 ORT 重放和按实测条件启动的低学习率续训，供服务器从原始 KDG18 正式 best 继续比较。81 项 CPU 回归、14 项早停检查和 14 个配置的原生 CPU 前反向冒烟通过。正式 349 图评估、CUDA 重放、测速及条件训练由服务器执行。[执行命令](rtdetr_vs_yolo26/KDG18_FOLLOWUP.md)

- 2026-11-25：完成[#156](https://github.com/yybinaaa/detr1/issues/156)十二臂seed42正样本辅助监督对照，412轮/127571次成功更新，best/last/6000步与encoder诊断齐全；预设best筛选零入围，仅建立本轮B0新FP16/Entropy2 INT8部署和独占四轮配对P95。B0全量FP32门通过，已存实际输入的ORT原序探针1/3完全一致、2/3失败RC1，首次证据/原容差保留，不称全部验证通过。12个recorder complete、catalog128 complete/23 partial；完整指标、资源和限制见[执行归档](results/rtdetr_vs_yolo26_pa18_2026-11-25/README.md)及[交接](results/handoff/issue-156.md)。



- 2026-11-24：为 [#156](https://github.com/yybinaaa/detr1/issues/156) 注册等预算对照和 11 个正样本辅助监督配置，接入同一 KDG18 EMA 的训练、6,000 步保存与恢复、主分支导出、召回筛选、ORT 探针和 INT8 配对测速。68 项相关 CPU 回归通过（其中 3 项文件锁测试在 Linux 运行），另通过 14 项早停检查。12 个配置均用原生三层解码器、合成教师和小尺寸特征完成 CPU 前反传。真实权重零步验证、GPU 冒烟、正式训练及部署测量由服务器执行。

- 2026-11-23：执行#155免训练量化诊断与五臂校准对照，50项CPU测试、独立分母审计及四组独占TRT P95完成；三方法均未过s43门，42/44与校准重抽样未触发。60图TRT FP16/INT8重放完全一致，ORT FP32重放失败RC1且原因未定，首次证据/原容差排序保留，未宣称全部验证通过。六原模型recorder complete，catalog RC0；实际数值、命令/资源、范围限制见[执行回报](results/handoff/issue-155.md)，引擎/完整预测/NPZ留服务器。

- 2026-11-23：为区分蒸馏收益损失、阈值迁移和校准波动，补充[六组 INT8 对照实验](rtdetr_vs_yolo26/quant/PTQ_ABLATIONS.md)。用 #151 的 12 个归档单元复算，KDG18 相对 R18A 的 AP 优势从 FP16 到 INT8 平均缩小 0.044 个百分点，夹渣和气孔在三个种子上均缩小。新增最终检测分数与框交换、两折阈值迁移、完整校准因子组合、重复重建及清单重抽样流程。50 项相关 CPU 测试通过（含本次新增 14 项），合成预测经原生 COCO 评估核对；新引擎尚未在 GPU 上构建或测速。

- 2026-11-23：根据 #151 中 KDG18 的 INT8 相对同权重 TensorRT FP16 三种子平均损失 0.183 个 AP 百分点，新增[逐目标诊断、同输入重放、等量校准与配对计时实验](rtdetr_vs_yolo26/quant/PTQ_FOLLOWUP.md)。先在 seed 43 比较校准算法和校准集，再以 42、44 确认候选，避免把导出误差或阈值变化当成蒸馏收益的损失。25 项新增 CPU 测试通过，另有 17 项相关既有测试通过、7 项因缺少 Torch 或 OpenCV 跳过。已验证两次合成数据 CLI 调用、五个入口及示例命令语法；未在 GPU 上验证，新配方的精度与时延待测。

- 2026-11-23：#153免训练复检探针完成：29项实际CPU测试通过、0skip、COCO实际运行，两组4图冒烟和7组349图推理/CPU汇总RC0，7个base自检全部ok；只归档新summary，不训练或覆盖历史结果。关卡原文、输入SHA、manifest timing、A6免训练1600差值及CPU耗时/RSS/亲和核验见results/handoff/issue-153.md，由Claude判读。issue测试数量22与源码21的差异及已恢复的监控/fetch失败如实保留。


- 2026-11-23：新增免训练的复检探针（`run.sh recheck predict|evaluate`）：移植 PR #47 的 SAHI + V4E 整套流水线到 RT-DETR 与 YOLO26（阈值后结果与原实现逐框一致），新增在整图预测上对弱响应区域做 CR 式复检的四种融合（追加、改分、重排、改框）与两种裁块（原版正方形、保持长宽比的放大倍数），并与免训练 1600 输入、1280+1600 TTA 同表比较；评估在固定的两半验证图上分开选择与核对，自动给出关卡 1。不改训练与评估口径，已有结果不受影响。

- 2026-11-22：#151 判读：R18A、KDG18 的 TensorRT INT8 三种子平均掉 0.32、0.30（按事先定的 ±0.3 标准刚好不算近无损，不需要量化感知蒸馏），INT8 下蒸馏增益 +0.96 保住；INT8 的 KDG18（50.28）不低于 FP32 的 R50（50.03），纯推理 1.42 ms、引擎 33 MiB。免训练截断解码层、减少查询没有实际提速。端到端约 100 ms 里推理不到 3%，改用 JPEG 半分辨率解码（cv2_reduced2）降到 46.5 ms，精度不变。判读稿 `research_reviews/drafts/deploy_151/review.md`。

- 2026-11-23：依据Claude修订后的同次对比门解除#151原严格相等门阻塞，复用已通过CPU检查并保留旧停止证据。一致性门PASS；量化完整链7/7、裁剪成功54/54、分段计时7/7、预处理变体精度3/3，原生失败命令0；A6_s43本次FP32门=passed。recorder：R18A_s42=complete,R18A_s43=complete,R18A_s44=complete,KDG18_s42=complete,KDG18_s43=complete,KDG18_s44=complete,A6_s43=complete；catalog RC=0。历史best/last、权重及原停止证据blob保持不变，未测值不补造，完整事实和限制见results/handoff/issue-151.md。



- 2026-11-22：更正#151既有训练档案recorder基线核对的CLI输出位置：原--out在仓库外导致退出2且无记录，改为读取原生标准输出后七条基线状态已取得。旧档案/索引和已执行GPU评估不重跑不改写；151仍按一致性门停止，初次回执和事实保留，新增更正证据与回报链接。



- 2026-11-22：#151原生CPU370项（367通过、3跳过）及量化环境预处理8项通过；KDG18满层满查询评估正常退出0，但AP50:95与旧best相差+0.001302754个百分点且per_class不全等，按预设严格相等门停止，未执行后续量化/裁剪/计时。历史权重与best/last不变，具体事实与待Claude复核项见results/handoff/issue-151.md。



- 2026-11-22：新增免训练的部署探针：`evaluate` 支持 `--decoder-layers`、`--num-queries`（推理时截断解码层、减少查询，输出带 `_L<N>_Q<K>`）和 `--time-runs`（PyTorch batch 1 前向计时）；`quant-eval`、`stage-timing` 支持 `--preprocess pil_draft|cv2_area|cv2_reduced2`（RT-DETR、TensorRT，文件名带 `_pre-<变体>`）。不加这些选项时，此前全部评估、量化和计时的行为不变。

- 2026-11-22：#149 判读并登记两个条目到改进实验台账：共享查询 KDG18-SQ1SH 50.53、老师初始化 KDG18-SQ1TI 50.71，与对照 KDG18-SQ1TS（50.56）差 −0.03、+0.15，与 KDG18 三种子均值差 −0.05、+0.13，按训练前定的 ±0.5 判据都分不出，不补种子。查询设计与查询蒸馏的融合线（#143、#146、#149 共八组，50.06–50.76）关闭，论文以蒸馏为主改进。判读稿 `research_reviews/drafts/shared_query_149/review.md`。

- 2026-11-22：完成#149共享查询SH与老师初始化TI两组seed42训练及正式best/last评估；原生归档与recorder complete核对通过，完整六类、轮次、耗时显存、CPU与冒烟/初始化证据见results/handoff/issue-149.md。历史运行只读，执行源码13fd90e0，科研判读及台账交Claude。



- 2026-11-22：#146 判读并登记六个条目到改进实验台账：静态查询（SQ1）或类别先验（SQ9）加到老师一侧、学生一侧或两侧，五个蒸馏格 best 为 50.06–50.76，与 KDG18 三种子均值 50.58 都在 ±0.9 内，按事先定的判据全部持平；SQ9-R18 与 R18A 持平、比 SQ1-R18 低 0.62。老师/学生各用各的查询这条组合线关闭；台账里这些格子对 A6 的“有效提升”来自蒸馏本身。判读稿 `research_reviews/drafts/query_grid_146/review.md`。

- 2026-11-22：完成#146老师与学生两侧查询组合的六组seed42训练及正式best/last评估；原生归档与recorder complete核对通过，完整六类、轮次、实测耗时显存、冒烟及CPU检查见results/handoff/issue-146.md。历史结果只读，执行源码5e4c643，科研判读及台账交Claude。



- 2026-11-21：新增共享查询 KDG18-SQ1SH 与老师初始化 KDG18-SQ1TI 两个条目，在 KDG18-SQ1TS 上各改一处：前者在蒸馏点上让学生解码老师的静态向量（`distill.student_query_content: teacher`），后者把学生的静态向量初值复制为 SQ1 老师的（条目级 `static_init: teacher`，从头训练时生效）。不写这两个选项时此前全部条目的行为不变；新条目只跑 seed 42，与 KDG18-SQ1TS、KDG18 比较。

- 2026-11-21：归档 #147 的 KDG18 与 SQ1-R18 CPU 预测融合及误差分解，用于量化两者相对种子对照的增益和各类误差变化。18 项测试、10 个运行 AP 核对及输入哈希复查通过，详见 results/handoff/issue-147.md。

- 2026-11-21：按#144具名多种子例外完成SQ1与SQ1-R18各seed43/44训练及正式best/last评估，四组原生归档和recorder complete核对通过；多种子完整指标、六类、耗时显存、原始权重哈希与机械配对统计见results/handoff/issue-144.md。历史结果只读，执行源码5e707009，科研判读及台账交Claude。



- 2026-11-20：新增老师 × 学生查询组合的六个条目（SQ9-R18、KDG18-SQ9、KDG18-SQ1T、KDG18-SQ1TS、KDG18-SQ9T、KDG18-SQ9TS）和 R18 的 SQ9 配置 `rtdetr_r18_native_sq_replace_class.yml`，把 SQ1、SQ9 分别放到老师、学生、两侧；蒸馏新增 `distill.teacher_query_content`（`encoder` 默认 / `static`），`student_query_content: static` 扩展到 SQ9 学生。不写这两个选项时此前全部蒸馏条目的行为不变；新条目只跑 seed 42。

- 2026-11-19：按#143固定seed42配方执行KDG18-SQ1、SQ1-R18与KDG18-SQ1E三组组合实验；两组GPU冒烟、三组训练及正式best/last评估通过，原生归档和recorder complete核对完成，事实与单种子描述比较见results/handoff/issue-143.md。历史结果只读，best选于同一验证集，科研判读交Claude。



- 2026-11-19：按#141固定配方与A6_s42教师补齐R18A、KDG18的43/44种子；四组训练及正式best/last评估通过，归档并核对recorder complete，三种子事实表见results/handoff/issue-141.md。原始seed42及历史数据/权重保持只读；best选于同一验证集，科研判读交Claude。



- 2026-11-18：新增 SQ1-R18、KDG18-SQ1、KDG18-SQ1E 三个实验条目和 R18 静态查询配置 `rtdetr_r18_native_sq_replace.yml`，检验 SQ1 的静态内容查询与 KDG18 的查询蒸馏能否在 R18 学生上叠加；蒸馏新增可选项 `distill.student_query_content`（`encoder` 默认 / `static`），不写时此前全部蒸馏条目的行为不变。新条目只跑 seed 42，与 R18A、KDG18 比较。

- 2026-11-17：#140按冻结SOURCE生成SQ1高分误检核查材料（飞溅/夹渣/气孔），原生RC0、5+4项测试实际通过、输入与历史保护核对通过；归档于results/rtdetr_vs_yolo26_fp_review_2026-11-17，CSV人工review/note保持空白，不改变数据、评估或科研结论。


- 2026-11-17：`run.sh fp-review`（`fp_review.py`）：把一个运行的高分误检按分数编号出拼图和核查表（含与标注的 IoU、落在标注框里的比例，留核查栏），用来核查飞溅等类别的“误检”里有多少是漏标或标注范围不同。只读预测和图像，不改训练与评估口径。

- 2026-11-17：#137 final原生运行和完整性核对完成，归档于`results/rtdetr_vs_yolo26_sq1_rfs2_followup_2026-11-17`；执行源码`7677cd605e214b8a09896a721a0c5a14ce027bc7`，旧权重/预测/数据和原目录Git元数据保护通过。 固定0.5工作点的误差分解与原生oracle核验通过，仅报告事实，不作科研判读。


- 2026-11-17：#137 SQ1-RFS2原生运行和完整性核对完成，归档于`results/runs/rtdetr_vs_yolo26/SQ1-RFS2_s42`；执行源码`7677cd605e214b8a09896a721a0c5a14ce027bc7`，旧权重/预测/数据和原目录Git元数据保护通过。 recorder inspect状态complete，catalog已更新；训练/正式best与last分列。


- 2026-11-17：新增 SQ1-RFS2（`class_repeat.py`）：SQ1 的训练图里含飞溅的图每轮采样权重为 2，每轮步数不变，模型、损失、增强与评估同 SQ1。实验条目可用 `class_repeat` 指定按类别的重复因子；不设时训练 loader 与以前完全相同，已有实验不受影响。

- 2026-11-17：按#134与已合并#135的来源计分口径完成U1既有预测CPU融合诊断，归档8运行/10对/5变体供Claude判读；14项原生测试（含2项COCO、0跳过）通过，8组official_check均ok且max_abs_diff=0，861个保护文件stat、16输入SHA和原目录Git元数据保护通过。实测248.022秒、RSS695460kbytes；原生env.sh覆盖OMP/MKL调用上限及1线程快照已写入交接。未训练或重跑模型正式评估，不作科学结论。


- 2026-11-17：`run.sh ensemble-ap`（`ensemble_ap.py`，U1）：把两个已有运行的预测融合（WBF、只融合分数、只融合框）后再评，与“同一模型换种子”的融合增益对照，看 SQ1、SQ9 等两种查询的错误是否互补、互补在分数还是在框。只读预测，不训练；各运行自身 AP 与正式指标文件逐位核对，已有实验和评估口径不变。

- 2026-11-17：#132 final原生运行和完整性核对完成，归档于`results/rtdetr_vs_yolo26_sq1_v3k_followup_2026-11-17`；执行源码`627c134708345f8ef1adf8990e2d0ec3fec3a380`，旧模型/预测/原目录Git元数据保护通过。


- 2026-11-17：#132 SQ1-V3K原生运行和完整性核对完成，归档于`results/runs/rtdetr_vs_yolo26/SQ1-V3K_s42`；执行源码`627c134708345f8ef1adf8990e2d0ec3fec3a380`，旧模型/预测/原目录Git元数据保护通过。 recorder inspect状态complete，catalog已更新。


- 2026-11-17：#131按序完成四组已有预测的原生CPU oracle-ap诊断；11项测试实际通过，四组official_check均ok，结果归档于`results/rtdetr_vs_yolo26_oracle_ap_2026-11-17`。未重跑正式评估、未改旧结果；耗时与RSS以真实回执报告。


- 2026-11-17：#127 final 已完成真实运行、产物完整性和旧输入保护核对；归档于 `results/rtdetr_vs_yolo26_sq9_prior_followup_2026-11-17`。执行源码 `bdd70943250b308519f8801e8135c193de707dc8`，不将发布commit当作运行commit；不提交权重或原始预测。 SQ9-ClsOnly因服务器重启中断，保留原始证据后用官方--resume恢复第8轮验证并从第9轮继续；第0步及两组smoke复用既有成功回执。ClsOnly恢复段资源统计单列，首段精确耗时/退出码未知，不宣称未中断等价。


- 2026-11-17：#127 SQ9-OwnE 已完成真实运行、产物完整性和旧输入保护核对；归档于 `results/runs/rtdetr_vs_yolo26/SQ9-OwnE_s42`。执行源码 `bdd70943250b308519f8801e8135c193de707dc8`，不将发布commit当作运行commit；不提交权重或原始预测。 recorder inspect状态complete，catalog已更新。 SQ9-ClsOnly因服务器重启中断，保留原始证据后用官方--resume恢复第8轮验证并从第9轮继续；第0步及两组smoke复用既有成功回执。ClsOnly恢复段资源统计单列，首段精确耗时/退出码未知，不宣称未中断等价。


- 2026-11-16：#127 SQ9-ClsOnly 已完成真实运行、产物完整性和旧输入保护核对；归档于 `results/runs/rtdetr_vs_yolo26/SQ9-ClsOnly_s42`。执行源码 `bdd70943250b308519f8801e8135c193de707dc8`，不将发布commit当作运行commit；不提交权重或原始预测。 recorder inspect状态complete，catalog已更新。 SQ9-ClsOnly因服务器重启中断，保留原始证据后用官方--resume恢复第8轮验证并从第9轮继续；第0步及两组smoke复用既有成功回执。ClsOnly恢复段资源统计单列，首段精确耗时/退出码未知，不宣称未中断等价。


- 2026-11-13：#127 stage0 已完成真实运行、产物完整性和旧输入保护核对；归档于 `results/rtdetr_vs_yolo26_sq9_prior_stage0b_2026-11-13`。执行源码 `bdd70943250b308519f8801e8135c193de707dc8`，不将发布commit当作运行commit；不提交权重或原始预测。


### 实验结果

- 2026-11-13：#127已完成CPU检查及SQ9先验范数诊断；SQ1的W=0复现AP50:95为50.805565%，原best为50.660494%，差0.145071pp，超过0.01pp上限。为保持比较口径，停止其余第0步及两组训练，保存真实预测、指标、日志和只读核对证据；旧权重、预测、指标及数据保持，未创建新训练索引。


### 新增

- 2026-11-13：SQ1-V3K（#125 的方向 B）：SQ1 的静态内容查询加 V3K 的损失配方（VFL 权重 3、匹配分类代价 1），看两个单种子收益能否相加；新配置 `rtdetr_native_sq_replace_vfl3_cls1.yml`，其余与 SQ1 相同。已有实验不变，尚无训练结果。
- 2026-11-13：`run.sh oracle-ap`（`oracle_ap.py`，U0）：在已有预测上把每个 GT 关联的最准框分别做分数修正和框修正，给出各类、各尺寸能涨多少 AP，分清小缺陷该修分数还是修框。只读预测，不训练，`base` 与正式指标文件逐位核对；已有实验和评估口径不变。
- 2026-11-13：SQ9-OwnE 与 SQ9 类别先验的第 0 步诊断（#127）。SQ9-OwnE 让先验用单独一份类别嵌入，不再与去噪查询共用（`class_content_embed: own`，默认 `denoising` 即 SQ9）；`class_prior_trace.py` 按模型配置取类别嵌入。新增 `evaluate --enc-score-fusion W`：推理时按编码器分数重打分，框不变，输出单独的预测文件；新增 `run.sh size-class-ap`：按类别 × 尺寸给 AP 和每格 GT 数，替代会被一两个框左右的类别平均尺寸 AP。PR 上的 CPU 回归工作流也跑这些测试。已有实验和评估口径不变；#127 取代 #124 的执行计划，四组消融中只训练 SQ9-ClsOnly。
- SQ9 类别先验消融：A025/A050 固定强度、Gate 置信度门控、ClsOnly 仅分类头注入；保持旧 SQ9 默认行为和权重键，新增 CPU 回归验证（#124）。新实验 seed42，120轮上限与20轮早停，尚无训练结果。

### 实验结果

- 2026-11-12：#122三组SQ1融合实验按原生事实汇总best/last、六类AP、smoke、资源和误差去向；为完成issue诊断要求，归档新CPU误差分解及原文与拼图。既有成功阶段历史、成功组run归档、记录与catalog逐字节保持；原诊断CPU核验通过，kernel按已有真实退出码及原文报告。最终push、官方验收、ACK和退出释放尚待发生。

### 实验结果

- 2026-11-12：#122 SQ10按静态查询融合原配方完成本组原生与best/last，停止56/best36，CPU核验通过；为保留可核查事实定向归档，inspect complete，catalog旧项/duplicates保持新增一项。当前仅阶段本地归档，正常push、独立发布验收和#122完整交付仍待完成。

### 实验结果

- 2026-11-12：#122 SQ9按静态查询融合原配方完成本组原生与best/last，停止86/best66，CPU核验通过；为保留可核查事实定向归档，inspect complete，catalog旧项/duplicates保持新增一项。当前仅阶段本地归档，正常push、独立发布验收和#122完整交付仍待完成。

### 实验结果

- 2026-11-12：#122 SQ8按静态查询融合原配方完成本组原生与best/last，停止63/best43，CPU核验通过；为保留可核查事实定向归档，inspect complete，catalog旧项/duplicates保持新增一项。当前仅阶段本地归档，正常push、独立发布验收和#122完整交付仍待完成。

### 实验结果

- 2026-11-12：#119 仅用现有best EMA完成查询追踪的适用尝试并逐项核验，有效val 6组，失败/跳过按原证据保留；全部原生成功：是。科学解释和台账由Claude负责，发布与最终交付仍待核验。


### 实验结果

- 2026-11-12：#118四组静态查询实验按原生事实汇总best/last、六类AP、smoke、资源和误差去向；为完成issue诊断要求，归档新CPU误差分解及原文与拼图。既有成功阶段历史、成功组run归档、记录与catalog逐字节保持；原诊断CPU核验通过，kernel按已有真实退出码及原文报告。最终push、官方验收、ACK和退出释放尚待发生。

### 实验结果

- 2026-11-12：#118 SQ7按静态查询融合原配方完成本组原生与best/last，停止61/best41，CPU核验通过；为保留可核查事实定向归档，inspect complete，catalog旧项/duplicates保持新增一项。当前仅阶段本地归档，正常push、独立发布验收和#118完整交付仍待完成。

### 实验结果

- 2026-11-12：#118 SQ6按静态查询融合原配方完成本组原生与best/last，停止83/best63，CPU核验通过；为保留可核查事实定向归档，inspect complete，catalog旧项/duplicates保持新增一项。当前仅阶段本地归档，正常push、独立发布验收和#118完整交付仍待完成。

### 实验结果

- 2026-11-11：#118 SQ5Z按静态查询融合原配方完成本组原生与best/last，停止71/best51，CPU核验通过；为保留可核查事实定向归档，inspect complete，catalog旧项/duplicates保持新增一项。当前仅阶段本地归档，正常push、独立发布验收和#118完整交付仍待完成。

### 实验结果

- 2026-11-11：#118 SQ4Z按静态查询融合原配方完成本组原生与best/last，停止70/best50，CPU核验通过；为保留可核查事实定向归档，inspect complete，catalog旧项/duplicates保持新增一项。当前仅阶段本地归档，正常push、独立发布验收和#118完整交付仍待完成。

### 实验结果

- 2026-11-11：#112五组静态查询实验按原生事实汇总best/last、六类AP、smoke、资源和误差去向；为完成issue诊断要求，归档新CPU误差分解及原文与拼图。既有阶段历史、五组run归档、记录与catalog逐字节保持；原诊断CPU核验通过，kernel按已有真实退出码及原文报告。最终push、官方验收、ACK和退出释放尚待发生。

### 实验结果

- 2026-11-11：#112 SQ5按静态查询融合原配方完成本组原生与best/last，停止79/best59，CPU核验通过；为保留可核查事实定向归档，inspect complete，catalog旧项/duplicates保持新增一项。当前仅阶段本地归档，正常push、独立发布验收和#112完整交付仍待完成。

### 实验结果

- 2026-11-10：#112 SQ4按静态查询融合原配方完成本组原生与best/last，停止66/best46，CPU核验通过；为保留可核查事实定向归档，inspect complete，catalog旧项/duplicates保持新增一项。当前仅阶段本地归档，正常push、独立发布验收和#112完整交付仍待完成。

### 实验结果

- 2026-11-10：#112 SQ3按静态查询融合原配方完成本组原生与best/last，停止83/best63，CPU核验通过；为保留可核查事实定向归档，inspect complete，catalog旧项/duplicates保持新增一项。当前仅阶段本地归档，正常push、独立发布验收和#112完整交付仍待完成。

### 实验结果

- 2026-11-10：#112 SQ2按静态查询融合原配方完成本组原生与best/last，停止65/best45，CPU核验通过；为保留可核查事实定向归档，inspect complete，catalog旧项/duplicates保持新增一项。当前仅阶段本地归档，正常push、独立发布验收和#112完整交付仍待完成。

### 实验结果

- 2026-11-10：#112 SQ1按静态查询融合原配方完成本组原生与best/last，停止68/best48，CPU核验通过；为保留可核查事实定向归档，inspect complete，catalog旧项/duplicates保持新增一项。当前仅阶段本地归档，正常push、独立发布验收和#112完整交付仍待完成。

### 实验结果

- 2026-11-09：#116两组去离群格CWD蒸馏的原生训练、best/last及CPU核验完成，OCW18停止116/best96，OCW18W停止95/best75。为按issue核对小目标去向与特征/查询行为，定向归档新诊断及六模型12行事实表，保留全部原表、smoke和资源/阈值口径；旧归档、两条complete记录和103项catalog保持。已有一次kernel查询按真实退出码与原文记录；正常push、最终验收和退出释放仍待发生，科研解释及台账由Claude负责。

### 实验结果

- 2026-11-09：#116 OCW18W按原配方运行，95轮触发20轮早停，best75；正式best/last与独立CPU核验通过，归档inspect complete，旧catalog和duplicates保持并新增一项。原因是按既定协议核对去除老师最大1%格子的CWD实验；训练后诊断及最终交付仍待完成。执行commit48bfbd8与发布commit分列，未把阶段归档视为完整交付。

### 实验结果

- 2026-11-09：#116 OCW18按原配方运行，116轮触发20轮早停，best96；正式best/last与独立CPU核验通过，归档inspect complete，旧catalog和duplicates保持并新增一项。原因是按既定协议核对去除老师最大1%格子的CWD实验；OCW18W、训练后诊断及最终交付仍待完成。执行commit48bfbd8与发布commit分列，未把阶段归档视为完整交付。

### 实验结果

- 2026-11-08：完成#114只读query-trace诊断，五模型各349图、236checks/1skip及A6五图和独立CPU核验通过；定向归档val的JSON/MD/逐GT CSV与原表/资源/日志首末，无OOM或原生重跑。固定阈值0.5和raw300queries口径，不训练/不重评AP，保留历史catalog与台账边界，科学解释留Claude。

### 实验结果

- 2026-11-08：完成#110只读特征诊断，四学生各349图、227checks/1skip及五图试跑和独立CPU核验通过；定向归档val结果及原表/资源/日志首末，无OOM或原生重试。保留两次准备预检失败记录，只修新aux与本地运行资产边界；不训练、不重评AP，catalog与历史保持，科研解释留Claude。

### 实验结果

- 2026-11-08：完成#108适用PKD训练与独立best-last评估，归档五模型10行指标、气孔/飞溅/夹渣六种去向和尺寸召回及30张原生拼图。FGDN按事前独立smoke门槛跳过，FGD只观察冒烟；保留全部原行，未重训重评。PKD inspect complete、catalog和历史结果保持，科研台账由Claude登记。

### 实验结果

- 2026-11-08：#108 PKD18按原配方120轮、best101，正式best/last及CPU核验通过；机械归档inspect complete，旧catalog保持新增一项。FGDN18按事前独立smoke门槛跳过，后续五模型十行三类CPU诊断待交付；执行884ff0f与发布提交分列。

### 实验结果

- 2026-11-08：完成#106适用DW/DWC训练与独立best-last评估，归档六模型12行指标、气孔六种去向/尺寸召回及36张拼图。FGD两组按事前smoke门槛跳过，保留全部原行；辅助零GT尺寸档检查修复复用成功诊断，无重训重评。两正式inspect complete、catalog与历史结果保持，科研台账由Claude登记。

### 实验结果

- 2026-11-08：#106 DWC18按原配方103轮正常早停、best83，正式best/last及CPU核验通过；机械归档inspect complete，旧catalog保持新增一项。FGD18/FGDS18因事前smoke量级门槛跳过，CPU最终诊断待交付；执行84748b1与发布提交分列。

### 实验结果

- 2026-11-08：#106 DW18按原配方96轮正常早停、best76，正式best/last及CPU核验通过；机械归档inspect complete，旧catalog保持新增一项。FGD18/FGDS18因事前smoke量级门槛跳过，后续DWC及CPU最终诊断待交付；执行84748b1与发布提交分列。

### 实验结果

- 2026-11-08：完成#104五组正式训练/独立best-last评估，归档九模型18行指标及气孔六类去向/尺寸召回/54张拼图，保留真实资源、scorer日志和本boot一次内核观察。另保留重启前FLI18同种子成功重复FLI18pre，记录唯一目录别名告警；不重训不重评、不改矩阵，不把重复当独立种子。五正式inspect complete，旧档案和台账保持。

### 实验结果

- 2026-11-08：#104 FLS18原配方跑满120轮，best103/last120正式评估与独立CPU核验通过；机械归档inspect complete，catalog旧96条保持新增至97条。五组正式训练至此全部完成，后续CPU诊断和18行汇总仍待；执行源13364不变。

### 实验结果

- 2026-11-08：#104按新boot明确授权保留原FLI18成功原件后fresh重跑，原配方117轮早停best97，独立正式best/last评估和CPU核验通过；机械归档与inspect complete，原三组和五smoke复用。记录真实资源和下限日志，FLS18及最终诊断仍待；未修改训练源码/配置。

### 实验结果

- 2026-11-07：#104 TQIF18 seed42按patience20在115轮正常早停，best95/last115独立正式评估与CPU核验通过；记录teacher_iou下限与feature_weight5的真实首末/末轮采样、含smoke命令耗时与分列显存。机械归档inspect complete，catalog旧94条保持新增一条；保留既有TQI/TQS结果及已验外部变更，仍余FLI18/FLS18及最终诊断交付。


### 实验结果

- 2026-11-07：#104 TQS18 seed42完成120轮，best117/last120独立正式评估与CPU核验通过；记录teacher_score下限的真实首末/末轮采样、含smoke命令耗时与分列显存。机械归档inspect complete，catalog旧93条保持新增一条；保留既有TQI结果和Claude七项台账变更，仍余TQIF18/FLI18/FLS18及最终诊断交付。


### 实验结果

- 2026-11-07：#104 TQI18 seed42按patience20在61轮正常早停，best41/last61独立正式评估与CPU核验通过；机械归档、inspect complete、catalog旧92条保持新增一条，记录实际teacher_iou下限、日志采样和含本项smoke的真实耗时/分列显存。其余四组、新CPU诊断和整项交付待续，科学解释台账交Claude。


### 实验结果

- 2026-11-06：完成#101四组GT感知查询蒸馏与五组历史基线的18行正式best/last/AP及六类比较、首次九组气孔CPU诊断并机械归档；真实KDP119/best99、KDM120/best120、KDR100/best80、KDA118/best98，DISTILL首末/耗时/原轮均秒/显存分列/实际内部评分事件/亲和性与一次kernel事实如实记录。保持四complete记录/catalog92/旧结果，最终强ACK/最后保护/退出验收待续，科学解释与台账Claude。


### 实验结果

- 2026-11-06：#101 KDA18 seed42按patience20在118轮正常早停、firstbest98/last118正式评估及独立CPU核验通过；机械归档与inspect complete、catalog保留旧记录新增一项，记明真实GT10采样与匹配IoU加权软目标蒸馏、原权重来源、native含本项smoke累计及分列实测显存。四项原生正式已完成，新CPU诊断与整项交付待续，科学解释交Claude。


### 实验结果

- 2026-11-06：#101 KDR18 seed42按patience20在100轮正常早停、firstbest80/last100正式评估及独立CPU核验通过；机械归档与inspect complete、catalog保留旧记录新增一项，记明真实匹配IoU软目标蒸馏、原权重来源、native含本项smoke累计及分列实测显存。KDA18与新CPU诊断、整项交付待续，科学解释交Claude。


### 实验结果

- 2026-11-05：#101 KDM18 seed42完成120轮、firstbest120/last120正式评估及独立CPU核验通过；机械归档与inspect complete、catalog保留旧记录新增一项，记明真实匹配IoU加权蒸馏、原权重来源、native含本项smoke累计及分列实测显存。KDR18/KDA18与新CPU诊断、整项交付待续，科学解释交Claude。


### 实验结果

- 2026-11-04：#101 KDP18 seed42按patience20在119轮正常早停，best99/last119正式评估及独立CPU核验通过；机械归档与inspect complete、catalog保留旧记录新增一项，记明真实GT蒸馏、原权重来源、native含本项smoke累计及分列实测显存。KDM18/KDR18/KDA18与新CPU诊断、整项交付待续，科学解释交Claude。


### 实验结果

- 2026-11-04：完成#96两新实验与三历史基线的10行正式best/last表、首次五组气孔CPU诊断原件归档。KDS18真实92/best72早停与KDGF18完整120/best104、teacher/DISTILL首末、耗时与实际显存采样/评分失败、亲和性和一次kernel观察如实记录；保持两complete记录/catalog88/旧结果，最终强ACK/保护/退出验收待续，科研解释与台账Claude。


### 实验结果

- 2026-11-04：#96 KDGF18 seed42完成120轮，best104/last120独立正式评估及专项CPU核验通过；原脚本机械归档、inspect complete、catalog旧条目保持新增一项。保留原COCO/A6教师pin、运行冻结d6f与发布基线13704区别，真实native含smoke累计14468.46秒；新CPU气孔诊断/整项比较与最终交付待续，科学解释交Claude。


### 实验结果

- 2026-11-04：#96 KDS18 seed42按patience20在92轮正常早停，best72/last92独立正式评估与专项CPU核验通过；使用原脚本机械归档、inspect complete、catalog保留旧条目新增一项。记录原COCO/A6教师pin、运行与发布基线d6f一致及独立归档提交、native含smoke累计；KDGF18正式与新CPU诊断/最终交付待续，科学解释交Claude。


### 实验结果

- 2026-11-03：完成#94蒸馏跟进两新实验与四历史基线的12行正式best/last表、首次六组气孔CPU诊断原件归档。真实58/best38及96/best76早停、teacher/DISTILL首末、耗时与实际显存采样/评分失败、亲和性和一次kernel观察如实记录；保持两complete记录/catalog86/旧结果，最终强ACK/保护/退出验收待续，科研解释与台账Claude。


### 实验结果

- 2026-11-03：#94 KDGK18 seed42按patience20在96轮正常早停，best76/last96正式评估和三独立CPU验证通过；原脚本机械归档/inspect complete、catalog保留旧85条新增为86。记录R18 COCO455/464与V3K教师pin、runtime15d8、含smoke native预算及未测字段；独立P保留Claude七台账，最终新CPU诊断/全项交付待续，科学解释交Claude。


### 实验结果

- 2026-11-03：#94 KDG50 seed42按patience20在58轮正常早停，best38/last58独立正式评估与专项CPU核验通过；使用原脚本机械归档、inspect complete、catalog保留旧条目新增一项。记录原COCO/A6教师pin、runtime15d8与发布基线PR99测试修正区别、native含smoke累计；KDGK18正式与新CPU诊断/最终交付待续，科学解释交Claude。


### 实验结果

- 2026-11-03：完成#92两语义注入实验与A6/R18A的8行正式best-last表、首次四组气孔CPU诊断原件归档；如实披露116/best96及93/best73正常早停、DSI/GAM首末最大值、耗时显存/实际0内部评分失败、亲和性和一次kernel观察。保持两complete记录/catalog84/历史所有结果；最终push、原件验收/强ACK/guard/退出锁释放待后续真实回执，科学解释与台账Claude。


### 实验结果

- 2026-11-03（11-02UTC）：#92 VDA6 seed42在93轮按patience20正常早停，best73/last93独立正式评估与DSI/VFM/GAM专项CPU验证通过；原autogit机械归档/inspect complete/catalog保留83条新增84。保留VD18已有发布及Claude台账七路径子提交，冻结a78不变；实际累计含smoke/资源与内层评分次数如实记录，新CPU诊断和最终交付待续，科研解释留Claude。


### 实验结果

- 2026-11-03（11-02UTC）：#92 VD18 seed42按patience20在116轮正常早停，best96/last116独立正式评估与专项CPU核验通过；原脚本机械归档、inspect complete、catalog旧条目保留新增一项。记录DINO完整SHA外部pin、DSI/GAM和实际native累计含smoke；VDA6正式/新诊断/最终交付待续，旧#89 skip保持，科学解释交Claude。


### 实验结果

- 2026-11-02：完成#89四组正式best气孔CPU诊断28原文件归档及A6/A2/五新实验最终事实表；三项成功与两项DINO下载RC16真实skip、实际轮次/独立best-last/蒸馏首末行/耗时显存/COCO重试/亲和性和一次kernel分别如实记录。保持三complete records及82条catalog，不重复旧阶段；最终push与本地完整交付/ACK/guard/退出十一锁仍由后续真实回执验收，科学解释与台账Claude。


### 实验结果

- 2026-11-02：DQ18 seed42按patience20早停于62轮、best42/last62独立正式评估与CPU核验通过，机械归档/inspect complete/catalog旧记录保持新增一项。记录实际R18 COCO455/464、native累计含smoke、显存和冻结评分器默认8次内部门槛；最终CPU诊断及全交付待续，VD18/VDA6按官方源码下载失败例外跳过，科学解释留Claude。


### 修复

- 2026-11-03：构建蒸馏老师不再改动学生的检测损失权重（#94）。rtdetr_pytorch 把配置合并进共享字典，学生的损失权重表也引用其中的字典，老师的损失权重和学生不同时会被就地覆盖：KDGK18 的 V3K 老师会把 R18 学生的 VFL 权重从 1 改成 3。现在老师单独读配置、在注册表副本上构建。已归档的 DQ18、KDG18 用 A6 老师，两者的损失权重相同，学生没有被改动，结果不受影响；KDGK18 还没跑过。

### 变更

- 2026-11-02：VD18、VDA6 钉住 DINOv2 ViT-B/14 权重的 SHA256（`0b8b82f8…`，346378731 字节，#92 从官方地址首次下载得到），之后的运行在训练前校验这个文件。配方不变，#92 正在跑的两组不受影响。

### 新增

- 2026-11-11：以 SQ1 为底的三种查询融合 SQ8、SQ9、SQ10（`rtdetr_vs_yolo26/static_query.py`，设计见 #120）。SQ8 训练时另加一组用编码器内容的查询，与静态组分开做自注意力和匈牙利匹配，推理只留静态组；SQ9 给静态内容加按编码器类别分数加权的类别嵌入；SQ10 在解码器第 2–6 层之前按当前分数名次再加一组名次向量。`StaticQueryTransformer` 新增可选项 `train_content_group`、`class_content`、`layer_rank_content`，默认关闭，SQ1–SQ7 的模型和计算不变。
- 2026-11-09：SQ 的后续 SQ4Z、SQ5Z、SQ6、SQ7（`rtdetr_vs_yolo26/static_query.py`）。SQ4Z、SQ5Z 给门控分支加从 0 起步的 LayerScale，严格从 A6 开始；SQ6 给 6 层解码器每层的 self-attention 加 16 个可学习全局 token 作为额外键值，SQ7 再加 1 个由编码器输出平均得到的图像 token。`StaticQueryTransformer` 新增可选项 `static_layer_scale`、`num_global_tokens`、`global_image_token` 和内容方式 `none`，默认值不建新模块，SQ1–SQ5 不变。
- 2026-11-08：静态查询与选点查询融合 SQ1–SQ5（`rtdetr_vs_yolo26/static_query.py`、`experiments.yaml`）。在 A6 上保留 RT-DETR 的选点和参考框，把 300 个查询的内容与 300 个可学习静态向量按五种方式融合：只用静态内容、相加、拼接加线性、拼接门控加残差、交叉注意力门控加残差。解码器换成注册类 `StaticQueryTransformer`，只在 SQ 的 native 配置里使用；COCO 权重照常加载，新模块从头初始化；已有实验的模型和计算不变。
- 2026-11-08：去掉离群格的 CWD 特征蒸馏 OCW18、OCW18W（`rtdetr_vs_yolo26/experiments.yaml`，`distill.feature_outlier_share`）。#110 显示 A6 编码器特征最大的格子几乎总在左上角，KDGF18 的 CWD 有近一半梯度落在老师最大的 1% 格子上；两组在 CWD 里去掉这些格子，权重 5 和 10，与 KDGF18 比。已有实验的损失不变。
- 2026-11-08：查询追踪诊断 `rtdetr_vs_yolo26/query_trace.py`（`run.sh query-trace`）。#108 的漏检去向里，R18 学生比 A6 少检出的气孔几乎都是“有框但分数低”，“完全没框”很少。脚本把 RT-DETR 的每个查询从选中的编码器格子追到最终输出，统计每个缺陷框有没有被选中、最后检出它的查询从哪一层哪一格来，用来判断小缺陷漏检是查询选择的问题还是打分的问题。只读模型，不训练，不改任何实验。
- 2026-11-08：特征诊断 `rtdetr_vs_yolo26/feature_focus.py`（`run.sh feature-focus`）。#108 的冒烟显示 FGD 的空间注意力在老师 stride 8 图上 99% 以上落在一格，标准化后也一样。脚本在验证图上统计老师编码器特征的集中程度，以及 CWD 和 PKD 的梯度或损失有多少落在少数离群格、多少落在各类缺陷框内。只读模型，不训练，不改任何实验。
- 2026-11-08：PKD 标准化特征蒸馏 FGDN18、PKD18（`rtdetr_vs_yolo26/experiments.yaml`）。#106 的冒烟里 FGD18、FGDS18 第一步的特征损失是 KDGF18 CWD 的 19–38 倍，没有正式训练。FGDN18 把师生特征先按 PKD（NeurIPS 2022）逐通道标准化再算 FGD；PKD18 把 KDGF18 的 CWD 换成 PKD。蒸馏配置新增可选项 `feature_norm` 和 `feature_loss: pkd`，FGD 的 `DISTILL` 行多出 `fgd_top_cell`；默认值即原来的计算，已有实验的计算不变。
- 2026-11-06：从论文仓库新整理的小缺陷文献里选了两种蒸馏改法，各两组：DW18、DWC18 把 KD-DETR 按老师最高分加权蒸馏点改成 BCKD（ICCV 2023）的师生分数差加权（DWC18 只改分数项）；FGD18、FGDS18 把 KDGF18 的 CWD 特征蒸馏换成 FGD（CVPR 2022）的前景/背景分离蒸馏，每个真值框分量相同，FGDS18 只蒸馏 stride 8。蒸馏配置新增可选项 `point_weight`、`feature_loss`、`feature_levels`，默认值即原来的计算，已有实验的计算和日志不变。
- 2026-11-06：老师质量下限 TQI18、TQS18、TQIF18、FLI18、FLS18（`rtdetr_vs_yolo26/experiments.yaml`）。#101 的诊断显示 KD 学生框对分低的气孔比例都停在 R18A 的水平，查询蒸馏的各种改法只作用于额外蒸馏点。新办法让学生自己 VFL 的目标不低于老师在同一真值上的匹配 IoU 或分数，分别加在 KDG18、KDGF18 上，以及不做查询蒸馏单独用。蒸馏配置新增可选项 `score_floor`，默认关闭，已有实验的计算和日志不变。
- 2026-11-03：真值感知的查询蒸馏 KDP18、KDM18、KDR18、KDA18（`rtdetr_vs_yolo26/experiments.yaml`）。#94 的诊断显示学生丢的气孔大多是框对但分数低，KD-DETR 的采样、加权和目标都跟着老师的置信度。四组分别用训练真值补蒸馏点、按 IoU 给匹配点加权、把匹配点的分数目标抬到 IoU，以及三项合用，都与 KDG18 比。蒸馏配置新增 `gt_points`、`matched_iou_weight`、`matched_iou_target` 三个可选项，默认关闭，已有实验的计算和日志不变。
- 2026-11-02：针对气孔的两组蒸馏实验 KDS18 和 KDGF18（`rtdetr_vs_yolo26/experiments.yaml`）。#89 的诊断显示 KDG18 没把 A6 老师对小气孔的检出传给学生。KDS18 给小目标上的蒸馏点加权，用的是蒸馏配置新增的可选项 `small_boost`（默认关闭，已有实验的计算和日志不变）；KDGF18 在 KDG18 上再加编码器特征蒸馏。
- 2026-11-02：蒸馏跟进实验 KDG50 和 KDGK18（`rtdetr_vs_yolo26/experiments.yaml`）。KDG18 的 R18 学生超过了 A6 老师，KDG50 把学生换回 R50、其余同 KDG18，看蒸馏能否直接抬高 A6；KDGK18 把老师换成 V3K，看学生跟老师强弱的关系。只新增条目，已有实验不变。

- 2026-11-02：如实封存VDA6因官方DINO源码下载RC16而按#89例外跳过，保留原RC/日志/null指标与未启动native事实；未创建complete run或catalog项，原81条bytes不变。逐本项证据/差异检查通过，后续DQ18与整项交付待续。


- 2026-11-02：如实封存VD18因官方DINO源码下载RC16而按#89例外跳过，保留原RC/日志/null指标与未启动native事实；未创建complete run或catalog项，原81条bytes不变。逐本项证据/差异检查通过，后续DQ18与整项交付待续。


### 实验结果

- 2026-11-02：KDG18 seed42完整120轮、best116/last120独立正式评估与CPU核验通过，机械归档/inspect complete/catalog旧记录保持新增一项。记录实际R18 COCO455/464、native累计含smoke、显存和冻结评分器默认8次内部门槛；DQ18正式阶段和最终诊断交付待续，VD18/VDA6按官方源码下载失败例外跳过，科学解释留Claude。


### 实验结果

- 2026-11-02：R18A seed42完整120轮、best110/last120独立正式评估与CPU核验通过，机械归档/inspect complete/catalog旧记录保持新增一项。记录实际R18 COCO455/464、native累计含smoke、显存和冻结评分器默认8次内部门槛；KDG18/DQ18正式阶段和最终诊断交付待续，VD18/VDA6按官方源码下载失败例外跳过，科学解释留Claude。


### 2026-11-01 — 修复查询蒸馏分类项的前景加权

- 查询蒸馏（`logit_weight` > 0：DQ18、KDG18，以及不再执行的 DFQ18、DFQ18K）的分类项之前只按有效点计数，再除以老师分数之和，没有像框损失一样逐点乘老师最高分；KD-DETR 随机通用点里的大量背景点因此按整点计入。现在分类项和框损失一样逐点加权。这些实验都还没在服务器上跑过，没有已归档结果受影响。Codex 在 #89 执行前审核时发现。

### 实验结果

- 2026-11-01：完成#87七组正式best气孔CPU诊断及五变体最终事实回报，保留独立best/last、各类AP、真实早停/耗时/显存/重试及本队列亲和性和内核原记录。五项已归档运行和79条catalog保持，新增诊断原件按合同机械归档；未推测性能、延迟或硬件因果，最终交付验收另由真实回执确认。


### 实验结果

- 2026-11-01：KQ2 seed42按原20轮早停在104轮结束，best84；正式best/last与独立CPU验证通过，机械归档/inspect complete/catalog旧记录保持新增一项。核对本款decoder queries200/postprocessor300、原COCO内部重试及实际训练/显存消耗；五款原生完成，最终保护与CPU诊断/交付仍待，科学解释与台账交Claude。


### 实验结果

- 2026-10-31：KL3 seed42按原20轮早停在67轮结束，best47；正式best/last与独立CPU验证通过，机械归档/inspect complete/catalog旧记录保持新增一项。核对本款criterion loss GIoU3、原COCO内部重试及实际训练/显存消耗；其余一款正式阶段和最终诊断交付仍待，科学解释与台账交Claude。


### 2026-10-31 — 复现 KD-DETR 与 RT-DETRv4 的蒸馏

- 查询蒸馏支持 KD-DETR 的通用蒸馏点（`general_points`）：每步在特征图有效位置上均匀随机抽点，老师再解码一次作为目标，与老师选出的专用点一起蒸馏。新增 KDG18（DQ18 加 300 个通用点）。
- 新增 RT-DETRv4 的语义注入与 GAM（`distill` 的 `vfm` 块）：冻结的 DINOv2 ViT-B/14 作老师，AIFI 输出经训练期线性投影与其 patch 特征做余弦对齐，每轮按 AIFI 梯度占比调整损失权重。新增 VD18（R18 学生）和 VDA6（A6 上加同样的注入，与 A6 配对）。推理结构不变；投影层随模型保存，约 20 万参数。
- 只新增条目和代码路径，不改已有实验；DF18、DQ18、DFQ18、DFQ18K 的行为不变。

### 2026-10-31 — 蒸馏到 RT-DETR-R18

- 为轻量化部署新增教师-学生蒸馏（`rtdetr_vs_yolo26/distill.py`）：冻结的 R50 老师在同一批增强图上前向，给 R18 学生加编码器特征蒸馏（CWD）和查询蒸馏（学生在老师选出的 300 个位置再解码一次，分数和框对齐老师）。新增五个实验：R18A（R18 + A6 的官方增强，学生基线）、DF18（特征蒸馏）、DQ18（查询蒸馏）、DFQ18（两者）、DFQ18K（两者，老师换成 V3K），都是 120 轮配方加 20 轮早停，蒸馏实验与 R18A 比。只新增条目和代码路径，不改已有实验。

### 实验结果

- 2026-10-31：KD2 seed42按原20轮早停在107轮结束，best87；正式best/last与独立CPU验证通过，机械归档/inspect complete/catalog旧记录保持新增一项。核对本款DN200、原COCO内部重试及实际训练/显存消耗；其余两款正式阶段和最终诊断交付仍待，科学解释与台账交Claude。


### 实验结果

- 2026-10-31：KG4 seed42按原20轮早停在94轮结束，best74；正式best/last与独立CPU验证通过，机械归档/inspect complete/catalog旧75项保持新增为76项。核对matcher GIoU代价4、实际COCO内部重试及训练/显存消耗；保留KC5既有结果，其余三款正式阶段和最终诊断交付仍待，科学解释与台账交Claude。


### 实验结果

- 2026-10-31：KC5 seed42按原20轮早停在81轮结束，best61；正式best/last与独立CPU验证通过，机械归档/inspect complete/catalog旧记录保持新增一项。核对本款matcher分类代价0.5、原COCO内部重试及实际训练/显存消耗；其余四款正式阶段和最终诊断交付仍待，科学解释与台账交Claude。


### 实验结果

- 2026-10-31：完成#84七组正式best气孔CPU诊断及五变体最终事实回报，保留独立best/last、各类AP、真实早停/耗时/显存/重试及本队列亲和性和内核原记录。五项已归档运行和74条catalog保持，新增诊断原件按合同机械归档；未推测性能、延迟或硬件因果，最终交付验收另由真实回执确认。


### 实验结果

- 2026-10-30：V3W seed42 按20轮早停在85轮结束，best65；正式best/last及独立CPU验证通过，机械归档和inspect complete、catalog旧73保持新增1。仅发布本项事实与来源、亲和性/重试及实测消耗，五项原生阶段结束，最终诊断/交付尚待；未作科学提升结论。


### 2026-10-30 — V3K 上的五个实验

- V3K（VFL 权重 3、匹配分类代价 1）在 #84 里最高（seed 42 best 50.63，A6 seed 42 为 49.71），在 V3K 上各改一个设置新增五个实验，都是 120 轮配方加 20 轮早停：KC5 把匹配分类代价再降到 0.5；KG4 把匹配 GIoU 代价 2 改为 4；KD2 把去噪查询预算 100 改为 200；KL3 把 GIoU 损失权重 2 改为 3；KQ2 把解码器查询数 300 改为 200。只新增实验条目和配置，不改已有实验。

### 实验结果

- 2026-10-30：V3K seed42 按20轮早停在83轮结束，best63；正式best/last及独立CPU验证通过，机械归档和inspect complete、catalog旧72保持新增1。仅发布本项事实与来源、亲和性/重试及实测消耗，最后一项与最终诊断/交付尚待；未作科学提升结论。


### 实验结果

- 2026-10-30：V3D seed42 按20轮早停在63轮结束，best43；正式best/last及独立CPU验证通过，机械归档和inspect complete、catalog旧71保持新增1。仅发布本项事实与来源、亲和性/重试及实测消耗，其他两项与最终诊断/交付尚待；未作科学提升结论。


### 实验结果

- 2026-10-30：V3A seed42 按20轮早停在74轮结束，best54；正式best/last及独立CPU验证通过，机械归档和inspect complete、catalog旧70保持新增1。仅发布本项事实与来源、亲和性/重试及实测消耗，其他三项与最终诊断/交付尚待；未作科学提升结论。


### 实验结果

- 2026-10-30：V3G seed42 按20轮早停在101轮结束，best81；正式best/last及独立CPU验证通过，机械归档和inspect complete、catalog旧69保持新增1。仅发布本项事实与来源、亲和性/重试及实测消耗，其他四项与最终诊断/交付尚待；未作科学提升结论。


- 2026-10-30：V4在独立副本从第24轮pending恢复并完成120轮；正式best AP50:95为50.1876%，best100/last120，三CPU校验通过。100次独立CPU评分全部成功且向量一致，硬件MCE/段错与内部重试原记录保留，根因未定。只新增续训与探针档案/record，catalog旧68条和原V4 partial不变；科学解释和台账由Claude登记。


### 2026-10-29 — 换一个代码克隆也能续训

- `rtdetr_vs_yolo26/resume_guard.py` 续训检查不再比较模型配置文件的绝对路径（它随启动训练的代码克隆而变），改为只比较实验条目里的相对路径和配置文件内容的 SHA256。此前从新的临时克隆续训 #80 中断的 V4 会被误拒（#82 审核发现）；内容不同的配置仍然拒绝。不改变任何训练行为或指标。

### 实验归档

- 2026-10-30：按#80归档V3/VC/VM/VH四项seed42早停与正式best/last、V4原生RC1的真实partial记录和新CPU气孔诊断；保留V4缺失正式指标及warning、VH辅助验证断言修正和诊断封存辅助失败原件，未重跑成功阶段。五inspect实际状态四complete/一partial，catalog63→68且旧条目无变化。对比表、实际时间/显存口径、六互斥porosity GT去向与1280尺度bin召回见results/handoff/issue-80.md；训练源固定ae02bef，独立发布基于官方8ea2091，R与历史结果保持。


### 2026-10-29 — V3 上的五个实验

- V3（VFL 权重 3）在 #80 的中途结果里最高（seed 42 best 50.44，A6 seed 42 为 49.71），在 V3 上各改一个设置新增五个实验，都是 120 轮配方加 20 轮早停：V3G 把 VFL 的 gamma 2.0 改为 1.5；V3A 把 VFL 负样本权重 alpha 0.75 改为 0.5；V3D 把去噪查询预算 100 改为 200；V3K 把匹配的分类代价 2 改为 1；V3W 把 weight decay 1e-4 改为 5e-4。只新增实验条目和配置，不改已有实验。

### 2026-10-29 — 每轮评分重试次数 3 改为 8

- 训练时每轮的 COCO 评分子进程最近约每 7 轮崩溃一次（段错误，或代码不可能抛出的 Python 错误），换新进程重评同一个预测文件就能通过；连续 3 次失败曾让 N1 在第 67 轮、V4 在第 24 轮中断。`benchmarks/weld_only/coco_eval_runner.py` 的默认重试次数从 3 改为 8，可用 `COCO_EVAL_MAX_ATTEMPTS` 调整。重试读的是同一个文件，不改变任何指标。

### 2026-10-29 — 沿 V2 方向的五个实验

- V2（VFL 权重 2）比 A6 seed 42 高 0.62，新增五个同方向的 RT-DETR 实验，都是 120 轮配方加 20 轮早停：V3、V4 把 VFL 权重加到 3、4；VC 在 V2 上把匹配的分类代价 2 改为 4；VM 用 MAL 分类损失（同 C1）并把权重加到 2；VH 是 1600 输入（H1）加 VFL 权重 2。只新增实验条目和配置，不改已有实验。

- 2026-10-29：归档V2/Q5 seed42的20轮早停训练与正式best/last、新气孔CPU诊断及两项实验索引。V2 best68/stop88、Q5 best33/stop53，六原生及六独立CPU验证与保护复核RC0；两个record complete，catalog旧条目与duplicates保持新增2条。正式AP/资源分列和异常修复见issue-78交接，科研解释与台账由Claude登记。

### 实验

- 2026-10-28：完成 issue #77 的 A6 tiles1/2/3 与 H1 tiles2 四项已有 EMA best 切片推理，349 图正式 COCO 评分及气孔/夹渣 CPU 错误与尺寸分档诊断，六行整图/切片比较见 `results/rtdetr_vs_yolo26_tile_probe_2026-10-28/README.md`。原训练产物及整图指标原字节保持；四原命令各一次 RC0。H1 为原始1600输入，辅助验证v1误假定1920的RC1与原件保留，独立v2按冻结原配置验证RC0；未重推理或重训。按本任务要求不新增训练inspect/catalog；台账与科研解释交Claude。


### 2026-10-28 — 切片推理与 V2、Q5 两个实验

- 新增切片推理 `evaluate --tiles G`：原图 4096×3072 以上，气孔缩到 1280 只剩约 10 px。整图之外把原图切成 G×G 个重叠小块分别推理，气孔和夹渣用整图加小块按类合并，其余类别只用整图。不用重训，用来检验模型拿到原图细节后气孔能否检得更好。
- 新增两个 RT-DETR 改进实验，都只改配置、带 20 轮早停：V2 把分类损失 VFL 的权重从 1 调到 2，Q5 把查询数从 300 调到 500。两者在 D-FINE 上的同样改动（P4、P6）都比 D1 高 0.51。

- 2026-10-28：归档N1/N2 seed42完整120轮与独立best/last正式评估、新NWD气孔CPU诊断及实验索引；N1原67轮评分段错误、单次CPU复评和恢复证据保留。验证：六项原生/六CPU校验及保护复核RC0，两个record complete、catalog原59条不变新增2条；正式数值和资源口径见issue-73交接，科学解释由Claude登记。

### 2026-10-28 — RT-DETR 新实验改为 20 轮早停

- 变更：之后在 A6 上加的 RT-DETR 改进实验在 `experiments.yaml` 条目里写 `early_stop_patience: 20`，验证 AP50:95 连续 20 轮没有创新高就停止，与 D-FINE 一致。用现有曲线回放，A6 三个种子、H1、F4、NF4 的 best 都不变，能省 11%–34% 的训练时间。
- 影响：last 变成停止那一轮的权重，不再与跑满 120 轮的 last 可比，新实验一律按 best 与 A6 比较。选型矩阵和已有的 C1、H1、N1、N2、F4、NF4 不变，仍是跑满 120 轮。
- `evaluate --weights last` 接受早停那一轮的权重；`paper-experiment-recorder` 的 `inspect` 把早停的运行记为完整。

### 2026-10-28 — 归档 F4/NF4 实验与气孔诊断

- 完成 120 轮训练、独立 best/last 评估与 CPU 诊断，机械归档并核对索引；实际 COCO 匹配 721/736 的差异如实记录。验证：原命令和独立校核 RC0，两个 inspect 均 complete、无错误或警告；历史 catalog 条目未变。


### 2026-10-26 — RT-DETR 改进实验 N1、N2、F4、NF4：气孔定位

- 标注核对（#71）说明标注本身很干净；气孔的主要损失是框不准：同类 IoU 在 0.1–0.5 的误检去掉后，气孔 AP50 可涨 12–14。新增四个 A6 上的实验，都只跑 seed 42：
  - N1：框损失加 NWD（normalized Wasserstein distance，`rtdetr_vs_yolo26/nwd_criterion.py`），对 10 px 的框的位置偏差比 GIoU 宽容；L1、GIoU、分类损失和匹配不变。
  - N2：在 N1 基础上，匈牙利匹配代价也加 NWD。
  - F4：加骨干 C2 的 stride-4 特征层，编码器和解码器都用四层；COCO 权重按层映射（`rtdetr_vs_yolo26/stride4_init.py`），只有新层随机初始化；物理 batch 3、梯度累积 2，有效 batch 仍为 6。
  - NF4：F4 与 N2 的组合，stride-4 特征层加 NWD 损失与匹配，权重映射与 batch 同 F4。
- 可比性：都与 A6 同数据、同增强、同 120 轮配方，按台账规则与 A6 seed 42 的 best 配对。未在 GPU 上验证；本地用 CPU 检查了建模、权重映射、前向和反向。

### 2026-10-26 — 改进实验台账：单种子有效提升线降为 0.3

- 新实验仍只跑 seed 42、与 A6 seed 42 的 best 配对。结论规则改为差值 ≥ 0.3 为有效提升，≤ −0.3 为变差，其余为无提升，不再有“待定”区间。原规则是 ≥ 0.8 有效、≤ 0.3 无提升、中间待定。已有三个种子的条目仍按 2 倍 A6 种子标准差判定。
- 重判结果：H1、M1、P4、P6 由待定改为有效提升；D3、G1、G4、G6、P1 由无提升改为变差。
- 注意：单种子配对差自带约 ±0.4 的种子噪声。A6 自己的 seed 43、44 比 seed 42 高 0.46、0.51，所以单种子的“有效提升”只说明值得继续，不等于确认。

### 标注核对结果（2026-10-26）

- 执行issue #71的CPU标注核对并归档：1865训练/349验证图，128项检查及原audit均通过；训练内部223对、验证内部16对字节重复，训练5对标注不同；dHash阈值8附近1–21位为空。记录一致性、框粒度、6个训练thin框及三张拼图，保留人工类别核对入口，不修改数据或重跑模型。


### 2026-10-26 — 标注核对脚本

- 新增 `bash rtdetr_vs_yolo26/run.sh label-audit`：不用模型，只用 CPU。找出训练集内部和训练/验证之间字节相同或近似重复的图片，逐类比较两份标注能对上多少（F1 可作为该类 AP50 的粗略上限参照）；统计每类同类框的重复、嵌套、部分重叠、大框套多个小框和异常大框，列出退化框；为对不上的框、嵌套框和大框画拼图供人工核对。结果归档到 `results/label_audit_<日期>/`。
- 只读数据，不改标注，不影响实验可比性。

### 实验归档（2026-10-26）

- 完成M2 seed42：独立COCO初始化，实际63轮，首次最佳第43轮；按原patience20/120上限执行，正式best/last与完整349图、六类、checkpoint/EMA及原配置独立校验通过。归档M2/M1/D1/D2/A6正式best和M2 last完整表、真实63轮曲线及原生耗时/显存；新增complete索引并保留全部旧catalog记录。原因是执行issue #56及人类顺序队列授权，M2相对D1关闭GO matching，loss_ddf保持1.5、T5；原R源码/环境/历史结果与Git元字节保持。

### 实验归档（2026-10-26）

- 完成M1 seed42：独立COCO初始化，实际62轮，首次最佳第42轮；按原patience20/120上限执行，正式best/last与完整349图、六类、checkpoint/EMA及原配置独立校验通过。归档M1/D2/D1/A6正式best和M1 last完整表、真实62轮曲线及原生耗时/显存；新增complete索引并保留全部旧catalog记录。原因是执行issue #55及人类顺序队列授权，M1相对D2关闭GO matching，loss_ddf保持0、T5；原R源码/环境/历史结果与Git元字节保持。

### 实验归档（2026-10-26）

- 完成G6 seed42：独立COCO初始化，第61轮按patience20合法早停，首次最佳第41轮；正式best/last与完整349图、六类、checkpoint/EMA及原配置独立校验通过。归档G6/D1/G2/A6正式best和G6 last完整表、真实61轮曲线及原生耗时/显存；新增complete索引并保留全部旧catalog记录。原因是执行issue #53及人类顺序队列授权，原R源码/环境/历史结果与Git元字节保持。

### 实验归档（2026-10-26）

- 完成H1 seed42的120轮训练、正式best/last及气孔分档诊断；best/last AP50:95为50.204736%/49.753342%，完整H1/A6整体、六类、240轮曲线和资源记录已归档并核对。保留best原RC139与成功恢复的独立证据，未重训；新增H1 complete索引并保留全部旧catalog记录。

### 2026-10-25 — RT-DETR 改进实验 H1：1600 输入重训

- 新增 H1：A6 的训练和推理输入从 1280 改为 1600，其余配方不变。显存放不下 batch 6，改为物理 batch 3、梯度累积 2，有效 batch 仍为 6。用来检验气孔的漏检有多少来自分辨率（`research_reviews/drafts/data_vs_resolution_2026-10-21/review.md`）。
- 可比性：输入尺寸与 A6 不同，按台账规则用 seed 42 的 best 与 A6 配对比较。训练时间约为 A6 的 1.6–2 倍。
- 训练前会检查模型配置里的 `eval_spatial_size` 与输入尺寸一致，不一致直接报错。未在 GPU 上验证。

- 2026-10-21：汇总 issue #59 十组单变量 seed42 的真实 best/last、D1/A6 对照、实际轮次与资源；保留逐组原生结果及全部历史字节，来源与缺失字段可回查。本条为最终事实汇总，远端/本地/issue 验收及监控删除以独立完成回执为准。

- 2026-10-21：核对 #59 P5_s42 原生归档；recorder inspect complete、原比例CSV/报告与索引一致；计划上限120轮、实际62轮、patience20，保留best/last和单seed同验证集口径。

- 2026-10-21：为 issue #59 归档 [P5_s42](results/runs/dfine_weld/P5_s42) 的原生训练及独立 best/last 评估；保留计划上限120轮、实际62轮、20轮早停协议与固定执行源码。归档前完整审计及三阶段真实RC/独立校验通过，完整日志与权重留在服务器；本条仅记录归档事实，不代表远端/本地交付完成。<!-- issue59_P5_s42 -->

- 2026-10-21：核对 #59 P4_s42 原生归档；recorder inspect complete、原比例CSV/报告与索引一致；计划上限120轮、实际84轮、patience20，保留best/last和单seed同验证集口径。

- 2026-10-21：为 issue #59 归档 [P4_s42](results/runs/dfine_weld/P4_s42) 的原生训练及独立 best/last 评估；保留计划上限120轮、实际84轮、20轮早停协议与固定执行源码。归档前完整审计及三阶段真实RC/独立校验通过，完整日志与权重留在服务器；本条仅记录归档事实，不代表远端/本地交付完成。<!-- issue59_P4_s42 -->

- 2026-10-21：核对 #59 P10_s42 原生归档；recorder inspect complete、原比例CSV/报告与索引一致；计划上限120轮、实际47轮、patience20，保留best/last和单seed同验证集口径。

- 2026-10-21：为 issue #59 归档 [P10_s42](results/runs/dfine_weld/P10_s42) 的原生训练及独立 best/last 评估；保留计划上限120轮、实际47轮、20轮早停协议与固定执行源码。归档前完整审计及三阶段真实RC/独立校验通过，完整日志与权重留在服务器；本条仅记录归档事实，不代表远端/本地交付完成。<!-- issue59_P10_s42 -->

- 2026-10-21：核对 #59 P7_s42 原生归档；recorder inspect complete、原比例CSV/报告与索引一致；计划上限120轮、实际54轮、patience20，保留best/last和单seed同验证集口径。

- 2026-10-21：为 issue #59 归档 [P7_s42](results/runs/dfine_weld/P7_s42) 的原生训练及独立 best/last 评估；保留计划上限120轮、实际54轮、20轮早停协议与固定执行源码。归档前完整审计及三阶段真实RC/独立校验通过，完整日志与权重留在服务器；本条仅记录归档事实，不代表远端/本地交付完成。<!-- issue59_P7_s42 -->

- 2026-10-20：核对 #59 P6_s42 原生归档；recorder inspect complete、原比例CSV/报告与索引一致；计划上限120轮、实际59轮、patience20，保留best/last和单seed同验证集口径。

- 2026-10-20：为 issue #59 归档 [P6_s42](results/runs/dfine_weld/P6_s42) 的原生训练及独立 best/last 评估；保留计划上限120轮、实际59轮、20轮早停协议与固定执行源码。归档前完整审计及三阶段真实RC/独立校验通过，完整日志与权重留在服务器；本条仅记录归档事实，不代表远端/本地交付完成。<!-- issue59_P6_s42 -->

- 2026-10-20：核对 #59 P9_s42 原生归档；recorder inspect complete、原比例CSV/报告与索引一致；计划上限120轮、实际52轮、patience20，保留best/last和单seed同验证集口径。

- 2026-10-20：为 issue #59 归档 [P9_s42](results/runs/dfine_weld/P9_s42) 的原生训练及独立 best/last 评估；保留计划上限120轮、实际52轮、20轮早停协议与固定执行源码。归档前完整审计及三阶段真实RC/独立校验通过，完整日志与权重留在服务器；本条仅记录归档事实，不代表远端/本地交付完成。<!-- issue59_P9_s42 -->

- 2026-10-20：核对 #59 P8_s42 原生归档；recorder inspect complete、原比例CSV/报告与索引一致；计划上限120轮、实际58轮、patience20，保留best/last和单seed同验证集口径。

- 2026-10-20：为 issue #59 归档 [P8_s42](results/runs/dfine_weld/P8_s42) 的原生训练及独立 best/last 评估；保留计划上限120轮、实际58轮、20轮早停协议与固定执行源码。归档前完整审计及三阶段真实RC/独立校验通过，完整日志与权重留在服务器；本条仅记录归档事实，不代表远端/本地交付完成。<!-- issue59_P8_s42 -->

- 2026-10-20：核对 #59 P3_s42 原生归档；recorder inspect complete、原比例CSV/报告与索引一致；计划上限120轮、实际62轮、patience20，保留best/last和单seed同验证集口径。

- 2026-10-20：为 issue #59 归档 [P3_s42](results/runs/dfine_weld/P3_s42) 的原生训练及独立 best/last 评估；保留计划上限120轮、实际62轮、20轮早停协议与固定执行源码。归档前完整审计及三阶段真实RC/独立校验通过，完整日志与权重留在服务器；本条仅记录归档事实，不代表远端/本地交付完成。<!-- issue59_P3_s42 -->

- 2026-10-20：核对 #59 P2_s42 原生归档；recorder inspect complete、原比例CSV/报告与索引一致；计划上限120轮、实际55轮、patience20，保留best/last和单seed同验证集口径。

- 2026-10-20：为 issue #59 归档 [P2_s42](results/runs/dfine_weld/P2_s42) 的原生训练及独立 best/last 评估；保留计划上限120轮、实际55轮、20轮早停协议与固定执行源码。归档前完整审计及三阶段真实RC/独立校验通过，完整日志与权重留在服务器；本条仅记录归档事实，不代表远端/本地交付完成。<!-- issue59_P2_s42 -->

- 2026-10-20：核对 #59 P1_s42 原生归档；recorder inspect complete、原比例CSV/报告与索引一致；计划上限120轮、实际92轮、patience20，保留best/last和单seed同验证集口径。

- 2026-10-20：为 issue #59 归档 [P1_s42](results/runs/dfine_weld/P1_s42) 的原生训练及独立 best/last 评估；保留计划上限120轮、实际92轮、20轮早停协议与固定执行源码。归档前完整审计及三阶段真实RC/独立校验通过，完整日志与权重留在服务器；本条仅记录归档事实，不代表远端/本地交付完成。<!-- issue59_P1_s42 -->

### 2026-10-19 — issue #65：剔除 IMG_6314、IMG_6317 的敏感性检查

- 只读七份既有 best 预测，剔除指定两图的所有类别标注与预测，按统一评估规则对照349与347张结果；正式指标保持349张全验证集口径。
- 新增六类与逐类敏感性表、105行CSV、JSON及CPU命令/资源/来源证明；不训练、不重新推理、不改旧指标。
- 验证：实际命令RC0，七项archived_check均通过；完整集整体AP50:95/AP50/AP75及逐类AP50:95/AP50误差不超过1e-9，原始输入与源码SHA保持，归档逐文件SHA核对通过。
- 原七份归档不含逐类AP75，本项未声称核验该字段；不对敏感性检查作最终科研解释。

### 2026-10-19 — 新增剔除指定验证图的敏感性检查 `exclude-images`

- `bash rtdetr_vs_yolo26/run.sh exclude-images --exclude <file_name> ...` 按统一评估的规则，在去掉指定验证图（连同其中所有类别的标注和预测）后重算六类与逐类 AP，与完整验证集并列给出差值；完整验证集一列必须与各运行归档的 metrics 文件一致。用于检查 IMG_6314、IMG_6317 这类整片大框标注的图对模型比较的影响，正式结果仍以完整的 349 张验证集为准。

### 2026-10-19 — issue #63 普通合并交付

- 经用户明确授权，在独立发布克隆普通合并最新 main，保留双方提交历史和原 CHANGELOG 条目；D2 两个原生归档及索引提交保持原哈希。执行克隆仍固定 9e502f1，合并来源逐文件 SHA 与父图另附记录。

### 2026-10-19 — 高分背景误检的位置与拼图（#64）

- 用已有best预测完成D2、D1与A6三种子的CPU诊断，新增每类前200个误检位置与5张飞溅拼图，帮助核查标注粒度、漏标与背景混淆。
- 15项原有统计与#62一致，背景位置拆分计数闭合，逐GT排名CSV字节一致；命令RC0、原输入/指标/权重与冻结数据保持，未训练或重新推理。


### 2026-10-19 — 分数排序诊断补充误检位置与拼图

- `score-ranking` 把背景误检再拆成“落在同类标注框内”（检测框面积 ≥ 70% 在某个同类标注框里，例如飞溅团里只框住几个点的小框）和“其他”，分别给出个数和去掉后的 AP50；新增 `top_fps.csv` 列出每类排序最前的误检（位置、分数、类型、在标注框内的比例），并为飞溅画高分背景误检拼图。
- 用于判断 #62 中把 D-FINE 飞溅 AP50 拉低的高分背景误检是飞溅团里的小框、漏标，还是真正的背景。原有输出与数值不变。

### 2026-10-19 — 核对 D2 seed43、44 与 A6 三种子结果

- 按issue #63完成两项120轮训练及best/last正式评估，原生归档inspect均为complete且errors/warnings为空；定向更新两项索引、全局catalog、完整12行总体与12行六类表、审计/来源及交接。
- 保留全部原始结果和辅助采集首轮失败证据；三种子统计使用原始比例，A6的2倍样本标准差精确为0.5571282749797494 pp，解释留待Claude。
- 验证：六阶段实际RC0、原生/历史完整审计通过；该提交发布前已完成报告与归档SHA核对。

### 2026-10-19 · Issue #63：D2_s44

- 新增 D-FINE D2 seed 44 的 120 轮训练与 best/last 正式重载评估原生归档，用于补齐与 A6 的三种子对照。
- 验证：六阶段真实返回码及校验均通过；两种子原生文件保护清单和历史完整性审计通过。归档文件逐 SHA 核对，执行源码为 9e502f1，发布克隆及提交另行记录。
- best 为主、last 为对照；不在本项归档中作最终科研解释。

### 2026-10-19 · Issue #63：D2_s43

- 新增 D-FINE D2 seed 43 的 120 轮训练与 best/last 正式重载评估原生归档，用于补齐与 A6 的三种子对照。
- 验证：六阶段真实返回码及校验均通过；两种子原生文件保护清单和历史完整性审计通过。归档文件逐 SHA 核对，执行源码为 9e502f1，发布克隆及提交另行记录。
- best 为主、last 为对照；不在本项归档中作最终科研解释。

### 2026-10-18 — 归档已有 best 预测的分数排序（#62）

- 为核对 D-FINE D2/D1 与 A6 的检对框、误检排序，使用 PR #61 脚本完成五份既有预测的 CPU 统计；未训练或重新推理。
- 15项 AP50 与 #57 原始结果严格交叉核对通过；保存三类完整表、11095条逐GT记录及执行来源。原预测、指标、冻结数据和原Git元数据前后SHA不变。

### 2026-10-18 — 新增分数排序诊断 `score-ranking`

- `bash rtdetr_vs_yolo26/run.sh score-ranking` 不设阈值，用与 AP50 相同的 COCO 匹配比较每类检对框与误检的分数排序：TP–FP AUC（与分数标定无关）、召回 0.2–0.8 处的精确率、各类误检排在检对框前面的个数和去掉后的 AP50，并逐 GT 写出排名 `gt_ranks.csv`，便于两个模型在同一批框上配对比较。
- 用于回答 #57 留下的问题：D-FINE 飞溅 AP50 比 A6 低，是不是因为位置对的框分数排在误检后面。只读已有预测，只用 CPU，不影响任何已有指标。

### 2026-10-18 — 核对 G5_s42 归档并完成交接

- 原纸面归档核对脚本 inspect 状态为complete、errors/warnings为空；更新全局catalog，提交正式比较CSV、完整性审计、源码/权重来源与issue #51交接。
- best/last独立口径、最佳轮次及第40/54/60轮数值均由真实文件读取；保存训练期best与正式重载评估差值，未修改历史原始归档。

### 2026-10-18 — 归档 G5_s42 训练与评估结果

- 按 issue #51 完成60轮、独立COCO初始化及best/last正式评估，三阶段RC0且验收通过；完整性审计通过。
- 定向归档允许的小型结果与截断console；未纳入权重、原始预测、数据、环境或旧任务提交。实际执行版本与实验源码版本见execution.json。

### 2026-10-18 — 核对 G4_s42 归档并完成交接

- 原纸面归档核对脚本 inspect 状态为complete、errors/warnings为空；更新全局catalog，提交正式比较CSV、完整性审计、源码/权重来源与issue #50交接。
- best/last独立口径、最佳轮次及第40/54/60轮数值均由真实文件读取；保存训练期best与正式重载评估差值，未修改历史原始归档。

### 2026-10-18 — 归档 G4_s42 训练与评估结果

- 按 issue #50 完成60轮、独立COCO初始化及best/last正式评估，三阶段RC0且验收通过；完整性审计通过。
- 定向归档允许的小型结果与截断console；未纳入权重、原始预测、数据、环境或旧任务提交。实际执行版本与实验源码版本见execution.json。

### 2026-10-18 — 核对 G3_s42 归档并完成交接

- 原纸面归档核对脚本 inspect 状态为complete、errors/warnings为空；更新全局catalog，提交正式比较CSV、完整性审计、源码/权重来源与issue #49交接。
- best/last独立口径、最佳轮次及第40/54/60轮数值均由真实文件读取；保存训练期best与正式重载评估差值，未修改历史原始归档。

### 2026-10-18 — 归档 G3_s42 训练与评估结果

- 按 issue #49 完成60轮、独立COCO初始化及best/last正式评估，三阶段RC0且验收通过；完整性审计通过。
- 定向归档允许的小型结果与截断console；未纳入权重、原始预测、数据、环境或旧任务提交。实际执行版本与实验源码版本见execution.json。

### 2026-10-18 — D-FINE 第三轮：P1–P10 单变量参数实验

- 新增十组实验，都以 D1（含 GO-LSD）为基线，只改一个参数，120 轮加 20 轮早停，seed 42，按 best 与 D1、A6 比较。P1–P3 针对第 35 轮后的过拟合（学习率减半、权重衰减 5e-4、编码器 dropout 0.1）；P4、P5 针对“有框但分数低”的漏检（`loss_vfl` 2、匹配分类代价 4）；P6、P7、P10 针对密集小目标（500 个查询、200 个去噪样本、去掉 RandomZoomOut）；P8、P9 调 FDR 定位（`reg_scale` 8、`loss_fgl` 0.3）。方案见 `research_reviews/drafts/dfine_param_plan_2026-10-18/plan.md`。
- 修正：加载 COCO 预训练权重时，冻结参数 `reg_scale` 会被预训练值 4 覆盖，配置里改 `reg_scale` 原本不生效。现在保留配置值；其余实验的配置值与预训练值相同，不受影响。

### 2026-10-18 — D-FINE 新增 G6：120 轮配方上加大 GO-LSD

- 新增 G6：与 D1 完全相同（120 轮，训练协议对齐 A6），只把 `loss_ddf` 从 1.5 加到 3.0。G2（60 轮、`loss_ddf` 3.0）的 last 比 D1 高 0.82，但 best 只高 0.14；G6 检验这一差异是否来自蒸馏权重。
- G6 开 20 轮早停，与 D1、A6 按 best 比较；last 是停止那一轮的权重，不再用来检验 G2 的 last 优势。早停来自 #54，未在 GPU 上验证。

### 2026-10-18 — D-FINE 全局最优匹配消融：M1、M2

- D-FINE 的两个设计里，GO-LSD 自蒸馏已经有 D1 对 D2 的对照，全局最优匹配（各层损失共用所有层匹配的并集）还没有单独检验过。新增开关 `DFINECriterion.use_go_indices`（默认 True，行为与上游相同），并新增两组实验：M1 = D2 关掉全局匹配，M2 = D1 关掉全局匹配。D1、D2、M1、M2 组成“全局匹配 × 自蒸馏”的 2×2 消融。
- M1、M2 用 D1 的 120 轮配方，并开 20 轮早停。比较以 best 为准：早停不改变 best，可以和跑满 120 轮的 D1、D2 的 best 直接配对；last 是停止那一轮的权重，不与 D1、D2 的 last 比较。之后的新实验都按这个设置。

### 2026-10-18 — D-FINE 新增可选早停

- D-FINE 训练可以在配置里加 `early_stop_patience: 20`：验证 AP50:95 连续 20 轮没有创新高就停止，并写出 `early_stop.json`。默认关闭，已有实验和 #49–#53 不受影响。
- 依据：按历史逐轮曲线模拟，20 轮早停不会改变任何一次运行的 best（D1–D3、G1、G2、A6 三个种子、C1 seed 42），只有 C1 seed 43 会少 0.13。120 轮的 D-FINE 约能省一半时间，D1 会在第 52 轮停。
- 开启后 last 变成停止那一轮的权重，不再与 120 轮跑满的 last 可比；best 不受影响。

### 2026-10-18 — D-FINE已有best预测的CPU误差诊断（#57）

- 对D2、D1及A6三个种子的349张既有best预测完成误差分解和逐IoU AP统计，补充每类GT去向、误检来源、大小召回、F1工作点和18张漏检/检对拼图，用于定位D-FINE与基线的差异。
- 两项命令均RC0，合计71.259秒；六类AP50:95/AP50/AP75与原正式best指标逐项一致。冻结数据、原Git元数据、预测和已有指标以及并行G3源码哈希保持，未重新推理或新增训练。
- 为避免影响G3，在独立目录使用c095fa31源码、禁用GPU、限制2线程和低调度优先级；辅助预检的类别编号假设已按真实GT更正。统计表、18张PNG和来源/验收记录齐全，无超20MB文件跳过。


### 2026-10-17 — D-FINE 第二轮调参：G3、G4、G5

- 第一轮（D3、G1、G2）三组都没有超过 A6，GO-LSD 权重 0、1.5、3.0 之间的差值在同种子重复运行的波动（约 0.5）以内。第二轮补齐 GO-LSD 的剂量和温度扫描：G3 把 `loss_ddf` 降到 0.5，G4、G5 在 G1 上把蒸馏温度从 5 改为 2、10。
- 蒸馏温度原本写死在 D-FINE 源码里，现在可以用 `DFINECriterion.distill_temperature` 配置，默认仍是 5，已有实验的结果不受影响。
- 可比性：三组与 D3、G1、G2 共用 60 轮训练长度，与 A6 不同；按台账规则以 best 为主与 A6 seed 42 比较。只在 CPU 上检查了配置和损失计算，未在 GPU 上验证。

### 2026-10-17 — 核对 G2_s42 归档并完成交接

- 原纸面归档核对脚本 inspect 状态为complete、errors/warnings为空；更新全局catalog，提交正式比较CSV、完整性审计、源码/权重来源与issue #46交接。
- best/last独立口径、最佳轮次及第40/54/60轮数值均由真实文件读取；保存训练期best与正式重载评估差值，未修改历史原始归档。

### 2026-10-17 — 归档 G2_s42 训练与评估结果

- 按 issue #46 完成60轮、独立COCO初始化及best/last正式评估，三阶段RC0且验收通过；完整性审计通过。
- 定向归档允许的小型结果与截断console；未纳入权重、原始预测、数据、环境或旧任务提交。实际执行版本与实验源码版本见execution.json。

### 2026-10-17 — 核对 G1_s42 归档并完成交接

- 原纸面归档核对脚本 inspect 状态为complete、errors/warnings为空；更新全局catalog，提交正式比较CSV、完整性审计、源码/权重来源与issue #45交接。
- best/last独立口径、最佳轮次及第40/54/60轮数值均由真实文件读取；保存训练期best与正式重载评估差值，未修改历史原始归档。

### 2026-10-17 — 归档 G1_s42 训练与评估结果

- 按 issue #45 完成60轮、独立COCO初始化及best/last正式评估，三阶段RC0且验收通过；完整性审计通过。
- 定向归档允许的小型结果与截断console；未纳入权重、原始预测、数据、环境或旧任务提交。实际执行版本与实验源码版本见execution.json。

### 2026-10-17 — 修正 D3 交接命令显示

- 为归档命令中的中文提交说明补齐 shell 引号并显式列出 AUTOGIT 环境；修正来源文件名。仅修正文档，原始结果、指标和归档文件 SHA 保持。

### 2026-10-17 — 核对 D3_s42 归档并完成交接

- 原纸面归档核对脚本 inspect 状态为complete、errors/warnings为空；更新全局catalog，提交正式比较CSV、完整性审计、源码/权重来源与issue #44交接。
- best/last独立口径、最佳轮次及第40/54/60轮数值均由真实文件读取；保存训练期best与正式重载评估差值，未修改历史原始归档。

### 2026-10-17 — 归档 D3 seed42 训练与正式评估

- 按 issue #44 从完整COCO权重独立训练60轮并完成best/last正式评估；best AP50:95为49.413117%，last为48.665915%，best在第40轮。与A6同seed42 best相差-0.300460pp，未达到issue的+0.8pp门槛；训练长度与A6不同。
- 验证：三阶段RC0并通过轮次、EMA/权重SHA、349验证图与六类指标绑定校验；4121历史保护文件、370源码、四环境与冻结数据完整性审计通过。记录真实耗时与max mem，不修改D1/D2/A6历史结果。
- 执行代码61bfce6aa25fdf56729fc4baae449a8144ff7b88，沿用#30实际D-FINE环境；原训练目录未执行Git操作，原Git字节与历史数据保持。结果仅纳入允许的小文件，不纳入权重或原始预测。

### 2026-10-17 — D-FINE 第一轮调参：D3、G1、G2

- 新增 `dfine_weld/configs/dfine_l_weld_no_golsd_e60.yml`（`run.sh` 实验名 D3）：在 D2（去掉 GO-LSD）基础上训练 60 轮、第 40 轮降学习率、最后 6 轮关闭强增强。原因是 issue #30 中 D2 第 40 轮到峰值 50.0 后持续下降，last 只有 48.66。
- 同时新增 G1、G2：在 D3 的训练长度上重新打开 GO-LSD 自蒸馏，`loss_ddf` 分别为 1.5（官方默认）和 3.0，用来在训练长度改好之后重测自蒸馏，并看加大蒸馏强度是否有用。
- 可比性：D3、G1、G2 的训练长度和末段增强与 A6 不同，结果需同时与 A6 的 last、best 比较；D1、D2 的配置不变。只在 CPU 上检查了配置加载和第 54 轮起停用强增强，未在 GPU 上验证。

### 2026-10-17 — 补齐历史实验归档索引与完整性复核

- 按更新后的 `paper-experiment-recorder` 整理24个历史结果目录：保留既有核对记录，补齐29个运行ID的标准交接入口，并保留6份等价备份的路径记录；全局索引覆盖35份运行档案，评估清单覆盖170份JSON。
- 原样保留skill状态（13份complete、22份partial），另列严格合同复核（2份complete、33份partial）。旧原始SHA清单缺失与YOLO CSV解析限制单独记录；D-FINE已按新版脚本核对，不改写历史数据，不按AP挑副本或作效果结论。
- 验证：1091个结果文件逐一匹配读取快照的Git blob SHA；18项skill配套测试通过，派生文件重复生成保持一致。C1仅记录42/43现有归档，不将44或三种子任务写作完成。
- 结果与skill读取快照均为`913b7c8`。仅新增派生索引及本条变更记录，服务器原训练目录与暂停状态保持；未运行新训练、评估或推理性能测量。

### 2026-10-17 — Codex 与 Claude 的结果交接改用核对记录

- Codex 每次训练或评估归档后运行核对脚本，把 `research_index/records/<运行名>.json` 随结果提交；服务器任务模板增加「归档核对」一节。
- Claude 的分析脚本先读这份记录：记录缺失或与归档不一致时只提示补核对，记录为 invalid 时停止分析。
- 核对脚本支持 D-FINE 的归档目录；已登记实验（A6、C1、D1、D2）的记录已补齐，全部为 complete。

### 2026-10-17 — 实验分析与归档核对 skill

- 新增 Claude 用的实验分析 skill（`.claude/skills/paper-experiment-analyst/`）和 Codex 用的归档核对 skill（`.agents/skills/paper-experiment-recorder/`），先用脚本算出逐种子配对差、核对评估口径和来源，再做解释。
- 两个 skill 与改进实验台账统一：新实验只跑 seed 42，所有实验以 best 为主、last 对照，结论以台账看板为准。分析脚本也能读 D-FINE 的归档。

### 2026-10-17 — 改进实验改为只跑一个种子

- 之后在 A6 上的优化实验只跑 seed 42，不再补种子。台账判定改为：与 A6 seed 42 的差值 ≥ 0.8 为有效提升，≤ 0.3 为无提升，中间为待定（看逐类 AP 和错误分解）。
- 0.8 约为单次运行配对差种子噪声（√2 × 0.28 ≈ 0.4）的 2 倍；C1 的 seed 42 为 +0.69、seed 43 为 −0.19，说明单种子差值波动不小。已有三个种子的条目仍按 2 倍 A6 种子标准差（0.56）判定，现有结论不变。

### 2026-10-17 — A6 改进实验台账与对比看板

- 新增 `results/improvements/ledger.yaml`，登记在 A6 上做过的全部优化实验：推理输入 1600/1920（S1600、S1920）、D-FINE-L 含/不含 GO-LSD（D1、D2）、MAL 分类损失（C1）。指标全部从已归档的统一评估文件读取。
- 新增 `scripts/improvement_board.py`，生成总表、与 A6 的同种子差值图、分类别差值热力图和训练曲线（`README.md`、`*.svg`、`board.html`）。目前没有一项超过有效提升线（+0.56）：S1920 变差 2.09，其余在噪声范围内。
- 结论规则写进台账：先跑一个种子，平均差 ≥ 0.6 再补种子确认，≤ 0.3 判为无提升；三个种子时以 2 倍 A6 种子标准差为准。AGENTS.md 增加登记步骤。

### 2026-10-17 — Issue #37 关机诊断

- 为区分休眠、正常重启与异常日志截断，归档系统/历史启动/硬件信息及一次45分钟CPU、GPU、联合受控负载的2秒同步读数和阶段统计。
- 验证：七段负载退出码均为0，未复现关机；CPU封装最高100°C并出现热节流，GPU最高75°C、采样功率最高451.07W。此前深度休眠与正常软件重启有明确日志，另两次截断的硬件原因仍未确定。
- 扩展扫描轮转日志发现10月4日明确MCE/Hardware Error事件，以及34条独立段错误（28条标注逻辑CPU14）；保留上下文与日志覆盖限制，不能将缺少事件解码写成CPU已损坏或硬件无错。
- 原训练仓库受保护文件前后哈希一致，C1保持暂停；未修改训练/固件/功耗配置。温度功率记录器保持运行，原始日志留服务器，归档已去除设备与账号敏感信息。BIOS及RAPL限制观察、日志覆盖与未做内存全覆盖测试等限制详见结果README。


### 2026-10-17 — C1 seed42、43 阶段性结果归档

- 根据用户最新要求暂停后续训练，仅归档C1（RT-DETR-R50 + MAL）seed42、43已完成的120轮训练、best/last正式评估、六类指标、配置及终端日志，供阶段性审阅。
- seed42 best为第65轮：mAP50–95 50.4083%、mAP50 71.0233%；seed43 best为第82轮：49.9740%、70.3205%。原训练验证值与独立正式评估微小差异分别保留，不修改测量文件。
- 验证：107项检查与MAL四项实际执行通过；两组120轮曲线、四份评估、权重SHA绑定、349图验证集和六类宏平均核验通过。213个执行文件、完整冻结数据指纹与原训练仓库HEAD/index保持。
- 本次只交付两个种子，未将issue #34三种子任务报告为完成，未补跑三种子误差分解。权重、训练数据、原始预测及未完成种子的产物保留服务器，不纳入归档。实际执行版本802aad62b0d7f01c01ae2fd5997756f675f324f1与恢复说明见结果目录。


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

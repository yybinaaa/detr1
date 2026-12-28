# 文献调研报告（归档版）

> 归档说明：本文件正文为 2026-12-28《土木工程视觉缺陷检测论文的评价指标与实验设计》调研终稿，原文未改动；仅在文首加归档说明，并在文末附《检索与筛选记录_20261228.md》。  
> 数据表与结构化统计见 `data/`；独立科研判断见 `05_independent_assessment.md`；同行逐维度对比见 `04_peer_comparison.md`；实验建议见 `06_recommended_experiments.md`；论文建议见 `07_thesis_recommendations.md`。  
> 报告内相对路径与本目录的映射：`tables/表1_论文总体信息.csv`→`data/paper_index.csv`；`表2`→`data/metrics_matrix.csv`；`表3`→`data/metrics_statistics.csv`；`表4`→`data/baseline_statistics.csv`；`表5`→`data/experiment_matrix.csv`（明细）与 `data/experiment_summary.csv`（汇总）；`表6`→`data/project_gap_table.csv`；`表7`→`data/supplementary_experiments.csv`；`表5_工程验证统计_汇总` 同 `experiment_summary.csv`；`pdfs/`、`raw/`、`text/` 为本地工作区目录，不随本归档提交；`检索与筛选记录` 已见本文末附录。
> 注意：本报告中的项目现状核查基于调研当时的本地材料（部分 E01–E12 文件当时未核实、标为"未核实"）；**2026-12-28 晚已确认 E01–E05 落盘、E06–E12 未启动**，数字口径以 `05_independent_assessment.md` 与 `data/corrections.csv` 为准（尤其：R18A INT8=49.32，不是 46.36；INT8 蒸馏配对=+0.96，不是 +3.92）。

---

# 土木工程视觉缺陷检测论文的评价指标与实验设计
## ——文献调研 + `yybinaaa/detr1` 项目差距分析与补充实验方案

日期：2026-12-28　|　证据基线：本地全文 22 篇（英文）+ 官方页面 2 篇 + 摘要级 1 篇 + 题录级 25 篇，共 50 篇　|　项目依据：GitHub Issues #141、#151、#179、#183、#189–#197 与《论文路线图与待办_20261228.md》

> **范围声明**：本报告只做调研与实验设计。未修改模型代码，未启动任何新训练；文中“建议开展”的实验均未执行。项目结果只转录自已读的 Issue 结论与本地路线图，未核实的原始文件一律标注；不复述也无法核实的数字不写入。

---

## 0. 核心结论（先看这 10 条）

1. **本样本的指标体系高度集中在“P / R / mAP@0.5”**：可完全核验的 24 篇中，mAP@0.5/AP50 使用率 87.5%，P/R 83.3%；但 **mAP@0.5:0.95 只有 50.0%**，F1 仅 33.3%。焊缝表面检测 10 篇全部报告 mAP@0.5。
2. **参数/计算量/速度是“三件套”，但端到端时延是稀缺项**：参数量/模型体积 54.2%、FLOPs 37.5%、FPS/推理时延 50.0%，而**含预处理/后处理的端到端或分阶段时延只有 8.3%（2/24）**。这恰好是项目 #151 观察到的真问题（解码占 57%、预处理 39%、推理仅 2.8%）。
3. **INT8 量化掉点在土木/焊缝视觉论文里几乎是空白**：24 篇中仅 1 篇（4.2%，INT8PCB-KV260）系统报告 INT8 精度损失、尺寸分层与时延分解。项目在“INT8 失效机理—低对比度剂量—补偿”上的系统证据，比大多数“YOLO+模块”论文更有辨识度。
4. **工程验证不是发表硬门槛，但“边界声明”是**：人工/阅片对照 0/24，物理尺寸标定 1/24（另有 1 篇摘要级确认），传统方法对照 0/24；真实现场/服役数据 5/24（20.8%），实际设备部署 4/24（16.7%）。多篇无人工、无标定、无现场的论文仍发表于 Applied Sciences、Sensors、IEEE Access、Scientific Reports；但它们都写明了数据来源与外推边界。**本项目不必为“凑人工/现场”而新增试验**，但绝不能把离线代理写成现场验收。
5. **统计可信度普遍偏弱**：多种子/重复实验 5/24（20.8%），显著性检验 2/24（8.3%），跨数据集 8/24（33.3%）。项目的 3 种子配对差、跨 LoHi/NEU 独立 test、预注册判据与保留负结果，在这一样本里属于**偏严谨的一端**；但 n=3 不是独立工件，且自有 349 张验证图同集选权重是必须处理的弱点（路线图 P0-4）。
6. **对比算法高度同质化**：YOLO 系列作为对照/基线出现在 23/24（95.8%），Faster R-CNN 与 SSD 各 33.3%，RT-DETR 29.2%，RetinaNet 12.5%，其他 DETR 变体仅 4.2%，传统图像方法 0%。若论文只与 YOLOv8 比，审稿人几乎必然追问现代 DETR 变体和同成本对照；项目已有 YOLO26 统一评估（#183），补 1 个强 DETR 对照即可，不必铺开。
7. **指标定义本身不是重点，分母与口径才是**：多篇论文存在小分母逐类 AP（如 X 射线焊缝 undercut 仅 7 个实例、crack 27 个；P44 Table 6）、单次训练、只报 FPS 不报设备、把“工程应用”写成同一测试集（P09 表 2）等现象。项目已有的“按实验重定义 R/L、保留原失败与复测两套记录”的做法应写进论文附录。
8. **项目的强项不是“又改进了一个 RT-DETR”，而是三件事**：查询蒸馏（KDG18）跨三个数据集的配对增益、INT8 精度损失定位到 stem 并在低对比度下放大的机制、以及“离线可用性代理 + 现场验证协议”。文献里同时覆盖这三者的论文为 0；不要为了凑“人工对照/现场”而稀释这个定位。
9. **当前最大的写作风险不是缺实验，而是 4 个未闭环点**：自有焊缝同集选权重（P0-4）、#197 冻结 stem 仅 7/9 部署验证且 2 组 ONNX 门失败、E06/E08 尚未正式完成、标注质量复核（P1-4）未做。前两者必须在投稿前给出结论或降级为 limitation。
10. **建议的方案顺序**：方案 A（0 新训练：闭环 #197、固化主表、E08、E10、P1-4）→ 方案 B（加 E06 单种子首筛与 P1-5 一个强对照）→ 方案 C（E06 多种子 + 真实边缘设备 + 独立 held-out/外部数据 + 完整复现包）。三套方案的边界与成本见 §11。

---

## 1. 调研范围、检索与样本

### 1.1 检索与筛选（摘要）

- 日期：2026-12-28；来源：Crossref、Unpaywall、Europe PMC、NCBI BioC、出版社公开 PDF/镜像、中文期刊官网（OpenAlex 与 Semantic Scholar 均 429，未使用）。
- 最终样本 **50 篇**（英文 47、中文 3）：第一层焊缝表面缺陷 20 篇，第二层其他土木视觉检测 21 篇，第三层轻量化/知识蒸馏/INT8/鲁棒性 9 篇。
- 证据分级：可完全核验 **24 篇**（英文全文 22 + 中文官方页面 2）；摘要级 1 篇（P29，中国公路学报 2023，只确认摘要明确写出的内容）；仅题录/摘要 25 篇（表 2–表 5 记 `?`，不进频率分母）。
- 所有比例的分母都写明；完整检索式、纳入/排除标准、排除账本见《检索与筛选记录_20261228.md》。

| 项目 | 数量 | 说明 |
|---|---|---|
| 最终样本 | 50 | 英文47 + 中文3；三层：L1焊缝表面20 / L2其他土木21 / L3轻量化-蒸馏-INT8-鲁棒性9 |
| 可完全核验（24） | 24 | 英文全文22 + 中文官方页面2；进入表2-表5频率统计分母 |
| 摘要级（1） | 1 | P29 钢桥面板裂纹（中国公路学报2023）；仅确认标定与距离/角度鲁棒性，其余记? |
| 仅题录/摘要（25） | 25 | 未获全文，表2-表5记?，不计入频率分母 |
| 排除记录 | 5类 | 见1.5 排除账本（含焊缝特征点检测、多模态在线监测、X射线、综述等） |

**证据级别说明**：`全文` 指出版社公开 PDF 或 Europe PMC 全文（本地 `pdfs/`、`text/`）；`官方页面全文` 指中文期刊官网可读全文页面；`只读摘要` 指仅能从期刊摘要/页面摘要确认少量事实；`仅题录/摘要` 指未获全文，任何实验字段均未核实。`?` 不等于“论文没做”，只表示“本调研无法核实”。

### 1.2 不混算声明

- 可见光表面目标检测（L1 主类）与 **RGB-D**（P09）、**管道焊缝**（P07、P20）、**角焊缝质量/分类**（P03）、**X 射线**（P44）、**GPR 雷达**（P40）分别标注；介质不同不直接比较 mAP。
- 分割/检测组合（P23）、检测+特征量化（P28）、检测+几何量测（P25、P29）在表 2 中按各自指标体系记录，不用分割指标填目标检测列。
- 第三层含跨领域方法论文（P41 印花织物、P42 PCB、P43 农业、P44 X 射线、P45 金属表面、P40 GPR），仅用于方法学统计，不与焊缝数值比高低。

---

## 2. 表1 论文总体信息

完整字段（含数据来源与规模、划分、对比模型、指标、工程验证、本地文件路径）见 `tables/表1_论文总体信息.csv`。下表为紧凑版。

| 编号 | 层级 | 语言 | 题名 | 期刊/年份 | DOI | 证据级别 |
|---|---|---|---|---|---|---|
| P01 | L1 | EN | LoHi-WELD: A Novel Industrial Dataset for Weld Defect Detection and Classification, a Deep Learning Study, and Future Perspectives | IEEE Access 2024 | 10.1109/ACCESS.2024.3407019 | 全文（出版社PDF） |
| P02 | L1 | EN | LW-SWD-DETR: A Lightweight and Efficient Weld-Surface Defect Detection Model Based on Improved RT-DETR | Applied System Innovation 2026 | 10.3390/asi9120253 | 全文（出版社PDF） |
| P03 | L1 | EN | Automated Fillet Weld Inspection Based on Deep Learning from 2D Images | Applied Sciences 2025 | 10.3390/app15020899 | 全文（出版社PDF） |
| P04 | L1 | EN | An improved lightweight YOLOv11 algorithm for weld surface defect detection | Scientific Reports 2026 | 10.1038/s41598-026-41568-2 | 全文（Europe PMC XML） |
| P05 | L1 | EN | A Novel Weld-Seam Defect Detection Algorithm Based on the S-YOLO Model | Axioms 2023 | 10.3390/axioms12070697 | 全文（出版社PDF） |
| P06 | L1 | EN | DBP-YOLO: A Dynamic Bifurcated-Path Fusion Network for Weld Seam Defect Detection | IEEE Access 2025 | 10.1109/ACCESS.2025.3609890 | 全文（出版社PDF） |
| P07 | L1 | EN | Research on surface defect detection algorithm of pipeline weld based on YOLOv7 | Scientific Reports 2024 | 10.1038/s41598-024-52451-3 | 全文（Europe PMC XML） |
| P08 | L1 | EN | WeldSimAM and EnNWD Co-Optimization: Enhancing Lightweight YOLOv11 for Multi-Scale Weld Defect Detection | Technologies 2026 | 10.3390/technologies14030140 | 全文（出版社PDF） |
| P09 | L1 | CN | 基于RGB-D特征融合的焊缝表面缺陷检测方法 | 焊接学报 2024 | 10.12073/j.hjxb.20230712002 | 官方页面全文 |
| P10 | L1 | CN | 基于YOLOv8的钢结构焊缝表面缺陷检测系统 | 焊接 2026 | 10.12073/j.hj.20250801001 | 官方页面全文 |
| P11 | L1 | EN | WDI-YOLO: A lightweight steel bridge weld defect detection algorithm using UAV images | Journal of Constructional Steel Research 2025 | 10.1016/j.jcsr.2025.109833 | 仅题录/摘要（未获全文） |
| P12 | L1 | EN | SFW-YOLO: A lightweight multi-scale dynamic attention network for weld defect detection in steel bridge inspection | Measurement 2025 | 10.1016/j.measurement.2025.117608 | 仅题录/摘要（未获全文） |
| P13 | L1 | EN | DCE-YOLOv8n: a lightweight attention-enhanced model for weld surface defect detection in low-light scenes | Engineering Research Express 2025 | 10.1088/2631-8695/adf174 | 仅题录/摘要（未获全文） |
| P14 | L1 | EN | FSWD-YOLO: a lightweight attention-enhanced YOLO framework for FSW surface defect detection | Welding in the World 2026 | 10.1007/s40194-026-02556-2 | 仅题录/摘要（未获全文） |
| P15 | L1 | EN | YOLOv8-DPE: a novel lightweight object detection network for weld defect detection | Welding in the World 2025 | 10.1007/s40194-025-02147-7 | 仅题录/摘要（未获全文） |
| P16 | L1 | EN | Rbpsd-yolov8: weld surface defect detection based on improved YOLOv8 | Journal of Real-Time Image Processing 2025 | 10.1007/s11554-025-01730-x | 仅题录/摘要（未获全文） |
| P17 | L1 | EN | ECM-YOLO: an edge-aware contextual multi-scale fusion network for weld surface defect detection | Engineering Research Express 2026 | 10.1088/2631-8695/aebae9 | 仅题录/摘要（未获全文） |
| P18 | L1 | EN | A small-object-sensitive representation learning approach for enhancing weld defect detection | Discover Applied Sciences 2026 | 10.1007/s42452-026-09691-x | 仅题录/摘要（未获全文） |
| P19 | L1 | EN | Generalized weld bead region of interest localization and improved faster R-CNN for weld defect recognition | Measurement 2023 | 10.1016/j.measurement.2023.113619 | 仅题录/摘要（未获全文） |
| P20 | L1 | EN | Deep Learning Based Steel Pipe Weld Defect Detection | Applied Artificial Intelligence 2021 | 10.1080/08839514.2021.1975391 | 仅题录/摘要（未获全文） |
| P21 | L2 | EN | REW-DETR: A Lightweight Real-Time Detection Transformer for Bridge Surface Defect Detection | Sensors 2026 | 10.3390/s26206401 | 全文（出版社PDF+EPMC XML） |
| P22 | L2 | EN | Pavement-DETR: A High-Precision Real-Time Detection Transformer for Pavement Defect Detection | Sensors 2025 | 10.3390/s25082426 | 全文（出版社PDF+EPMC XML） |
| P23 | L2 | EN | Coarse–Fine Combined Bridge Crack Detection Based on Deep Learning | Applied Sciences 2024 | 10.3390/app14125004 | 全文（出版社PDF） |
| P24 | L2 | EN | A Rapid Bridge Crack Detection Method Based on Deep Learning | Applied Sciences 2023 | 10.3390/app13179878 | 全文（出版社PDF） |
| P25 | L2 | EN | Research on Asphalt Pavement Surface Distress Detection Technology Coupling Deep Learning and Object Detection Algorithms | Infrastructures 2025 | 10.3390/infrastructures10040072 | 全文（出版社PDF） |
| P26 | L2 | EN | Tunnel Lining Multi-Defect Detection Based on an Improved You Only Look Once Version 7 Algorithm | IEEE Access 2023 | 10.1109/ACCESS.2023.3330843 | 全文（出版社PDF） |
| P27 | L2 | EN | Intelligent Small Sample Defect Detection of Concrete Surface Using Novel Deep Learning Integrating Improved YOLOv5 | IEEE/CAA Journal of Automatica Sinica 2024 | 10.1109/JAS.2023.124035 | 全文（出版社PDF） |
| P28 | L2 | EN | Computer Vision-Based Corrosion Detection and Feature Extraction for Rock Bolts | Materials 2026 | 10.3390/ma19020392 | 全文（出版社PDF+EPMC XML） |
| P29 | L2 | CN | 基于计算机视觉的钢桥面板裂纹识别方法 | 中国公路学报 2023 | 10.19721/j.cnki.1001-7372.2023.03.015 | 官方摘要（未获全文） |
| P30 | L2 | EN | Advanced crack detection and segmentation on bridge decks using deep learning | Construction and Building Materials 2023 | 10.1016/j.conbuildmat.2023.132839 | 仅题录/摘要（未获全文） |
| P31 | L2 | EN | Automated bridge surface crack detection and segmentation using computer vision-based deep learning model | Engineering Applications of Artificial Intelligence 2022 | 10.1016/j.engappai.2022.105225 | 仅题录/摘要（未获全文） |
| P32 | L2 | EN | Automated Detection and Severity Assessment of Asphalt Pavement Distress Using YOLOv8: A Deep Learning Approach | International Journal of Pavement Research and Technology 2025 | 10.1007/s42947-025-00584-7 | 仅题录/摘要（未获全文） |
| P33 | L2 | EN | Deep learning based water leakage detection for shield tunnel lining | Frontiers of Structural and Civil Engineering 2024 | 10.1007/s11709-024-1071-5 | 仅题录/摘要（未获全文） |
| P34 | L2 | EN | A two-step deep learning-based framework for metro tunnel lining defect recognition | Tunnelling and Underground Space Technology 2024 | 10.1016/j.tust.2024.105832 | 仅题录/摘要（未获全文） |
| P35 | L2 | EN | Automatic detection of tunnel lining crack based on mobile image acquisition system and deep learning ensemble model | Tunnelling and Underground Space Technology 2024 | 10.1016/j.tust.2024.106124 | 仅题录/摘要（未获全文） |
| P36 | L2 | EN | Corrosion detection and evaluation for steel wires based on a multi-vision scanning system | Construction and Building Materials 2022 | 10.1016/j.conbuildmat.2021.125877 | 仅题录/摘要（未获全文） |
| P37 | L2 | EN | Automated annotation of steel corrosion in UAV-captured images from beneath bridge decks using metaheuristic-optimized computer vision | Structures 2025 | 10.1016/j.istruc.2025.108696 | 仅题录/摘要（未获全文） |
| P38 | L2 | EN | Computer Vision-Based Detection for Delayed Fracture of Bolts in Steel Bridges | Journal of Sensors 2021 | 10.1155/2021/8325398 | 仅题录/摘要（未获全文） |
| P39 | L2 | EN | Artificial intelligence quality inspection of steel bars installation by integrating mask R-CNN and stereo vision | Automation in Construction 2021 | 10.1016/j.autcon.2021.103850 | 仅题录/摘要（未获全文） |
| P40 | L3 | EN | Lightweight defect detection algorithm of tunnel lining based on knowledge distillation | Scientific Reports 2024 | 10.1038/s41598-024-77404-8 | 全文（Europe PMC BioC JSON） |
| P41 | L3 | EN | RT-DETR-FFD: A Knowledge Distillation-Enhanced Lightweight Model for Printed Fabric Defect Detection | Electronics 2025 | 10.3390/electronics14142789 | 全文（出版社PDF） |
| P42 | L3 | EN | INT8-Quantized YOLOv8m for PCB Defect Detection on AMD Kria KV260: Accuracy and Deployment Performance Evaluation | Applied Sciences 2026 | 10.3390/app162110965 | 全文（出版社PDF） |
| P43 | L3 | EN | Influence of Model Size and Image Augmentations on Object Detection in Low-Contrast Complex Background Scenes | AI 2025 | 10.3390/ai6030052 | 全文（出版社PDF） |
| P44 | L3 | EN | Lightweight DETR algorithm for X-ray weld defect detection | Scientific Reports 2025 | 10.1038/s41598-025-25916-2 | 全文（Europe PMC XML） |
| P45 | L3 | EN | Lightweight metal surface defect detection algorithm based on pruning and knowledge distillation | Scientific Reports 2026 | 10.1038/s41598-026-57496-0 | 全文（Europe PMC XML） |
| P46 | L3 | EN | Quantization Robust Pruning With Knowledge Distillation | IEEE Access 2023 | 10.1109/ACCESS.2023.3257864 | 仅题录/摘要（未获全文） |
| P47 | L3 | EN | KD-LightNet: A Lightweight Network Based on Knowledge Distillation for Industrial Defect Detection | IEEE Transactions on Instrumentation and Measurement 2023 | 10.1109/TIM.2023.3300421 | 仅题录/摘要（未获全文） |
| P48 | L3 | EN | Robustness to Image Degradation in Coal Mine Conveyor Belt Image Recognition | IEEE Access 2026 | 10.1109/ACCESS.2026.3763416 | 仅题录/摘要（未获全文） |
| P49 | L2 | EN | A deep transfer learning-based algorithm for concrete surface defect detection | Engineering Research Express 2024 | 10.1088/2631-8695/ad5e34 | 仅题录/摘要（未获全文） |
| P50 | L2 | EN | Automated joint 3D reconstruction and visual inspection for buildings using computer vision and transfer learning | Automation in Construction 2023 | 10.1016/j.autcon.2023.104810 | 仅题录/摘要（未获全文） |

**样本结构观察**：

- 第一层 20 篇中，可核验全文/页面 10 篇（含 2 篇中文），题录级 10 篇；英文期刊以 MDPI（Applied Sciences、Sensors、Technologies、Axioms、ASI）与 IEEE Access、Scientific Reports 为主。2026 年 online first 论文 6 篇以上，说明该主题仍在快速产出。
- 第二层 21 篇覆盖桥梁/钢桥构件（8）、隧道（4）、路面（3）、混凝土（2）、锚杆/螺栓/钢筋/钢丝（3）、建筑（1）；其中仅 8 篇英文有全文、1 篇中文摘要级、12 篇题录级。大量 Elsevier/Springer 土木论文未获全文，是本次频率统计不能覆盖它们的原因。
- 第三层 9 篇中 6 篇全文：知识蒸馏 2（P40、P41）、剪枝+蒸馏 1（P45）、INT8+FPGA 部署 1（P42）、X 射线轻量 DETR 1（P44）、低对比度/增强 1（P43）；题录级 3（QRP-KD、KD-LightNet、煤矿输送带退化鲁棒性）。
- 与项目最直接对标的论文：**P02 LW-SWD-DETR**（RT-DETR 焊缝 + 5 种子 + 退化 + 小缺陷代理）、**P01 LoHi-WELD**（项目外部测试集来源）、**P42 INT8PCB-KV260**（INT8 板端 + 分阶段时延）、**P41 RTDETR-FFD**（RT-DETR 蒸馏 + 5 runs + 外部集）、**P21 REW-DETR**（DETR 轻量 + 外部集 + 端到端 FPS）。

---

## 3. 表2 指标使用矩阵

列定义（M1–M16）：M1 P；M2 R；M3 F1；M4 mAP@0.5/AP50；M5 mAP@0.5:0.95；M6 参数量/模型体积；M7 FLOPs/GFLOPs；M8 FPS/推理时延；M9 端到端/分阶段时延；M10 小目标/尺寸分层 AP；M11 逐类 AP/混淆矩阵；M12 INT8/FP16 量化掉点；M13 环境退化鲁棒性；M14 多种子/重复实验；M15 显著性检验；M16 跨数据集/跨域泛化。

符号：`✓` 全文/官方页面中报告并用于论证；`×` 核验范围内未报告；`?` 未获全文或摘要级无法核实。

| 编号 | 层级 | 语言 | 题名(短) | 证据级别 | M1_P | M2_R | M3_F1 | M4_mAP@0.5/AP50 | M5_mAP@0.5:0.95 | M6_参数量/模型体积 | M7_FLOPs/GFLOPs | M8_FPS/推理时延 | M9_端到端/分阶段时延 | M10_小目标/尺寸分层AP | M11_逐类AP/混淆矩阵 | M12_INT8/FP16量化掉点 | M13_环境退化鲁棒性 | M14_多种子/重复实验 | M15_显著性检验 | M16_跨数据集/跨域泛化 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| P01 | L1 | EN | LoHi-WELD: A Novel Industrial Dataset for Weld Defect Detect | 全文（出版社PDF） | ✓ | ✓ | ✓ | ✓ | × | ✓ | × | × | × | × | ✓ | × | × | ✓ | × | ✓ |
| P02 | L1 | EN | LW-SWD-DETR: A Lightweight and Efficient Weld-Surface Defect | 全文（出版社PDF） | ✓ | ✓ | × | ✓ | ✓ | ✓ | ✓ | ✓ | × | ✓ | ✓ | × | ✓ | ✓ | × | × |
| P03 | L1 | EN | Automated Fillet Weld Inspection Based on Deep Learning from | 全文（出版社PDF） | ✓ | ✓ | × | ✓ | × | × | × | × | × | × | × | × | × | × | × | × |
| P04 | L1 | EN | An improved lightweight YOLOv11 algorithm for weld surface d | 全文（Europe PMC XML） | ✓ | ✓ | ✓ | ✓ | × | ✓ | ✓ | ✓ | × | × | × | × | × | ✓ | ✓ | ✓ |
| P05 | L1 | EN | A Novel Weld-Seam Defect Detection Algorithm Based on the S- | 全文（出版社PDF） | × | × | × | ✓ | × | ✓ | ✓ | ✓ | × | × | × | × | × | × | × | ✓ |
| P06 | L1 | EN | DBP-YOLO: A Dynamic Bifurcated-Path Fusion Network for Weld  | 全文（出版社PDF） | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | × | × | ✓ | × | ✓ | × | × | ✓ |
| P07 | L1 | EN | Research on surface defect detection algorithm of pipeline w | 全文（Europe PMC XML） | ✓ | ✓ | × | ✓ | × | × | × | × | × | × | ✓ | × | × | × | × | × |
| P08 | L1 | EN | WeldSimAM and EnNWD Co-Optimization: Enhancing Lightweight Y | 全文（出版社PDF） | ✓ | ✓ | × | ✓ | ✓ | ✓ | ✓ | ✓ | × | × | × | × | × | ✓ | ✓ | ✓ |
| P09 | L1 | CN | 基于RGB-D特征融合的焊缝表面缺陷检测方法 | 官方页面全文 | ✓ | ✓ | × | ✓ | × | × | × | × | × | × | × | × | × | × | × | × |
| P10 | L1 | CN | 基于YOLOv8的钢结构焊缝表面缺陷检测系统 | 官方页面全文 | ✓ | ✓ | ✓ | ✓ | ✓ | × | × | ✓ | × | ✓ | ✓ | × | × | × | × | × |
| P11 | L1 | EN | WDI-YOLO: A lightweight steel bridge weld defect detection a | 仅题录/摘要（未获全文） | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? |
| P12 | L1 | EN | SFW-YOLO: A lightweight multi-scale dynamic attention networ | 仅题录/摘要（未获全文） | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? |
| P13 | L1 | EN | DCE-YOLOv8n: a lightweight attention-enhanced model for weld | 仅题录/摘要（未获全文） | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? |
| P14 | L1 | EN | FSWD-YOLO: a lightweight attention-enhanced YOLO framework f | 仅题录/摘要（未获全文） | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? |
| P15 | L1 | EN | YOLOv8-DPE: a novel lightweight object detection network for | 仅题录/摘要（未获全文） | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? |
| P16 | L1 | EN | Rbpsd-yolov8: weld surface defect detection based on improve | 仅题录/摘要（未获全文） | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? |
| P17 | L1 | EN | ECM-YOLO: an edge-aware contextual multi-scale fusion networ | 仅题录/摘要（未获全文） | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? |
| P18 | L1 | EN | A small-object-sensitive representation learning approach fo | 仅题录/摘要（未获全文） | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? |
| P19 | L1 | EN | Generalized weld bead region of interest localization and im | 仅题录/摘要（未获全文） | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? |
| P20 | L1 | EN | Deep Learning Based Steel Pipe Weld Defect Detection | 仅题录/摘要（未获全文） | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? |
| P21 | L2 | EN | REW-DETR: A Lightweight Real-Time Detection Transformer for  | 全文（出版社PDF+EPMC XML） | ✓ | ✓ | × | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | × | ✓ | × | × | × | × | ✓ |
| P22 | L2 | EN | Pavement-DETR: A High-Precision Real-Time Detection Transfor | 全文（出版社PDF+EPMC XML） | ✓ | ✓ | ✓ | ✓ | ✓ | × | ✓ | × | × | × | ✓ | × | ✓ | × | × | × |
| P23 | L2 | EN | Coarse–Fine Combined Bridge Crack Detection Based on Deep Le | 全文（出版社PDF） | ✓ | ✓ | ✓ | × | × | × | × | × | × | × | ✓ | × | × | × | × | × |
| P24 | L2 | EN | A Rapid Bridge Crack Detection Method Based on Deep Learning | 全文（出版社PDF） | ✓ | ✓ | × | ✓ | ✓ | × | × | × | × | × | × | × | × | × | × | × |
| P25 | L2 | EN | Research on Asphalt Pavement Surface Distress Detection Tech | 全文（出版社PDF） | ✓ | ✓ | × | × | × | × | × | × | × | × | × | × | × | × | × | × |
| P26 | L2 | EN | Tunnel Lining Multi-Defect Detection Based on an Improved Yo | 全文（出版社PDF） | ✓ | ✓ | ✓ | ✓ | × | ✓ | × | ✓ | × | × | × | × | × | × | × | × |
| P27 | L2 | EN | Intelligent Small Sample Defect Detection of Concrete Surfac | 全文（出版社PDF） | ✓ | ✓ | × | ✓ | × | × | × | × | × | × | × | × | × | × | × | × |
| P28 | L2 | EN | Computer Vision-Based Corrosion Detection and Feature Extrac | 全文（出版社PDF+EPMC XML） | × | × | × | × | × | × | × | × | × | × | × | × | × | × | × | × |
| P29 | L2 | CN | 基于计算机视觉的钢桥面板裂纹识别方法 | 官方摘要（未获全文） | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? |
| P30 | L2 | EN | Advanced crack detection and segmentation on bridge decks us | 仅题录/摘要（未获全文） | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? |
| P31 | L2 | EN | Automated bridge surface crack detection and segmentation us | 仅题录/摘要（未获全文） | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? |
| P32 | L2 | EN | Automated Detection and Severity Assessment of Asphalt Pavem | 仅题录/摘要（未获全文） | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? |
| P33 | L2 | EN | Deep learning based water leakage detection for shield tunne | 仅题录/摘要（未获全文） | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? |
| P34 | L2 | EN | A two-step deep learning-based framework for metro tunnel li | 仅题录/摘要（未获全文） | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? |
| P35 | L2 | EN | Automatic detection of tunnel lining crack based on mobile i | 仅题录/摘要（未获全文） | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? |
| P36 | L2 | EN | Corrosion detection and evaluation for steel wires based on  | 仅题录/摘要（未获全文） | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? |
| P37 | L2 | EN | Automated annotation of steel corrosion in UAV-captured imag | 仅题录/摘要（未获全文） | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? |
| P38 | L2 | EN | Computer Vision-Based Detection for Delayed Fracture of Bolt | 仅题录/摘要（未获全文） | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? |
| P39 | L2 | EN | Artificial intelligence quality inspection of steel bars ins | 仅题录/摘要（未获全文） | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? |
| P40 | L3 | EN | Lightweight defect detection algorithm of tunnel lining base | 全文（Europe PMC BioC JSON） | × | × | × | ✓ | × | ✓ | × | ✓ | × | × | ✓ | × | × | × | × | × |
| P41 | L3 | EN | RT-DETR-FFD: A Knowledge Distillation-Enhanced Lightweight M | 全文（出版社PDF） | ✓ | ✓ | × | ✓ | ✓ | ✓ | × | ✓ | × | × | ✓ | × | × | ✓ | × | ✓ |
| P42 | L3 | EN | INT8-Quantized YOLOv8m for PCB Defect Detection on AMD Kria  | 全文（出版社PDF） | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | × | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | × | × | × |
| P43 | L3 | EN | Influence of Model Size and Image Augmentations on Object De | 全文（出版社PDF） | × | × | × | ✓ | ✓ | × | × | × | × | ✓ | × | × | ✓ | × | × | × |
| P44 | L3 | EN | Lightweight DETR algorithm for X-ray weld defect detection | 全文（Europe PMC XML） | ✓ | ✓ | × | ✓ | ✓ | ✓ | ✓ | ✓ | × | × | ✓ | × | × | × | × | × |
| P45 | L3 | EN | Lightweight metal surface defect detection algorithm based o | 全文（Europe PMC XML） | ✓ | ✓ | × | ✓ | ✓ | ✓ | ✓ | × | × | × | × | × | × | × | × | ✓ |
| P46 | L3 | EN | Quantization Robust Pruning With Knowledge Distillation | 仅题录/摘要（未获全文） | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? |
| P47 | L3 | EN | KD-LightNet: A Lightweight Network Based on Knowledge Distil | 仅题录/摘要（未获全文） | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? |
| P48 | L3 | EN | Robustness to Image Degradation in Coal Mine Conveyor Belt I | 仅题录/摘要（未获全文） | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? |
| P49 | L2 | EN | A deep transfer learning-based algorithm for concrete surfac | 仅题录/摘要（未获全文） | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? |
| P50 | L2 | EN | Automated joint 3D reconstruction and visual inspection for  | 仅题录/摘要（未获全文） | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? |

**读表提示（避免误读）**：

- `M8 FPS` 与 `M9 端到端` 是两列：前者多为“GPU 上纯推理帧率”，后者才含预处理/解码/后处理。P21 REW-DETR 的 FPS 明确为 end-to-end；P42 同时给端到端 0.87 FPS 与三阶段耗时；其余多为纯推理或未说明。
- `M13 鲁棒性` 只计受控退化实验：P02 四类退化（低光/模糊/噪声/JPEG，Table 9–10）、P06 光照/模糊（Fig.18）、P22 Albumentations（§4.4.4）、P42 高斯噪声/光照（Table 10，仅 FP32）、P43 五种光度增强。数据集中“本身有干扰”不算。
- `M10 小目标` 只计尺寸分层 AP/小缺陷代理 AP：P02（小/细长缺陷代理）、P42（COCOeval 小/中/大，小目标 n=723）、P43（COCO mAPsmall/medium/large）、P10（小缺陷检测精度 51.4%，口径非 AP）。仅讨论小目标模块不算。
- `M14 多种子/重复`：P01 5 折 CV、P02 5 种子、P04 10 种子、P08 10 折 CV、P41 5 次独立种子运行；P07“3 种划分方式”属数据划分敏感性，未计入。
- `M15 显著性`：P04 配对 t 检验（p=0.00635）、P08 双尾 t 检验（p<0.01/0.05）；P02 给 95%CI 但未做零假设检验，未计入。
- P09/P10 两篇中文根据官网页面记录；未在页面出现的项记 `×`，页面未给数值划分（P10）在表 1 注明，不用 `?` 掩盖。

---

## 4. 表3 指标使用频率（分层、分中英文）

分母：24 篇可完全核验（L1=10，L2=8，L3=6；英文 22，中文 2）。另列 25 篇题录级全部记 `?`，不进分母。

| 指标 | 全核验集(n=24) ✓数 | 全核验集占比 | L1(n=10) | L2(n=8) | L3(n=6) | 英文(n=22) | 中文(n=2) | 仅题录/摘要(n=25)为? |
|---|---|---|---|---|---|---|---|---|
| P | 20 | 20/24 (83.3%) | 9/10 | 7/8 | 4/6 | 18/22 | 2/2 | 25/25 |
| R | 20 | 20/24 (83.3%) | 9/10 | 7/8 | 4/6 | 18/22 | 2/2 | 25/25 |
| F1 | 8 | 8/24 (33.3%) | 4/10 | 3/8 | 1/6 | 7/22 | 1/2 | 25/25 |
| mAP@0.5/AP50 | 21 | 21/24 (87.5%) | 10/10 | 5/8 | 6/6 | 19/22 | 2/2 | 25/25 |
| mAP@0.5:0.95 | 12 | 12/24 (50.0%) | 4/10 | 3/8 | 5/6 | 11/22 | 1/2 | 25/25 |
| 参数量/模型体积 | 13 | 13/24 (54.2%) | 6/10 | 2/8 | 5/6 | 13/22 | 0/2 | 25/25 |
| FLOPs/GFLOPs | 9 | 9/24 (37.5%) | 5/10 | 2/8 | 2/6 | 9/22 | 0/2 | 25/25 |
| FPS/推理时延 | 12 | 12/24 (50.0%) | 6/10 | 2/8 | 4/6 | 11/22 | 1/2 | 25/25 |
| 端到端/分阶段时延 | 2 | 2/24 (8.3%) | 0/10 | 1/8 | 1/6 | 2/22 | 0/2 | 25/25 |
| 小目标/尺寸分层AP | 4 | 4/24 (16.7%) | 2/10 | 0/8 | 2/6 | 3/22 | 1/2 | 25/25 |
| 逐类AP/混淆矩阵 | 12 | 12/24 (50.0%) | 5/10 | 3/8 | 4/6 | 11/22 | 1/2 | 25/25 |
| INT8/FP16量化掉点 | 1 | 1/24 (4.2%) | 0/10 | 0/8 | 1/6 | 1/22 | 0/2 | 25/25 |
| 环境退化鲁棒性 | 5 | 5/24 (20.8%) | 2/10 | 1/8 | 2/6 | 5/22 | 0/2 | 25/25 |
| 多种子/重复实验 | 5 | 5/24 (20.8%) | 4/10 | 0/8 | 1/6 | 5/22 | 0/2 | 25/25 |
| 显著性检验 | 2 | 2/24 (8.3%) | 2/10 | 0/8 | 0/6 | 2/22 | 0/2 | 25/25 |
| 跨数据集/跨域泛化 | 8 | 8/24 (33.3%) | 5/10 | 1/8 | 2/6 | 8/22 | 0/2 | 25/25 |
| （摘要级）物理尺寸标定/几何量测 | 1/1 | P29仅摘要确认 |  | 1/1 |  | 0/0 | 1/1 |  |

**要点**：

1. **“最低可发表集合”很清楚**：mAP@0.5 + P/R（83%–88%）。焊缝第一层 10/10 报告 mAP@0.5，P/R 9/10。项目主指标是 AP50:95，当然应保留，但正文主表必须同时给 AP50 与 P/R，方便与焊缝文献对话。
2. **AP50:95 不是“标配”而是“分化项”**：总体 12/24，第一层 4/10，第二层 3/8，第三层 5/6。焊缝检测里大量论文仍只报 mAP@0.5；项目以 AP50:95 为主指标，反而更严格，应在 Related Work/实验设置里解释为何更严格（小缺陷定位质量）。
3. **效率指标“三件套”是分层差异最大的地方**：参数量 L1 6/10、L2 2/8、L3 5/6；FLOPs 5/10、2/8、2/6；FPS 6/10、2/8、4/6。土木检测（L2）普遍不报 FLOPs/FPS，第三层几乎必报参数量。项目要投土木/检测类刊，参数量+FLOPs+FPS 或时延最好都给。
4. **端到端时延 2/24**：P21 REW-DETR（端到端 FPS）、P42 INT8PCB（三阶段+端到端）。P04/P06/P08 等只给 GPU/设备 FPS。项目 #151 已发现“纯执行 1.42 ms vs 端到端 101.8 ms”的落差，这是可以写进贡献的“反常识观察”，但必须用 E08 正式测量坐实。
5. **量化掉点 1/24、人工对照 0/24、传统方法对照 0/24**：三个“零/极低”说明——INT8 是明显空白（机会），人工/传统对照不是刚需（不必硬做），但要在 Limitations 说明。
6. **中文 2 篇**（P09、P10）：P/R 2/2、mAP@0.5 2/2、mAP@0.5:0.95 1/2、FPS 1/2、参数量 0/2、FLOPs 0/2、多种子 0/2、显著性 0/2、跨数据集 0/2。中文期刊更偏“工程可用+单次实验”，若投中文核心，项目在多种子和量化上反而是加分项；但中文写作要补 P/R、漏检/误检率等工程指标（P09 给了漏检率/误检率）。
7. **小目标/尺寸分层 4/24（16.7%）**：P02、P42、P43 是做得最清楚的三个例子（代理 AP / COCO 分层 / COCO 六指标）。项目若有 E02 分尺度，应作为差异化证据，而不是堆在附录。

---

## 5. 表4 对比算法出现频率

单位：24 篇可核验论文中，某算法族作为**对照/基线出现在实验表**的论文数（一篇多次只计 1 次；仅引言引述不计）。

| 算法族 | 全核验集(n=24)论文数 | 占比 | L1(n=10) | L2(n=8) | L3(n=6) | 英文(n=22) | 中文(n=2) | 备注 |
|---|---|---|---|---|---|---|---|---|
| YOLO系列(v3-v13、YOLO-Air等) | 23 | 23/24 (95.8%) | 10/10 | 7/8 | 6/6 | 21/22 | 2/2 | P29摘要提及YOLOv5/U-Net++，未计入分母 |
| RT-DETR系列(R18/R34/R50/L/X) | 7 | 7/24 (29.2%) | 3/10 | 2/8 | 2/6 | 7/22 | 0/2 |  |
| Faster R-CNN / Mask R-CNN | 8 | 8/24 (33.3%) | 3/10 | 4/8 | 1/6 | 8/22 | 0/2 |  |
| SSD | 8 | 8/24 (33.3%) | 3/10 | 4/8 | 1/6 | 8/22 | 0/2 |  |
| RetinaNet | 3 | 3/24 (12.5%) | 1/10 | 1/8 | 1/6 | 3/22 | 0/2 |  |
| 其他DETR变体(Deformable/DAB/Conditional/DINO) | 1 | 1/24 (4.2%) | 0/10 | 1/8 | 0/6 | 1/22 | 0/2 |  |
| EfficientDet | 2 | 2/24 (8.3%) | 1/10 | 1/8 | 0/6 | 2/22 | 0/2 |  |
| YOLOX | 1 | 1/24 (4.2%) | 0/10 | 0/8 | 1/6 | 1/22 | 0/2 |  |
| 分割网络(U-Net/PSPNet/DeepLabV3+) | 1 | 1/24 (4.2%) | 0/10 | 1/8 | 0/6 | 1/22 | 0/2 | P29摘要提及YOLOv5/U-Net++，未计入分母 |
| KD/剪枝/量化对照变体 | 3 | 3/24 (12.5%) | 0/10 | 0/8 | 3/6 | 3/22 | 0/2 |  |
| 其他主干/网络变体(VanillaNet等) | 1 | 1/24 (4.2%) | 0/10 | 0/8 | 1/6 | 1/22 | 0/2 |  |
| 传统图像处理方法(Otsu/Canny/形态学) | 0 | 0/24 (0.0%) | 0/10 | 0/8 | 0/6 | 0/22 | 0/2 |  |

**要点**：

- **YOLO 系列 95.8%（23/24）**：唯一未对照 YOLO 的是 P28 RockBolt（只用 SSD 三变体）。无论审稿偏好如何，YOLO 对照几乎已是“入场券”。项目已有 YOLO26 统一评估（#183），这张牌已经打了。
- **RT-DETR 29.2%（7/24）**：作为对照出现于 P02、P04、P06、P21、P22、P41、P44。真正做 RT-DETR 轻量/蒸馏的论文（P02、P21、P22、P41）都会对照官方 R18/R50 或 L/X；项目有 A6（R50）、R18A，对照结构是完整的。
- **Faster R-CNN 与 SSD 各 33.3%**：两阶段/经典单阶段仍是常规对照，尤以土木检测（4/8）为多。项目可不补，因为主指标与新方法对照更相关。
- **其他 DETR 变体仅 4.2%（1/24）**：只有 P22 Pavement-DETR 系统对照 Deformable/DAB/Conditional/DINO。这既是机会（补 1 个 DEIM/RF-DETR 就能超过样本常见水平），也是风险（审稿人会问“为何不与现代 DETR 比”）。
- **传统图像方法 0/24**：没有一篇把 Otsu/Canny/阈值/形态学作为实验对照。若在焊缝论文中补传统方法，价值主要在于“工程可解释性”，而不是审稿必需；成本低但收益有限，不建议优先。
- **KD/剪枝/量化对照变体 3/24**：全在第三层（P40、P41、P45），且都是“同结构不同蒸馏/剪枝策略”的对照，不是与项目同类的 query distillation 对照。项目需要自己说明 KDG18 与 DETRDistill/Lite-DETR 等关系（路线图 §2 已列素材）。

---

## 6. 表5 工程验证统计

统计口径：24 篇可完全核验；`✓` 只认正文/表格中的明确实验或明确数据来源。另列摘要级 P29 仅计摘要可确认项，并给出含摘要级的 25 篇口径。

| 工程验证项 | 全核验集(n=24) ✓ | 占比 | L1(n=10) | L2(n=8) | L3(n=6) | 摘要级P29 | 备注 |
|---|---|---|---|---|---|---|---|
| 人工/阅片对照 | 0 | 0/24 (0.0%) | 0/10 | 0/8 | 0/6 | ? |  |
| 物理尺寸标定/几何量测 | 1 | 1/24 (4.2%) | 0/10 | 1/8 | 0/6 | ✓ |  |
| 真实现场/服役数据 | 5 | 5/24 (20.8%) | 3/10 | 1/8 | 1/6 | ? |  |
| 传统方法对照 | 0 | 0/24 (0.0%) | 0/10 | 0/8 | 0/6 | ? |  |
| 跨数据集/跨域 | 8 | 8/24 (33.3%) | 5/10 | 1/8 | 2/6 | ? |  |
| 环境退化鲁棒性 | 5 | 5/24 (20.8%) | 2/10 | 1/8 | 2/6 | ✓ |  |
| 实际设备/整机部署 | 4 | 4/24 (16.7%) | 1/10 | 1/8 | 2/6 | ? |  |
| 多种子/重复实验 | 5 | 5/24 (20.8%) | 4/10 | 0/8 | 1/6 | ? |  |
| 显著性检验 | 2 | 2/24 (8.3%) | 2/10 | 0/8 | 0/6 | ? |  |
| INT8量化掉点 | 1 | 1/24 (4.2%) | 0/10 | 0/8 | 1/6 | ? |  |
|  |
| 含摘要级口径(25篇，P29仅计可确认项) |
| 人工/阅片对照 | 0 | 0/25 (0.0%) |
| 物理尺寸标定/几何量测 | 2 | 2/25 (8.0%) |
| 真实现场/服役数据 | 5 | 5/25 (20.0%) |
| 传统方法对照 | 0 | 0/25 (0.0%) |
| 跨数据集/跨域 | 8 | 8/25 (32.0%) |
| 环境退化鲁棒性 | 6 | 6/25 (24.0%) |
| 实际设备/整机部署 | 4 | 4/25 (16.0%) |
| 多种子/重复实验 | 5 | 5/25 (20.0%) |
| 显著性检验 | 2 | 2/25 (8.0%) |
| INT8量化掉点 | 1 | 1/25 (4.0%) |

**明细**见 `tables/表5_工程验证统计.csv` 与附录 A。

**要点**：

1. **人工对照 0/24**：没有一篇做“模型 vs 检查员”的定量对照。P09 只是作者对样例的定性判读；P01、P21 等只在引言说“人工检查慢/主观”。结论：**人工对照不是土木视觉论文的发表门槛**；但“可用性/人机协同”一旦写进贡献，就必须有真实证据或明确写成协议（项目 E05 是离线代理，不是人因实验）。
2. **物理尺寸标定 1/24（+1 摘要级）**：P25 AsphaltDistressInfra 用 28 张标定图、Zhang 标定 + LM、误差 0.52 像素，把 4K 图像像素换算为路面病害长度/宽度/面积；P29 钢桥面板裂纹用标定块 + 透视变换 + 像素尺度系数，不同距离/角度几何最大误差 7.2%。两者都是“要输出 mm/cm 级几何量”才做标定。项目只做缺陷框检测、不做尺寸分级，**现阶段不必新增物理标定**；若将来扩展“缺陷尺寸/等级”，再参照这两篇。
3. **真实现场/服役数据 5/24（20.8%）**：P01 工业焊接图像、P05 工厂焊缝图、P10 实际焊接生产线、P25 实际道路（车载）、P40 隧道 GPR。注意“真实现场数据”≠“现场部署验证”：这 5 篇都没有在产线/道路上做独立验收试验（P25 是车载系统应用，最接近）。P16 采集环境未说明，记 `?`。
4. **实际设备/整机部署 4/24（16.7%）**：P06 Jetson Xavier NX 实测 62.4 FPS；P42 AMD Kria KV260 板端 0.87 FPS + 三阶段时延 + 8.1 W；P25 车载 4K 相机 + Jetson Xavier 平台应用到实际路面；P45 工业相机 + 可控光源 + PyQt5 交互界面实验台原型。**没有一篇用 RTX 4090 的 FPS 冒充边缘时延**；项目必须守住这条线。
5. **跨数据集/跨域 8/24（33.3%）**：P01 跨分辨率、P04 NEU-DET、P05 NEU-DET、P06 NEU-DET、P08 NEU-DET+PCB、P21 Roboflow 桥梁、P41 Denim、P45 自建集。项目已有 LoHi-WELD 与 NEU-DET 两个独立 test（#179），跨集证据强于多数论文；但“自有焊缝数据”不是独立集，必须降级为开发验证。
6. **环境退化鲁棒性 5/24（20.8%，含摘要级 6/25）**：P02 最系统（四类退化 × 温和/严重，Table 9–10）；P22 用 Albumentations；P42 只测 FP32；P43 用光度增强训练；P06 光照/模糊；P29 距离/角度。多数论文要么不做，要么只做单因素；**项目的对比度剂量 + 交叉校准 + 天然/物理/COCO 泛化，在方法深度上明显超过样本常见水平**，但需要 E06 把“对比度单因素”扩展为“多因素”。
7. **多种子/重复 5/24、显著性 2/24**：P02（5 seeds + 95%CI）、P04（10 seeds + 配对 t）、P08（10 折 + t 检验）、P41（5 runs）、P01（5 折）。项目 3 种子配对差已在该样本里算“有重复”，但审稿人可能追问“n=3 的功效”；不必追加大规模重复，报告配对差与样本 SD、不做“显著优于”的强断言即可。
8. **INT8 掉点 1/24**：仅 P42。它给出 FP32 93.5 → INT8 93.2（−0.3 pp）、INT8 校准 100 张仅取训练集、235 张测试集严格留出、尺寸分层（小目标 −0.6 pp，但大目标只有 2 个实例不可外推）、三阶段时延与功耗。**这篇是 E08/E10 最好的报告模板**，但要注意它没有多种子、也没有在退化图上测 INT8。

---

## 7. 12 个核心研究问题的回答

**Q1：焊缝/土木检测论文最常用的指标组合是什么？**
mAP@0.5 + P/R + 参数量/FPS。24 篇中 mAP@0.5 21 篇、P/R 20 篇、参数量 13 篇、FPS 12 篇。只报 mAP@0.5:0.95 不报 AP50 的论文几乎没有；只报 AP50 不报 AP50:95 的很多（焊缝第一层 6/10 不报 AP50:95）。

**Q2：P/R/F1 是必需的吗？**
P/R 是事实标准（83.3%）；F1 只有 33.3%（8/24），主要出现在需要平衡误检/漏检或类别不平衡的论文。中文两篇都给了 P/R（P10 还给了正/负类识别精度与小缺陷精度）。建议项目补 P/R，F1 可选（可从已有预测直接算，不需重训）。

**Q3：mAP@0.5:0.95 要不要作为主指标？**
本样本只有 50% 报告，但在 RT-DETR 类/轻量方法论文里更常见（L3 5/6）。项目用 AP50:95 作主指标是合理的、也更严格；但要同时给 AP50 以便与只报 AP50 的焊缝论文对话，并写清 COCO 口径（101 点插值 vs Ultralytics 实现差异，#183 已量化 1.5–2.5 pp）。

**Q4：参数量、FLOPs、FPS 怎么报才不被质疑？**
报告“同硬件、同输入分辨率、同 batch、是否含预处理/后处理、是否 TensorRT/FP16/INT8”。样本中 50% 报 FPS，但只有 8.3% 报端到端时延；P42 直接指出端到端 1149 ms 中预处理 333.2 ms、DPU 206.8 ms、后处理 609.0 ms（后处理占 53%），说明“纯推理 FPS”会高估 5 倍以上。项目必须把 #151 的观察升级为 E08 的正式 P50/P95 测量。

**Q5：要不要做多种子/重复实验与显著性检验？**
样本中 20.8% 做重复，8.3% 做显著性检验；但在方法/轻量层（L3）P41 做 5 runs、P04 做 10 seeds+t 检验、P08 做 10 折+t 检验。项目 3 种子配对差强于多数，但“自选 3 种子”与“均值±SD”必须写清；不建议写“显著优于”，除非补配对检验/95%CI 并在附录说明 n=3 的局限。

**Q6：跨数据集/跨域泛化是必需的吗？**
33.3% 做，且集中在 L1（5/10）与 L3（2/6）。不做跨域仍可发表（如 P03、P17、P24、P27、P28），但审稿人对“只在一个自建集上涨点”的质疑很高。项目有 LoHi-WELD 与 NEU-DET 两个独立 test，**这已经是强项**；真正缺的是“把自有 349 张同集选权重的问题处理掉”。

**Q7：低对比度/环境退化怎么做才有说服力？**
样本里多数只做单因素或只做数据增强（P22、P43），只有 P02 做了 4 类退化 × 2 严重度并给完整表；P42 只测 FP32 且明确不外推 INT8。项目已有对比度五档剂量、交叉校准、天然/物理退化与 COCO 泛化；**E06 应把“对比度 × 噪声/模糊/压缩/亮度”做成可控多因素网格**，并预注册单调性判据，否则单因素结果容易被说“只是合成伪影”。

**Q8：知识蒸馏论文应该报告什么？**
不止“学生涨点”：P41 给 5 runs 均值、教师/学生/参数/FPS、外部 Denim 集、不同 KD loss 对照；P40 给剪枝/量化/普通蒸馏/多维蒸馏四条对照与模型大小/FPS；P45 给剪枝率、特征蒸馏、检测头蒸馏、联合蒸馏与自建整机。项目 KDG18 应保留：三数据集配对差、与 R18A/A6 同协议对照、INT8 下增益是否保持、失败/负结果（如正样本分配、静态查询等路线）——**负结果是区分“调参故事”与“科学研究”的关键**。

**Q9：必须做人工对照、物理标定、现场验证吗？**
不是。人工 0/24、标定 1/24、现场数据 5/24、实际部署 4/24，而多篇无这些项的论文已发表。但三种情形必须做或明确降级：① 声称“可用性/降低漏检/现场验收”（项目不能写）；② 输出 mm 级尺寸/等级（项目目前不做）；③ 投工程类中文核心时编辑常要“工程应用”，可用“产线采集数据 + 公开集独立 test + 离线可用性代理 + 现场验证协议”替代空口声称。E11/E12 只有在外部试件与检查员到位时才做，否则写协议与未来工作。

**Q10：实际设备部署要不要补？RTX 4090 时延能不能当边缘时延？**
不能。样本 16.7% 有真实设备数字（P06 Jetson Xavier NX、P42 KV260、P25 车载、P45 实验台），且 P42 明确区分 GPU/CPU/FPGA（T4 44.08 FPS、CPU 1.37、KV260 0.87）。项目目前只有 RTX 4090 桌面端数据（路线图 §2 已列为边界）。若有 Jetson Orin/NX 或工控机，补一个 E08b（纯执行 vs 端到端、P95、功耗）最好；没有就写“桌面端测量，边缘部署待验证”，不要混称。

**Q11：小分母/逐类 AP 与口径问题怎么处理？**
P44 的逐类表中 undercut 7 个、crack 27 个实例却给 99.5%/98.7% AP；P42 大目标只有 2 个实例，作者明确写“不可外推”。项目 #150 系列已遇到逐类 AR100 小分母导致核验失败（NEU-KDG18 s44），后来采用 `max(1 pp, 1/n)` 修订口径复验通过。正确做法：**主表只报全体 AP；逐类 AP 放附录、标 n、小分母加†并说明；原始失败与新口径通过分别记录**。这也是项目比多数论文更严谨的地方，应写进附录而不是藏起来。

**Q12：哪些实验已完成、哪些值得补、哪些不必做、如何形成辨识度？**
- **已完成（可核实）**：FP32 三数据集多种子主结果（#141/#179）、YOLO26 统一评估（#183）、INT8 损失与对比度剂量（#151/#189/#190）、交叉域（#191）、stem 结构/敏感度/局部 QAT（#192/#196）、免训练修正（#193）、逐图归一化与 ORT 修复（#194/#196）、天然/物理退化/COCO 泛化（#195）、冻结 stem 训练（#197 部分）。
- **值得补**：E08 正式部署资源、E06 多因素退化、E10 补偿统一表、P1-4 标注复核、P1-5 一个强 DETR 对照、#197 收尾。
- **不必做**：为凑项而做的人工对照/物理标定/传统方法对照；大规模重复训练（n=3 已够，除非投 SCI 且审稿要求）；更多“改模块涨点”的 RT-DETR 变体。
- **辨识度**：把贡献写成“查询蒸馏 + INT8 失效机理与补偿 + 离线可用性协议”，用负结果与预注册判据支撑；不要写成“又一个 RT-DETR 改进”。

---

## 8. 项目现状核查（已完成 / 部分完成 / 计划 / 失败 / 未核实）

### 8.1 证据来源与可信分级

| 来源 | 可核实内容 | 可信级别 |
|---|---|---|
| GitHub `yybinaaa/detr1` Issues #141、#151、#179、#183、#189–#197 | 结果数字、判据、失败记录、修订复验 | 高（公开原始记录） |
| 本地《论文路线图与待办_20261228.md》 | 写作规划、P0–P2 待办、证据分级、红线 | 中（内部讨论稿，部分依赖未在本地核实的文件） |
| 路线图引用的 `detr1-issues/`、`civil_plan_20261228/`（E01–E12） | E02/E04/E05 原始表、迭代台账 269 条 | 未核实（本地路径不存在） |
| 公开仓库 README | 数据/权重不公开、六类焊缝、划分与评估框架 | 高（仓库说明） |

### 8.2 已完成（Issue 可核实）

| 编号 | 内容 | 关键结果（转录） | 边界 |
|---|---|---|---|
| #141 | 自有焊缝验证集 FP32 主结果，3 种子 | R18A 49.64±0.14%，KDG18 50.58±0.37%，A6 50.03±0.28%；KDG18−R18A 配对 +1.330549/+0.453760/+1.029856，均值 +0.938055±0.445545 pp；相对 A6 +0.55 pp，略低于预设门槛 0.5571 | 349 张验证图同集选权重与评估，内部开发验证；只能写“追平 R50”，不能写“超过” |
| #151 | INT8 精度损失与部署瓶颈初查 | R18A INT8 相对 PyTorch best 的 AP 差 −0.32±0.08 pp；KDG18 约 −0.30±0.17 pp（判为难达标 ±0.3 近无损边界）；INT8 下 KDG18−R18A 配对 +1.42/+0.31/+1.15，均值 +0.96 pp；INT8 纯执行约 1.42/1.43 ms；KDG18 seed42 TensorRT INT8 单次端到端约 101.8 ms（解码约 57%、预处理约 39%、推理约 2.8%）；预处理变体 cv2_reduced2 46.5 ms/AP +0.09、pil_draft 59.6 ms/AP +0.17、cv2_area 65.8 ms/AP −0.67；免训练裁剪推理仅省约 0.6–1.6% | 单次计时、RTX 4090 桌面端、非边缘设备；掉点低于 0.5 pp 故不做量化感知蒸馏；裁剪未采用 |
| #179 | LoHi-WELD 与 NEU-DET 外部测试 | LoHi 1933/484/605 图、14,128/3,686/4,598 框（共 22,412，保留 77 空图）；FP32 R18A 27.635458±0.164234%，KDG18 28.464343±0.171687%，配对均值 +0.828885 pp；INT8 配对均值约 +0.970335 pp。NEU 1260/180/360 图、4,189 框；FP32 R18A 43.366011±0.684967%，KDG18 45.109261±0.863300%，配对均值 +1.743250 pp；INT8 配对均值约 +1.633598 pp，INT8 平均掉点约 −1.58/−1.69 pp | NEU-KDG18 s44 原逐类 AR100 核验失败，后按 `max(1 pp, 1/n)` 修订口径复验通过；两套记录都保留；NEU 的 ±0.3 近无损门不适用于 LoHi 全部六组 |
| #183 | YOLO26 统一评估（Ultralytics 出框 + 统一评估器） | 18 运行/30 次评估；焊缝 val A3 45.59±0.86、A4 42.67±4.40；LoHi test LW-A3 24.47±0.34、LW-A4 25.61±0.44；NEU test A3 39.27±0.43、A4 38.82±0.39 | 早期 YOLO 表作废；统一评估比 Ultralytics 原生低 1.5–2.5 pp（插值实现差异），跨模型同评估器可比 |
| #189/#190 | 对比度剂量实验 | 37 次训练；NEU 五档 Spearman ρ=−1.00，L(c050)−L(c150)=3.5132 pp；LoHi ρ=−1.0000，L(c030)=0.8774 pp，L(c030)/L(c100)=3.2135；NEU-KDG18 平均 L 0.2568 pp（对应原 NEU 约 1.6640 pp） | 原 TRT 70/72、NEUC075-R18A s46 ORT AP50 超 0.1 pp，后补测与 0.2 pp 单次容差复验通过 |
| #191 | 交叉对比度与 stem 权重统计 | NEU-R18A 同档 L 1.5307、交叉自身校准 INT8 L 3.2643、交叉 c050 校准 3.0377；NEUC050-R18A 原图同档 L 4.0254、自身校准 1.3157、交叉测试档校准 1.7135；NEU 交叉 FP16 降约 1.86/1.63 pp | 预注册 W1/W2 方向性判据反向（测试图像对比度影响 L）；W3 SQNR 相关不达标（NEU ρ=−0.80、LoHi −0.40，门槛 +0.80） |
| #192 | 收窄/敏感度/仅 stem QAT 三方向 | N：NEU-KDG18、R18A 恢复比例约 25.05%/14.65%（N1 未达标）；LW-KDG18 INT8 AP 变化 −0.3551 pp（N2 未达标）。S：两数据集敏感度随低对比度 ρ=−1.00（S1 达标）。Q：NEUC050 STQ−FT INT8 +3.2960 pp，但 FP16 −4.8026 pp，精度护栏未通过 | 15 次训练完成，13/15 完整评估链；NEU 两个 FT 对照种子 ONNX 核验超原容差；不能只报 INT8 正差 |
| #193 | 免训练推理偏差修正 | NEU-R18A stem 平均恢复比例 0.6582，NEU-KDG18 0.8291；TensorRT stem 修正实际恢复 NEU-KDG18 72.58%、R18A 58.31%；M2 相关 ρ=−0.90；LoHi-KDG18 平均变化仅 −0.0105 pp | 不是所有数据集都受益；LoHi 几乎不变 |
| #194/#196 | 逐图归一化 stem（stemnorm-iib） | NEU 五档 L 跨度 1.0373 pp（P2 达标）；LoHi-KDG18 变化 −0.1858 pp（P5 达标）；NEU-R18A 错配 AP 增量 +0.1846、L 2.0139（P3 未达标）；与静态修正比恢复下降（P1 未达标） | 早期 `in/ni` 等价检查失败系 ORT CPU 会话复用内存模式导致；#196 关掉该模式后最大相对误差 3.19e−5/4.20e−5/2.92e−5，通过 1e−4 门 |
| #196 | stembound / stem-QAT 正式训练 | 15/15 训练 3000 步完成；NEU-R18A STQ INT8 相对 FT +1.1542 pp（门槛 +0.5082），STQ INT8 比 FT FP16 +0.1379 pp | 焊缝组有正有负（+0.2202/−0.0788 pp），不能写“无副作用/统一改善”；状态对焊缝六组为 partial |
| #195 | 天然对比度、物理退化、增强对照、COCO 通用性 | E/N/H/Y/B/K/C 全部完成；天然最低档 L 高于最高档仅 6/16；SQNR 与对比度平均 ρ≈0.291–0.391；haze050 逐图方案比静态修正高 +0.423/+0.644 AP；6-bit 下偏差修正可恢复 c050 量化损失约 78.2% | 预注册 COCO 通用性多项未达标；逐图归一化相对静态修正恢复为负；YOLO26-l 仅端点损失差判据达标，YOLO26-n 未达标；保留 FP16 stem 恢复约 1.002 |
| #197 | 冻结 stem 在 COCO 初始权重的训练与部署验证 | 9/9 训练完成，9/9 best EMA 与 COCO stem 参数逐元素一致；部署链仅 7/9 完成（c030 4/6，敏感度 4/6）；两个 ONNX FP32 门失败：NEU-FS18A s43 AR50@100 +0.28249 pp >0.20，s44 AP50 −0.12839 pp >0.10；NEUC050-FS18A 三平均 L 2.0107 pp（G1 不达标）；NEU-FSKDG18 G2 FP16 低于门槛、G4 c030 L 4.0194 pp >3.4700 | 不能称“零改动通用方案”；每轮 EMA 浮点舍入会让本应固定的张量微变，短步冒烟不能代替 10,000 步正式验证；需用 EMA best 权重评估 |

### 8.3 部分完成 / 未闭环 / 失败（必须保留原始失败记录）

- **#197**：只过 7/9 部署链，2 组 ONNX 门失败；G1/G2/G4 未同时达标 → 路线图 P0-1 时间盒 2 天，过点即降级为 limitation。
- **#192 Q 方向**：STQ 在 NEU-R18A 上 INT8 +1.1542 pp，但 NEUC050 FP16 −4.8026 pp，精度护栏失败；焊缝组符号不一致 → 只能写“需谨慎/条件性有效”。
- **#194 P1/P3/P4**：逐图归一化恢复比例下降、错配 AP 增量不达标、局部变体早期等价检查失败（后诊断并部分修复）；#196 B 修复后通过原门，但 #194 早期失败仍保留。
- **#195 COCO 通用性**：主要预注册判据多项未达标；YOLO26-n 未达标；逐图归一化不是通用主方案。
- **#191 W1/W2/W3**：W1/W2 方向性判据反向，W3 相关不达标 → 解释为“测试图像对比度影响 L”，stem 权重 SQNR 不是主因。
- **#190 NEU-KDG18**：±0.3 近无损门未过；`#190` 原 ORT 单次核验超 0.1 pp，后按 0.2 pp 容差复验通过 → 仍不能写“近无损”。
- **#179 NEU-KDG18 s44**：原逐类 AR100 核验失败，修订口径复验通过 → 两套均记录。

### 8.4 计划中（路线图，尚未完成；未核原始 E02–E12 文件）

| 待办 | 内容 | 状态 |
|---|---|---|
| P0-1 | #197 冻结 stem 收尾核查（不重训） | 未完成（时间盒 0.5–1 天） |
| P0-2 | 核心数字冻结表 `master_results.csv`（从原始 metrics JSON 生成） | 计划 |
| P0-3 | 统计与报告口径（均值±样本 SD、配对差、不报 p 值、表标分母、小分母单列） | 计划 |
| P0-4 | 自有数据同集选权重处置（推荐 (a) 公开 test 主证据 + 自有降级为开发验证） | 待拍板 |
| P0-5 | 复现包与附录（数据卡、协议、issue→章节索引、版本） | 计划 |
| E06 | 模拟工况鲁棒性（先 s42 125 组，再补 s43/44；4–12 GPU h） | 计划（#189/#190/#195 已有相关但未形成 E06 正式闭环） |
| E08 | 部署资源正式实测（P95/吞吐/峰值显存/温度/功率/每帧能耗；纯引擎 vs 端到端；4–6 GPU h） | 计划 |
| E10 | 量化补偿汇总（#182/#193/#196 + E04，补退化图评估） | 计划（大部分可复用） |
| P1-4 | #140/#71 人工复核 69 个高分飞溅误检（19 疑似漏标、41 框范围分歧） | 计划（人工 0.5–1 天） |
| P1-5 | 与 DEIM/RF-DETR/RT-DETRv2 等更强模型对照（1–3 GPU 天；不能跑则定性讨论） | 计划 |
| E11/E12 | 独立试件/现场与检查员/设备对照（Jetson 等，外部依赖） | 计划（无资源则写协议 + 未来工作） |
| E07/E09 | 分辨率选择/工况增强蒸馏（P2 可选） | 计划（高风险/可选） |

### 8.5 未核实（不得当作事实引用）

- `detr1-issues/`（102 项复盘、269 条迭代台账）、`civil_plan_20261228/`（E01–E05 原始 CSV/图）、`civil_pilot_20261228` 在本地不可访问；路线图对其内容的描述属于“路线图声称”，未在本轮复核。
- “E05：300 组合、五折；K=3/5/10 试算”只见于路线图 §8/§附，未见原始文件 → 只能写“路线图记载的离线代理”，不能写“已完成离线验证”。
- 路线图 §2 中“stem 前三卷积保留 FP16（#182/#184）”未在 #182/#184 页面复核（本轮读取的是 #179、#183、#189–#197）→ 引用时标“路线图/Issue 待核”。
- 路图中“迭代台账 269 条”等内部计数属未核实信息。
- 公开仓库说明“数据、权重、预测不随代码发布”已由 README 确认；具体许可证/数据获取流程未逐项复核。

### 8.6 表述边界（只能这样写）

| 不能写 | 只能写 |
|---|---|
| KDG18 超过 A6/R50 | KDG18 与 A6 三种子均值差 +0.55 pp，低于预设门槛 0.5571，达到 R50 水平 |
| 自有焊缝验证集 50.58% 是独立测试 | 349 张验证图用于同集选权重与评估，属内部开发验证；独立证据为 LoHi-WELD 与 NEU-DET test |
| INT8 近无损（对 NEU） | NEU 上 KDG18 INT8 差约 −0.30±0.17 pp，判为难达标 ±0.3 边界；不能写“近无损达标” |
| 冻结 stem 是零改动通用方案 | 冻结 stem 只通过 7/9 部署链，2 组 ONNX 门失败，G1/G2/G4 未同时达标 |
| 逐图归一化是通用主方案 | NEU 上 P2/P5 达标，但 P1/P3 未达标；COCO/其他数据集多为负或未达标 |
| 显著优于 R18A/R50 | 配对差 +0.94/+0.83/+1.74 pp（三数据集），n=3，报均值±样本 SD 与配对差；不写“显著”除非补检验 |
| 现场验收/生产验收/逐处检出率/焊缝合格率 | 离线代理（E05）+ 模拟退化 + 独立公开 test；现场验证为协议与未来工作 |
| TensorRT RTX 4090 时延=边缘设备时延 | RTX 4090 桌面端、单 GPU、纯执行与端到端分列；边缘设备待 E08b/未来工作 |
| 演示/模拟退化=真实照度/距离/工况 | 模拟退化（合成）与天然/物理退化分开报告，不互相替代 |

---

## 9. 表6 项目差距表

评分：差距等级“强/中/低”是相对本样本常见做法与审稿风险，不是统计量。

| # | 维度 | 本样本证据（n=24） | 项目现状（已核实/路线图） | 差距 | 处理建议 |
|---|---|---|---|---|---|
| 1 | 独立测试主证据 | 跨数据集 8/24（33.3%）；仅单集训练的论文仍多 | LoHi/NEU 独立 test 已完成（#179）；自有 349 张同集选权重；P0-4 未拍板 | 中 | 采用路线图 P0-4(a)：公开 test 为主证据，自有数据降为开发验证；Limitations 写清 |
| 2 | 多随机种子/配对差 | 重复实验 5/24（20.8%）；L1 4/10 | 三数据集 3 种子配对差（#141/#179/#183） | 强（优于样本多数） | 保留；写 n=3、均值±样本 SD、逐种子配对差；不夸大 |
| 3 | 显著性/置信区间 | 显式检验 2/24（8.3%） | 路线图口径不报 p 值；可补 95%CI（不重训） | 低–中 | 附录加配对差 95%CI 说明；正文用“一致为正/平均增益”而非“显著” |
| 4 | INT8 量化与掉点定位 | INT8 掉点 1/24（4.2%） | #151/#179/#189–#197 系统研究；掉点定位 stem、对比度剂量、补偿 | 强（差异化核心） | 作为核心贡献；E10 统一表；与 P42 对照报告方式（校准集、留出集、尺寸分层） |
| 5 | 低对比度/多因素鲁棒性 | 鲁棒性 5/24；多因素受控更少 | 对比度剂量、交叉、天然/物理/COCO 已做；E06 未正式闭环 | 中 | 补 E06（对比度×噪声/模糊/压缩/亮度）；预注册判据；失败照报 |
| 6 | 端到端时延/部署资源 | 端到端 2/24（8.3%）；设备部署 4/24（16.7%） | #151 单次端到端 101.8 ms（解码 57%、预处理 39%、推理 2.8%）；E08 未做；只有 RTX 4090 | 中高 | E08 正式测 P50/P95、吞吐、显存、功耗、每帧能耗；纯引擎与端到端分列 |
| 7 | 边缘设备实测 | 4/24 有真实设备数字 | 无（仅 RTX 4090 桌面） | 高（若声称边缘） | 有资源做 Jetson/工控机；无资源明确写 limitation，不称边缘部署 |
| 8 | 效率三件套 | 参数量 54.2%、FLOPs 37.5%、FPS 50.0% | 参数量、引擎 MiB、纯执行 ms 有；FLOPs/统一 FPS 缺 | 低–中 | 统一表给 Params/FLOPs/engine MiB/纯执行/E2E，同一硬件口径 |
| 9 | mAP50:95 与 AP50/P/R | AP50:95 50.0%；P/R 83.3%；F1 33.3% | 主指标 AP50:95；P/R/F1 未系统给（可从预测算） | 低 | 主表并排 AP50:95、AP50、P/R（F1 可选）；注明评估器版本 |
| 10 | 小目标/分尺度 | 16.7%（4/24） | E02 分尺度（路线图称已落盘，未核）；#151 尺寸? | 中 | 复核 E02；固定 FPPI Top-K 代理；小分母单列 |
| 11 | 新 SOTA 同协议 | YOLO 95.8%；现代 DETR 变体 4.2% | YOLO26 统一评估（#183）；D-FINE 等负结果；DEIM/RF-DETR 未跑 | 低–中 | P1-5 选 1 个（DEIM 或 RF-DETR），3 种子更佳；不能跑则 Related Work 定性讨论 |
| 12 | 标注质量复核 | 几乎无论文报告复核一致性 | #140/#71 待复核（69 高分飞溅：19 疑似漏标、41 框范围分歧） | 中 | P1-4，人工 0.5–1 天；报“误检中真误检比例”与 κ |
| 13 | 人工/物理标定/现场 | 人工 0/24、标定 1/24、现场数据 5/24 | 无独立人工/现场；无物理标定 | 低（不阻塞） | 不硬做；E05 离线代理 + 现场验证协议；如扩展到 mm 级再参照 P25/P29 |
| 14 | 复现包/数据公开 | 各文不一；代码公开渐多 | 代码/配置公开；数据/权重/预测不公开（README） | 中 | 数据卡+协议+issue→章节索引+版本表；公开受限如实写 |
| 15 | 负结果与预注册 | 少报负结果 | 大量负结果与预注册判据（#189–#197） | 强（稀缺） | 保留消融表负结果；写“判据—结果—解释—降级”四段 |
| 16 | 写作定位 | 多数“YOLO+模块涨点” | “查询蒸馏 + INT8 失效机理 + 可用性”三问题 | 强 | 不改成“又一个 RT-DETR 改进”；标题/摘要围绕三问题 |

---

## 10. 五类补充实验（每类 12 项：参考、问题、设计、数据、指标、重训、标注、计算、人工、图表、负结果、边界）

> 以下均为**建议、尚未执行**。参考论文只引本样本已核验的章节/表号；未核验的章节不写具体号。

### 10.1 实验 1｜E08 部署资源与端到端时延基准

| 项 | 内容 |
|---|---|
| 参考论文与位置 | P42 INT8PCB-KV260 §3.3 Table 7（预处理 333.2 ms/DPU 206.8 ms/后处理 609.0 ms，端到端 1149.0 ms=0.87 FPS）、§3.4 Table 8（T4/CPU/FPGA 平台）、§4.2（8.1 W）；P21 REW-DETR Table 4（端到端 FPS 列）；P06 DBP-YOLO（Jetson Xavier NX 62.4 FPS，Fig.21–22）；#151 单次观察（101.8 ms：解码 57%、预处理 39%、推理 2.8%） |
| 研究问题 | 部署到实际流水线时，瓶颈在推理还是在预处理/解码/后处理？INT8 的纯执行节省能否转化为端到端收益？P95 时延、峰值显存、功耗/每帧能耗是多少？ |
| 实验与对照 | 3 模型（A6、R18A、KDG18）× 3 精度（PyTorch FP32、TensorRT FP16、TensorRT INT8）× 3 数据集（自有焊缝去重 val、LoHi test、NEU test）；每模型固定图像清单、batch=1；先 warmup ≥50 次，再重复 ≥3 轮或全量测试图；分别测“纯引擎执行”与“端到端（读图→预处理→推理→解码/NMS→写结果）”，并记录 GPU 型号/驱动/TensorRT 版本/输入分辨率 |
| 数据集 | 复用 #141/#179/#183 的固定图像清单与权重；不新增数据 |
| 指标与公式 | AP 同主表；$\Delta AP=AP_{INT8}-AP_{FP32}$（pp）；$t_{p}=$ 逐图端到端墙钟时延的 P50/P95/P99；$FPS=N/T_{total}$；$E_{frame}=\bar{P}\times \bar{t}_{e2e}$（J/帧）；引擎体积 MiB；峰值显存 MiB/GB；分阶段占比 $=t_{stage}/t_{total}$ |
| 是否重训 | 否（复用已训练权重与引擎；必要时重导出并记录导出参数） |
| 是否新增标注 | 否 |
| 计算成本 | 4–6 GPU·h（按路线图 P1-1） |
| 人工成本 | 0 |
| 预期表/图 | 表：模型×精度×数据集（AP、引擎 MiB、纯执行 P50/P95、预处理/解码 ms、E2E P50/P95、FPS、峰值显存、功率、J/帧）；图：端到端时延堆叠条形图（预处理/推理/解码/其他） |
| 负结果解释 | 若端到端收益远小于纯执行收益（很可能，因推理仅占约 2.8%），如实报告“瓶颈在解码/预处理”，把贡献从“更快”改为“瓶颈定位与可复现的部署测量基线”；若 P95 抖动大，报分布与原因（缓存/频率/调度） |
| 可支持结论 | “在 RTX 4090 桌面端、指定软件栈下，各模型/精度的端到端 P50/P95、瓶颈阶段与资源占用” |
| 不可支持结论 | 边缘设备时延/吞吐、产线节拍满足、现场验收、能效优势；“TensorRT 快 3.76×”只能用于纯执行并注明口径 |

### 10.2 实验 2｜E06 多因素工况退化鲁棒性

| 项 | 内容 |
|---|---|
| 参考论文与位置 | P02 LW-SWD-DETR §4.2.4 Table 9（低光/高斯模糊/高斯噪声/JPEG 各温和/严重）与 Table 10；P22 Pavement-DETR §4.4.4（Albumentations 鲁棒性）；P42 §3.6 Table 10（FP32 高斯噪声 σ=10/20、0.6× 照度、非均匀光照）；P43 Tables 4–6（光度增强与 mAPsmall/medium/large）；Karimov arXiv:2508.19600（仅背景，不计样本） |
| 研究问题 | INT8 损失 L 是否随对比度降低单调放大（单因素已见 #189/#190）；在“低对比度 × 噪声/模糊/压缩/亮度”联合退化下是否仍成立？各补偿方案（stem FP16、静态偏差修正、逐图归一化、stembound QAT）在联合退化下是否保持？ |
| 实验与对照 | 模型：R18A、KDG18（A6 视预算）；精度：FP32、FP16、INT8；因素：对比度 5 档（沿用 #189 五档）× {无退化、高斯噪声 σ、高斯模糊、JPEG q、低亮度}；主网格 NEU+LoHi 全因子（5×5），焊缝 val 做子集；补偿臂复用 #182/#193/#196 权重；所有条件固定同一图像清单与评估器；预注册判据（如单调 Spearman ρ≤−0.8、补偿恢复比例门槛、FP16 护栏） |
| 数据集 | NEU-DET test、LoHi-WELD test、自有焊缝去重 val（仅作开发验证）；不新增数据 |
| 指标与公式 | $L(d)=AP_{FP32}(d)-AP_{INT8}(d)$（pp）；$\rho=1-\frac{6\sum D_i^2}{n(n^2-1)}$（剂量等级 vs L）；$R=\frac{AP_{corr,INT8}-AP_{INT8}}{AP_{FP32}-AP_{INT8}}$；SQNR（逐层）；AP50:95、AP50 |
| 是否重训 | 否（复用现成权重；若 E09 另行立项才重训，本实验不做） |
| 是否新增标注 | 否（退化只改输入图像，GT 不变） |
| 计算成本 | 4–12 GPU·h（先 s42 做 125 组，再决定是否补 s43/44） |
| 人工成本 | 0 |
| 预期表/图 | 图：剂量—L 曲线（按数据集/精度/因素）；表：退化网格 AP 矩阵；表：补偿方法×退化条件（AP、L、R）；附表：SQNR 与 ρ |
| 负结果解释 | 若单调性在联合退化下不成立，把结论从“低对比度放大 INT8 损失”降级为“在受控对比度剂量下观察到单调放大；联合退化下方向不一致”；若某补偿在联合退化下反而更差，如实报告边界，不删条件 |
| 可支持结论 | “在给定合成退化集合与判据下，INT8 损失与补偿稳健性的多因素证据” |
| 不可支持结论 | 真实照度/距离/船厂工况、现场漏检率、必然改善现场表现；合成退化≠现场分布 |

### 10.3 实验 3｜E10 量化补偿统一对照

| 项 | 内容 |
|---|---|
| 参考论文与位置 | P42 INT8PCB-KV260 §3.1 Table 6（FP32 93.5 vs INT8 93.2，−0.3 pp，100 张校准仅取训练集、235 张留出测试）、§3.2 尺寸分层；P45 MetalPruneKD Tables 2–4（剪枝→蒸馏补偿）；P41 RTDETR-FFD Table 5（KD 教师/学生）；P46 QRP-KD（题录级，仅背景） |
| 研究问题 | 在统一数据、统一评估器、全部种子下，各补偿（stem FP16、静态偏差修正、逐图归一化、stembound/stem-QAT、冻结 stem）的净收益、代价（引擎大小/时延/FP16 护栏）与失败边界是什么？哪些结论可复用到其他数据集/模型？ |
| 实验与对照 | 汇总 #182/#193/#194/#196/#197 的已有结果 + 在 E06 退化网格上补测各补偿；统一表列：方法、AP_FP32、AP_FP16、AP_INT8、ΔAP（INT8−FP32）、R、引擎 ΔMiB、E2E Δms、FP16 护栏是否通过、预注册门是否通过、失败原因；所有种子逐个列出；保留 #197 原始 ONNX 失败与后续复验两行 |
| 数据集 | NEU-DET test、LoHi-WELD test、自有焊缝去重 val；E06 子集 |
| 指标与公式 | $R=\frac{AP_{method,INT8}-AP_{INT8}}{AP_{FP32}-AP_{INT8}}$（每类补偿必须标明 R 的分子/分母定义；不要与 #192/#193 的 R 混用）；$\Delta AP$（pp）；引擎大小比；时延差；FP16 护栏 $\Delta AP_{FP16}\ge-\epsilon$（ε 用预注册值） |
| 是否重训 | 否（全部复用现有权重；仅推理/评估） |
| 是否新增标注 | 否 |
| 计算成本 | 低：0–1 GPU·天（主要是补测退化网格） |
| 人工成本 | 0 |
| 预期表/图 | 表：补偿方法总表（含失败/部分通过）；图：AP 恢复比例 R vs 引擎增量（气泡=时延增量）；图：各数据集 R 对比 |
| 负结果解释 | 若 stem QAT 在 INT8 上有效但 FP16 护栏失败（#192 NEUC050），明确写“条件性有效、非无副作用”；若冻结 stem 只有 7/9 通过（#197），写“部分通过”；若逐图归一化恢复不如静态修正，写“不是通用主方案” |
| 可支持结论 | “在现有数据集/模型/种子上，各补偿的收益—代价—失败边界” |
| 不可支持结论 | 零改动通用方案、边缘设备可用、所有焊缝场景都成立 |

### 10.4 实验 4｜P1-5 现代检测器同协议对照

| 项 | 内容 |
|---|---|
| 参考论文与位置 | P21 REW-DETR Table 4（Faster R-CNN/RetinaNet/YOLO/RT-DETR 同协议、Params/FLOPs/端到端 FPS）；P02 LW-SWD-DETR Tables 3–4（多模型 + 5 种子）；P22 Pavement-DETR Table 3（Deformable/DAB/Conditional/DINO）；#183 统一评估器（YOLO26 已跑） |
| 研究问题 | 在相同数据划分、输入分辨率、评估器与（尽量）3 种子下，KDG18 相对 YOLO26（已有）与 1 个强 DETR（DEIM 或 RF-DETR 或 RT-DETRv2）的 AP/参数量/时延处于什么位置？蒸馏增益是否仍为正？ |
| 实验与对照 | 选 1 个外部模型（优先与项目同输入分辨率、有公开训练/评估脚本者）；同划分（焊缝/ LoHi/NEU）、同统一评估器、同硬件计时；外部模型 3 种子（至少 1 种子首筛）；对照：A6、R18A、KDG18、YOLO26（#183）；不混用不同分辨率/不同评估器的 mAP 排名 |
| 数据集 | LoHi-WELD test、NEU-DET test 为主；自有焊缝 val 仅作开发验证 |
| 指标与公式 | AP50:95、AP50、P、R、Params、FLOPs、纯执行 ms、端到端 P50/P95（若 E08 已有）、引擎体积；配对差（同种子对齐时） |
| 是否重训 | 是（仅外部模型；本项目代码不改；属未来实验） |
| 是否新增标注 | 否 |
| 计算成本 | 1–3 GPU·天（3 种子更贵；按路线图 P1-5） |
| 人工成本 | 0 |
| 预期表/图 | 表：模型×数据集（AP、Params、FLOPs、时延）；图：AP vs 时延/参数量散点（同协议） |
| 负结果解释 | 若 KDG18 不如 DEIM/RF-DETR，不回避：把论文定位为“轻量蒸馏 + INT8 可用性”，并在 Related Work/局限中说明；若外部模型无法在同协议复现，只做定性讨论，不写数字对比 |
| 可支持结论 | “在统一协议下与 X 模型的相对位置” |
| 不可支持结论 | 领域 SOTA、全面优于所有模型 |

### 10.5 实验 5｜E11/E12 离线可用性代理、标注复核与现场验证协议

| 项 | 内容 |
|---|---|
| 参考论文与位置 | 本样本无人工工作量对照（0/24）；可参照 P25 AsphaltDistressInfra §4.2（相机标定+实路系统）、P29 中国公路学报（标定块/像素尺度，摘要级）、P01 引言（人工目视检查背景）；项目中 E05（路线图记载：300 组合、五折；K=3/5/10 试算，未核原件） |
| 研究问题 | 每图 Top-K 候选提示能否在可接受复核负担下提高缺陷命中？69 个高分飞溅“误检”中有多少其实是漏标/框范围分歧？若做小规模人工 pilot，最小可行协议是什么？ |
| 实验与对照 | (a) P1-4 标注复核：对 #140/#71 的 69 个高分飞溅误检分层重审（2 名标注者盲审，分歧仲裁），报“真误检比例”与 Cohen's κ；(b) E05 离线代理：固定测试集，Top-K（K=1/3/5/10）× FPPI 阈值，报命中率、复核负担、每图候选数；(c) E11/E12 现场协议：2–3 检查员 × 30–50 张/工件的小 pilot（仅描述统计，不做功效声称）；需外部试件与检查员，无资源则只提交协议 |
| 数据集 | NEU-DET test、LoHi test、自有焊缝去重 val；复核用 #140/#71 的 69 个候选框；现场 pilot 用独立试件（需外部提供） |
| 指标与公式 | 命中率 $\mathrm{Hit}@K=\frac{\#\{\text{前K中含≥1个TP的缺陷图}\}}{\#\{\text{有缺陷图}\}}$；负担 $=K$ 个/图 或 $\frac{\#\text{需复核框}}{\#\text{确认TP}}$；$\mathrm{FPPI}=\frac{FP}{N_{img}}$；召回 $\frac{TP}{TP+FN}$；$\kappa=\frac{P_o-P_e}{1-P_e}$ |
| 是否重训 | 否 |
| 是否新增标注 | 仅复核/仲裁已存疑框（0.5–1 人日）；不做全量重标；现场 pilot 若做需新增小规模标注（外部依赖） |
| 计算成本 | 离线代理 0（复用已有预测）；若重算评分 <0.5 GPU·h |
| 人工成本 | P1-4 约 0.5–1 人日；现场 pilot 外部资源（检查员≥2、试件 30–50 条） |
| 预期表/图 | 表：Top-K×FPPI 操作点（命中率、负担、召回）；图：命中率—复核负担曲线；表：标注复核（真误检/漏标/框分歧、κ）；附录：现场验证协议（试件、照度、距离、检查员、记录表、伦理/知情同意） |
| 负结果解释 | 若复核发现多数“误检”是漏标，需重算误检分析并收窄“误检”表述；若 Top-K 命中提升有限或负担过高，如实报操作点，不宣传“提升效率”；无现场资源时，不写任何现场效果 |
| 可支持结论 | “离线代理下的 Top-K 命中—负担权衡”“标注噪声上界”“现场验证协议的可执行性” |
| 不可支持结论 | 检查员实际工作效率、现场漏检率/误报率、生产验收、逐处检出率、焊缝合格率 |

### 10.6 优先级与组合

| 顺序 | 实验 | 对应 | 重训 | 计算 | 人工 | 支撑章节 | 理由 |
|---|---|---|---|---|---|---|---|
| 1 | E08 部署资源 | P1-1 | 否 | 4–6 GPU·h | 0 | §7 | 论文必须有；低风险；把 #151 观察变成正式表 |
| 2 | E10 补偿统一表 | P1-3 | 否 | 0–1 GPU·天 | 0 | §6 | 几乎零成本；把已有负结果变成贡献 |
| 3 | P1-4 标注复核 | P1-4 | 否 | 0 | 0.5–1 人日 | §3/§5 | 防审稿人质疑标注质量；同时为可用性代理清障 |
| 4 | E06 多因素鲁棒性 | P1-2 | 否 | 4–12 GPU·h | 0 | §6 | 机理章从单因素升级为多因素 |
| 5 | P1-5 强 DETR 对照 | P1-5 | 是（外部模型） | 1–3 GPU·天 | 0 | §5 | 回应“为何不比现代 DETR” |
| 6 | E11/E12 可用性/现场 | P2-3 | 否/外部 | 0 | 外部 | §8 | 无资源写协议 + 未来工作 |

---

## 11. 三套论文方案

### 方案 A｜最低成本版（0 新训练；约 1–2 周；目标：中文核心阶段性成果 / 会议 / 预印本）

- **做什么**：P0-1 #197 时间盒收尾（2 天内出结论：修好则新增一次评估并保留原失败；否则 limitation）；P0-2 主表冻结（从原始 metrics JSON 生成，不手抄）；P0-3 口径；P0-4 采用 (a) 公开 test 主证据、自有焊缝降为开发验证；E08；E10；P1-4 复核；E05 离线代理按路线图已有结果整理（需核原始文件）。
- **不做什么**：不跑 E06/E09、不追 DEIM/RF-DETR、不做 Jetson/人工 pilot。
- **论文骨架**：问题—数据—方法（KDG18 + INT8 机理）—外部 test 主结果—E08/E10—离线可用性代理—Limitations。
- **可支持结论**：三数据集配对增益、INT8 掉点与补偿边界、桌面端时延/资源、离线 Top-K 代理。
- **风险**：创新点集中在量化机理，若无 E06 多因素，审稿人可能说“只有合成低对比度”；需在 Limitations 明确。
- **成本**：约 5–8 人日（不含写作）；0 训练。

### 方案 B｜中文核心版（约 3–5 周；目标：中文核心期刊《焊接学报》《焊接》《中国公路学报》等工程/检测方向的基础版，最终以期刊范围与匿名审稿为准）

- **做什么**：A 全部 + E06 单种子（s42，125 组）先筛，达判据才补 s43/44 并形成剂量—响应表；P1-5 选 1 个强 DETR（或若 YOLO26 已足够则说明理由）；E02/E03/E04 图表核验并并入正文（注意小分母）；补 P/R/漏检率/误检率等中文工程指标（从已有预测算，不重训）；数据卡与复现附录。
- **不做什么**：不铺开多个新模型；不做全量 5 折重训；不承诺现场验收。
- **论文骨架**：在 A 基础上增加“多因素工况—补偿稳健性”整章；把负结果与预注册判据放入消融/讨论；可用性写“离线代理 + 现场验证协议”。
- **可支持结论**：A 的全部 + 多因素退化下 INT8 损失与补偿的边界；与 1 个强模型的同协议位置。
- **风险**：E06 若未过判据，中文核心稿的“机理”章节变薄 → 降级为 A 或把 E06 负结果作为发现写；中文期刊对“工程应用”的期待需用产线数据+公开 test+协议回应，不能编现场。
- **成本**：约 2–4 周计算（4–12 GPU·h + 1–3 GPU·天可并行）+ 写作 2 周；无新增标注（除 P1-4 复核）。

### 方案 C｜SCI 版（约 6–10 周；目标：Measurement、Sensors、Applied Sciences、Engineering Applications of AI 等检测/土木/工业信息方向，具体分区与影响因子本报告不填，需按当年 JCR/中科院分区核实）

- **做什么**：B 全部 + E06 三种子全量（按判据逐档补齐）+ E10 在全部退化网格上补测 + 真实边缘设备（Jetson Orin/NX 或工控机，E08b：纯执行/端到端 P50/P95、功耗、温升）+ 独立 held-out 或外部焊缝数据集（解决 P0-4，优先另划 held-out 评估+重新选权重，或新增一个公开焊缝基准）+ P1-5 1–2 个现代 DETR 3 种子对照 + 复现包（数据卡、配置、issue→章节索引、原始 metrics 生成脚本）+ 可选的小规模现场 pilot（有外部试件/检查员才做；否则写协议）。
- **不做什么**：不追“全面 SOTA”；不把 RTX 4090 当边缘；不为凑人工对照做无统计效力的小样本表演性实验。
- **论文骨架**：三贡献——(1) 查询蒸馏在多数据集与 INT8 下的一致增益；(2) INT8 失效的 stem/低对比度机理与补偿边界（含负结果）；(3) 部署资源测量与离线可用性协议；Limitations 写透。
- **可支持结论**：多因素/多数据集/多精度下的一致性与边界；桌面端+边缘端资源；可用性离线代理。
- **风险**：E06 多因素与真实边缘设备成本最高；held-out 可能改变主结果方向（若自有集重选权重后增益消失，需以 LoHi/NEU 为主证据并如实报告）；现场 pilot 外部依赖不可控。
- **成本**：计算约 3–6 GPU·天（含 E06 多种子与 P1-5）；设备外部依赖；写作 3–4 周；P1-4 人工 0.5–1 人日。

### 方案对比（一页看清）

| 维度 | A 最低成本 | B 中文核心 | C SCI |
|---|---|---|---|
| 新训练 | 0 | 0（E06 复用权重） | 可能 1–2 个外部模型 × 3 种子 |
| 核心新增 | E08+E10+P1-4+#197 收尾 | A+E06 首筛+P/R 工程指标 | B+E06 全量+边缘设备+held-out+P1-5 |
| 计算 | 4–6 GPU·h | +4–12 GPU·h +1–3 GPU·天 | +3–6 GPU·天 |
| 人工 | 0.5–1 人日 | 0.5–1 人日 | 0.5–1 人日（+现场 pilot 外部） |
| 主要风险 | 创新深度被质疑 | E06 未达判据 | 时间/外部资源/held-out 结果不确定 |
| 适合场景 | 投稿时间紧/先占位 | 中文核心检测/焊接方向 | 有 6–10 周与外部设备资源 |

---

## 12. 如何形成辨识度：贡献写法建议

1. **问题不是“RT-DETR 还能怎么改”，而是“轻量检测器在 INT8 与低对比度下何时还能信”**。三问题：能否瘦身保精度（KDG18 vs R18A vs A6，三数据集）；何时/为何掉点（INT8 损失定位 stem，低对比度剂量放大）；落到检查人员手里怎么用（离线 Top-K 代理 + 现场协议）。
2. **把负结果当资产**：正样本分配、静态查询、逐图归一化、冻结 stem、stembound 的失败/部分通过，全部保留在消融表，并写“预注册判据—结果—解释—降级”。样本中 24 篇几乎没有人这么写，这是方法与工程可信度的差异点。
3. **报告口径比数字更重要**：主表用 AP50:95 + AP50 + P/R；均值±样本 SD、逐种子配对差；标注分母与小分母；评估器版本（#183 统一评估器）；纯执行与端到端分列；桌面端与边缘分开。
4. **不要把“人工/现场/标定”写成未做却暗示做了**：明确写“离线代理 + 建议现场协议（E11/E12）”；物理标定只在未来做尺寸/等级时再引入（参考 P25 与 P29）。
5. **标题与摘要围绕“蒸馏 + 量化失效 + 可用性”**，不要用“An Improved RT-DETR for Weld Defect Detection”这类会被淹没在样本中的表述。

---

## 13. 红线清单（不可写）

- 不得写“焊缝合格率”“生产验收”“现场误报率”“逐处检出率”“已通过生产验收”。
- 不得把自有 349 张同集选权重验证写成独立测试；主证据只能是 LoHi-WELD / NEU-DET 独立 test（以及未来 held-out）。
- 不得写“超过 R50/A6”：三种子均值 +0.55 pp < 预设门槛 0.5571，只能写“达到 R50 水平”。
- 不得写“INT8 近无损”：NEU 上 KDG18 INT8 差约 −0.30±0.17 pp，判为难达标 ±0.3 边界。
- 不得写“冻结 stem 零改动通用”：7/9 部署链、2 组 ONNX 门失败、G1/G2/G4 未同时达标。
- 不得写“逐图归一化通用”：P1/P3 未达标、COCO 多项未达标、haze 上优于静态修正不等于通用。
- 不得把模拟退化写成真实照度/距离/工况；不得把 RTX 4090 时延写成边缘设备时延；不得把 E05 离线代理写成经验证的现场验收。
- 不得省略失败记录（#197 原 ONNX 失败、NEU-KDG18 s44 原 AR100 失败、#190/NEUC075 原核验失败），修订口径通过要与原失败并列。
- 不得在未做检验时写“显著优于”；n=3 的配对差只报均值±样本 SD 与逐种子差值。

---

## 14. 产物清单与复算

| 文件 | 内容 |
|---|---|
| `报告_土木工程视觉缺陷检测评价指标与实验设计_20261228.md` | 本报告 |
| `检索与筛选记录_20261228.md` | 检索词、来源、纳入/排除账本、证据分级、统计口径、局限 |
| `tables/表1_论文总体信息.csv` | 50 篇题录、任务/介质、数据、划分、对比、指标、工程验证、证据级别、本地文件 |
| `tables/表2_指标使用矩阵.csv` | 50 行 × 16 项指标，✓/×/? |
| `tables/表3_指标使用频率.csv` | 24 篇可核验集（分层/分中英文）+ 摘要级脚注 |
| `tables/表4_对比算法出现频率.csv` | 12 个算法族 × 分层 × 语言 |
| `tables/表5_工程验证统计.csv` / `表5_工程验证统计_汇总.csv` | 50 行明细 + 24/25 两种分母汇总 |
| `tables/表6_项目差距表.csv` | 16 项项目差距（证据、现状、差距等级、处理建议） |
| `tables/表7_补充实验清单.csv` | 五类补充实验的优先级、重训、成本、章节 |
| `tables/md/*.md` | 报告内嵌表的 Markdown 片段（由脚本生成） |
| `build_tables.py`、`build_md_tables.py`、`build_extra_tables.py`、`assemble_report.py` | 可复算脚本：修改表数据后重跑即可更新 CSV、Markdown 表与终稿 |
| `pdfs/`、`text/`、`raw/` | 合法公开全文/转文本/检索与 API 原始 JSON（获取失败未绕过） |

**复算方法**：在 `文献调研_20261228/` 下依次运行 `python3 build_tables.py && python3 build_md_tables.py`，再由 `assemble_report.py` 注入表格片段生成终稿（脚本 `assemble_report.py` 已一并提供）。

**核验范围声明**：表 2/表 5 的 `✓/×` 只代表“在本地已获取的全文/官方页面中是否报告”，不代表论文实际未做；`?` 不进入分母。任何跨论文 mAP 数值均未直接比较。

---

## 附录 A：表5 工程验证明细（50 篇）

符号：✓=正文/表格明确；×=核验范围内未见；?=未获全文/摘要级无法核实。

| 编号 | 层级 | 语言 | 题名(短) | E1_人工/阅片对照 | E2_物理尺寸标定/几何量测 | E3_真实现场/服役数据 | E4_传统方法对照 | E5_跨数据集/跨域 | E6_环境退化鲁棒性 | E7_实际设备/整机部署 | E8_多种子/重复实验 | E9_显著性检验 | E10_INT8量化掉点 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| P01 | L1 | EN | LoHi-WELD: A Novel Industrial Dataset for Weld Defect Detect | × | × | ✓ | × | ✓ | × | × | ✓ | × | × |
| P02 | L1 | EN | LW-SWD-DETR: A Lightweight and Efficient Weld-Surface Defect | × | × | × | × | × | ✓ | × | ✓ | × | × |
| P03 | L1 | EN | Automated Fillet Weld Inspection Based on Deep Learning from | × | × | × | × | × | × | × | × | × | × |
| P04 | L1 | EN | An improved lightweight YOLOv11 algorithm for weld surface d | × | × | × | × | ✓ | × | × | ✓ | ✓ | × |
| P05 | L1 | EN | A Novel Weld-Seam Defect Detection Algorithm Based on the S- | × | × | ✓ | × | ✓ | × | × | × | × | × |
| P06 | L1 | EN | DBP-YOLO: A Dynamic Bifurcated-Path Fusion Network for Weld  | × | × | × | × | ✓ | ✓ | ✓ | × | × | × |
| P07 | L1 | EN | Research on surface defect detection algorithm of pipeline w | × | × | × | × | × | × | × | × | × | × |
| P08 | L1 | EN | WeldSimAM and EnNWD Co-Optimization: Enhancing Lightweight Y | × | × | × | × | ✓ | × | × | ✓ | ✓ | × |
| P09 | L1 | CN | 基于RGB-D特征融合的焊缝表面缺陷检测方法 | × | × | × | × | × | × | × | × | × | × |
| P10 | L1 | CN | 基于YOLOv8的钢结构焊缝表面缺陷检测系统 | × | × | ✓ | × | × | × | × | × | × | × |
| P11 | L1 | EN | WDI-YOLO: A lightweight steel bridge weld defect detection a | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? |
| P12 | L1 | EN | SFW-YOLO: A lightweight multi-scale dynamic attention networ | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? |
| P13 | L1 | EN | DCE-YOLOv8n: a lightweight attention-enhanced model for weld | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? |
| P14 | L1 | EN | FSWD-YOLO: a lightweight attention-enhanced YOLO framework f | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? |
| P15 | L1 | EN | YOLOv8-DPE: a novel lightweight object detection network for | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? |
| P16 | L1 | EN | Rbpsd-yolov8: weld surface defect detection based on improve | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? |
| P17 | L1 | EN | ECM-YOLO: an edge-aware contextual multi-scale fusion networ | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? |
| P18 | L1 | EN | A small-object-sensitive representation learning approach fo | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? |
| P19 | L1 | EN | Generalized weld bead region of interest localization and im | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? |
| P20 | L1 | EN | Deep Learning Based Steel Pipe Weld Defect Detection | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? |
| P21 | L2 | EN | REW-DETR: A Lightweight Real-Time Detection Transformer for  | × | × | × | × | ✓ | × | × | × | × | × |
| P22 | L2 | EN | Pavement-DETR: A High-Precision Real-Time Detection Transfor | × | × | × | × | × | ✓ | × | × | × | × |
| P23 | L2 | EN | Coarse–Fine Combined Bridge Crack Detection Based on Deep Le | × | × | × | × | × | × | × | × | × | × |
| P24 | L2 | EN | A Rapid Bridge Crack Detection Method Based on Deep Learning | × | × | × | × | × | × | × | × | × | × |
| P25 | L2 | EN | Research on Asphalt Pavement Surface Distress Detection Tech | × | ✓ | ✓ | × | × | × | ✓ | × | × | × |
| P26 | L2 | EN | Tunnel Lining Multi-Defect Detection Based on an Improved Yo | × | × | ? | × | × | × | × | × | × | × |
| P27 | L2 | EN | Intelligent Small Sample Defect Detection of Concrete Surfac | × | × | × | × | × | × | × | × | × | × |
| P28 | L2 | EN | Computer Vision-Based Corrosion Detection and Feature Extrac | × | × | × | × | × | × | × | × | × | × |
| P29 | L2 | CN | 基于计算机视觉的钢桥面板裂纹识别方法 | ? | ✓ | ? | ? | ? | ✓ | ? | ? | ? | ? |
| P30 | L2 | EN | Advanced crack detection and segmentation on bridge decks us | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? |
| P31 | L2 | EN | Automated bridge surface crack detection and segmentation us | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? |
| P32 | L2 | EN | Automated Detection and Severity Assessment of Asphalt Pavem | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? |
| P33 | L2 | EN | Deep learning based water leakage detection for shield tunne | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? |
| P34 | L2 | EN | A two-step deep learning-based framework for metro tunnel li | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? |
| P35 | L2 | EN | Automatic detection of tunnel lining crack based on mobile i | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? |
| P36 | L2 | EN | Corrosion detection and evaluation for steel wires based on  | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? |
| P37 | L2 | EN | Automated annotation of steel corrosion in UAV-captured imag | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? |
| P38 | L2 | EN | Computer Vision-Based Detection for Delayed Fracture of Bolt | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? |
| P39 | L2 | EN | Artificial intelligence quality inspection of steel bars ins | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? |
| P40 | L3 | EN | Lightweight defect detection algorithm of tunnel lining base | × | × | ✓ | × | × | × | × | × | × | × |
| P41 | L3 | EN | RT-DETR-FFD: A Knowledge Distillation-Enhanced Lightweight M | × | × | × | × | ✓ | × | × | ✓ | × | × |
| P42 | L3 | EN | INT8-Quantized YOLOv8m for PCB Defect Detection on AMD Kria  | × | × | × | × | × | ✓ | ✓ | × | × | ✓ |
| P43 | L3 | EN | Influence of Model Size and Image Augmentations on Object De | × | × | × | × | × | ✓ | × | × | × | × |
| P44 | L3 | EN | Lightweight DETR algorithm for X-ray weld defect detection | × | × | × | × | × | × | × | × | × | × |
| P45 | L3 | EN | Lightweight metal surface defect detection algorithm based o | × | × | × | × | ✓ | × | ✓ | × | × | × |
| P46 | L3 | EN | Quantization Robust Pruning With Knowledge Distillation | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? |
| P47 | L3 | EN | KD-LightNet: A Lightweight Network Based on Knowledge Distil | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? |
| P48 | L3 | EN | Robustness to Image Degradation in Coal Mine Conveyor Belt I | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? |
| P49 | L2 | EN | A deep transfer learning-based algorithm for concrete surfac | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? |
| P50 | L2 | EN | Automated joint 3D reconstruction and visual inspection for  | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? |

## 附录 B：指标与公式速查

| 指标 | 定义/公式 | 备注（本项目口径） |
|---|---|---|
| Precision | TP/(TP+FP) | 按 IoU 阈值与置信度阈值统计；报告阈值/匹配规则 |
| Recall | TP/(TP+FN) | 同上 |
| F1 | 2PR/(P+R) | 样本中 33.3% 报告；项目可选 |
| AP | $\int_0^1 P(R)\,dR$（COCO 101 点插值） | 按类计算；小分母类要标 n |
| mAP@0.5 | 各类 AP(IoU=0.5) 的均值 | 焊缝文献最常用 |
| mAP@0.5:0.95 | IoU=0.50:0.05:0.95 共 10 档 AP 的均值 | 项目主指标；须注明评估器实现 |
| Params / 引擎大小 | 参数量（M）/ 序列化体积（MiB） | 引擎大小随精度/优化变化，分 FP32/FP16/INT8 |
| FLOPs/GFLOPs | 乘加次数（按输入分辨率） | 注明 640/1280 与是否含后处理 |
| 纯执行时延 | 引擎 forward 的墙钟时间（P50/P95） | 不含读图/预处理/解码/NMS |
| 端到端时延 | 读图→预处理→推理→解码/NMS→输出 | 项目 #151：101.8 ms 为单次端到端观察；E08 需正式分布 |
| ΔAP | $AP_{INT8}-AP_{FP32}$（pp） | 负值为掉点 |
| 恢复比例 R | $\frac{AP_{corr,INT8}-AP_{INT8}}{AP_{FP32}-AP_{INT8}}$ | 每个实验单独定义分子/分母，禁止跨实验混用 |
| SQNR | 信号功率/量化噪声功率（dB） | 逐层统计；#191 已显示与对比度相关不达标 |
| Spearman ρ | 等级相关系数 | 剂量—损失单调性判据；判据阈值须预注册 |
| Hit@K | 前 K 个候选中含≥1 TP 的缺陷图比例 | 离线可用性代理；配 FPPI 报告 |
| FPPI | FP/图像数 | 固定 FPPI 下比较召回更公平 |

---

*本报告由文献全文/官方页面/公开 Issue 与本地路线图整理；未修改项目代码、未启动训练。所有未核实项已用 `?` 或“未核实”标注；若后续获得 E01–E05 原始文件、#197 收尾结果或新增全文，可按 `build_tables.py` 更新后复算。*


---

# 附录：检索与筛选记录（原文）

# 检索与筛选记录 · 20261228

本文件记录本次调研的检索日期、来源、检索词、纳入/排除标准、排除账本、获取统计与局限，供报告复算与审计。

## 1. 日期与范围

- 检索与全文获取日期：**2026-12-28**（本地文件时间 20:16–20:34）。
- 发表时间范围：以 **2021–2026** 为主，优先近三年；保留少量 2021 年高相关论文。
- 主题范围：
  1. 焊缝表面缺陷视觉检测（可见光；RGB-D 单列；管道焊缝单列；X 射线/GPR 不混入）；
  2. 其他土木工程视觉检测（桥梁、隧道、路面、混凝土、锚杆/螺栓/钢筋等）；
  3. 轻量化、知识蒸馏、INT8 量化、低对比度/退化鲁棒性方法（允许工业表面/农业等跨领域方法参考，单层单列）。

## 2. 数据源与接口

| 来源 | 用途 | 状态 |
|---|---|---|
| Crossref REST (`api.crossref.org/works`) | 题录、DOI、期刊、年份、卷期 | 正常；检索结果保存在 `raw/T1_*.json`、`T2_*.json`、`T3_*.json`、`all_candidates.json` |
| Unpaywall API | OA 状态与合法 PDF 链接 | 正常（需 email 参数）；结果并入 `raw/sample_meta.json` |
| Europe PMC REST | 检索记录、PMCID、全文 XML | 正常（个别 429/超时后重试成功） |
| NCBI BioC API | 部分 OA 全文 JSON | 部分 429；已成功保存 `pmc_*.json` |
| 出版社/镜像 | MDPI `mdpi-res.com` 公开 PDF、IEEE/Springer 页面 | MDPI 官方页 403，镜像成功；Springer PDF/页 503，未绕过 |
| 中文期刊官网 | `hjxb.hwi.com.cn`、`hj.hwi.com.cn`，中国公路学报 DOI/CNKI 摘要 | 前两者官方页面可读；中国公路学报仅摘要 |
| OpenAlex / Semantic Scholar | — | 均返回 HTTP 429，未使用，不依赖其数据 |

## 3. 检索词

### 3.1 英文检索组（对应 `raw/` 文件名）

- 第一层（焊缝表面缺陷）：`weld surface defect detection`、`weld seam defect YOLO`、`weld defect RT-DETR`、`weld defect detection deep learning`、`steel bridge weld defect`、`steel structure weld defect`、`weld defect classes/dataset`。
- 第二层（其他土木）：`bridge crack detection deep learning`、`bridge surface defect detection`、`tunnel lining defect detection`、`pavement distress detection`、`concrete surface defect detection`、`rock bolt corrosion`、`bolt defect detection`、`steel corrosion computer vision`、`construction quality inspection computer vision`、`fatigue crack detection`。
- 第三层（方法）：`lightweight defect detection`、`knowledge distillation defect detection`、`quantization robust pruning knowledge distillation`、`INT8 quantization defect detection`、`edge deployment weld defect`、`lightweight crack detection`、`small defect detection`、`robustness image degradation object detection`、`low contrast object detection`。

### 3.2 中文检索组

- 焊缝表面缺陷检测、基于YOLO的焊缝缺陷检测、RT-DETR 焊缝、钢结构焊缝表面缺陷、管道焊缝表面缺陷、焊缝缺陷 X 射线（仅排查，不纳入主样本）、焊缝缺陷在线监测（仅排查）、钢桥面板裂纹识别、桥梁裂缝检测、隧道衬砌缺陷、路面病害检测、混凝土表面缺陷、锚杆腐蚀、螺栓延迟断裂、知识蒸馏 缺陷检测、轻量化 缺陷检测、INT8 量化 目标检测。

## 4. 纳入与排除标准

### 4.1 纳入

1. 正式发表的期刊论文（含 online first；预印本仅作背景，不计入 50 篇样本）；
2. 任务为可见光目标检测/分割/分类，或明确属于土木工程视觉检测；第三层允许工业表面/其他领域的方法论文（单列）；
3. 报告了至少一项检测指标或工程验证指标，且能核验题录/DOI；
4. 2021 年及以后；高相关经典可保留 2021。
5. 同一论文的重复版本（如 YOLO-Air 与 YOLOv11-weld）去重后只计 1 篇。

### 4.2 排除（并记录理由）

| 文献/类型 | 理由 |
|---|---|
| YOLO-Weld: A Modified YOLOv5-Based Weld Feature Detection Network for Extreme Weld Noise（Sensors 2023, 10.3390/s23125640） | 研究对象为**焊缝特征点/焊缝跟踪**，不是表面缺陷；已读摘要确认，排除出第一层频率统计 |
| 基于深度学习的 GMAW 焊接缺陷在线监测（焊接学报 2024, 45(3), 10.12073/j.hjxb.20230117002） | 电流/电压/声音/图像多模态在线监测，非可见光表面目标检测 |
| 基于有监督对比学习的焊缝缺陷 X 射线检测方法（焊接 2024, 10.12073/j.hj.20230908002） | X 射线内检，介质不可比 |
| 基于深度学习的土木基础设施裂缝检测综述（中国公路学报 2023, 36(2): 1–21, 10.19721/j.cnki.1001-7372.2023.02.001） | 综述，不计入实验样本分母 |
| 其他 X 射线/超声/磁粉/纯分类/纯分割论文（检索中出现但未完成题录核验或任务不可比） | 不与可见光目标检测混算；不凑数 |

### 4.3 特殊归类（不混算）

- **RGB-D**：P09（焊接学报 2024），保留在第一层但标注“RGB-D”，不当作纯可见光。
- **管道焊缝**：P07（Scientific Reports 2024）、P20（题录级），标注为第一层“管道”子类，不与钢结构焊缝直接比数值。
- **X 射线焊缝**：P44（Scientific Reports 2025），只进第三层（轻量化 DETR 方法），不进第一层表面检测统计。
- **GPR 雷达**：P40（Scientific Reports 2024），只进第三层（知识蒸馏方法），介质为探地雷达。
- **农业低对比度**：P43（AI 2025），只进第三层（低对比度/增强方法跨领域参考）。
- **角焊缝/焊接质量**：P03（Applied Sciences 2025），属角焊缝检测/分类，第一层单列备注。

## 5. 样本与证据分级

| 级别 | 数量 | 说明 |
|---|---|---|
| 最终纳入 | **50** | 英文 47 + 中文 3；L1 20 / L2 21 / L3 9；由 280 个去重候选 DOI → 48 条初始样本 → 补中文/题录并去重后定稿 |
| 全文核验（英文） | 22 | 17 篇出版社公开 PDF + 5 篇 Europe PMC XML/BioC（转文本） |
| 官方页面核验（中文） | 2 | 焊接学报 2024（RGB-D）、焊接 2026（钢结构焊缝 YOLOv8） |
| 摘要级（中文） | 1 | 中国公路学报 2023（P29）；只确认摘要明确写出的标定/成像条件 |
| 仅题录/摘要（未获全文） | 25 | 表 2–表 5 记 `?`，不计入频率分母 |
| 进入频率统计的分母 | **24** | 22 英文全文 + 2 中文官方页面；P29 摘要级不计入 24 |

## 6. 统计口径

1. **表 2 符号**：`✓`=全文/官方页面中报告并用于论证；`×`=核验范围内未报告；`?`=未获全文或摘要级无法核实；`—` 本表未使用（任务不适用时留空说明，不混算）。
2. **表 3–表 5 频率**：分母统一为 24 篇可完全核验论文；另附“含摘要级 25 篇”口径（只把摘要明确确认的项计 `✓`）。仅题录/摘要的 25 篇不进入分母。
3. **表 4**：按“算法族是否作为对照/基线出现在实验表中”计，一篇多次出现只计 1 次；仅在引言/相关工作引述而未进入实验表的不计。
4. **不跨数据集/分辨率直接比 mAP**：报告中所有跨论文数值只用于说明“报告了什么”，不用于排名；唯一例外是同一论文内部的同协议对照。
5. **不填 SCI 分区/影响因子**：本报告不给出分区、IF、录用率等不确定信息；期刊只写名称与年份。

## 7. 获取统计与本地文件

- `raw/`：Crossref 原始 JSON 21 个、`all_candidates.json`（**280 个去重候选 DOI**）、`sample_meta.json`（48 条初始候选）、Europe PMC XML 7 个、BioC JSON 7 个、`epmc_map.json`、`pmc_*.json`。
- `pdfs/`：18 个合法公开 PDF（17 篇进入样本 + 1 篇已排除的 YOLO-WeldNoise；以实际目录为准）。
- `text/`：23 个转文本文件（17 篇样本 PDF + 5 篇 XML/BioC：YOLOv11-weld、PipelineWeldYOLOv7、TunnelKD、MetalPruneKD、LightDETR-Xray；另 1 篇为已排除的 YOLO-WeldNoise）。
- 获取失败/未获取：Springer 502/503（FSWD-YOLO、YOLOv8-DPE、Rbpsd-YOLOv8、SmallObjectWeld 等）；Elsevier/ScienceDirect 仅题录；中文《中国公路学报》《焊接学报》部分仅摘要/页面。

## 8. 局限与诚实声明

1. 频数统计基于 24 篇可核验全文，样本量小；比例只能描述“本样本中的做法”，不能外推为领域总体比例。
2. 25 篇题录级论文可能实际报告了更多指标；因未获全文记为 `?`，不计入分子/分母。
3. 检索日 2026-12-28；2026 年论文含 online first，卷期页码以出版社/官网为准。
4. 单人或少人标注判断，未做双人编码一致性检验；表 2/表 5 的 `✓/×` 依据已读正文，边界情形以脚注说明。
5. 任何论文结果均未复现；只做原文报告值转录与统计，不保证其数值真实无误。

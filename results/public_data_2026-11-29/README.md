# #179 公开数据集转换与划分冻结

执行源码 cd2fd81bed7be6b5af0ae6cce4eb2c28e0ae2b34，日期 2026-11-29。阶段0原生 checks 563项：560通过、3跳过、0失败/错误，RC0/145.999秒；两项OpenCV、一项未设置DINOV2_REPO，不装包或更改测试。

| 数据集 | train/val/test 图数 | train/val/test 框数 | 空图 |
|---|---|---|---|
| LoHi-WELD | 1933 / 484 / 605 | 14128 / 3686 / 4598 | 77 |
| NEU-DET | 1260 / 180 / 360 | 2916 / 438 / 835 | 0 |

两集 public-data、split、calib 各自原生RC0，均打印SPLIT_FROZEN，problem_counts为空；各500张唯一校准图仅来自train。LoHi六份作者列表SHA匹配14e7b7a6，图旁yolo与作者仓库一致。NEU按类别seed0、70/10/20，每类210/30/60；不采用原包train/validation目录作为最终划分。

数据、权重、划分清单和校准清单留在服务器，不纳入Git；这里只归档原始conversion_report.json、原生格式manifest及独立核对信息。依据#179，不运行只适用私有六类焊缝数据的paper-experiment-recorder。

执行时Git操作均在独立临时检出，作者仓库采用相同固定提交的稀疏检出后复制所需3029个文件到约定标注目录，原训练仓库无Git操作。最初作者完整克隆180秒超时，保留原临时目录，filtered sparse恢复4步RC0；本阶段无GPU训练、无模型精度结论。

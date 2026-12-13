# 实验配方

按文件名前缀从小到大合并本目录的 `*.yaml`，组成一个 YAML 文档。保留原始缩进和锚点，后面的配方可以继承前面的定义。部分文件接续 `improvements`，无需重复声明顶层键。

- `00` 保留选型矩阵、种子和输入尺寸。
- `10` 到 `40` 收录焊缝改进、蒸馏、静态查询、量化与剪枝。
- `50` 到 `80` 收录公开数据、对比度、stem 微调与冻结实验。
- `90` 管理主表、阶段、对照和量化设置。

修改配方或固定教师权重哈希时，先编辑对应的分片，再从仓库根目录执行

```bash
python rtdetr_vs_yolo26/experiment_matrix.py --write
python rtdetr_vs_yolo26/experiment_matrix.py --check
python -m unittest rtdetr_vs_yolo26.tests.test_experiment_matrix
```

提交分片和生成的 `../experiments.yaml`。后者供直接读取单文件的旧脚本使用。部署时请同步整个目录。`common.matrix()` 在分片与快照不一致、显式键重复或不同分组使用同一实验 ID 时会报错。解析缓存按完整文本更新，每次返回独立副本。

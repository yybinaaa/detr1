# data/ 说明

12 张主表（UTF-8 CSV，首行表头，pandas 可直接读取）+ 1 张定义表 + 复算脚本。

| 文件 | 行数（不含表头） | 说明 | 主键 |
|---|---:|---|---|
| `01_literature_index.csv` | 59 | 文献总表：原编号、题名、来源、DOI、本地副本名、页数、阅读等级、阅读范围、随机性编码、随机性依据、笔记路径 | 原编号 |
| `02_datasets.csv` | 19 | 数据集对比（18 个同行/公开集 + 本研究） | 编号 |
| `03_innovations.csv` | 30 | 创新方法与验证实验（按论文一行） | 原编号 |
| `04_model_performance.csv` | 32 | 论文报告的最佳结果 + 本研究 12 组（#141/#151/#179） | 原编号/运行 |
| `05_ablation.csv` | 22 | 逐项消融数值（有原文表号的保留） | — |
| `06_reliability.csv` | 59 | 随机性六分类、方差/CI、t 检验、消融、负结果、错误分析（Y/N/NR/U） | 原编号 |
| `07_engineering.csv` | 59 | 6 项工程属性逐篇编码 + 证据 | 原编号 |
| `07b_engineering_definitions.csv` | 7 | 工程属性严格定义（判据） | 指标 |
| `08_master_theses.csv` | 13 | 硕士论文结构（章数、核心章、系统、目录要点） | 原编号 |
| `09_evidence_index.csv` | 16 | 证据编号 → 主张 → 来源 → 定位 | 证据编号 |
| `10_peer_statistics.csv` | 12 | 统计量：分子、分母、纳入编号、算法说明 | 统计项 |
| `11_project_measurements.csv` | 18 | 仓库实测 R01–R18（含未执行的计划项） | 编号 |
| `12_competitiveness_matrix.csv` | 21 | 20 篇对标 + 本研究 | 编号 |

补充文件：
- `evidence/evidence_index.csv`：与 `09_evidence_index.csv` 同内容（证据索引入口）。
- `evidence/stats_basis.md`：每个统计量的分子/分母/纳入与排除编号、四分位算法。
- `evidence/repo_measurements.md`：仓库数字的逐条出处（issue/评论/归档文件/字段）。
- `references/paper_index.csv`：= `01_literature_index.csv`（文献索引入口）。
- `references/bibliography.bib`：58 条 BibTeX；未匹配作者时省略 author 字段（不伪造）；学位论文用 `@mastersthesis`。

## 编码约定

- 阅读等级：A 全文各章；B 部分正文；C 目录+摘要；D 摘要/题录。
- 字段取值：`Y` 明示开展；`N` 明示未开展；`NR`（仅 A 级可判）全文核查后未见；`U` 材料不足；`Y*` 有引用但不满足严格定义（F05 的 ISO 15792-3）。
- 随机性六分类（互斥）：多个随机种子 / 多次独立重复训练 / K 折交叉验证 / 明确只进行一次训练 / 未报告 / 无法确认。

## 复算

```bash
python3 data/recompute_stats.py          # 打印并校验所有统计量
```
脚本只读 CSV，不依赖任何网络或原始文件；统计与正文 `README.md` §6、`evidence/stats_basis.md` 一致。

## 读取示例

```python
import pandas as pd
lit = pd.read_csv('data/01_literature_index.csv')
print(lit['阅读等级'].value_counts())
print(lit['随机性编码'].value_counts())
eng = pd.read_csv('data/07_engineering.csv', keep_default_na=False)
eng[eng['阅读等级']=='A'].iloc[:, :9].head()
```

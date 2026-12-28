# 参考文献说明

- `bibliography.bib`：**58 条** BibTeX（45 篇期刊/会议 + 13 篇学位论文），编号与 `data/paper_index.csv`、`data/theses_index.csv` 一致。
- 字段来源：调研期间 Crossref/出版社/官网题录（`文献调研_20261228/raw/sample_meta.json`）按 DOI/标题回填作者、卷期页；中文文献与学位论文按题录记录。
- **已知不足**：25 条 `@article` 缺作者（显示 `Anonymous`），因为对应中文文献/学位论文/部分 2025–2026 新刊在本地元数据中无作者字段，且部分 Crossref 查询失败；仅保留题名/出处/年份/DOI（如有），需人工补全后再用于正式投稿。
- **PDF 政策**：本归档**不包含任何论文 PDF**（含 OA 论文），只保留题录、DOI 与合法链接。调研时下载的 OA PDF 存于本地工作区 `文献调研_20261228/pdfs/`（18 篇，不随仓库提交）；其中 MDPI/Europe PMC 的 OA 原文可通过 DOI 合法获取，付费墙论文（Elsevier/Springer/CNKI）需通过机构权限访问。
- 学位论文链接以 `data/theses_index.csv` 的"链接"列为准（万方/CNKI 页面），同样不转载全文。

## 键名规则
- `@article{F01…A25}`：期刊/会议论文（F=焊缝/土木应用层，A=方法层，与 `paper_index.csv` 一致）。
- `@mastersthesis{T01…T13}`：学位论文。
- 调研报告正文用 `P01–P50` 编号（另一套）；对照见 `data/id_crosswalk.csv`（27/50 自动匹配；其余待人工补）。

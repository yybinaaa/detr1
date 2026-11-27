# #161 B 续跑完成

修订 v2 对应 [#161 评论 7219239574](https://github.com/yybinaaa/detr1/issues/161#issuecomment-7219239574)，运行源码 `de38e13486545d305a4079538ef150542a658638`（PR #163）。原 A/C、预登记、24 图计划、seed 161 的 2000 次抽样及区间、首次 B 失败原样保留，继续见 [原归档](../rtdetr_vs_yolo26_kdg161_partial_2026-11-26/README.md)。

实际命令：`bash rtdetr_vs_yolo26/run.sh kdg161 b-retry /home/seu/Desktop/detr/reports/kdg161-2ylg7c6c/execution r2`。原生 RC0，阶段耗时 8.054 秒。B-r2 原生摘要 winner=null；A 无入围者，执行零候选分支，无引擎加载、无测速，未产生新的延迟或 AP 测量。D-gate-r2 原生 eligible=true，仅供参考。D 在门评估前已由用户取消：D-cancelled-D-gate-r2.json 记录 cancelled，训练 0、新引擎 0；eligible 不触发训练。

服务器实际通过 25 项相关 CPU 回归（0 跳过、0 错误、0 失败）、3 份变更 Python 的内存编译、2 份逐文件 Bash 语法检查和 3 个真实 CLI 入口。旧 108 项/14 原生早停/14 CLI 等已成功阶段未重跑。源检出 HEAD/洁净状态与 canonical blob 一致。原 1617 个科学文件全 SHA 及状态、450 项上游输入完整 SHA 与保护链通过；新输出逐文件 SHA 见 checks/server_new_output_manifest.json。

控制层首次顺序启动器因进程身份嵌套格式 KeyError 退出 2，未启动回归或实验；原日志保留，后续核验实际身份。两次未进入实验的源码准备拉取由操作者明确停止（原生 -15 回执保留），最终显式使用原缓存提交作为协商起点，源码准备 v3 RC0，12.898 秒完成。实际 B 仅运行一次 r2。

完整修订执行范围已完成；原 C 的科学 RC1、原 B 首次 RC1 和原部分交接保持，未把科学不通过改写成通过。没有新训练运行，recorder inspect/catalog 不适用；本次检查状态 complete，使用原生诊断回执核对，不构造训练索引。科研解释、台账与关闭 issue 交由 Claude。

命令文件以 lossless UTF-8 保存在 checks/runtime.json，保留原字节 SHA；原始 .command 留服务器。未归档权重、数据、完整预测或大数组。

归档首次提交因新克隆未带入仓库级作者身份而失败；原错误与 RC2 保留。恢复提交仅在本进程沿用上次已验证归档的作者身份，未改全局或远程配置，B 未重复运行。

发布前主分支并发合入 #164（3075c5affaeeccac3a085f871bdeda15e17b996b），旧基线保护检查在提交前退出 2。新发布检出以该主分支为父提交，只追加本单归档及变更记录；运行源码仍为 de38e13486545d305a4079538ef150542a658638，未用新训练代码重跑本单。前次暂存与失败日志保留。

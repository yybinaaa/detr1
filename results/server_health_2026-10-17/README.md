# Issue #37 服务器关机诊断

完成日期：2026-10-17（北京时间）。任务：[issue #37](https://github.com/yybinaaa/detr1/issues/37)。

## 结论

- 指定的一次七段、2700秒受控负载已完成，7段退出码均为0，测试期间未复现关机或重启。机器仍处于同一次启动。
- CPU封装最高 **100°C**，cpu段2、both段6出现热节流计数上升；这确认热限制现象，不能单凭本轮测试认定CPU损坏，或确定历史突然关机原因。
- 轮转日志明确保留 **10月4日02:07:10的MCE/Hardware Error事件**，kern.log.1与syslog.1是同一事件的两份副本；另有34条独立进程段错误，28条标注逻辑CPU14。硬件稳定性值得优先排查，但无MCE bank/status解码，段错误也可能来自软件或内存，不能直接定位损坏部件。
- GPU最高 **75°C**、采样功率最高 **451.07W**。GPU位掩码与每段计数见表及原始thermal.log；空闲降频/软件功率限制不能直接解释为硬件故障。
- 10月11日长时间中断有明确深度休眠记录。10月10日15:23和10月11日11:05的日志截断没有正常关机序列，原因仍未确定。历史记录不包含关机瞬间温度功率，不能由本轮反推。

## 各阶段实测

开始：2026-10-17T10:24:08.915+08:00；结束：2026-10-17T11:09:09.843+08:00。

| 段 | 负载 | 实际秒数 | 样本数 | CPU °C 最大/均值 | GPU °C 最大/均值 | GPU W 最大/均值 | CPU均频 MHz | GPU时钟事件位（采样数） |
|---:|---|---:|---:|---:|---:|---:|---:|---|
| 1 | idle | 180.00 | 90 | 43.00/36.48 | 43.00/43.00 | 25.99/25.75 | 1749 | 0x1 (90) |
| 2 | cpu | 600.02 | 300 | 100.00/89.63 | 43.00/37.99 | 25.77/24.53 | 4659 | 0x1 (300) |
| 3 | idle | 120.00 | 60 | 56.00/40.95 | 37.00/36.72 | 24.65/23.96 | 1877 | 0x1 (60) |
| 4 | gpu | 600.19 | 300 | 70.00/64.03 | 75.00/74.05 | 450.65/447.99 | 2065 | 0x0 (1), 0x4 (299) |
| 5 | idle | 120.00 | 60 | 51.00/41.55 | 58.00/43.47 | 250.67/29.50 | 1890 | 0x0 (1), 0x1 (59) |
| 6 | both | 900.52 | 451 | 100.00/93.32 | 73.00/72.56 | 451.07/448.43 | 4467 | 0x1 (1), 0x4 (449), 0x0 (1) |
| 7 | idle | 180.00 | 90 | 50.00/42.24 | 54.00/42.26 | 84.80/25.86 | 1905 | 0x1 (90) |

CPU达到99°C以上的采样数：cpu段2：220/300、both段6：356/451。均值按各段时间边界内的有效2秒样本计算；最大值为采样最大，不代表已捕捉所有瞬态峰值。CPU均频来自32个逻辑CPU的/proc/cpuinfo算术平均，不是只计算性能核。

空闲段保留负载结束后的降温与功率过渡，未裁掉段首或段尾读数；因此冷却空闲段的瞬时最大功率可明显高于其稳态空闲读数。

测试窗口内核中MCE/Hardware Error、段错误、Xid、临界温度、lockup或OOM等严重关键词匹配 **0行**，具体原文保留在14号文件和phase_summary.json。原负载父进程不汇总各CPU工作子进程的退出码，七段RC0指各阶段命令的退出码；本轮也不包含内存全覆盖或数值正确性自检，不能把完成负载写成全面硬件自检通过。

GPU已用显存单点观测：gpu段4：1250 MiB；both段6：1250 MiB，包含桌面显示占用；见22号材料，未连续采集显存峰值。

CPU节流字段记录每个采样点各逻辑CPU导出的core/package计数最大值，并非32路计数之和，也不能换算为独立过热事件次数。GPU事件位：0x1空闲、0x4软件功率上限、0x20/0x40热限制、0x80硬件电源刹车、0x8硬件降速（也可能出现在状态切换）；同时置位需按位解码，定义见[NVIDIA官方文档](https://docs.nvidia.com/deploy/archive/R535/nvml-api/group__nvmlClocksEventReasons.html)。

## 逐次历史中断分类

系统journal持久化已启用，当前留存6次启动。最早留存启动的内核仅25行、未含完整启动过程，早期日志覆盖有限。wtmp更久，但不能仅以reboot行认定硬件断电。

| 时间（北京时间） | 日志证据 | 判断 |
|---|---|---|
| 10-04 02:07:10 | mce: [Hardware Error]: Machine check events logged；之后仍有系统日志 | 确实报告过机器检查事件，未提供bank/status细节；当时并未立即关机 |
| 10-10 15:23:05，下一启动15:28:27 | 系统日志直接结束；无正常shutdown序列；时点附近留存内核未见新增MCE/Hardware Error、过热关机或Xid | 异常终止样式，原因未定；内核覆盖有限，不能忽略更早的MCE |
| 10-10 15:57:56至16:11:51 | PM suspend entry(deep)与suspend exit | 深度休眠后唤醒 |
| 10-11 02:06:53至11:01:54 | PM suspend entry(deep)与suspend exit | 明确深度休眠，约8小时55分钟 |
| 10-11 11:05:54，下一启动11:07:15 | 日志截断，无正常shutdown；留存内核未见MCE/Hardware Error、过热关机或Xid | 异常结束/重启，原因未定 |
| 10-11 11:27:17，下一启动10-12 10:06:24 | 最后记录进入deep suspend，无后续resume/shutdown | 先休眠；其后为何变为新启动未留证据 |
| 10-12 13:04:36请求至13:06:07 | logind请求reboot、完整shutdown与Journal stopped | 正常软件重启 |
| 10-12 13:26:31至13:27:07；13:28:25至13:28:52 | deep suspend/exit；之后请求reboot并正常结束journal | 短暂休眠，之后正常软件重启 |

02、08、11、13号材料提供原始片段与覆盖情况；17号完整扫描保留轮转文件中MCE等严重关键词，19号为10月4日MCE上下文，21号为kern.log系列的34条段错误与CPU分布（不重复计syslog副本）。10月17日01:08:34也有Python段错误标注CPU14，早于本轮负载测试。进程当时运行在哪个CPU不等于该核心已经损坏，调度/亲和性与软件路径可能造成采样偏向。

`thermal_zone1: failed to read out thermal zone (-61)`是传感器读失败，不等同过热保护；`Thermal monitoring enabled`、`NMI watchdog: Enabled`、NVIDIA模块加载等为初始化信息。未暴露EDAC计数，未安装rasdaemon/mcelog，也无/var/log/mcelog；pstore为空，不能补出已丢失的MCE解码。没有对应计数不能写成硬件错误数为零。

## 配置观察与后续建议

本机Intel i9-14900KF，主板ROG STRIX Z790-H GAMING WIFI，BIOS1202（DMI日期2023-06-13），内存DMI配置6400MT/s。Linux实际微码0x133，启动时从0x115更新；BIOS日期不能代替实际微码版本。

RAPL long_term/short_term限制均读为4095000000µW，即4095W。这是读取到的**限制值**，不是实际CPU功率，也不能据此计算整机功耗。Intel列出的14900KF最大睿频功耗为253W、结温上限100°C，内存规格至DDR5-5600，见[Intel规格](https://www.intel.com/content/www/us/en/products/sku/236787/intel-core-i9-processor-14900kf-36m-cache-up-to-6-00-ghz/specifications.html)。

建议优先现场核查CPU散热器贴合、水泵/风扇与积灰，并评估更新主板BIOS、使用Intel默认设置后再做稳定性确认。[华硕发布说明](https://www.asus.com/uk/supportonly/rog%20strix%20z790-h%20gaming%20wifi/helpdesk_bios/)记录后续BIOS引入Intel Default Settings及稳定性更新。本次没有刷BIOS、限功率、改governor、改内存或电源配置；也未运行内存全覆盖测试。风扇RPM没有可读取传感器，不能把未暴露RPM解释为风扇不转。若后续仍无正常关机日志地掉电，再核查PSU额定能力、供电线和外部电源；目前不能确认PSU或CPU损坏。

## 执行方法与边界

- 评估结论：有常规实施建议，已执行。用户先暂停C1并只上传seed42/43，随后明确要求现在执行#37。C1及其监控保持暂停。
- 原始负载程序直接从issue提取，附`load_test.py`。CPU为32个进程的原整数循环；GPU为8192×8192 FP16矩阵乘法，每50次同步；顺序idle180/cpu600/idle120/gpu600/idle120/both900/idle180秒。只执行这一次。
- Python为现有benchmarks/.venv/bin/python，加载benchmarks/weld_only/env.sh。辅助driver位于`.code_sync/issue37_20261017`，nohup脱离SSH，由root systemd-inhibit临时阻止sleep:idle、runuser以seu执行；不安装或改动依赖。
- 保留已有持久`.queue.lock`字节，非阻塞flock核验空闲并持有整个负载生命周期，没有删除锁文件。
- sudo始终使用`sudo -n`，dmidecode和临时inhibit成功，未输入sudo密码；rasdaemon不存在、EDAC计数不可用，已记录。测试没有训练任务参与。
- 原driver测试后journal查询的ISO时间格式被本机journalctl拒绝，保留09号原输出；另以本机支持的日期格式生成14号完整测试窗口内核记录。该查询格式问题不影响负载或测温。
- 独立Git HTTPS克隆两次遇到连接重置/连接失败；GitHub API正常。通过Git Objects API创建单父提交、force=false快进main并逐文件独立读回校验。保留C1精确续训临时源码，原训练仓库不运行Git操作。
- 原仓库HEAD/ref/index、基线中的现存源码配置及C1三个seed输出共574个文件前后SHA256一致，详见integrity_summary.json。测试未改训练源码、数据、环境、配置、权重或旧结果。

实际入口命令（使用变量表示同一展开路径；辅助文件保留服务器，不能再次启动负载）：

```bash
R=/home/seu/Desktop/detr
H=$R/.code_sync/issue37_20261017
D=$R/logs/server_health
sudo -n dmidecode -t bios -t baseboard -t processor -t memory > "$D/04_dmidecode.txt" 2>&1
LC_ALL=C python3 "$H/health_control.py" collect
nohup /usr/bin/python3 "$H/health_control.py" logger </dev/null > "$D/logger_console.log" 2>&1 &
nohup sudo -n systemd-inhibit --what=sleep:idle --mode=block --who=issue37-diagnostic --why='issue37 controlled load test' runuser -u seu -- bash "$H/run.sh" </dev/null > "$D/runner.log" 2>&1 &
```

driver内部原顺序执行sleep180、Python load_test.py cpu600、sleep120、Python load_test.py gpu600、sleep120、Python load_test.py both900、sleep180；每段独立子进程并同步记录开始、结束、退出码。辅助driver与logger只写本轮日志和辅助目录。

## 记录器与文件

记录器PID **1671833**，任务结束后保持运行。服务器日志：`/home/seu/Desktop/detr/logs/server_health/thermal.log`，PID文件同目录`logger.pid`；停止时先核对PID命令确属本记录器，再发送SIGTERM。系统休眠时记录器也会暂停；本任务的临时防休眠锁只覆盖诊断队列，原电源策略没有永久更改。

采样：1393条、错误0条，最大单调时钟间隔2.003秒。当前JSON字段比issue简版日志多，按本次密度预计每天约15.3MiB，实际随行长度变化。本归档是2026-10-17T11:10:01.746+08:00的快照，后续读数继续留在服务器。

01–04为系统/历史/硬件信息，08与11/13补充逐次判断证据，10为CPU微码与功耗限制，12/15为CPU节流计数，14为测试窗口内核记录，16为RPM可观测性，phases.log为同步的开始结束与退出码。测量数值保留原值，只脱敏主机名、IP/MAC、序列号、UUID及账号认证内容。sanitization_manifest.json逐文件绑定私有原始字节与脱敏快照SHA；权重、数据和凭据均未上传。

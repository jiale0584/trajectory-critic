# 环境准备阶段的状态与依赖修正

> 历史准备记录：后续用户手动启动已解决当时的 GPU 库存问题。正式采集已有 24 次尝试、23 条有效评分、1 条基础设施未评分，GPU 已保存证据后停止。当前结果见 `ANALYSIS.zh-CN.md`，下文的“当前库存阻塞”为此前准备阶段的历史状态。

## 状态判定

原 PID 49100 在本次接续开始时存活，实际也有进展：Requests-1724 的镜像验真后新增 READY 模板，14:00 前后的真实计数已是镜像 8/10、READY 8/10、准入 6/10；旧进度文件仅更新到 13:48:14，不能凭 PID 或旧文件认定整个后台正常。

补充的观察器记录每任务的真实最新产物时间、路径及完成计数，观察时间与产物时间分开标记。`observation_is_not_a_new_completion=true` 表示定时更新只是检查，不代表新完成了任务。正式 Actor 是否开始以 `rollouts/*/generations.jsonl` 和对应工具记录为准，后台程序启动不算实验开始。

## 四项未准入任务的实际阻碍

1. **matplotlib__matplotlib-25122**：镜像大层下载、随后 ACR 推送耗时。已有 Worker 49107 完成镜像及 READY 模板后，实时进程检查发现官方安装命令的 PEP517 子进程等待 certifi、oldest-supported-numpy、pybind11 和 setuptools_scm 的外部下载。补齐离线构建 wheel 后仅恢复中断控制，不重复镜像复制或模板创建。镜像运行时 NumPy 1.25.2 保持不变；隔离构建的 NumPy 1.23.2 来自 oldest-supported-numpy 官方 CPython 3.11 依赖选择器。
2. **psf__requests-1724**：镜像与模板已经完成。官方测试依赖 httpbin；无外网环境使原基线不断连接超时。使用上游 httpbin 0.7.0 和冻结 wheel，在同一 Sandbox 的回环地址启动真正 HTTP/HTTPS 服务。单 HTTP 首次尝试导致 HTTPS 测试失败，双协议尝试暴露直接 `Session.send()` 不读取环境 CA 设置。两次失败控制均保留于 history，未伪装成模型失败或准入成功。
3. **psf__requests-6028**：Docker Hub manifest/token 查询出现 EOF，之后由原准备队列重试。保留已有 Worker 51607，ACR 已有内容由原传输接口识别复用。
4. **pytest-dev__pytest-6202**：原官方安装命令 `python -m pip install -e .` 的 PEP517 构建隔离环境尝试访问 PyPI，导致等待。新增冻结离线 wheel；setuptools 75.1.0、wheel 0.44.0、packaging 23.1 与镜像已有版本一致，缺失构建组件单独冻结。官方命令和脚本不改。该任务已经真实完成基线 0 / 正对照 1 准入，准入总数升至 7/10。

## 依赖与执行协议

- Requests 使用其上游 `HTTPBIN_URL` 配置；HTTP 与 HTTPS 分别为回环 80/443。测试 CA 加入独立信任包，`sitecustomize` 仅设置 `requests.adapters.DEFAULT_CA_BUNDLE_PATH`，使直接 Session.send 与正常 request 使用同一 CA。继续校验证书和主机名，没有 `verify=False`，不修改测试断言或评分列表。
- 辅助服务、信任包和离线 wheel 放在 `/opt/tc-*`，不修改冻结仓库文件。基线、参考补丁、Actor 和独立终局 Verifier 使用相同依赖设置。
- 原始 SWE-bench eval.sh、test_patch、FAIL_TO_PASS、PASS_TO_PASS 和 get_eval_report 保持不变。是否准入仍要求原基线 0 / 正对照 1。
- Bash RPC 新增外层有限超时，避免 Sandbox 已销毁而 SDK 流永久等待。官方输出先合并 stderr，再经过 tee 保存现场，保留边界顺序与 pipefail 退出状态。
- 源码修订使用版本化清单；原 source snapshot、失败对照和修订前清单完整保留。九项本地恢复/依赖测试通过。

最终准备计数：镜像 10/10、READY 10/10、成功评分准入 10/10。Requests-1724、Requests-6028、Pytest-6202、Matplotlib-25122 均已取得官方基线 0 / 正对照 1。四个独立 Sandbox 同时存活并真实执行 Bash 的验收通过；冻结 24 条 Rollout SHA256 和十个官方测试脚本逐字节连续性校验通过。此前成功的六项准入未重算。

## 当前真正阻塞：GPU 库存

环境及四并发验收完成后，后台向现有 `gpu-instance-38e4d58d` 请求启动。平台返回明确错误 **226604：This GPU type is currently out of resources**。实例仍为 Stopped，StartTime/StopTime 保持用户此前手动窗口的值，没有新的成功开机或 GPU 计费窗口。它不是余额不足，也不是准备金门禁导致。

本轮新 Actor generation 文件为 0、Actor 工具反馈文件为 0；24 条真实 Rollout 尚未开始。后台已按异常路径收尾，Sandbox remaining=0；没有创建额外 GPU，没有自动重启。`shutdown-confirmation.json` 的通用字段 `ambiguous_start_response=true` 仅源于“存在意图但没有成功回执”的旧通用逻辑；此次实际有明确 226604 拒绝，应以 `gpu-start-rejection.json` 的显式分类为准。

原始证据包保存 585 个载荷文件，逐成员 SHA256 和 gzip CRC 均通过。代码与中文报告已由既有发布程序提交。环境准备已完成不等于实验完成；GPU 库存恢复后应复用十项准入接续原冻结 24 条，不能重算准备或替换任务。

## 单批次衔接

原协调器的内存结果已经捕获一次失败准入，不能在依赖修复后仍用那份旧结果判断。因此退出协调器，保留正在工作的两个准备 Worker，改由 `runs/mini-coder-verified-aliyun-003/continue-preparation.py` 读取落盘的十项最终准入。该控制器没有创建第二组冻结实验。

只有 10/10 的真实对照通过，才接入既有 `aliyun_session.main`，继续四 Sandbox 并发验收、现有 GPU、64K/BF16/四 Agent、24 条原冻结任务及 Seed、Checkpoint、独立评分、分析、回传和停机。未通过的阶段不能宣称已开始 Actor 或已完成实验。

## 费用纠正

119 秒 GPU 窗口由用户手动启动，来源已确认，不继续调查，费用照常计入。¥179.367239 是已发生用量估算、历史上界和未来准备金合计，不是账户余额或实付。分类详见 `cost-classification-correction.json`。保留全部 24 条 Rollout，不因风险准备金接近旧预算而缩减任务；如预计实际支出超出旧 ¥200 预算，报告追加金额供用户决定；若余额不足，仅通知充值。

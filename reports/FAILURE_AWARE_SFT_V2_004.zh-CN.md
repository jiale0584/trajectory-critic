# Failure-Aware SFT v2-004：配方初稿撤回，保留真实训练及中止评价

**004 不作为最终第二轮效果结果。发现额外监督构造错误后主动撤回；不是根据评价成败选择重跑。最终修订见 005。旧 001—003 未修改。**

## 已完成且保留的事实

- A/B 均从原始固定 7B NF4 权重初始化，LoRA 配置不变，各训练 6,144 损失 Token、3 次更新。完整前向输入曝光均为 194,522 Token。
- A/B 训练分别耗时 306.590 / 303.488 秒；基础权重身份均为 `2857c8acb12b73b37b291a7465f1ebfbae80f2bb99196188be9147dd1f325284`。
- Ansible、Vuls 同任务来源配对，保留真实生产修改；全部九条恢复的 15 个生产修改候选均已恢复。
- NodeBB Base、A 已完成独立 pristine Regrade，均为 0；B 在当前任务运行中因配方撤回中止，**评分未知**。其他任务未启动。不能把它写成三组 0/4。
- 中止后只删除属于 `tc-failure-aware-sft-v2-004` 的一个存活 Sandbox，确认该实验剩余 Sandbox=0，见 `sandbox-abort-cleanup.json`。

## 撤回原因

逐目标复核发现：

1. A 选中 Ansible `t01-a` 第 11 回合的临时验证脚本（654 Token），断言错误地假设线上 multipart 数据采用 LF；漏选第 12 回合真正修正为 CRLF 的动作。脚本失败被 `trace ... | tail` 掩盖为工具返回 0，不能仅检查返回码。
2. A/B 都选中了 Vuls `t04-a` 第 12 回合失败的仓库测试替换（879 Token）。输出明确为 `target block not found`，后续 `go test` 和 `git diff` 返回成功，不能据此把该写入当作有效验证脚本修改。
3. 会话中曾把 Vuls 第 15 回合的 `returncode=-1` 误称为未执行，现明确纠正：**它已输出 8 条 OK 边界检查，随后整条命令超时**。它不是 `action was not executed` 控制响应，005 保留这个动作。Submitted 的 `-1` 也继续按控制语义保留。

因此，004 虽然修复了生产 EDIT 丢失和曝光不公平，仍没有完整满足“不能监督错误写入却漏掉纠正”的要求。其配方、权重、日志、两条已完成的负面评分和中断轨迹全部保留。

005 的处理是：失败替换归为无效 EDIT；临时验证写入若随后输出明确失败则不作正向写入目标；正确脚本修正设为必选；纯 TEST 失败反馈仍可作为真实验证尝试；仅剔除非提交的明确未执行动作，不按所有非零返回一刀切。

## 证据及归档

- 配方及旧选择：`failure-aware-sft-v2-004/{recipe-summary,dataset-summary,actions,freeze}.json`。
- 完整候选及训练 IDs：`supervision-data.tar.gz`，训练原数据不覆盖。
- 真实训练日志及结果：`training-complete.json`、`A/`、`B/`。
- 两组 adapter、optimizer/RNG、部署源码和失败导入记录的本地归档：`runs/failure-aware-sft-v2-004/gpu-training-artifacts.tar.gz`，**902,934,923 bytes**，SHA256 `a76dbae051d599f4bc1a019f0794cc445194f6c35ec70cac42ff49cfcdf527a4`。逐成员校验见 `training-archive-receipt.json`。
- GPU 评价日志：`gpu-evaluation-artifacts.tar.gz`，SHA256 `ac36482bc346e07ad57b1a4a59a892998c950183b2a9fd1cbaeff03986a1a6e2`。
- 本地原始轨迹、周期状态证据、终局补丁、评分 stdout：`evaluation-evidence.tar.gz` 及 `evaluation-evidence-manifest.json`；包含中断 B 已持久化的部分证据。
- 训练首次部署缺少 `actor.schema`，在任何模型加载/更新前失败；补齐原模块后才训练。原始失败日志在训练归档内，未做 GPU 链路探针或验收重跑。

004 和 005 共用一次原实例启动窗口，成本及最终关机回执统一在 005 结算，不重复计费。

# 统一 Coding Agent 真实 GPU 验收与磁盘清理 002

日期：2026-10-28。执行源码：`fc02b1c`，分支 `research/failure-aware-sft-v2`。

**结论：磁盘清理完成；真实 Qwen → mini-SWE/Harbor → Bash → Checkpoint → 空终局补丁 → pristine Regrade 链路已执行，Restore 也完成。任务修复失败，Reward=0。完整验收尚未通过：没有发生真实文件修改或 Bash 非零退出，且发现 continuation RL 导出的来源 Checkpoint 关联缺口。** 这不是因 Reward=0 判定环境失败；已执行的环境与评分环节正常，未覆盖的验收项及真实发现的数据关联问题单独保留。完成这一次任务验收后停止，没有追加采样或训练。

## 1. 实例接管与环境

- 唯一实例 `gpu-instance-f7cfb46e`，`cn-bj2/cn-bj2-03`，RTX4090 24GB、14核、64GiB、50GB盘。
- 本地 `gpu_watch.py status`：launchd 未加载、后台未运行；进程查询也未发现自动启动监控。没有启动或重置监控。
- 本次首次官方查询 `1793181665.446134` 已是 **Running**，平台 `StartTime=1793181309`。本次发送启动请求 **0 次**；没有资源不足重试或新实例。
- SSH hostname 核对一致。复用 `/workspace/p2-v2-venv`、现有 CUDA/Python 和 `/workspace/models/Qwen2.5-Coder-7B-Instruct`。服务加载原 NF4 路径，没有重新安装环境或下载模型。
- Base revision：`c03e6d358207e414f1eca0bb1891e29f1db0e242`。原四份权重通过服务的 `verify_base`；权重、tokenizer、runtime、量化身份进入 generation ledger。未加载 SFT adapter。
- 服务参数：`--base-only --record-generation --history-policy full --align-tool-example --require-native-bash`；本次配置 `max_length=32768`、`evaluation_max_new_tokens=1024`，保留配置文件。greedy，seed `20261028`。
- 部署最初遗漏 protocol 模块/config，补齐后又发现 `actor.schema` 缺失；补齐后服务正常启动。两次失败都在服务就绪前，没有生成请求；原始异常日志保留。只补传原有文件，没有修改执行源码。

## 2. 安全磁盘清理

| 指标 | 清理前 | 清理后 |
|---|---:|---:|
| `df -h /` | 41G used / 9.3G available / 82% | 35G used / 16G available / 69% |
| 精确可用字节 | 9,950,605,312 | 16,724,746,240 |
| `/workspace` 实际目录占用 | 40G | 34G |
| 主历史项目目录 | 14G | 8.9G |
| 模型目录 | 15G | 15G |
| 验证环境目录 | 5.6G | 5.6G |

**实际新增可用空间 6,774,140,928 bytes = 6.309GiB（6.774GB）。** 清理后可用 15.576GiB，达到至少 15GB 目标。最终验收日志新增很小，关机前仍显示 16G 可用，见 `disk-final.txt`。

实际删除的重复归档，共 **6,704,466,137 bytes**：

1. `/workspace/trajectory-critic/training/artifacts/project2-local-v3.1-gpu-001.tar.gz`：4,900,422,902 bytes，SHA256 `046075f5155497842104f15f2e4a8b8fb7416f776708b4889ce22bcbfae41565`。GPU 当前文件重新哈希，与既有 Mac 回传记录和冷存完整回读校验记录匹配。该包目前在 Mac 已按既有冷存流程移走；本次依据的是可恢复的已校验冷存包，**不是声称它仍有完整 Mac 本地副本**。相关既有校验收据已嵌入 `deletion-admission.json`。
2. `/workspace/project2-failure-aware-sft-v2-004-training.tar.gz`：902,934,923 bytes，与当前 Mac `runs/failure-aware-sft-v2-004/gpu-training-artifacts.tar.gz` 重新 SHA256 匹配。
3. `/workspace/project2-failure-aware-sft-v2-005-training.tar.gz`：901,108,312 bytes，与当前 Mac `runs/failure-aware-sft-v2-005/gpu-training-artifacts.tar.gz` 重新 SHA256 匹配。

此外运行原环境 `python -m pip cache purge`。可见 pip 缓存原为 4.7G，但绝大部分来自只读镜像层，实际可写层约 67M；不能把 4.7G 全算作释放空间。Hugging Face 缓存仅几 KB，没有删除模型。没有为了扩充清理量而删除实验目录。

注意本平台 overlay 的 `du -x` 会跳过部分真实文件、误显示 `/workspace` 仅数 MB。本次改以普通 `du` 与 `/run/write/fs` 可写层交叉核对；报告采用 `df -B1` 差值统计实际释放量。清理前后目录明细、精确字节与删除准入证据均保留。

## 3. 只执行一个冻结真实任务

Task：`instance_future-architect__vuls-cc63a0eccfdd318e67c0a6edeffc7bf09b6025c0`。
真实仓库 HEAD：`fd18df1dd4e4360f8932bc4b894bd8b40d654e7c`。

| 执行段 | 根任务 `root-000` | 同任务 Restore `restore-000` |
|---|---|---|
| 预算 | 12 calls，1024 tokens/call，600s Actor / 1200s total | 仅新增 1 call，180s Actor / 600s total |
| 实际新增模型调用 | 9 | 1 |
| 实际新增生成 Token | 45 | 1 |
| 实际新增 Bash 调用 | 4 | 0 |
| 退出原因 | `RepeatedFormatError` | `LimitsExceeded` |
| 终局补丁 | 0 bytes | 0 bytes |
| 原 rollout / pristine Regrade reward | 0 / 0 | 0 / 0 |

Restore 是为验证恢复而进行的同任务单次续跑，不是第二个任务或第二次 root 采样。实际新增合计 **10 次模型生成、46 个生成 Token、51,001 个 prompt Token**；GPU inference ledger 的生成 wall 合计约 25.051s。不能把 Restore 轨迹中继承的 6 次历史模型调用、4 次历史 Bash 再算成新增样本。

### 六项验收结果

1. **真实输出转换成 Bash：通过已发生的动作。** Qwen 原始 native JSON 后缀转换为 4 次 `bash` 调用，实际命令均为 `ls -la /app`。日志保留 raw response、response ID 与 tool call ID。强制 schema 前缀不含命令内容。
2. **工具反馈：部分覆盖。** 4/4 调用都有相同 tool-call ID 的真实反馈、`returncode=0`、原始输出。5 次空/不完整生成触发 mini-SWE 格式错误反馈，进入后续历史，未伪装成工具执行。**未发生非零 Bash 退出或 shell 异常，不能声称该分支已由本次真实任务验证。** 仍遵循原执行器合并输出语义，没有伪造独立 stdout/stderr。
3. **Checkpoint/Restore：恢复通过，改文件项未覆盖。** 根任务保存 step 1/3/4/6 四份 Checkpoint，20 个 payload SHA 全部核验。真实新 Sandbox 从 step 6 恢复，manifest SHA `5f2cf637a8c189c833d13b5d8cfd9c61bb2b0b60ca241d91ce1dbabe6140a6bb`；恢复消息前缀逐项等于原 `agent_state.json`，api_calls 从 6 起继续，restore≈0.088445s。模型没有产生文件修改，四份 Checkpoint patch 和终局补丁均为空，**非空文件修改的捕获/恢复没有实际覆盖**。
4. **终局补丁导出、独立评分：空补丁路径通过。** 两段均从真实退出后的仓库导出 `model.patch`，SHA256 均为标准空文件 SHA。各自用新 pristine Sandbox 的 PatchReplay/Regrade 独立评分，Harbor exceptions=0，reward=0。没有改评分规则，也没有跳过空补丁 Regrade。非空补丁 replay 未覆盖。
5. **Token/概率/动作 ledger：原始生成数据完整，continuation 状态关联不完整。** root 9 次、continuation 新增 1 次均有真实 IDs、mask、selected decoding-score logprob、greedy behavior logprob、policy identity 与 response/tool IDs；原始 provider 轨迹本次也保留了 `tc_generation`。按原 ledger join 再导出一致。**但 Restore 原始外层记录的 `restored_from_checkpoint` 在 `export_with_ledger` 中丢失；其目录下没有新 Checkpoint，新增 generation 的 `environment_checkpoint_before=null`，并错误标记为 `root:<task>`。** 原始外层记录和源 Checkpoint 足够保留审计证据，但当前 `.rl.json` 不能视作完整的 continuation 状态关联数据，禁止直接消费为恢复态 RL 样本。本次记录真实缺口，没有用手工补标签掩盖它。
6. **缺失数据/篡改拒绝：通过。** 对实际轨迹的临时副本移除 inline generation 且提供空 ledger，导出拒绝：`generation ledger is incomplete; refusing an RL-admissible export`。对副本追加一个换行、保持记录原 hash，导出拒绝：`original trajectory changed since record creation`。root 和 restore 均验证；原始证据未改动。只移除 ledger、仍有完整 inline generation 不算“缺失数据”。

因此环境执行和评分基础环节已获得真实证据，模型修复失败；**完整六项验收为部分通过，而不是“所有要求已满足”的通过**。阻碍完整通过的不是 0 reward，而是缺失的真实修改/非零退出分支覆盖，以及已观察到的 Restore RL 状态关联问题。没有为追求成功再改温度、重跑根任务或换任务。

## 4. 概率与训练兼容性

- 本次 greedy 是 delta 行为策略：选中 Token 行为概率为 1，`behavior_logprobs=0`。模型 decoding 分布对该 Token 的概率通常小于 1，`decoding_model_logprobs<0`；两者逐项分开保存，已核验没有混写。
- decoding logprob 来源为同一次 `generate(output_scores=True)` 的 score 经归一化后的选中 Token 值，没有 teacher-force 二次重算；ledger **不保存整张词表逐步 score tensor**。本次能够证明实际选中 Token 的 score/logprob 对齐，不宣称归档了完整 logits。
- 强制 `<tool_call>...arguments:` 前缀是输入，mask=0；Actor 生成后缀及其终止 Token mask=1。格式失败的一 Token 生成也保留，不删掉失败来制造完整动作分布。
- `cispo_sampling_eligible=false`：greedy 并非正温度完整支持的 CISPO 行为采样。
- 服务为 **NF4 double quantization + BF16 compute + prepare_model_for_kbit_training**；旧 `actor.transport.Actor` 的训练数值路径为 BF16/FP32 residual/head。即便权重 revision 同名，也不能把两条数值策略的概率混同；`direct_legacy_trainer_compatible=false` 保持不变。
- 未来任何训练仍须匹配量化、权重、adapter、tokenizer、前缀、采样及 runtime 并校验 token/probability alignment；本次没有做训练兼容性验证、梯度更新或任何训练实验。

## 5. 回传、校验、关机

- GPU 日志/ledger/实际部署源码/config 归档已回 Mac，GPU 与 Mac SHA256 一致，见 `gpu-transfer.json`。Sandbox 原始轨迹、Checkpoint、patch、评分日志由原 runner 落盘 Mac。
- 本地最终证据包：[`unified-coding-agent-002/execution-evidence.tar.gz`](unified-coding-agent-002/execution-evidence.tar.gz)，**1,412,262 bytes**，SHA256 **`d9e09a009c66b437a33448f9fec356fb0a09f77fc24a35cf81633f028d5410a9`**。139 个文件、23,909,765 payload bytes，每个成员重新读取并 SHA256 核验。清单见 `evidence-manifest.json`。
- generation ledger SHA256：`6b9e982d57c5a7c32bcd045415020ddb1f924bcf787afb34dc8a1f3065fe7e4c`。完整 raw、`records/*.json`/`*.rl.json`、源 manifest、终局 patch、四份 Harbor job 的 verifier/result 和负例检查结果均保留。
- 本地包按已有 secrets 文件值和 bridge token 做内容匹配扫描，未发现密钥；没有打包仓库外凭据或 SSH 私钥。
- 原模型服务、SSH 转发、Cloudflare 隧道停止；校验回传后调用官方 `StopCompShareInstance`，`RetCode=0`。于 **2026-10-28 10:12:33 UTC / 18:12:33 北京时间** 查询确认 **Stopped**，本地 autostart 仍未运行。
- 平台 `StartTime=1793181309`、`StopTime=1793182339`，运行窗口 1,030s（17m10s）；`UsageSeconds=66398` 是实例累计字段，不冒充本次使用时长。

## 6. 本地核验与 Git

```sh
.venv-prep/bin/python -B -m unittest training.test_unified_rollout -v
.venv-prep/bin/python -B -m training.analysis.verify_unified_acceptance \
  --run runs/unified-coding-agent-002 \
  --ledger runs/unified-coding-agent-002/gpu/evidence/generation-ledger.jsonl \
  --output reports/unified-coding-agent-002/acceptance-audit.json
git diff --check
```

4 项原有测试通过；实际证据离线审计通过，输出明确 `full_acceptance_passed=false`、`continuation_rl_state_link_complete=false`。离线审计脚本不调用模型，不更改原执行器、工具协议或评分规则。

本次 Git 只整理验收报告、审计器及小证据归档；原执行实现保持 `fc02b1c`。最终提交以包含本报告的 Git commit 为准，父提交 `fc02b1c`。本次到此停止，不自行进入接口修订或下一轮研究实验。

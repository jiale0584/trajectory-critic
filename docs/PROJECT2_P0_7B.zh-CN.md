# P0：训练信号瓶颈修复与 7B 开发摸底入口

后续进展：[7B RTX4090 真实单步更新与恢复报告](../reports/7B_CISPO_GIGPO_001.zh-CN.md)。本文保留此前 Mac 准备工作的验证边界；现行 `config-7b.json` 已增加固定 CUDA 数值控制，namespace 受限容器使用经显式选择和实测的 chroot/seccomp 后端。正式 A/B/C 仍未开始。

## 1. 离线审计：只读原有 25 条失败

基线 `1e45cbaae85a7240b34609e10c9558ea9e83d9f6`。输入是 Git 已留存的 `reports/multifile-gigpo-001/final/steps.jsonl`，不重新采样、执行旧动作、重评分或更新旧 batch。逐项原始生成、历史错误、主分类及 v2 的纯语法解析结果在 [`project2-protocol-audit-001.json`](../reports/project2-protocol-audit-001.json)，包含输入 SHA256。

| 互斥主分类 | 数量 | 明细与可修复程度 |
|---|---:|---|
| 完整合法单动作被错误拒绝 | 0 | 没有证据支持“解析器误拒完整合法单动作”。 |
| 多动作计划 / 单动作执行器不匹配 | 10 | e000/0–5、e002/0–3。仅 e002/0 为两个完整 READ，可按原顺序无推断执行。另 9 条混入 EDIT/TEST/FINISH、说明文字或缺少 symbol，继续拒绝。 |
| 路径占位符、非法路径、工具参数错误 | 12 | e001/1,2,4,5；e004/0；e005/0,3；e006/0–4。多重问题按占位/参数优先归类；包含反引号、普通解释等次级问题，去掉包装也不能获得可执行的真实参数。不能推断路径或函数。 |
| 无动作的普通文本 | 0 | 有解释性文字的记录仍伴有明确的畸形协议头，已归入上面类别。 |
| 其他协议不匹配 | 3 | e006/5 的 END；e007/1 的 ALTER+表达式；e007/4 的 EDIT 缺 symbol 且内容只有表达式。不能将 END 偷换成 FINISH、ALTER 改成正确 EDIT，或从表达式编出函数。 |

总数 25。v2 可确定性解析 **1/25**；这不是事后成功率。READ 两条的语法可确定，未重放其环境，也未改变其历史 Reward。其余 **24/25** 不能靠本轮合法适配修复。旧批次另有 8 次 dispatch 后的 tool_error，不属于这 25 条；原报告已有实际执行统计。

最小协议适配：`tc-repository-actions-v2` 允许纯 READ 多行作为一个只读批次，逐行提取实际参数，沿用路径隔离/输出上限；任意混合动作仍拒绝，不选择性执行长计划的第一条，不补 symbol 或源码。单批次占一次决策，但每个底层 READ 都保留 `read_results`；正式比较须同时统计决策、底层操作和输出 Token，避免把批次当一次物理读取。提示词明确真实路径、完整 EDIT 和等待反馈。新错误反馈使用 `$TASK_ROOT`，不事后清洗旧上下文。

采样仍为 temperature=1、top_p=1、top_k=0 的完整支持 categorical；无语法约束、重试择优、动作截断或概率改写。完整生成（含无效格式和 EOS）照常作为动作 Token。未来约束解码必须重新实现约束后分布的采样与两侧重评分，不能只改 parser 或 old logprob。

## 2. 预算与研究目标

`actor/pilot-7b.json` 预选当前两个真实仓库缺陷为 **development-only** 摸底任务，复用来源、独立公开/私有 harness；它们已经用于开发，不能再充当独立正式测试集。当前不硬塞进新的 1.5B 阶段。

初始候选：每任务 4 条、16 决策/条、1024 新 Token/动作、8192 累计生成 Token/条、16K 上下文；工具 8 秒、episode 900 秒、会话 10800 秒；输出 6000 字符、源文件 1MiB、评分 3 CPU 秒和 Linux 512MiB 地址空间限制。实际累计 Token 余额会降低最后一次生成的上限，提前写入 sampling/budget，不事后截断动作。上下文溢出前停止，不清洗历史。

依据：boltons 需要两份实现及 helper 读取（约 4 次）、两次 EDIT、TEST、反馈后再读取/两处返修/复测及 FINISH，约 12–16 次；more-itertools 的本体/helper/导出读取、编辑、测试、返修也需要余量。1024 Token 给完整函数留空间；累计上限避免 16×1024 全部拉满。开发测量可以调整为 12–20 次或其他合理值，并增加任务难度层级；不是永久上限。记录 decision/context/token/time 终止、有效读写、真实成功失败、显存/吞吐/费用之后，再统一冻结正式 A/B/C。

正式主奖励保持 **独立终局全部私有测试通过=1，否则=0，基础设施异常=null 并中止**。公开 TEST 仅是环境反馈；不增加工具/编辑/过程奖励，无人工优势。分级终局分数未在本轮实现或接入训练。

## 3. 7B 与 Linux 最小运行准备

- 模型 `Qwen/Qwen2.5-Coder-7B-Instruct`，revision **`c03e6d358207e414f1eca0bb1891e29f1db0e242`**。四个分片 LFS SHA256、config/index/tokenizer 元数据 Git blob ID 固定于 `actor/config-7b.json`，取自 [Hugging Face 固定 revision API](https://huggingface.co/api/models/Qwen/Qwen2.5-Coder-7B-Instruct/revision/c03e6d358207e414f1eca0bb1891e29f1db0e242?blobs=true)，2026-10-25 核对。权重约 15.23GB，未在 Mac 下载或加载。载入前流式验全部分片 SHA、index 引用集合及元数据字节；行为身份使用分片 SHA 映射的 canonical digest，不伪装成单文件 SHA。
- 复用 rank16/alpha32/dropout0、七类 LoRA、BF16 matmul + FP32 residual/head/LoRA、microbatch1、原始 CISPO、GiGPO 和 checkpoint。1.5B 的单文件校验分支保留。7B 不能恢复 1.5B checkpoint 作为同一策略。
- Linux 使用 bubblewrap 的 mount/user/PID/network 等独立 namespace、空根、只读系统与 Python 路径、仅 `/workspace` 可写的持久源码，以及独立 `/tmp`。不挂载宿主 home、源码 cache、模型或私有 harness 文件；公开进程只收到公开 harness 代码。隔离探针验证宿主 sentinel 不可读、根外不可写、外网不可连、工作区可写。缺 bwrap/namespace 权限或探针失败即中止，无无隔离降级。
- `repo_prepare --pilot` 在目标 Linux 上先运行探针，再验证两个缺陷版本公开通过/私有失败、参考版本公开私有均通过，冻结任务/评分器/执行器/config/预算身份。Mac 预检不能代替 Linux 预检。
- `pilot_7b` 的 capability 模式只收集新的真实 rollout，输出 exact-context 与行为概率审计、A/B 非零优势数和成本；不调用更新。train 模式复用原 update，每轮只消费本轮新 on-policy batch；每轮保存 before/checkpoint，恢复只接受已消费 7B 边界。零优势依旧跳过，不是成果。
- 概率数值入口就是每轮 `audit.json`：cached 实采 old 与 exact-token teacher-force、current/old 对照、ratio 偏差、固定 atol=0.1；失败停机并保留原 old。不用 1.5B 的容差通过记录冒充 7B 已通过。16K 是资源候选，必须 GPU 实测；不预承诺 24GB 可运行，优先 48GB。

### 目标 Linux 主机命令

在项目根目录，先安装 `bubblewrap` 并按 `actor/requirements-gpu.txt` 准备 Python 3.11/3.12 + CUDA 依赖；源码 cache 从已有归档同步或 clone 到 `actor/repo_tasks.json` 指定目录。所有输出目录须全新。`BASE` 是持久盘绝对路径：

```sh
huggingface-cli download Qwen/Qwen2.5-Coder-7B-Instruct \
  --revision c03e6d358207e414f1eca0bb1891e29f1db0e242 --local-dir "$BASE"
python -B -m actor.sandbox_probe
python -B -m actor.repo_prepare --pilot actor/pilot-7b.json \
  --output training/artifacts/7b-linux-freeze-001
timeout --signal=TERM --kill-after=30s 10800s python -B -m actor.pilot_7b \
  --freeze training/artifacts/7b-linux-freeze-001/freeze.json \
  --model-path "$BASE" --output training/artifacts/7b-dev-001 \
  --mode capability --rounds 1 --hourly-cost "$HOURLY_PRICE"
```

费用字段为实付时价×程序墙钟的估计，须与实例账单核对；超时终止进程不代表停止实例计费，沿用租机自动结束与归档安排。程序内部会话/单条 alarm 和外部 timeout 双重限时，超时保留 pending 证据并中止，不把未完成采集当正常负奖励。

摸底后只调整开发任务与预算，记录更改后重新 freeze。若两个任务全失败或全成功，扩大/降低开发难度形成同任务组内自然方差；不要重放这次 batch 或制造优势。训练任务分布可训练后，冻结独立测试集、任务/预算/初始 Actor/seed/组大小/更新与总 Token 上限，A/B 各自采新数据，多轮开始。入口示例（新的输出目录，二者起始 config/seed/预算相同）：

```sh
timeout --kill-after=30s 10800s python -B -m actor.pilot_7b \
  --freeze "$FROZEN" --model-path "$BASE" --output "$NEW_A" \
  --mode train --advantage episode --rounds 10 --seed 20261025 --hourly-cost "$HOURLY_PRICE"
timeout --kill-after=30s 10800s python -B -m actor.pilot_7b \
  --freeze "$FROZEN" --model-path "$BASE" --output "$NEW_B" \
  --mode train --advantage gigpo --rounds 10 --seed 20261025 --hourly-cost "$HOURLY_PRICE"
```

这些是开发训练入口，不是已经冻结/完成的正式 A/B。正式评估与 C 协议仍按原 7B 计划预注册；先积累真实多轮学习曲线，再谈 Critic 增益。

## 4. 本轮验证边界

已通过的针对性检查（2026-10-25）：

```sh
TOKENIZERS_PARALLELISM=false .venv-prep/bin/python -B -m unittest \
  actor.preparation_tests \
  actor.repo_tests.RepositoryTests.test_symbol_read_edit_and_complete_snapshot_path_boundary \
  actor.multistep_tests
# 最初 8 项通过；随后新增共享 Token 预算/anchor 回归，并验证受影响的环境分组：
TOKENIZERS_PARALLELISM=false .venv-prep/bin/python -B -m unittest \
  actor.preparation_tests.PreparationTests.test_episode_token_pool_caps_generation_and_anchor \
  actor.gigpo_scope_tests
# 后一组 9 项通过，共 17 项不同的针对性测试。
```

历史语法审计完整覆盖 25 条；新增共享 Token 池测试用 tiny 随机数值 fixture 验证 3+2 Token 后停止，anchor 正确声明共享池，不作为 RL 证据。另单独通过 `actor.preparation_tests.PreparationTests.test_session_deadline_is_not_swallowed_as_candidate_tool_error`，验证会话超时不被当作候选 tool_error 吞掉，合计 18 项。缺陷/参考 Mac Seatbelt 评分预检也通过：每任务缺陷版 public=1/private=0、参考版 public=1/private=1，原始结果位于本地 `training/artifacts/project2-p0-mac-preflight-002/`。此目录冻结的是检查当时源码，仅为 Mac 评分证据；上机必须用最终源码重新生成 Linux freeze。`actor.pilot_7b --help` 导入与 CLI 检查通过。

本轮没有加载 7B、采样预训练 1.5B、训练 Critic、消费历史 batch 或租 GPU。

仍待目标 Linux/GPU：namespace 与隔离实测、7B 分片实际下载校验、16K 内存与训练峰值、cached/full-prefix 数值误差、真实 READ/EDIT/TEST 修复能力、可训练难度及非零优势、真实多轮参数更新/恢复和独立成功率/样本效率比较。准备完成不等于上述验证完成。

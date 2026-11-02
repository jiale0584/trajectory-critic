# Actor + CISPO 最小闭环验收（2026-10-22）

## 结论与边界

**已建立固定Qwen2.5-Coder-1.5B-Instruct + LoRA的可训练Actor，完成真实模型的两类CISPO更新：人工优势数值验收、真实Python测试奖励驱动的单轮Coding RL验收。两者均在Mac CPU/FP32执行，不能宣称CUDA/BF16或多步Coding Agent RL已成功。**

研究终点仍是 A=CISPO+轨迹优势、B=CISPO+GiGPO、C=B+Trajectory Critic 的公平策略改进比较。一次参数更新、3/8初始成功或更高动作logprob均不是该研究结果。本轮没有GiGPO实现、Critic重训、A/B/C规模实验、新API请求或付费GPU。

代码与操作入口：[`actor/README.zh-CN.md`](../actor/README.zh-CN.md)。配置：`actor/config.json`。模型revision `2e1fd397ee46e1388853d2af2c993145b0f1098a`，加载前核验已归档3,087,467,144 bytes权重SHA；没有修改Critic/S0产物或项目一。

## 两阶段实测

| 项目 | 阶段一：数值链路 | 阶段二：真实测试奖励 |
|---|---|---|
| 模型 | 真实固定1.5B，CPU/FP32 + rank16 LoRA | 独立从相同初始模型/LoRA开始 |
| 样本 | 1个输出，4个真实生成token | 2任务各4输出，574个生成token |
| 优势来源 | **人工+1**，不算环境RL | 实际独立Python测试reward的task内均值中心化 |
| 实际backward/step | 是 | 是，8个microbatch累计后一次step |
| loss | .0713561624 | −.0871074137 |
| clip前梯度L2 | 1.5487915277 | .1911756843 |
| LoRA参数delta L2 | **.0320716773** | **.0320358193** |
| 最大参数变化 | 9.99999975e−6 | 9.99998520e−6 |
| old snapshot | 参数SHA及原概率未变 | 参数SHA及原概率未变 |
| 保存与重载 | post-update token logprob逐项完全一致 | post-update token logprob逐项完全一致 |
| 该次进程耗时 | 31.73s | 最终复用样本更新进程76.30s，不含先前采集/诊断 |

两阶段实际可训练LoRA参数18,464,768；基础模型不更新。阶段一第一个生成token的重评分logprob从 −.2759723663 到 −.2025413513。阶段二first_index失败样本也保留，负优势无需伪造“更差答案”。全部loss、梯度和参数delta有限，策略版本已发生变化并保存：

- 共同初始／冻结behavior：`2259b5f7c971ce99ba4627656659bc0648a71d4e949aa7ab6f6d9c9df5c439f7`
- 阶段一更新后：`b8a27c5d753a065c7a13ace09df9014f4e5ea70cc9e042c5c1aed2aba198b529`
- 阶段二更新后：`0800e5774ee1969d5252750b4ed24f7998dd218ad67447cf6ae130de1c18c84a`

### 阶段二真实reward与优势

`tasks.json`、prompt、测试、解析和预算在采集前固定。最多2轮，每轮2任务×4样本，即16个唯一输出上限；第一轮已有非零优势，故只采了8个。没有剔除失败、人工替换输出或改变reward凑信号。

| task | 实测reward | 对应episode优势 |
|---|---|---|
| first_index | 0,0,0,1 | −.25,−.25,−.25,.75 |
| second_largest | 1,0,1,0 | .5,−.5,.5,−.5 |

共3个通过、5个失败，均在原始生成token上训练。失败包括CPU时间限额、截断／语法、错误结果与格式子集不符。评分器是有限Python纯函数测试环境（禁止imports/额外顶层代码，独立解释器、有限CPU/墙钟），不是SWE-bench，也不是多步工具Agent。没有更新后task成功率复测，不能声称一次更新已提高策略成功率。

## 必须保留的两次停止与恢复

1. `actor-cispo-001-cpu-reward`：首个输出命中评分子进程CPU limit（SIGXCPU −24），初版误记为环境invalid/null并停止，未执行更新。修复明确CPU超限分类，并以真实无限循环fixture验证。原结果不覆盖，后续复用完全相同token重新评分为预算内候选失败0。
2. `actor-cispo-001-cpu-reward-recovery`：取得全部8个样本及真实reward后，原CPU概率parity阈值1e−4未通过（max2.4604797e−4），停止于更新之前，未产生checkpoint。`actor.audit_numerics`在原8输出上比较LM head chunk16/1，最大误差分别2.46048e−4/2.37286e−4；mean2.30354e−5，ratio最大偏差约.0246%。
3. 显式校准CPU容差为1e−3，记录校准发生在开发数据上；保留旧失败，不宣称原1e−4通过，也不改写实际behavior logprob。`actor-cispo-001-cpu-reward-update`复用原8条、重新评分并执行更新；**没有额外采样这8条**。任何模型/采样/任务/训练预算变更仍拒绝恢复。

本轮唯一实际生成：阶段一1条 + 阶段二8条，共9条、578个生成token。初始失败/恢复目录是同一次有限试验的证据链，不是额外独立样本。4次有记录的执行进程累计284.61s，另有单测和无采样数值诊断。API/GPU租赁费用0；本地CPU计算不伪装为GPU算时。

## 算法与协议验收

最终13项CPU测试通过：

- causal shift的target位置与dense参考一致；padding不计梯度；temperature采样与重评分一致；同seed可重现tiny采样。
- 多轮上下文中的历史assistant/tool文本全部是prompt，只有本步新token参与loss。
- ratio1的loss和梯度精确预期；clip上下界不丢梯度；极大ratio稳定；old/adv不接收梯度。
- 正负优势使tiny真实LoRA的目标平均logprob分别上升／下降，参数delta非零。
- 可变长度microbatch累计等于全窗口token-mean；全平局、无token不执行optimizer（已有momentum也不漂移）。
- old adapter独立不变；更新后必须显式snapshot才能新采样；新snapshot拒绝旧batch。
- LoRA/optimizer/RNG保存恢复，tiny下一次更新bitwise一致；损坏checkpoint拒绝加载。
- 真实Python测试的正确/错误输出、明确CPU超限、基础设施OSError/null区别正确。

真实1.5B原始token/logprob/可见上下文/分组/环境状态/seed和采样配置已保存为JSONL；`behavior_record_hash`绑定不可变采样身份。`action_token_span`为完整当前assistant输出；真实工具解析/细粒度span待多步适配器接入。所有实际reward episode仅有step0，**非初态GiGPO自然锚点尚无观测**。历史DeepSeek的82对照没有混入本轮batch。

## GPU状态、证据与下一步

CUDA不可用，未租卡，未启动后台训练。**RTX4090 24GB峰值allocated/reserved均未测，报告字段为null。** GPU方案是同一固定模型BF16+两份FP32 LoRA、microbatch1、decoder gradient checkpointing、分块checkpointed LM log-softmax；安装与启动命令已准备。短smoke成功也不能替代8K context显存压力验收。GPU/BF16 cache parity及训练恢复均待真实GPU检查。

证据：

- `reports/actor-cispo-001.json`：两阶段数值、两次原失败、配置/源码SHA、checkpoint payload索引、tiny测试与CPU数值校准。
- `reports/actor-cispo-001-steps.jsonl`：9条唯一真实生成；字段包含token IDs、实际old logprob和真实reward证据。
- `reports/actor-cispo-cpu.json`：13项测试结果与tiny正负梯度／恢复数值。
- `reports/actor-cispo-fp32-calibration.json`：无新采样的原概率误差诊断。
- `training/artifacts/actor-cispo-001-cpu-numerical/` 与 `...-reward-update/`：标准PEFT current/behavior adapter、完整AdamW/RNG checkpoint、manifest与原始step。
- `training/artifacts/actor-cispo-001-cpu-reward/`、`...-reward-recovery/`：原始失败证据，不覆盖。

原始执行后新增的极端ratio诊断、stale batch拒绝及额外metadata校验不改变CISPO数值目标；最终版本由13项CPU测试覆盖，执行时源码SHA保留在原experiment记录，不能将最终源码hash追溯冒充原执行hash。

### Todo

- [x] 可训练Actor、固定模型/LoRA/模板版本、真实token/old概率协议。
- [x] 正确CISPO、token累计归一化、独立old snapshot与保存恢复。
- [x] 真实1.5B CPU/FP32人工优势参数更新。
- [x] 真实测试reward驱动的单轮Coding参数更新，失败与校准证据保留。
- [x] GPU脚本、操作说明与13项CPU验收。
- [ ] **P0：用户提供CUDA GPU后，执行单卡BF16两阶段smoke与8K显存/概率校验。**
- [ ] **P0：连接真实多步Agent工具循环，2任务各至少2步，终局reward回填与一次CISPO更新。**
- [ ] P1：在同一新Actor batch测非初态有效anchor覆盖，再实现GiGPO轨迹／局部优势。
- [ ] P1：随后才进入Critic增量和公平A/B/C；不由本轮基础设施成功推断策略增益。

# AB002 离线数值与逐合同诊断

日期：2026-10-26；分析基线 `d369e72`。**没有租 GPU、加载预训练模型、采样、重评分、backward 或参数更新。AB002 仍是被拒绝、未消费的历史批次。**

机器证据：[7b-ab-002-offline.json](../reports/7b-ab-002-offline.json)。工具直接读取完整归档成员，不解包覆盖历史目录；核对归档 SHA、原始 steps SHA、208 个 behavior record，连接原只读 GPU 诊断中的 teacher-force 数值。归档 SHA 为 `dcb443784646d8dcb4b145573e399a9490109f90c1307419120398c4b29e27c1`；steps SHA 为 `3615626cb4cff85ef3d7cadcc093a73f04a317798e6220ffeb55d918fc595556`。

## 1. 两个异常到底意味着什么

这里的 `.1` 是**绝对 logprob 差**，不是概率绝对误差。令 `δ=LP_teacher−LP_cached`，则相同权重下训练路径相对实采路径的比率为 `r=exp(δ)`。

| 项目 | addlist e021 / step3 | backoff e008 / step1 |
|---|---:|---:|
| 生成索引（0起）/ token ID / 文本 | 187 / 16949 / `EDIT` | 753 / 364 / ` '` |
| prompt / response 长度 | 1696 / 375 | 1850 / 768 |
| input target / 预测它的 hidden 索引 | 1883 / 1882 | 2603 / 2602 |
| LM head 16-token chunk / chunk内位置（0起） | 11 / 11 | 47 / 1 |
| 实采 cached LP | −1.0080146789550781 | −3.684471845626831 |
| teacher-force LP | −1.138559341430664 | −3.5831527709960938 |
| δ | −0.13054466247558594 | +0.1013190746307373 |
| cached 概率 | 0.3649427894 | 0.0251104334 |
| teacher-force 概率 | 0.3202801039 | 0.0277879510 |
| 概率绝对差 | 0.0446626856 | 0.0026775176 |
| teacher / cached 比率 | **0.8776172955** | **1.1066296829** |
| 当前 CISPO detached weight | 0.8776172955 | 1.1066296829 |
| CISPO 是否裁剪 | 否 | 否 |

e021 的 `EDIT` 是同一响应中第二条 EDIT 的头部；整条响应被多动作规则拒绝。e008 长输出到达 768 token 上限，EDIT 正文不完整，工具报错。**工具无效不等于这些 token 不是策略采样**；二者 mask 均为1，不能据此删除。

### 实际数值路径

代码：`actor/transport.py:Actor.generate/log_probs`，`actor/cispo.py:cispo_loss`。

1. 采样：固定 chat template → behavior adapter、eval、no_grad → prompt prefill，然后逐 token KV-cache（`use_cache=True`，只取最后一位 logits）→ FP32 head → FP32 `log_softmax` → `exp` → `multinomial`，当场记下该 token 的 LP。
2. 重评分：同一 prompt 与完整 response token IDs → behavior adapter、eval、无 cache 的完整 causal decoder → 按 target 前一位置取 hidden → 16 token 一块 FP32 head → `target_logit−logsumexp`。两侧均 temperature=1，无 top-p/top-k 截断。
3. 两侧 decoder 在 CUDA autocast 下使用 BF16 matmul，embedding/residual/head/LoRA 有既有 FP32 配方；TF32 和 BF16 reduced-precision reduction 均关闭。相同权重、输入、因果关系不保证不同张量形状/attention kernel 的浮点结果逐位相同。
4. 真正训练还将 current adapter 设为 train、开启 autograd/decoder 和 head checkpoint 重计算。已存 GPU 诊断是 **eval/no_grad teacher-force**，不能据此声称验证了可导 train 路径的 Jacobian 或 checkpoint backward。

208 个决策的 prompt/history/mask 重建已有通过记录。本次准确连接两个 token 的实采 LP 与诊断 LP，未发现索引偏移。两个位置既不接近5120总上限，也不在 LM head 的16-token分块边界；这削弱“长序列/OOM或块边界导致”的简单解释，**不排除 head GEMM 形状效应或 decoder 中累积的误差**。

`log_softmax` 与 `x−logsumexp` 的 FP32 实现差异、cached/full decoder GEMM、SDPA backend、train/eval、checkpoint 重计算是不同候选原因。缺少逐层 hidden、全词表 logits、实际 kernel trace，不能离线指定某个 CUDA 算子为根因。记录的 `exp(LP)` 是实现记录的分类概率；没有全词表输出，不能进一步量化 `exp` 后总和/`multinomial` 再归一化的浮点误差。

### 梯度影响：能算的与不能算的

当前 `epsilon_low=1, epsilon_high=.2`：

`L=−Σ A_t stopgrad(clamp(exp(LP_current−LP_old),0,1.2)) LP_current / N`，`N=20868`。

所以 `∂L/∂LP_current=−A_t w_t/N`，不是 PPO min-surrogate，也没有对 ratio 再求导。两异常的系数相对理想同策略 `w=1` 分别偏 **−12.23827% / +10.66297%**；没有翻转优势符号，也没有触发 `.2` 上裁剪（其 log 边界是 `log(1.2)=.18232156`）。

- **本批实际影响：** 24条回报全0，任务中心化 `A_E=0`，所有环境组 `A_S=0`；A/B 的 loss 系数均为0。若走到 update，它会在可导评分前直接 skip。真实执行因 parity 先失败，backward/step 仍0，未消费轮数仍0。
- **非零优势的反事实系数敏感性：** 若只令这两个 token 的 `|A|≤1`，相对 `w=1` 的绝对系数误差分别 ≤`5.86461e−6`、`5.10972e−6`，合计 ≤`1.09743e−5`；若 B 的 `|A_E+A_S|≤2`，此界翻倍。这是系数 L1 界，**不是参数梯度范数或更新误差界**。
- 原全批 GPU 统计 max/mean/P99 `|δ|=.13054466/.0004811242/.0136681432`，仅2/20868（约0.009584%）超`.1`。由均值与最大值可得所有 token 的平均 `|exp(δ)−1| ≤ exp(max|δ|)·mean|δ| ≈ .00054822`（上界约0.05483%）。它不等于实测 ratio 均值，也不能排除大 Jacobian、梯度抵消或 Adam 非线性放大。
- 归档 GPU 诊断保存了全批聚合统计、逐决策统计及 top errors，**没有保存20868个完整 teacher-force LP**。本次不伪造全量 ratio 直方图/clip fraction、KL或参数梯度；两个异常的局部系数用 CPU autograd 针对性检查通过。

### 原硬停止规则是否充分

**执行上有依据，作为普适科学边界则证据不足。** 冻结的 v1 明确要求 max logprob error≤.1，按它停止保住了预注册与 old 的真实性；历史拒绝结论必须保留。但 `.1` 没有从梯度偏差预算或学习稳定性推导出来，也不是 CISPO 裁剪边界。它在正/负方向分别对应 `r=1.10517/.90484`，不是对称10%概率误差。用单个最大值决定整批是否可学习还会随 token 数增加而更容易被极端值触发。

因此不能由这两点推出“这一批会造成错误更新”，更不能推出“改成.15就安全”。本次**不调整阈值、不移动零优势判断绕过审计、不更换 old、不恢复该批训练**。下一版先做固定 token 数值定位，保持原`.1`准入线；若无法通过，停留诊断阶段。未来若要提出不同数值风险判据，须独立定义误差/梯度预算、验证并另注册，不能追认本批。

## 2. 六合同逐 episode 根因

下表所有终局 reward=0。终局错误是 suite 实际观察的首批错误，**不是证明其后所有边界也失败或通过**；完整动作、公开输出、最终 suite 原文在机器证据 `episode_evidence`。

| 合同 / episode | 实际操作与终止 | 终局证据与主要瓶颈 |
|---|---|---|
| replace e000 | 1 READ、6 EDIT、5 TEST；决策耗尽 | 猜 `self.mappings`；AttributeError。未读构造器核对字段 |
| replace e001 | 同上；决策耗尽 | `hasattr` 等兜底直接返回输入；`abcabc` 未变成 `xzxz`，破坏非空替换 |
| replace e002 | 1 READ、3 EDIT、3 TEST、FINISH | 同上，主动结束仍未修正正常路径 |
| replace e003 | 1 READ、6 EDIT、5 TEST；决策耗尽 | 猜 `self._replacements`；AttributeError，重复错误假设 |
| ISO e004 | READ→EDIT→TEST→FINISH | 将分离出的字符串 `1` 当作数值1乘1e6；microsecond越界 |
| ISO e005 | 同上 | 检查 `len(dt_args)==9`，真实分割为7项；`.1` 仍1而不是100000 |
| ISO e006 | 2 READ、EDIT、TEST、FINISH | 提前转int丢前导零，再乘1e6；microsecond越界 |
| ISO e007 | READ→EDIT→TEST→FINISH | 对int做 `'.' in dt_args[6]`；TypeError；还有未触及的越界pop路径 |
| backoff e008 | 1 READ、3 EDIT、LIST、2 TEST；context limit | 一次合法替换把生成器循环丢掉，返回None；终局None不可迭代 |
| backoff e009 | 1 READ、4 EDIT；context limit | 长正文多次截断，最终仍旧 `log(...,1)` 除零 |
| backoff e010 | 2 READ、2 EDIT；context limit | 同类正文/长度阻塞，旧除零仍在 |
| backoff e011 | 1 READ、11 EDIT；决策耗尽 | 多次错误EDIT未解决除零；不是把决策数加大即可修复 |
| Indexed e012 | 4 READ、4 EDIT、TEST、FINISH | `max(0,None)` TypeError；已有多方法编辑仍错误 |
| Indexed e013 | 12次parse failure；决策耗尽 | 无有效读改测，缺陷原样留下，负islice边界ValueError |
| Indexed e014 | 4 READ、5 EDIT、TEST、FINISH | 与e012同类 `max(0,None)`；真实共享非初态但都失败 |
| Indexed e015 | 4 READ、4 EDIT、TEST、FINISH | apparent/real index 混用，负islice边界ValueError；溢出校验也未充分解决 |
| JSONL e016 | 8次parse failure后3 EDIT、TEST；决策耗尽 | 捏造构造器参数/成员，丢 `rel_seek`；TypeError |
| JSONL e017 | READ后4 EDIT均错误；context limit | 输出整个类且长docstring截断；终局247，无JSON |
| JSONL e018 | 12次parse failure；决策耗尽 | 无修改；终局247，无JSON |
| JSONL e019 | READ批次+READ、EDIT、TEST、FINISH | alignment循环仍未处理read返回空串；终局247，无JSON |
| addlist e020 | 7 READ、5次parse failure；决策耗尽 | 无EDIT，保留生成器耗尽及空迭代器错误 |
| addlist e021 | READ批次、11 EDIT均tool_error；决策耗尽 | 混合两份EDIT/TEST，且正文仍双遍历；无有效修改 |
| addlist e022 | READ、6 EDIT、5 TEST；决策耗尽 | 猜memberdict、误用返回标量的 `self.setdefault`，链表/values不一致；没有完成两份修复 |
| addlist e023 | 2 READ、2 EDIT、TEST、FINISH | 两文件均合法修改但仍双遍历；保留核心生成器bug和空key问题 |

### 各合同的难度结构与可修方向

- **replace：低补丁复杂度不等于低观测难度。** `sub` 本身只一行，但有效字段 `group_map` 定义在 `__init__`；四条各只一次READ。需要读 `sub/__init__/_get_value` 再编辑，而不是在任务文字中直接送字段/补丁。完整合同仍适合作为短多步候选。
- **ISO：合法语义失败，最有价值的校准候选。** `_NONDIGIT_RE.split` 已把点去掉；在int转换前保留位数字符串才能处理前导零、补齐和截断。四条均测试后主动结束，说明当前public只测整秒给出虚假完成感；预算不是主因。新public应有独立小数示例，私测保留更多位数和回归。
- **backoff：长函数替换成本与多约束耦合。** 完整docstring反复占满768输出、增长context；factor=1和count/repeat/zero-start/旧校验一起修，难度高于“中”。下一版核心分布先移出；未来单独合同校准或选更短的真实修复族，不能靠删旧测试使其成功。
- **Indexed：一次合并两次上游修复，放大依赖面。** 切片对 apparent indices 归一化与整数/pop溢出不是一个同等简单改动。下一版新ID只要求切片族，明确现存整数溢出不在新目标；保留合法整数与pop的既有正常行为回归，不把它称为完整修复。
- **JSONL：构造/seek/alignment/EOF循环和运行限制耦合。** 247与无JSON支持候选限制退出，不足以离线证明每条是同一种信号/死循环；原0不改。core先移出，后续独立EOF合同须新checkout/新测试及单独校准。
- **addlist：真实跨文件可验证，但二元联合成功更难。** e023证明两份合法修改自然发生，不证明已会修复。需要读取helper、理解 `super().setdefault` 与override区别；新公开反馈覆盖一次性迭代器与空key的代表情况，并保留联合私测、两份实现一致性。它是两阶段状态分叉候选，不是已验证“可学”的任务。

当前public大多只测缺陷版本来通过的正常路径。保留独立私测有必要，但公开TEST完全不触及任务所述bug，会使合法错误修改获得“可结束”的反馈。**为新版本增加代表性bug反馈是可学习性设计，不是给历史失败加分**；不向Actor展示私测、不加过程奖励。新public也不应覆盖所有私测输入。

## 3. 非初态分叉的实际条件

新离线检查找到两个跨episode非初态组：

| 任务 / anchor前缀 | occurrence / episode | 动作 / prompt种数 | 回报方差 |
|---|---|---|---:|
| Indexed / `4100ec4a78de` | 5；e012×2、e014×3 | 5 / 5 | 0 |
| replace / `04086ff9f845` | 6；e001×4、e002×2 | 4 / 6 | 0 |

前者到相同文件状态时已剩10或6次决策；后者也有6与10次剩余决策等差异。它们不是同一个完整策略状态：prompt/history及剩余生成量、时间预算不同。论文式环境聚合允许这些差异，但**不同动作/文件状态匹配不等于受控因果动作价值**。

必要条件：同一 task/初始仓库身份 → 自然独立episode到达**字节完全相同、确实改动过**的非初态 → 尚有未完成的可修义务且预算够继续 → 后续有效决策/后缀产生不同终局回报。terminal-only、gamma=1下，同episode的TEST/FINISH重访永远同回报；仅单episode组不可能提供这种方差。相同完整补丁后的成功收尾也没有辨别力。

设计上优先两阶段缺陷：第一处短而规范的修复易自然收敛到相同文本，第二处需要进一步读改测，可能正确、遗漏或回归。addlist两份实现符合候选结构；但实际文本是否相同、剩余义务是否成立，必须从自然轨迹验证，不以模型提示固定首补丁、不canonicalize文件、不合并“语义相似”状态、不恢复中间状态补采。单函数ISO更可能只有终态重访，可提供episode信号，不能独担局部信用实验。

下一版同时记录：精确环境匹配、跨episode组成、return variance、有效工具动作而非raw文字种数、prompt/budget差异、首个分歧后缀、非初态 `A_S` 非零tokens及真实额外梯度。对成功/失败但历史预算不同的组，只称聚合状态信用信号；受控Q(s,a)研究仍需更强条件，不能提前宣称Critic可识别。

## 4. 本地最小修复及复现

`actor/repo_environment.py` 仅在匹配EDIT的完整source fence前对payload调用`.strip()`。既有单完整函数、同名、禁止decorator、多动作拒绝、路径约束仍由原执行器负责。没有拆分多EDIT、推断缺失def或修改生成mask。该代码变化使旧freeze身份不再适用于新运行，必须新版本冻结。

语法检查直接读归档：dev的21个完整单函数fence空行payload可被正确解析，train同类可修计数仍0。**没有执行这些旧动作，不推断修复后的历史成功率。** e017的整个类、截断正文不属于这21例。

```sh
.venv-prep/bin/python -B -m training.analysis.ab002_offline \
  --output reports/7b-ab-002-offline-recheck.json
TOKENIZERS_PARALLELISM=false .venv-prep/bin/python -B -m unittest \
  training.analysis.test_ab002_offline \
  actor.ab_tests.ABTests.test_explicit_read_wrapper_only_and_no_body_inference
```

输出须新路径；`write_new`拒绝覆盖已有结果。针对性检查3项通过：真实历史fence样例、正负/零优势及裁剪情形的CISPO导数、原READ兼容/拒绝规则。下一版设计与GPU待验证清单见 [AB v2提案](PROJECT2_7B_AB_V2_PROPOSAL.zh-CN.md)，决策成本见[独立复盘](PROJECT2_EXPERIMENT_DECISION_POSTMORTEM.zh-CN.md)。

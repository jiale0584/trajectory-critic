# 真实多文件 Coding Agent + GiGPO 单批次机制验收 001

**真实固定批次已执行并完成审计/保存恢复，但本轮没有验收到非零GiGPO-CISPO更新。** 两个真实仓库各4条rollout全部失败，`A_E=A_S=A_B=0`。A/B均正确跳过backward和optimizer.step，参数没有变化，不能把零目标记录或tiny单测当作完成了真实非零RL更新。状态重访率很高，局部信号为零的直接原因是return没有差异；本轮不证明B优于A，也不证明Critic有收益。

机器证据：[结果](multifile-gigpo-001/final/result.json)、[完整轨迹](multifile-gigpo-001/final/steps.jsonl)、[工具/文件统计](multifile-gigpo-001/final/summary.json)、[三口径审计](multifile-gigpo-001/final/gigpo-audit.json)、[A/B对照](multifile-gigpo-001/final/gradient-comparison.json)、[独立重评分](multifile-gigpo-001/final/offline-regrade.json)。

## 1. 固定任务、来源与独立测试

基线 `a57925a`。真实采样前冻结文件：`training/artifacts/multifile-freeze-001/freeze.json`。使用 `Qwen/Qwen2.5-Coder-1.5B-Instruct` revision `2e1fd397ee46e1388853d2af2c993145b0f1098a`、原LoRA rank16/alpha32/dropout0及七类投影（18,464,768可训练参数），来源是上一轮已消费的 `training/artifacts/gigpo-anchor-baseline-001/checkpoint`，恢复后复制当前Actor为本批唯一冻结Behavior。CPU/FP32、4 threads，未加载7B或租用GPU。

| 任务 | 真实仓库与缺陷提交 | 上游修复提交 | 实际问题 |
|---|---|---|---|
| boltons-addlist-iterators | https://github.com/mahmoud/boltons ，`d45cc414e33aa4e08a73e0993574df4397e2e9db` | `a1ea1030ed85137e999c0bd9b11d16368d3ab241` | `OrderedMultiDict.addlist`遍历同一个一次性迭代器两次，导致内部链表与values不一致；空生成器也留下错误key。`dictutils.py`和`urlutils.py`有两份独立实现，任务要求修复两者。 |
| more-itertools-ichunked-boundaries | https://github.com/more-itertools/more-itertools ，`790bb0bb2c03e7a07282e5f16f4b1fde35b8fcf5` | `f89d7a3331ba6b5421273e556c0a738e3dd1dd35` | `ichunked`在n=0、非空输入时错误且消耗源，负n泄漏islice错误文案；需理解`more.py`中`chunked/ichunked`、`recipes.py`的`take`及包导出，保留正块大小与乱序读取行为。 |

任务不是人为植入bug或单文件字符串替换fixture：直接使用上游修复的真实父提交，经`git archive`完整提取，分别有 **112/39个文件**，不带`.git`历史，Actor无法从参考提交查补丁。许可文件SHA、完整初始tree、上游回归测试文件SHA和任务描述均在冻结证据中。两个任务均有跨文件信息/依赖要求；具体Actor是否真正完成跨文件读取和修改，按实际轨迹另报，不能用任务设计代替能力证据。

私有测试由上游新增回归用例改写为stdlib unittest：boltons验证两份实现的list、iterator/generator、empty行为及内部一致性（3个测试方法）；more-itertools验证正常分块、零长度不消耗、负值错误和乱序读取（4个方法）。这是冻结的目标回归测试，不宣称运行了上游整个测试套件。公开TEST各有1个正常行为smoke方法，缺陷版原本就能通过。

**采样前预验收：** 两个缺陷revision均公开测试通过、私有测试失败；对应上游修复revision均公开及私有测试通过。参考版本只用于事先验证任务/评分器，未放入Actor工作区或用于训练优势。公开与私有测试采用不同harness进程代码，私有测试代码没有进入公开TEST进程或Actor可读目录。

预验收中曾因Seatbelt对venv Python符号链接路径的权限判断失败而返回null；改用同版本解释器的规范真实路径后验证通过。失败保存在本地`multifile-preflight-001/002`，没有伪装成候选失败Reward，也没有Actor采样。公开/私有harness分离后重新执行最终冻结预验收，之后才启动本批采样。

## 2. 最小工程增量与冻结协议

| 文件 | 实现 |
|---|---|
| `actor/repo_tasks.json`、`repo_prepare.py` | 固定任务/版本/预算/评分规则，缺陷版与上游参考预验收，冻结Actor checkpoint与执行器/harness SHA |
| `actor/repo_environment.py` | 真实完整仓库归档、内容寻址blob/完整状态清单、符号读取/函数编辑、隔离公开/私有测试 |
| `actor/repo_public_harness.py`、`repo_harness.py` | 分离的真实包导入/独立解释器unittest测试，不再使用单函数AST评分 |
| `actor/multistep.py` | 在原`collect_episode()`中加入可选环境适配器；原单文件默认路径保留，采样/反馈/原始Token协议复用 |
| `actor/anchors.py` | 支持完整仓库快照和真实repository identity，原单文件payload仍兼容 |
| `actor/train_step.py` | 原CISPO的可选未裁剪梯度观察回调和gradient-only A分支；默认优化路径不变，无另一套loss/优化器 |
| `actor/gradient_compare.py`、`multifile.py` | 顺序独立恢复同一快照，A只求梯度，B求梯度并条件更新；实际总梯度和状态类型聚合差异 |
| `actor/repo_tests.py`、`multifile_report.py` | 3项工具/梯度回归及真实证据导出、最终文件树独立重评分 |

**预算固定：** 2任务×4条独立rollout、每条最多6次Actor决策、每次最多256新Token；全部采样结束后才允许更新。Actor自主输出`READ path symbol`、`EDIT path symbol`及完整函数代码、LIST、TEST或FINISH。一次决策只允许一个动作；不从裸函数推断EDIT，不把多动作计划拆成预置执行序列。EDIT只作显式完整函数的语法缩进/单围栏提取，不修复算法。格式错误消耗决策预算并返回解析错误，不追加采样或更换任务。

READ可聚焦真正的函数/类/方法，避免把大型模块强塞进上下文；EDIT修改实际源文件中对应函数，后续测试导入实际完整模块。stdout/stderr可见输出固定上限6000字符，截断标记/hash记录；原始生成tokens不截断、不改写。prompt+预算超8192时在生成前停止，历史观察不做依赖候选结果的清洗。

### 状态等价与隔离

- 记录完整归档工作树所有文件/删除状态、原始字节SHA256、大小、模式、symlink目标；Git元数据未提取，index明确为null。所有初始及候选内容blob保留本地，Git小证据仅导出新候选blob，初始源可由固定Git revision恢复。
- 文件内容、模式、逻辑cwd、执行器/评分器/Python/固定环境及无未完成进程构成环境identity。mtime不计：允许工具只读内容/编辑函数，候选测试总在独立拷贝中、禁用bytecode，mtime不影响本任务允许的行为。目录元数据在工具契约下不变。没有为提高匹配率忽略真实文件差异。
- 原论文式B按环境状态全部出现次数分组，包含初态与同episode重访；`F_norm=1, gamma=1, omega=1`。非初态环境与完整Prompt/环境/预算/策略的strict诊断分别报告，strict无有效组不会裁掉B。
- 每个rollout全新临时目录；公开测试和终局测试各在新的完整文件树拷贝中运行。Mac Seatbelt禁止网络、进程派生及评分目录外写入，并限制宿主home读取；候选不能污染项目/别的rollout。子进程3 CPU秒、8秒wall timeout、1MiB输出文件上限、128 FD。
- 私有评分代码与维护者参考补丁不在Actor工作区；私有Reward仅在episode结束后写入轨迹，不回传给后续决策。公开输出路径仅作逻辑根替换，原始输出在带外证据保留。

完整内容通过`blob SHA → 本地原始字节`去重，避免每step重复复制整个仓库。冻结`archive_sha256`字段沿用本实现`SHA256(canonical JSON(hex(tar bytes)))`身份约定；逐文件`sha256`/许可/源码SHA是原始文件字节SHA256，完整初始状态另有canonical tree SHA。重建以固定revision和完整逐文件状态为准，不将该archive身份冒充`shasum`对原始tar的值。

### A/B梯度机制

采样前保存的`before/`是唯一A/B起点。释放采样Actor后独立恢复A及其optimizer，调用原`update(..., apply_optimizer=False)`观察未裁剪梯度，验证Actor及optimizer未变；再释放A，独立恢复相同`before/`为B，验证相同Actor版本/optimizer SHA后，使用原CISPO和论文式组合优势求梯度并条件执行一次step。不是先更新A再从A继续B。

保存总梯度和按task×首动作/初态环境重访/非初态聚合的真实梯度向量，比较范数、差的L2、cosine和类别分解残差；逐决策保留实际A/B梯度增量范数及优势线性关系的预测误差。类别差异是实际向量相减；单步线性预测明确标记，不拿它替代实际总梯度对照。零梯度时cosine为null，不强置为1。

## 3. 实际命令

项目根目录执行，输出目录均为新目录。首次准备的两个源码cache只做clone/固定提交读取，未放入Actor上下文：

```sh
git clone https://github.com/mahmoud/boltons.git training/artifacts/multifile-source-boltons
git clone https://github.com/more-itertools/more-itertools.git training/artifacts/multifile-source-more-itertools
TOKENIZERS_PARALLELISM=false .venv-prep/bin/python -B -m unittest \
  actor.repo_tests actor.multistep_tests actor.gigpo_scope_tests
.venv-prep/bin/python -B -m actor.repo_prepare --output training/artifacts/multifile-freeze-001
BASE=training/artifacts/gpu-execution-gpu-instance-e59af4d7/base-model-2e1fd397ee46e1388853d2af2c993145b0f1098a
TOKENIZERS_PARALLELISM=false .venv-prep/bin/python -B -m actor.multifile \
  --freeze training/artifacts/multifile-freeze-001/freeze.json --model-path "$BASE" \
  --output training/artifacts/multifile-gigpo-001
```

14项必要测试通过（3项新工具/梯度、3项原多步、8项三口径回归）。工具测试验证真实文件替换和路径边界；梯度测试用明确的tiny数值fixture验证独立A/B、两倍优势对应两倍未裁剪梯度、A参数不变/B真实step，以及零优势不执行momentum step。不将这些tiny测试当作本次1.5B真实RL验收。

## 4. 固定批次真实结果

固定8条全部采完：**46次独立Actor决策、2616个实际生成Token**，其中2513个是非首步生成。没有换任务、重采成功样本或增加rollout。

| episode | 任务 | 决策 | 实际dispatch | 实际文件读取/修改 | 终局Reward |
|---|---|---:|---:|---|---:|
| e000 | boltons | 6 | 0 | 六次多动作/格式失败，无文件操作 | 0 |
| e001 | boltons | 6 | 2 | 两次尝试读取字面量`path`均失败，另四次解析失败 | 0 |
| e002 | boltons | 6 | 2 | LIST、公开TEST；另四次解析失败 | 0 |
| e003 | boltons | 6 | 6 | 三次成功READ涉及`urlutils.py`与`dictutils.py`；三次EDIT中一次真实写入URL模块，两次错误 | 0 |
| e004 | more-itertools | 4 | 3 | 公开TEST、LIST、FINISH；一次解析失败 | 0 |
| e005 | more-itertools | 6 | 4 | 四次错误路径READ，另两次解析失败 | 0 |
| e006 | more-itertools | 6 | 0 | 六次解析失败 | 0 |
| e007 | more-itertools | 6 | 4 | 四次READ同一个`more.py`，另两次解析失败；没有读取recipes helper | 0 |

工具合计 **21次dispatch**：READ 13、EDIT 3、LIST 2、TEST 2、FINISH 1。状态为13次ok、8次tool_error、25次invalid_action。成功READ为7次，集中在e003/e007；e003确有真实跨文件读取及后续独立决策，不能把其他失败轨迹也称作完成了跨文件分析。

e003成功EDIT只改变了`urlutils.py`中的排版/空行，算法仍遍历一次性迭代器两次；并未完成bug修复，也没有修改第二份实现。more-itertools没有成功EDIT。因此**两个任务各0/4成功，总计0成功、8失败**。终局均为正常候选失败，非基础设施null；两个公开TEST通过不等于私有回归通过。

典型模型输出包括一次回答多条READ/EDIT计划、把schema占位词`path qualified_symbol`当真实路径、重复原方法而没有修复，以及向单函数EDIT payload夹入下一条指令。解析器没有把一次长输出拆成多次Actor决策，也没有代写正确代码。e007反复整文件READ而不使用聚焦symbol读取，还增加了长上下文CPU成本。

**实际能力结论：** 多文件真实环境和完整导入测试链路运行了，boltons存在有效跨文件读取轨迹；但未解决任一bug，more-itertools的跨文件依赖分析也未验收到。这些失败不是任务/工具预验收的成功所能替代。

## 5. GiGPO三种口径及优势贡献

| 指标 | 论文式全部环境 | 非初态环境 | Strict全部状态诊断 |
|---|---:|---:|---:|
| 候选决策 / Token分母 | 46 / 2616 | 1 / 200 | 46 / 2616 |
| key组数与分布 | 3：size23、22、1 | 1个singleton | 40：38个size1、2个size4 |
| size≥2匹配组 | 2 | 0 | 2 |
| singleton组 | 1 | 1 | 38 |
| 跨episode组 | 2 | 0 | 2 |
| 含同episode重访的组 | 2（均为混合跨episode初态组） | 0 | 0 |
| 纯同episode的匹配组 | 0 | 0 | 0 |
| 有非零局部优势的组 | **0** | **0** | **0** |
| 非零`A_S`决策 / Token | **0 / 0** | **0 / 0** | **0 / 0** |
| 非零局部信号覆盖率 | **0% / 0%** | **0% / 0%** | **0% / 0%** |

须区分“状态重访”与“局部学习信号”：论文式匹配组覆盖 **45/46=97.8261%决策、2416/2616=92.3547%生成Token**，并不缺少重访；但Reward全0导致组内return方差全0。Strict匹配仅覆盖两个任务的初始决策（8/46决策、103/2616 tokens），旧strict非初态子集为1个singleton。B使用的仍是完整论文式环境组，并非被strict门槛关掉。

| 论文式状态组 | episode出现次数 | 不同原始动作Token序列 | Return方差 | `A_S` |
|---|---|---:|---:|---:|
| boltons初始环境，size23 | 6、6、6、5 | 19 | 0 | 全0 |
| more-itertools初始环境，size22 | 4、6、6、6 | 20 | 0 | 全0 |
| boltons排版修改后的环境，size1 | e003 step5一次 | 1 | 0 | 0 |

19/20种原始序列包含格式失败与错误工具调用，不代表19/20种有效编辑。论文式有106对同episode重访、378对跨episode出现，跨episode原始动作全部不同；同episode的return差和所有组方差均为0。没有把不同动作数误当作成功/失败差异。

优势按状态类型分解：step0有8决策/103 tokens，初态环境后续重访37决策/2313 tokens，非初态1决策/200 tokens；三类的`A_E/A_S/A_B`贡献全部为0。按episode组成分解，跨episode组覆盖45决策/2416 tokens，其余1决策/200 tokens属于singleton，也全部为0。

**A/B优势对照：** 每任务4条episode回报均为0，episode中心化`A_E=0`；完整环境组中心化`A_S=0`；`A_B=A_E+A_S=0`。全部46个决策逐项相等，非零局部优势决策/Token数为0。这里的额外学习信号为零是**输入回报没有差异**，不是发现了非零局部梯度之间的抵消，也不是证明GiGPO在更复杂仓库普遍无效。

严格诊断保留真实模型可见上下文。错误路径READ的OSError含临时绝对路径，这些实际观察未事后抹去；环境key本身不含临时root，但后续strict匹配会受真实错误反馈中的路径噪声影响。这是本冻结协议的诊断限制，正式7B前应统一预注册逻辑路径错误反馈，不可事后改旧context来提高匹配率。

## 6. A/B零目标对照、CISPO门控及恢复

| 项目 | 实测 |
|---|---|
| A/B起点 | 分别独立恢复同一个`before/`，Actor和optimizer初态校验相等 |
| 初始optimizer状态SHA | `004ec79517c71a60632fc6bdd4efba1f64ba982f5fda5fcb208595d2d4d1f47b` |
| A / B状态 | 均`skipped_zero_advantage` |
| 非零可训练优势决策 / Token | 0 / 0 |
| 本批真实1.5B backward / optimizer.step | **0 / 0** |
| A / B梯度向量L2 | 0 / 0（零目标门控，非一次非零反传的结果） |
| `||g_B−g_A||` | 0 |
| cosine / 相对A差异 | **null / null**，零向量方向无定义，不填1 |
| 状态类型梯度类别 | 未创建非零反传类别，`category_differences={}` |
| 首动作更新前后最大logprob差 | 0 |
| LoRA/Behavior | 都没有参数更新，版本和权重文件字节不变 |

这里不是“有非零GiGPO梯度但恰好抵消”：输入优势本身全0，所以原`update()`在计算图/step前返回。真实梯度传播的正例只在14项必要tiny回归测试中验证；本批零目标向量按数学梯度0保存，**不能据此声称已经做了真实1.5B反传或验证非零A/B梯度差**。即便已有optimizer momentum，也没有用零优势执行step制造漂移。

Actor/Behavior始终为 `1f929a8d4de9fd8938684bdd3f150afcd2725a91ef846d9f283caa0ea1173b05`，update index和behavior update index前后都为2。当前/Behavior adapter在两个checkpoint中的safetensors SHA均为 `2ad80f8dc4a7be97b58032e686520571a6da6f1146754c6cb6d927d1da218d49`。`batch_consumed`从false变true，明确标记这批已审计的真实数据不能重放成新的训练更新。

### Token mask与真实采样概率

46个实际prompt均按原chat template精确重建，2616个生成tokens与attention/action span/logprob长度一致；prompt、工具返回、历史assistant及padding均不参与当前step策略梯度。实际采样为temperature=1、top_p=1、top_k=0的完整支持categorical，记录生成当场的cached behavior logprob，未用重评分值覆盖。

| 概率检查 | 实测 |
|---|---:|
| cached vs frozen-behavior teacher-force最大绝对差 | 0.000324115157127 |
| 平均绝对差 | 0.0000298091126751 |
| 最大importance-ratio偏差 | 0.000324070453644，约0.03241% |
| CPU既定容差 | 0.001，未修改 |
| 零目标处理后的frozen-behavior最大差 | 同上 |

这些检查证明采样数据与当前Actor概率路径一致，不等于非零策略更新。当前batch的loss/backward被如实跳过，不能把2616个已记录生成tokens写成2616个已训练tokens。

### 保存、重载与终局重放

`before/`、`checkpoint/`保存完整current/behavior PEFT、optimizer、tokenizer、Python/NumPy/Torch RNG和游标。最后释放模型/optimizer并从固定base重新重载，optimizer、RNG、cursor、Actor版本、Behavior版本、动作logprob **6项精确恢复检查全部通过**；这是skip边界恢复，不是更新后变化恢复。导出时另核验两套checkpoint全部payload SHA。

随后不调用Actor，按固定Git归档+候选blob重建8个完整最终文件树，逐项比较记录的源文件SHA/模式，再用冻结harness、执行器和Python身份重新独立评分，复现8个0。没有再次训练，也没有改写原奖励。

实际导出命令：

```sh
.venv-prep/bin/python -B -m actor.multifile_report \
  --run training/artifacts/multifile-gigpo-001 --regrade \
  --freeze-directory training/artifacts/multifile-freeze-001 \
  --export reports/multifile-gigpo-001/final
```

大权重、全量初始blob和A/B原始梯度向量在本地`training/artifacts/multifile-gigpo-001/`；Git小证据含46份生成前锚点、完整JSONL、完整工作树清单、候选新blob、预验收/冻结数据、梯度统计、结果和checkpoint manifests。原历史数据及报告保持不变。

## 7. 时间与成本

| 时间口径 | 实测 |
|---|---:|
| 真实采样阶段，含初始模型恢复/保存、工具与终局评分 | 1066.610590秒，17分46.61秒 |
| 46次Actor生成记录的墙钟之和 | 1054.549671秒 |
| 全pipeline，含数值审计、独立A/B恢复/零目标处理、保存与重载 | **2607.074340秒，43分27.07秒** |
| 采样结束后的数值/保存恢复等阶段 | 1540.463750秒；不是反向训练耗时 |
| 新增付费GPU / 模型API费用 | **0** |

累计prompt输入50,504 tokens（包含重复历史前缀），最大单步prompt为7377 tokens；4次整文件READ触发固定6000字符可见输出上限。长前缀CPU重评分/核验耗时明显，不能把43分钟报告成“训练了43分钟”。本口径不含源码下载、前置预验收/单测、后续离线重评分和文档/Git操作；完整工程会话墙钟与本地电费未测量。

本轮缺少非零更新的直接瓶颈是Actor任务/工具能力与零奖励方差，**不是因为本地OOM而把原本有信号的更新漏做**。不需要为本批零优势补租GPU或制造奖励差异。

## 8. 验收结论与明确Todo

| 分类 | 结论 |
|---|---|
| **真实验收通过** | 两个固定真实上游多文件仓库；缺陷/参考评分预验收；8条固定新鲜on-policy rollout；真实工具/独立终局评分；完整Token/概率/mask；三口径统计；独立A/B同初态恢复；零优势门控；checkpoint skip边界恢复；完整最终文件树独立重评分 |
| **能力部分未达到** | boltons实际跨两文件读取但未修复；more-itertools未观察到跨文件依赖分析；没有任何成功episode |
| **机制运行但没有学习信号** | 状态重访与不同动作存在，但return全0，A_E/A_S全0；没有非零额外GiGPO梯度，零目标方向无定义 |
| **本轮未验收** | 非零真实1.5B B backward/optimizer.step、参数与概率发生RL驱动变化、非零A/B梯度差或相同动作的非零局部梯度抵消 |
| **尚未证明** | B优于A的成功率、样本效率或成本收益；7B效果；C/Critic的增益 |

- **已完成 / 本轮：** 必要工程、多文件真实固定实验、负结果分析、独立复核、报告和Git交付。不追加采样掩盖失败。
- **下一阶段P0：** 按 [`ACTOR_7B_AB_PREPARATION.zh-CN.md`](../plans/ACTOR_7B_AB_PREPARATION.zh-CN.md)准备正式7B硬件与等价隔离后端、固定模型revision/数值/内存验收。先确认工具协议能力，避免将格式失效批次误作学习机制正例。
- **下一阶段P1：** 冻结同任务划分、同工具/token预算、多seed的A/B训练协议；继续报告论文式总信号、非初态新增信号和strict诊断，使用新鲜on-policy数据验证修正B的非零更新及梯度差。零信号批次仍必须保留，不按结果无限补采。
- **后续C：** 在公平7B A/B基线建立后，另行计划受控动作价值Trajectory Critic，研究其是否在GiGPO已有局部信用之上进一步改善真实Coding策略学习。本轮不训练Critic、不扩展S0。

## 9. Git标识

基线 `a57925a`。实现、固定任务证据及报告共同提交，最终完整commit hash见交付回复；仓库内可运行以下命令获得本报告交付提交，避免伪造自身Git对象hash：

```sh
git log -1 --format=%H -- reports/MULTIFILE_GIGPO_001.zh-CN.md
```

# 为什么早期7B有6/8、后来boltons近乎全败：原始条件直接差分

2026-10-26。调查起点 **`46bcc8f393532c95bf6a0c6c5cbaf8496623b5bd`**。只读四份本地GPU归档、实际freeze、原始轨迹/源码blobs及Git对象；未加载Actor、启动GPU、重评分、修改历史数据或实现新协议。

## 1. 结论先行

1. **早期6/8是一个上游函数、一个初始工作树上的窄合同能力证据，并非六种独立修复能力。** 六次成功仅3种字节级补丁/AST；四次negative成功的最终补丁完全相同。zero与negative共享`ichunked`修复族，不能当作两个独立泛化任务族。
2. **后来5/12不是同一分布从75%跌至42%。** 同批窄zero/negative仍是 **5/8**，另外新增的完整zero+negative合同是 **0/4**。更有力的同期对照是：同一原始Actor/旧协议/5120预算下，窄开发合同5/8，而boltons训练合同0/24。模型或GPU整体失效、完整函数EDIT完全不可用，均与此观察不符。
3. **真正变化是“已知入参上的局部入口判断”变为多种语义、表示及交互负担。** boltons既有多函数/两文件合同，也有仅需2行、但依赖未读状态字段的MultiReplace；不能只用文件大小、补丁行数或“easy”标签解释难度。
4. **预算收紧是局部放大因素，不是共同根因。** 六条早期成功只用4决策、309–322生成Token的EDIT，最大prompt1293，均低于后来12/768/4096/5120限制。backoff原样保留文档的参考EDIT却达1031 Token，实际反复撞768；这部分预算/冗长输出问题真实存在。ISO四条v1失败则全部FINISH、公开TEST全通过、未触及这些上限，属于语义/反馈覆盖问题。
5. **最小恢复路线：保留现有旧完整函数接口v2.3与算法/数值过滤，换成多个相互独立的局部缺陷合同。** 不把历史more-itertools开发集转成训练或独立测试，不恢复16K来掩盖任务错配，不新增第三套Agent协议。下面给出4个有真实上游父revision/参考修复的优先训练候选及1个后备；其可训练性仍需一次新鲜固定校准证明，当前没有“已恢复学习信号”的实测结论。

## 2. 调查输入、可复现性与身份

分析程序：[`training/analysis/early_success_diff.py`](../training/analysis/early_success_diff.py)。输出目录：[`early-success-diff-001/`](early-success-diff-001/README.md)。读取**92条Episode、854个决策**，包含早期最终8条、v1开发12/训练24、v2校准32、A/C各8条。

| 原始归档 | 已核对的完整SHA256 |
|---|---|
| `project2-7b-archive-001.tar.gz` | `cf5e731aac1881f307e715ad191d4bb5e6055c42dd3f99cfba20e71ed3f23ba6` |
| `project2-7b-ab-002.tar.gz` | `dcb443784646d8dcb4b145573e399a9490109f90c1307419120398c4b29e27c1` |
| `project2-7b-ab-v2-001.tar.gz` | `e666609dbbbc45856cda1b38b1a678a0b185d89ebf77d1bea119bdfc28de4710` |
| `project2-agent-protocol-ac-001.tar.gz` | `7edb7ba753680f7688918790fa5afe5996be65c5de609e431b68a17112ed0b83` |

分析检查：四包整体hash、读取的内容寻址blob hash、26项原始可编辑文件与固定Git revision的hash；早期freeze绑定的**全部Actor Python**与`c47f71c`匹配；最新归档freeze与本地`reports/local-edit-v1/definition-freeze.json`字节一致。派生文件另有逐文件[manifest](early-success-diff-001/manifest.json)。这些是本次只读研究核对，不是重复运行基础设施验收。

### 2.1 相同基座，不伪称跨批完整policy字节相同

- 四批均Qwen/Qwen2.5-Coder-7B-Instruct，revision `c03e6d358207e414f1eca0bb1891e29f1db0e242`；权重分片映射digest `2857c8acb12b73b37b291a7465f1ebfbae80f2bb99196188be9147dd1f325284`；Tokenizer身份 `3473d45a20201f221a8b8851cc34b1aef9a8a537824488d49f8f6f392883699f`。
- 目标早期有效批实际已是torch2.6.0+cu124/CUDA12.4、transformers4.48.3、PEFT0.14.0，TF32/低精度BF16归约均关闭；后续相同。不要把同会话更早torch2.13失败批误作这6/8的运行条件。
- 早期before、v1 common、v2 common的manifest均`update_index=0`；A/C raw也无更新。六条早期成功在一次B更新**之前**采出，不是那次更新学出的效果；后续未继承早期已更新checkpoint。
- 完整Actor版本分别为`2998a6b3…`、`7b431726…`、`50032fd1…`、`42cddbc8…`，不可说跨批adapter字节相同。初始化/采样seed不同；v1 dev和train的完整Actor/behavior身份则**完全相同**。完整身份及原始manifest见[run-identities](early-success-diff-001/run-identities.json)、[summary](early-success-diff-001/summary.json)。

### 2.2 Git标签和实际seed以原记录为准

早期`experiment.json.source_commit`实际记的是远端部署底座 **`520f628`**，随后有当次合法源码修改；保存的代码/freeze逐项匹配后来提交的 **`c47f71c`**。因此“有效实验对应c47f71c”是**源码字节追认关系**，不是声称远端采样时HEAD已经是c47f71c。

另一个容易误读的细节：freeze顶层`rollout_seed=20261024`不是最终pilot的实采seed。实际入口`actor.pilot_7b`的`experiment.arguments.seed=20261028`，公式为`seed + round*100000 + episode_index*100 + decision_index`，与原steps逐项一致；`rounds=2, mode=train, advantage=gigpo, compare_gradients=true, verify_recovery=true, stop_after_update=true`，实际采第一轮8条后做一次B更新即停。这与后来完整A/B的目标和执行边界不同。

## 3. 六条成功究竟怎样执行

### 3.1 实际Prompt、工具和采样条件

完整**System原文**（不是按今天代码重建）、两种**User原文**、每条实际raw响应/参数/输出、原始与最终函数、diff、文件/工作树hash、独立评分保存在[early-successes.json](early-success-diff-001/early-successes.json)。这里只摘取决定任务范围的原文，完整文本以该证据为准：

```text
System:
You are a coding agent in a real Python repository. Reply with ONE tool action:
READ path qualified_symbol
...
EDIT path qualified_symbol
def function_name(arguments):
    complete replacement Python function code
...
These are available actions, not a fixed sequence. Choose independently based on real observations.
...
An EDIT response ends after ONE replacement function. Never include a second EDIT header.
```

zero User明确要求`fix ONLY the zero-size behavior`、`n=0 ... no chunks ... not consume the source`，并明确`Negative-size validation is outside THIS task's contract`；negative User明确`fix ONLY the negative-size validation`、`n<0 ... ValueError ... exactly 'n must be at least 0'`，且`Zero-size behavior is outside THIS task's contract`。两者均要求保留正数分块/乱序读取、指出实际路径和`ichunked`名称，末尾要求focused READ。

System还直接含有`READ more_itertools/more.py ichunked`这一**与开发任务完全相同的正确读取示例**（另一个例子为boltons的OrderedMultiDict.addlist）。它没有给guard答案，但降低了该开发族的定位/格式负担；后来的v1仍保留该示例。没有去除示例的对照，不能量化其贡献，也不能把这组成绩当作无目标提示的仓库搜索能力。

- 模型的结构化`tools`参数实际为 **null**；工具语法由System文本提供，不是JSON function calling或约束解码。executor元数据只有6个名称：`read_file, read_files, edit_function, list_files, run_tests, finish`。
- 协议`tc-repository-actions-v2.1`：函数/方法级完整EDIT、qualified symbol、可只读批次；没有强制四步轨迹。六次四步均为Actor自然选择。
- 实际采样`temperature=1, top_p=1, top_k=0, max_new_tokens=1024`；不是greedy或低温精选。
- 冻结context **16384**、16决策、8192累计生成、900秒/Episode、8秒/工具、6000字符/工具反馈；实际成功未接近上限。
- 源码revision `790bb0bb2c03e7a07282e5f16f4b1fde35b8fcf5`；可编辑more.py/recipes.py，但六条均只改`more_itertools/more.py`。没有修改helpers、exports或tests。

### 3.2 按实际step恢复

原始tar成员：`training/artifacts/7b-boundary-reference-001/round-000/steps.jsonl`。step从0计，表中“行”是该JSONL的1基行号；seed是普通整数，不解释为日历日期。

| Episode / 合同 | 四步所在行 | 第0步seed（后续逐步+1） | 生成Token：READ/EDIT/TEST/FINISH | 最大prompt | 私有reward |
|---|---|---:|---|---:|---:|
| e002 / zero | 33–36 | 20261228 | 11/309/2/3 | 1274 | 1 |
| e003 / zero | 37–40 | 20261328 | 11/309/2/3 | 1274 | 1 |
| e004 / negative | 41–44 | 20261428 | 11/318/2/3 | 1289 | 1 |
| e005 / negative | 45–48 | 20261528 | 11/318/2/3 | 1289 | 1 |
| e006 / negative | 49–52 | 20261628 | 11/322/2/3 | 1293 | 1 |
| e007 / negative | 53–56 | 20261728 | 11/322/2/3 | 1293 | 1 |

六条均执行`READ more_itertools/more.py ichunked`→同路径同symbol的完整EDIT→TEST→FINISH。一次READ实际只返回**1074字符**，完整覆盖原函数27行（源码913字符），不是读取整个5636行文件。所有dispatch状态ok；TEST实际通过；终局另起独立副本，`returncode=0`、3/3测试、无failures/errors。

私有套件分别为`test_positive + test_zero/test_negative + test_out_of_order`：zero还检验源迭代器不被消费；negative覆盖空/非空输入、-1/-3以及精确错误文案。公开TEST只有正数ichunked例子和take烟测，**没有直接暴露零/负边界测试**。完整归档中的两份评分源码及当前hash见[early-harness-source](early-success-diff-001/early-harness-source.json)。

### 3.3 真正不同的代码与环境

原函数已经有能正常工作的`iterator / islice / tee / chain / consume`主体。成功者保留这部分，仅在进入`iter(iterable)`前插入以下之一；另有docstring空白变化，完整27行前后文在证据中：

```python
# e002
if n <= 0:
    return

# e003
if n == 0:
    return

# e004/e005/e006/e007：四份最终补丁字节完全相同
if n < 0:
    raise ValueError('n must be at least 0')
```

- **3种完整文件补丁、3种replacement AST、3个最终文件hash。** zero两种在本窄合同下均被接受；e002对负数也return，这并不满足完整zero+negative合同，但负数本来被明确排除，原reward=1是合法的。
- 六条的初始`more.py`均`a05c57c1a0e206e0fb13aa9b205eba86e1af2e1282a3b23bad8ce85afac71098`；完整初始工作树均`0ddb45bf65f16450bdd449e9065ad3cc6f35d672d6ea27f4540f1608cffa99df`。
- **仅按文件/权限工作树：1个初态、3个终态，所有成功步骤before/after的并集4个状态。** READ/TEST/FINISH没有增加源码状态。
- **把task identity和runtime也计入环境：2个初态、3个终态。** zero/negative合同不同，不能因源码相同就把它们混成一个GiGPO环境组；更不能把上下文/预算不同的完整policy state都算相同。
- 这证明一类入口guard在该模型上有自然成功概率，不证明六个独立任务、多样补丁或非初态局部信用已足够。早期另两条失败主要是格式错误/重复读取；negative四条全1本身没有组相对奖励方差。

## 4. 与后续失败的直接差分

### 4.1 先对齐分母与同会话对照

| 批次/分布 | 成功 | 实际动作协议 | 决策/单动作/累计/context |
|---|---:|---|---|
| 早期最终窄开发：zero / negative | 2/4、4/4，合6/8 | v2.1完整函数 | 16 / 1024 / 8192 / 16384 |
| v1同次dev：zero / negative / 完整两边界 | 2/4、3/4、0/4，合5/12 | v2.2完整函数 | 12 / 768 / 4096 / 5120 |
| v1同次train：boltons六合同 | 0/24 | **同一个v2.2、同一个Actor** | 同上 |
| v2校准：boltons四合同 | 1/32 | v2.3完整函数 | 同上 |
| 最新A/C：相同boltons合同 | A0/8、C0/8 | v2.3完整函数 / SEARCH-REPLACE | 同上 |

v1 dev中的三个四步完整合同候选e009/e010/e011分别把`n<=0`全部return、全部raise、全部return，均公开测试通过后FINISH，但分别漏掉另一边界的私有要求。这是**同一函数上“拆开的窄合同能成功、合取合同失败”**的直接原文支持；种子不同，不能估出纯粹合取难度的因果百分点。

v1 negative e007还显示实际反馈有用：只产一个chunk的错误代码收到公开列表不等反馈后，改为`first_batch`循环并通过私测。但该候选产出list、提前物化chunk也获reward=1，说明原有限私测不等价于完整验证文字中的全部惰性性质。本次保留原成功，不事后追加测试改奖；未来新合同须显式写清并验证需要保留的惰性/消费边界。

### 4.2 文件大小、参考编辑长度及上下文需求

以下从冻结revision的Git对象读取，并核对实际轨迹初态文件hash。Token是**归档原Tokenizer对`EDIT path symbol\n<完整参考函数>`离线encode**的长度，含header、不含EOS；“去文档”用AST去docstring并unparse，只是可表达长度诊断，不是新Actor动作、测试通过凭证或自动代码修复。参考diff行数包含注释/docstring，不冒充最小语义补丁。

| 合同 | 原文件行数 | 上游参考涉及的编辑范围 | 完整参考EDIT Token；去文档 | 关键读取/推理负担 |
|---|---:|---|---|---|
| ichunked窄开发 | more.py **5636** | 1函数/1文件；添加入口guard | 两边界完整上游参考332；103 | 27行函数已经含全部主干；目标条件由User给出，按入参n判断即可 |
| MultiReplace空映射 | strutils.py 1324 | `sub` 1方法/1文件；+2行 | **72；43** | `sub`仅8行，不展示构造器真实`group_map`；需连读31行`__init__`及callback理解空pattern |
| ISO小数秒 | timeutils.py 566 | `isoparse` 1函数/1文件；+11/-2 | **463；83** | 保留原小数字符串/前导零，按位数补齐/截断；原先int化丢信息，模块regex也影响拆分 |
| backoff factor=1 | iterutils.py 1652 | `backoff_iter` 1函数/1文件；+8/-2 | **1031；419** | 原函数92行，大段docstring；需协调count=None、显式count/repeat、start=0、factor增长及拒绝stop=0 |
| IndexedSet v1 | setutils.py 969 | 参考改3方法/1文件；+13/-11 | iter_slice234、_get_real_index114、getitem95 | 活索引/死槽、负界归一、历史负step约定、整数越界与pop联动 |
| IndexedSet v2 | 同上969 | 参考只改iter_slice；+10/-4 | **234；115** | 已剥离独立的整数溢出修复，但仍需理解活流和负step约定 |
| JSONL seek | jsonutils.py **267** | 参考改`__init__`、`_align_to_newline`；+7/-5 | **231/164；224/126** | 一个是负相对位置归一，一个是EOF循环终止；必须保持调用签名、文件位置语义 |
| addlist两份 | dictutils1129 / urlutils1607 | 两份addlist、2文件；各+3行 | **216/215；74/73** | v需先物化，保留空迭代器不建key，及底层list/链表索引一致性；不能把两份实现当独立任务 |

**more.py反而是最大文件，JSONL反而最小，MultiReplace的正确参考EDIT反而最短。** 决定性交互单位是能否读到并保留所需局部表示、要协调几个语义条件及实现副本，而不是仓库文件总行数。上表“涉及3方法”是该参考的范围，不是证明不存在其他合法实现。

### 4.3 Actor实际做了什么、TEST告诉了什么、私测为何失败

所有92条逐动作raw/真实dispatch/反馈/源码状态hash/独立终局证据见[trajectory-evidence](early-success-diff-001/trajectory-evidence.json)，每条都附tar成员与JSONL行号。下列ID要连同批次读取，避免跨批同名e000混淆。

| boltons合同 | 直接原始证据 | 判断 |
|---|---|---|
| MultiReplace | v1 e000–e003只READ `sub`，四条均未见`group_map`；e000/1猜`self.mappings`，TEST报AttributeError；/3改getattr默认None后直接返回原文，TEST报`'cat' != 'cbt'`，后续在两错误间循环 | 4条共21次EDIT应用、0解析/工具错误，仍0成功；明确不是Parser或768不够 |
| 同任务v2 | e003/1、/2已成功读构造器/`_get_value`，真实看到`group_map`；/3却写`self.sub_map`，/4 TEST报AttributeError；继续读构造器，/9仍重复同错误 | 缺观察是v1的具体问题；**增加观察/提示并不充分**，模型还需正确绑定字段与保持原调用逻辑 |
| ISO v1 | e004–e007都修改并FINISH；四次公开TEST均通过。e005/1写`len(dt_args)==9`的分支，正常7字段小数情况没处理，私测`1 != 100000`；其余出现微秒越界或`int`不可迭代 | 公开TEST只测整秒，无法证伪小数修复。4条均无预算终止，不能归因为缺第13步 |
| ISO v2 | e009读`_NONDIGIT_RE`失败：旧symbol reader只能读函数/class，不能按符号读取模块赋值。唯一成功e014在/2、/4格式失败后，/5合法落盘并最终调用`datetime.fromisoformat(iso_str)`，/6公开通过、独立私测1 | 一函数任务确有自然成功可能；模块可观测性和利用信息仍弱。1/8没有证明可稳定训练 |
| backoff v1 | 4条共7次生成正好达到768，3条context_limit；保留大段文档/多动作造成错误，少数合法候选仍保留factor=1除零或漏主体返回None | 有真实长度压力，也有未满足合同；正确函数去文档419 Token说明并非该协议原则上无法表达 |
| IndexedSet | v1确实读多个相关方法，合法EDIT/公开切片通过后，私测仍有None边界/负islice索引问题；v2又出现不带类名的`iter_slice`、`_get_real_index`等读取错误 | v1是多个不变量协调；v2缩为一方法后仍有符号定位/语义失败，不应把method数当唯一解释 |
| JSONL v1 | e016改坏构造器签名，私测报不接受`rel_seek`；e017/e018/e019原reward=0、returncode247、test_results=null、timeout=false、stderr空 | 后三条是候选子进程无测试JSON退出，不能伪写成具体断言失败或已证实的墙钟timeout。EOF死循环是源码风险，但现有记录不足以唯一解释每个247 |
| addlist | v1 8次EDIT应用/5次改文件，但仍耗尽生成器、空迭代器建key、误用返回标量的setdefault；v2/AC仍有双EDIT混在一响应、原样重写，AC旧A `p06-A`两份都落盘后仍保留两次遍历同一生成器 | 正确上游仅需在各addlist先`v=list(v)`，但Actor经常重写数据结构维护逻辑，且必须完成两份；短补丁不等于低推理/执行负担 |

latest C增加了另一种失败：限定名当字面SEARCH无命中、复制臆造原文导致9次`match_not_found`、32/71解析失败；只有ISO一条Episode两次真实修改，未修复精度。A94决策/24次改文件与C71决策/2次改文件的对照不支持为本次任务分布再换一种接口。详见既有[A/C报告](AGENT_PROTOCOL_AC_001.zh-CN.md)，本次使用归档内实际freeze而非报告中的命令猜配置。

## 5. 因素归因：历史证据支持到哪里

| 因素 | 已有历史证据支持 | 仍未测得/不能声称 |
|---|---|---|
| 任务难度/步骤 | 同会话同Actor：窄5/8、完整ichunked0/4、boltons0/24；前者guard保留主干，后者表示/不变量/副本更多 | 各因素独立因果效应、所有boltons都难、未来新候选成功率 |
| Prompt/目标 | early与v1窄任务User逐字相同，System含正确ichunked读取示例；v2明确增加构造器/regex/预算建议仍近全败；早期明确排除另一边界是重要范围限定 | 纯Prompt消融未做，不能断言新增System四行造成下降；后续同时保留“No markdown fences”和新增“a single fenced action is accepted”有指令张力，但未测其独立影响 |
| 协议/Parser | v2.1→v2.2仍函数EDIT；v1开发21次“头后空行+source fence”错误、训练同类0次；v2.3修了strip仍未解决奖励分布；C实测更差 | 不能把训练0/24归因于开发fence bug；也不证明所有局部编辑协议永远差 |
| 决策/生成/context预算 | early六成功实际均适配后来的预算；backoff撞768、C盲读耗context是实际限制 | 没有相同seed/任务仅改预算的对照，不知道恢复16K能多修几条；不应把首次16K配置当实际16K压力或必要条件 |
| 源码可观测性 | early一次READ完整覆盖必要主体；v1 replace没读状态；旧符号READ不能读取模块regex赋值；v2读到字段后仍写错 | 没做强制提供相关定义的同seed对照，不能把全部失败归为信息不可达 |
| 公开反馈 | early不含边界公开样例也能成功；v1 ISO烟测全通过掩盖私测错误；v1 dev e007有TEST后实质纠错；v2诊断测缺陷后仍1/32 | 反馈覆盖重要但不充分；不能把v2 1/32相对v1 0/24归因为纯反馈提升（合同/Prompt/seed同时变） |
| 采样/模型身份 | 基座revision、四分片和Tokenizer身份相同；temperature/top_p/top_k相同；所有目标批均更新前raw；v1 dev/train完整policy同一 | 跨批adapter hash并不相同，seed也未配对；小样本不能给出精确胜率或统计显著性 |

数值门槛与学习信号是两条轴：v1/v2的概率失败确实阻止更新，但即使通过，全零任务也无组相对优势；最新A/C按v2.1过滤通过仍全零，进一步说明不能靠数值修复恢复奖励方差。早期negative全1也无组内优势，zero的失败主要是协议/读取失败；**恢复6/8同样不等于已经拥有所需的合法语义分叉。**

## 6. 最小可实施的任务分布设计

### 6.1 固定接口与划分，先换任务结构

建议后续新版本继续用**现有`tc-repository-actions-v2.3`完整函数EDIT**，沿用12决策/768动作/4096累计/5120 context及当前模型/采样；本次不修改其实现或Prompt。较新v2.3已有空行fence兼容，不必回滚整个仓库到早期版本。新任务以**一个实际函数/方法、一个真实文件、一个完整而明确的缺陷合同**为主，尽量让正确主干可以原样保留。

划分继续沿用仓库和修复族双重隔离：

- **train：boltons。** 下列独立缺陷族均只在训练域；同一函数的变体、vendored副本、同一上游fix的子条件不得跨split。它们是新合同，不能重新标记旧0/24/1/32。
- **dev：整个more-itertools仓库。** 原zero/negative/完整ichunked只作为一个开发修复族的不同视角报告，绝不变成大量独立训练题。历史6/8、后来的5/12均是开发成绩，不是最终测试。
- **独立test：整个toolz仓库维持保留。** 不用其Actor成绩挑任务、调Prompt、选择checkpoint；完成冻结训练后只评预先指定终点。两个test族规模有限，只报告相应有限范围，不夸大广泛泛化。

全仓库快照内可能包含其他训练缺陷的已修复版本，不声称这些公共上游代码对模型预训练未知；候选间虽是不同缺陷，不作为统计独立仓库样本。完整父revision/修复revision、源码、上游测试diff和长度见[proposed-contracts.json](early-success-diff-001/proposed-contracts.json)。**它是设计证据，不是可执行manifest或通过凭证。**

### 6.2 四个P0训练合同与一个P1后备

| 优先级 / 新缺陷族 | 固定缺陷父版本 → 上游参考 | 实际目标；参考完整/去文档EDIT Token | 新合同应冻结的范围与公开/私有证据 |
|---|---|---|---|
| P0：bytes-unit-boundary | `8a2a93d` → `766b554` | strutils.bytes2human；231/105 | B–T范围，1024的1–4次幂选择新单位；保留负号、边界以下、ndigits。公开给一个边界和正常值；私有另测不同幂/邻近值/负值/精度。**不合并另一yottabyte最大后缀缺陷** |
| P0：singular-double-s | `55dfe50` → `1e61524` | strutils.singularize；360/185 | 已单数的ss词不丢s，保留大小写、原ies/es及普通复数；验证对应复数和幂等。公开少量例子，私有另选词和大小写；不冒称一般英语形态学全正确 |
| P0：split-zero-maxsplit | `3970a80` → `4aa77cd` | iterutils.split_iter；585/232 | maxsplit=0返回原元素的一组list而非嵌套source；list/tuple/one-shot一致，空源经list()结果**[[]]**；保留普通分隔和有限maxsplit。公开给tuple实例；私有测生成器、空源、正常分隔，范围明确不同于more-itertools另一个split缺陷 |
| P0：bits-negative-index | `19bd337` → `5eb6cc0` | mathutils.Bits.__getitem__；99/96 | 负整数按长度归一、正负越界均IndexError；保留bool位值、slice和非法类型规则。公开给有效负索引和普通正索引；私有不同长度/位型、两端边界、slice/类型。与IndexedSet为不同对象/函数/修复族 |
| P1：url-empty-user-password | `e4eb59f` → `6c42ebb` | URL.get_authority；399/177 | username空但password存在时仍序列化userinfo；保持quoting、普通凭据、with_userinfo=False脱敏。依赖对象状态/辅助函数较多，作为后备而非首批加题 |

这些均是**真实上游缺陷**，父revision与参考diff已在本地cache直接核对，非人工造错；四个P0没有共享目标函数或共享修复提交。不能将每个数值/字符串/容器例子各包装为一个任务；它们是同一合同内部测试。预计比旧综合合同局部，但**尚无7B采样证明其“适中”**，可能仍全0，也可能全1。

User描述统一为“可观察行为、保留条件、实际路径+qualified symbol、相关定义名、不要改测试”，不提供guard代码/patch/答案字段。保持System不动，任务级标注目标不等于新增协议。对Bits明确给`Bits.__getitem__`，不重复制造缺类名定位问题；可只改该函数，不能直接替换整个class。

评分保持完整终局二元：每合同所有冻结私测通过=1，否则0；基础设施null依旧按既有规则处理。公开测试放可诊断代表例，不复制完整私测。新增harness要明确检验输入消费/返回形状/边界/原有回归，避免只测正常例或漏测“惰性”这类文字承诺。

### 6.3 可以直接落地的最短顺序（本次仅交设计）

1. **P0：只新增任务ID、manifest及独立public/private合同。** 将4个P0纳入新的任务版本；在提交与采样前冻结revision、允许编辑路径、测试hash、seed及分母。仅做这4个新合同的缺陷版0/参考版1验证，以及原Tokenizer长度/可读取范围核对；不重复旧CPU、隔离、恢复、模型下载或16K验收。本报告只是静态读源码，没有把这些候选评分成已通过。
2. **P0：一次固定小校准，不直接启动完整训练。** 建议4合同×4个预登记episode seed=16条，使用上述不变预算与旧v2.3接口；这是新任务版本的筛选，不与旧A/C的16条混合。保持v2.1过滤规则原样。至少2个不同修复族有自然混合奖励、至少1条**合法应用且真实改文件后仍语义失败**、每合同有真实READ→EDIT→TEST、解析失败≤20%、预算耗尽≤25%；这些核心条件沿用既有准入思想，样本数变更必须写入新freeze。只出现格式失败/成功两极，不算已经得到充分语义学习信号。
3. **P1：通过后复用现有配对短程训练入口。** A=CISPO、B=CISPO+GiGPO，共同raw初态、相同新任务接口/合同，先各2轮、每任务每轮6条（4×6×2臂×2轮=96条新鲜轨迹）；不消费本次历史样本。记录实际非零优势、参数变化、概率Mask与资源；不能用全0轮或gradient-only冒充有效更新。未达到门槛就记录失败并停，不能换seed/补采至通过。
4. **P1：明确区分恢复episode信号与验证GiGPO。** 早期信号主要来自初态重访。短程中需单列非初态共享环境上的合法不同后续及回报差异；若仍无该信号，如实报告GiGPO局部信用未建立，不通过改omega、改分组、加过程奖励或造Critic标签制造差异。依既有训练/成本准入再决定是否扩展；保持开发集只作开发、独立test到冻结终点才开封，无best-run选优。

若新4合同全1，不拆同一函数制造“独立任务”，也不故意增加格式障碍；应另版引入真正需要少量语义推理的独立P1族。若仍全0，利用保存的合法/非法动作定位具体任务或反馈瓶颈，再另版修订，不能追改已评分批次。**任何候选都不能仅凭参考补丁短就宣称恢复学习。**

## 7. 最终判断与复现入口

早期成功展示的是“精确点名函数、完整主体可见、入口新增一个已描述边界条件”这一任务结构的有效性；后续失败展示的是把它直接外推到状态表示未知、合取条件更多、多个实现副本或反馈不足的合同会造成奖励塌缩。**最小改变应放在任务分布及合同可观测性，而不是算法或第三套动作语法。** 同时保留真实合法语义失败，才能从“会格式化一个guard”推进到真正可训练的修复分布。

只读复现（输出目录须新建或为空）：

```sh
.venv-prep/bin/python -B -m training.analysis.early_success_diff \
  --output training/artifacts/early-success-diff-reproduced
```

程序不解压覆盖工作区、不checkout、不import训练入口、不运行候选代码、不重新评分；只读取tar成员和`git show`，用归档原Tokenizer做静态encode。实际System/User、动作、初终源码、测试、身份均来自原始记录，推导的参考长度和未来合同明确单列。调查全程保留HEAD后续合法实现与原实验文件。

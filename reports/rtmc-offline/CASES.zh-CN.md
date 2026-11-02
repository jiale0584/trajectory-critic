# RTMC真实案例：信号、近似匹配与先验

所有决策ID均为`batch:原步骤文件index`；对应`run-v3/decisions.jsonl`中的原文件行号、episode、原始message位置、Checkpoint和Reward SHA。优势在各模式`*-advantages.jsonl`中按相同ID连接；`cases.json`另保存自动选出的状态组和成员。

## 1. 根状态：同一动作失败也可能得到正MC值

- `B-3:175`：`B-3-django__django-14539-s0`，step0，Reward0。
- `B-3:222`：同任务s1，step0，Reward0。
- 两条首命令均为`find . -type f -name "*.py" | head -20`，同一动作分支的另一条后缀成功。
- 分支`Q=1/3`，根状态`V=1/4`，故两条失败轨迹的`A_raw=1/12≈+0.083333`。
- 它们原`A_E=-0.25`、`A_S≈-0.198020`。正负差异来自动作分支平均与访问加权方式，不是修改标签，也不是模型能力提升。

根状态记录的可见上下文/预算/仓库一致，有Root Seed差异；完整外部运行态仍未认证。该结果是根层统计，不是新增中间状态信用。

## 2. 看似有中间态动作差异，实际Prompt/预算已不同

组：`abstract_pre` / `d84d626a0d237e3d74ac01adbdc90a45bc3ea88e4ed56ebf93113cfd8ea20f23`。

| 决策 | episode | step | Reward | 已用模型/工具调用 | 已用墙钟 |
|---|---|---:|---:|---:|---:|
| A-2:844 | sympy-19346 s0 | 2 | 0 | 2/2 | 12秒 |
| A-2:869 | sympy-19346 s1 | 2 | 1 | 2/2 | 11秒 |
| A-2:953 | sympy-19346 s3 | 2 | 1 | 2/2 | 13秒 |

累计签名都包含同一早期搜索和`view:full@sympy/printing/repr.py`，仓库投影相同，但context种数3、budget种数3。

s0/s1都用`python3 -c`打印`srepr`的List/Tuple/Set/Dict例子，脚本主要差别包含`x,y`与`x, y`等格式；第三条改用grep搜索打印器。因此分支签名有差异，但**至少部分文本分叉未必是语义不同动作**，不能把该组提升为严格可比较状态或受控动作价值标签。

该组`V=2/3`、组先验1/2、`V'=0.6`。不同脚本文本的样本各只有1条，其Q分别0/1，原始优势−2/3或+1/3；平滑后−0.6或+0.4。计算可复查，因果含义不足。

## 3. 一个真实中间态符号翻转：仍非新增GiGPO覆盖

组：`abstract_pre` / `d3d14b6396b48b46192deae40b569d0ea9f7745c4e5d15df8926c9a1a5aaed78`。

四条`A-3-scikit-learn__scikit-learn-14894-s0…s3`在step1共享早期抽象历史；仓库相同，context种数4、budget种数3，已用时间10/10/11/9秒。

- `A-3:508`（s1，Reward1）与`A-3:548`（s2，Reward0）都执行`find . -name "base.py" -path "*/svm/*"`。
- 其他两条执行带更多条件/管道或fallback的查找命令，终局均失败。
- 共享find分支`Q=0.5`，状态`V=0.25`，故失败的`A-3:548`得到`A_raw=+0.25`，原`A_E=A_S=-0.25`。

这是动作均值与轨迹终局标签不同的机制例子；但可见上下文和预算不等价，分支收益受后续动作影响，且原A_S本来非零。它既不是新增支持集，也没有证明首个find动作更优。A臂的A_S在原正式训练中没有使用。

## 4. 已有GiGPO非初态组：MC重新计权没有创造新状态

组：`repository_control` / `61dbf865582c4dabaca6811801a0c4f2ef7c888c96238f3a6a10a8ff5ee0253c`。

原B-3 Django-14539仓库投影组45次访问、三条episode；本次first-visit成员为：

- `B-3:242`，s1 step20，Reward0，已用220秒。
- `B-3:293`，s2 step20，Reward1，已用549秒。
- `B-3:329`，s3 step22，Reward0，已用324秒。

三条均运行`django.utils.html.urlize`的探针，但输出文字/脚本不同。仓库身份相同，context与budget各3种。

原GiGPO访问均值1/15，失败/成功A_S为−1/15、14/15；first-visit MC改成episode样本均值1/3，各单样本动作Q为0/1/0，A_raw为−1/3、2/3、−1/3。先验1/4使V'=0.3。

本次能给原组中6个动作匹配访问、639个有效Token分配原始MC非零值，但没有新Checkpoint、没有新严格上下文，也没有新增GiGPO缺失位置。差异来自访问权重和动作分组。

## 5. 单样本的非零：明确来自先验，不是局部对照

组：`abstract_pre` / `7303a1e0d5b954e575ba75423bfcae7515c05e11b5541105e2b8583a88f402a8`。

- 唯一成员`A-2:846`，SymPy-19346 s0 step4，Reward0。
- 当前命令：`grep -n -A 5 -B 5 "_print_tuple" ./sympy/printing/repr.py`。
- 只有1个回报：Q=V=0，故原始A=0。
- 任务组先验1/2、nprior=2，使V'=1/3、A_smoothed=−1/3。

输出support为singleton，`empirical_action_comparison=false`。负值数值真实，但不是观察到了另一动作更好；不能把大量类似值算作大量新增局部信用样本。

## 6. 案例边界

例子只解释已保存后缀的统计。严格观察量匹配不等于完整运行态认证；抽象匹配不等于因果控制；正优势不等于这条轨迹最终成功；先验非零不等于新增动作信息。原始Reward和模型版本始终保持不变。

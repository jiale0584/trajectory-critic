# 未修复状态受控动作对照002：预先固定的执行协议

基线`0be7c7b`。候选与数据划分在本轮任何新终局回报产生之前声明。

- 沿用原任务/奖励/函数EDIT协议、7168 context、原raw 7B common、完整快照/messages/budget/runtime。
- 三个既有未修复状态为singular/split/Bits。bytes改取001中破坏修复后的真实Actor决策边界，不再使用已修好的状态；来源为原始后缀记录，保留原预算和策略身份。
- **训练**：bytes、singular。**开发**：Bits。**测试**：split。任务间不交换候选/标签；split的新回报只在模型选择冻结后读入评价。split是本项目曾检查过的任务，不能称首次盲测；本轮新标签保持留出。
- 每状态三个固定候选：上游reference修复函数、parent缺陷函数、reference的等长度语义变异。统一AST去文档/注释并unparse，避免修复注释或明显长度单独泄漏标签。来源/commit/转换逐项记录，均非Actor自然采样。
- 语义变异：bytes `< next_size`→`> next_size`；singular `endswith('ss')`→`endswith('zz')`；Bits `k += self.len`→`k -= self.len`；split `list(src)`→`list(sep)`。这些是预先固定的离线负候选，不根据新测试终局回报搜索。
- 每种动作在同一完整未修复状态必须真实分派；验证成功执行且发生文件变化。训练/开发侧执行即时private修复验证；测试候选定义先冻结，其验证/终局回报不用于修改训练候选。若候选不符合预期，报告而不静默替换。
- 每状态×3候选×2个新配对后续Seed=24条新受控续跑。不是给001的旧动作增加Seed；保持全部成功/失败分母。
- 正确动作必须通过真实修复验证；同时报告后续策略是否保留/破坏修复。预算消费含干预实际Token/决策；干预不进入on-policy训练。
- Critic沿用轻量state/action/budget特征，固定600步、lr=.03、L2=.02；预定比较state-only、state+action BCE、BCE+pair及action-length-only。只由开发集在预定动作模型中选择；模型参数/选择记录写出后，才加载test结果。
- 新标签揭示前发现旧词级特征将bytes的`<`/`>`及Bits的`+=`/`-=`编码为完全相同向量。修正输入为Python NAME/OP/NUMBER/STRING的128维hash（保持轻量线性模型），显式保留运算符；加入等长度候选排序对照。此修正不使用test回报，不把候选来源、reference标记或修复验证反馈输入模型。
- 在来源明确的任务隔离排序之外，检查既有真实7B决策上的支持域/非零信号。若仍不能可靠区分或只能区分人工候选，记录局限，不以任意非零分数启动C。
- 若证据足以继续：新一Seed、每臂两轮、每轮24条的最小7B B/C；相同common、LoRA/optimizer独立，沿用原数值mask/图生命周期；A_C及权重在开发上一次冻结；最终独立评价不调参。
- GPU结束先远端持久归档/哈希/CRC，再关机；不等待Mac大包下载。已存在runtime/模型不重建。

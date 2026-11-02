# 002 条件性 B/C 信用项：终局数据揭示前固定

本文件不表示C已准入或B/C已执行。即时修复probe未通过开发/独立排序，也不是终局Q，禁止加载到C。

在原raw 7B common、原四训练任务/奖励/EDIT协议上，最小一Seed（20313001）、每臂两轮×24条，B/C各独立恢复LoRA/optimizer/RNG。新鲜完整on-policy训练，不消费参考干预轨迹。

- B优势：`A_E + A_S`。
- C优势：`A_E + A_S + A_C`，**lambda=1固定**。
- `A_C = stop_gradient(Q_terminal(s,a,b) - V_state(s,b))`。两模型均只训练于新的真实7B受控终局回报；state-only基线不含动作。与仅仅预测即时修复的模型严格区分。
- 只为冻结任务目标路径/函数上可解析的单个完整EDIT提供信用项；其他动作A_C=0，原A_E/GiGPO仍保留，不删除Episode、动作或失败。该支持域与Actor实际生成覆盖必须单列。
- 不选择/替换Actor动作，不向Actor喂参考修复，不额外搜索候选。Q及state baseline在两轮Actor更新中固定，记录策略漂移限制。
- 在结构准入之后、v2.1最终数值mask之前对齐附加优势；实际更新仍使用原mask/数值隔离与图生命周期释放。记录raw覆盖及最终mask后的有效Token，不能混为一谈。
- 开发仅dev0/dev2；最终固定checkpoint。独立toolz评价不用于选择Critic、lambda或候选；任务/样本预算在启动B/C前冻结。
- `actor/action_value_credit.py`拒绝immediate-repair模型；`ab_train.train_round`仅显式C接受credit，且C缺失credit立即报错，防止形式化C。
- 只有终局任务隔离动作排序、等长度比较及真实Actor支持证据成立，才生成明确的探索性BC准入凭证；不能凭任意非零分数或扩大重复分母准入。单测试任务/少量状态不作稳定泛化或显著性承诺。

本轮目前没有终局模型选择或准入凭证，因此此接口只完成离线接线；待用户启动原GPU后取得真实终局数据再决策。

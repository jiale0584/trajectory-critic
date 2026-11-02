# local-v3.1 显存生命周期故障与显式恢复

原提交 `7ddef3c` 的持久会话已真实执行：8192 OOM，7168 双步探针通过并冻结，raw common 身份匹配；A dev0 12条成功7条，A round0 24条成功3条。在首轮 filtered_update 的可微前向发生 OOM（申请194MiB、设备剩余64.56MiB），未生成 round result/checkpoint，未抵达 optimizer.step。原目录及失败栈全部保留。

## 最小修复

`actor/train_step.py`：每个决策结束显式释放 `current`；存在 backward 时释放 `loss/grads` 临时引用。原零优势决策不 backward，其前向图会跨越下一次右侧前向求值；单决策探针未覆盖此生命周期。数学、mask、奖励、优势、采样、context和优化器均不变。

4项CPU针对性检查通过：零优势图在下一前向前已释放（weakref回归）；保留loss精确梯度；1/2/3%异常隔离后更新；poisoned backward隔离。

## 恢复合法性

- 新建独立 `local-v31-001-recovery-1`，原失败目录不可覆盖。
- 新freeze只重绑修复后的代码hash，严格断言唯一变化为 `train_step.py`，原协议及7168预算不变。
- 独立子进程从原raw common恢复并保存相同Actor/空优化器/RNG，只重绑freeze元数据；两臂都从这个统一common独立恢复。
- 原A round0全部24条未消费轨迹原样复制复用，逐字节保留steps、奖励、anchors和blobs；重新计算审核及更新。原A dev0评价同一raw Actor和空优化器，直接复用，不再采样。
- 不把失败前的局部backward或合成探针计作真实更新。不产生重复Episode，不重复optimizer.step。
- 恢复时RNG从raw common恢复；LoRA dropout为0，后续每次生成按原规则显式设种子；不声称重建了未保存的故障进程采样末尾RNG。
- 本次不是任务/算法新实验：原始定义及失败证据与新代码freeze并列留档，最终报告必须标注恢复。

恢复入口：`training/analysis/local_v31_recover.py`。原首发入口及定义保持历史原样；最终完成情况以恢复目录真实result/checkpoint为准。

## 最终执行结果补记（2026-10-27）

`local-v31-001-recovery-1`在重绑common时因父目录未创建退出，耗时23.257秒，未新增Episode或optimizer.step。`ee1a798`补建父目录后，独立`local-v31-001-recovery-2`完成A/B各两轮，各2次真实参数更新。上文recovery-1为首次恢复尝试记录，**最终成功目录是recovery-2**；三个尝试目录均保留于同一原始归档，未覆盖历史失败。

完整结果和已核验归档见[最终GPU研究报告](../LOCAL_REPAIR_V3_1_GPU_001.zh-CN.md)。

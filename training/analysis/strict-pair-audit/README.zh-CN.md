# 严格同状态对照审计证据

主报告：[STRICT_PAIR_VALIDITY_AUDIT.zh-CN.md](../STRICT_PAIR_VALIDITY_AUDIT.zh-CN.md)。

## 复现

在项目根目录运行：

```sh
.venv-prep/bin/python -B training/analysis/audit_strict_pairs.py
```

使用已有 NumPy、tokenizers，本地读取冻结数据、首次训练预测/系数与原始轨迹；不联网、不运行轨迹中的命令、不加载模型、不拟合任何参数。脚本禁止产生归档内 Python bytecode。

依赖本地完整的 `data/0b543e15ef46e1a5/`、`training/artifacts/critic-v1/8702da81749d0851/`、首次 GPU 归档、前次离线诊断的 `sample_errors.csv`，以及原始证据引用的 sibling 项目目录。Git 中保留小型索引与摘录，**不复制这些大数据或模型目录**。每个输入的 hash 见 `inputs.csv`，原始证据和 Checkpoint payload 的路径/hash 见 `evidence_files.csv`。`source-example.json`、`metadata-inventory.json` 是审计过程中留下的本地检查材料，继续被忽略，不属于交付依赖，脚本不需要它们。

## 字段与定位

- `R01–R52`、`V01–V21`、`T01–T09` 是按冻结 pairs 文件原顺序命名的**对照 ID**，不是前次报告的任务简称。精确身份以 state/sample/task 全长 ID 为准。
- `ACTIONS.zh-CN.md` 提取所有 164 个分支的完整可执行首动作；`action_annotations.tsv` 是逐组人工语义判断及依据，脚本不会自动重写它。`substantive` 是信息目标/操作策略有可描述差异，`near` 是同一定位意图的近似检索/阅读，`presentation` 是命令展示差异；不表示因果效应有无。
- `pairs.csv` 是 82 行主审计表；其中 `checks` 为真实逐条件比较，`verified_branch_evidence` 为原始材料及身份核验结果。**两者不涵盖未记录的模型权重、RNG 或运行时环境状态**。
- `branches.csv` 含 164 个选中分支，加 14 个同可执行动作重复控制分支，共 178 行。`source_kind` 是路径来源分类，不是模型输入。
- `structure_counts.csv` 给出每状态、parent、任务、仓库的对照数量及对应对照 ID。`aggregates.csv` 按 split 独立聚合，训练组不产生泛化指标。
- `prediction_relations.csv` 是 30 行留出预测关系表。Critic 与 Shallow 概率复用前次诊断，并分别与归档逐条预测、冻结浅层系数重算核对。margin 为成功分支减失败分支，严格正/负/零对应 credit 1/0/0.5。
- `shallow_feature_delta` 的九维顺序：`log1p(JSON字符数)`、context数、observed数、tool消息数、tool-call数、diff标志、apply_patch标志、测试命令标志、初始调用预算。`shallow_logit_contributions` 是逐维标准化差乘冻结系数，可精确重建 logit margin。
- `encoded_history_equal` 比较实际送入 Critic 的历史 token 序列，而非仅比较原始 context。动态 history 容量可能受动作长度影响。
- `trajectory_events.csv` 记录每次可执行 assistant turn 的完整动作摘要 hash、命令/反馈摘录及结构化返回码。它是**动作轮次**，不是每一次模型调用：格式错误调用可能没有可执行动作。`write_candidate` 只是定位写入候选的词法标记，不是已证实修改。
- `exact_action_repeats.csv` 与 `repeat-inventory.json` 补充检查全 855 条中的同状态、同可执行首动作重复；完整 assistant message 是否相同另列。重复组的成员都保留，不只保留成败冲突。
- `CASE_EVIDENCE.zh-CN.md` 是 7 组代表性轨迹摘录，不替代总体表。摘录明确标示截短，可按 sample ID 和路径回查原文。
- `T09-feedback-comparison.json` 仅移除明确记录的两个 echo 标签，比较其余全部结构化反馈；未排序或删除源码匹配行。

CSV 的结构化字段与含换行的文本单元格采用 JSON 字面量编码；多行文本可用 `json.loads(cell)` 还原，避免一条记录占多条物理行。人类可读案例 Markdown 仅去掉展示行尾空白；原动作 JSON、内容 hash 和原始证据不受此展示处理影响。

旧版空 patch replay 使用 `{"patch": null}`，无 apply/normalize 返回码。脚本遵循原校验器对此合法结构的处理，同时单独记录 `replay_normalization_recorded`；未把“字段缺省”写成“实际记录了环境归一化”。

## 版本管理

根 `.gitignore` 对本轮报告、脚本及这里列出的证据采用精确白名单。历史诊断、临时检查材料、`.DS_Store`、权重和原始数据目录继续沿用原有忽略/未跟踪状态。本轮不自动创建 commit。

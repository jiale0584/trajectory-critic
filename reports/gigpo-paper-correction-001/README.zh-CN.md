# GiGPO 论文口径校正（仅离线）

输入固定为 `../gigpo-anchor-baseline-001/final/` 的8条历史rollout；不采样、不评分、不重放训练，不修改原始轨迹、锚点、旧优势、旧结果或checkpoint。

`comparison.json` 记录三种相互独立的口径：论文式全部环境状态、排除初态环境后的环境状态、完整Prompt/环境/预算/策略的strict诊断（含完整状态和旧非初态子集）。顶层 `A_S/combined` 使用修正后的论文式分组；`legacy_strict_noninitial` 完整保留旧算法复算以核对历史结果。CLI核验旧证据全部payload SHA，并在计算前后比较源文件hash。

论文式组允许初态、同episode重访及相同动作，均值按状态出现次数计算，不按episode/action去重。`gamma=1`、terminal-only、`F_norm=1`、`omega=1`。环境key沿用冻结数据中任务/初始仓库、完整工作树和执行器环境identity；不包含Prompt、剩余决策预算或临时目录。

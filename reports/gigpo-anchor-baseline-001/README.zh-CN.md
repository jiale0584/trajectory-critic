# GiGPO 自然锚点基线 001

`offline-baseline.json` 对基线 `1c2c918` 的最终4条多步轨迹进行只读审计，不训练旧batch。旧数据缺失的运行平台身份仅按当时执行器契约统一重建，限制在审计JSON中明确记录。

`final/` 保存新鲜batch的完整小型证据。每个 `anchor-e*-*.json` 在对应Actor生成前落盘，随后与真实prompt/token/budget再次核对。随机临时目录、episode/step ID、采样seed不进入锚点匹配；这些仅作来源与随机性记录。

主指标排除step0以及环境工作树仍等于该任务初态的后续决策，包括只READ但未修改文件的状态。严格匹配包含实际可见上下文与Token IDs、策略/采样分布、预算和完整环境；environment-only仅作诊断，从不用于局部优势。有效组必须跨episode、原始动作tokens不同、终局return方差>0。组内优势采用论文v1 Eq.(7)的F_norm=1版本，gamma=1。

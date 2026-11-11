# GitHub 发布范围与本地证据保留

## 发布方式

首次发布采用独立 `main` 快照。原 `research/failure-aware-sft-v2` 分支及研究历史留在本地，原有 `main` 另存为归档分支。原因是历史轨迹摘录含无法确认有效性的第三方 API Key 字面量，且旧历史含原始实验压缩包；发布不继承这些历史对象。

发布副本保留源码、必要配置/测试、原正式与失败报告、逐条审计 CSV、小型统计 JSON 和来源 SHA 清单。历史报告中命中的 Key 字面量替换为 `[REDACTED_THIRD_PARTY_API_KEY]`，原始文件不改。具体路径及发布文件的原始/发布 SHA 记入 `publication-manifest.json`。因此原报告内引用的旧源文件 SHA 仍表示原研究输入，不代表脱敏后的发布字节。

## 纳入版本管理

- `actor/` 的采样概率语义、Checkpoint 精度恢复、真实更新相关修改。
- `training/agentic_rl*.py`、真实 Sandbox 适配与评分修改、关键测试。
- `training/test_in_loop*.py`、`training/test_test_in_loop.py` 与本地验收证据。
- `s0/verified_continuation.py`、`s0/verified_tests.py` 与受控恢复准备/本地报告。
- `analysis/` 中 Wash、RTMC、Portfolio 代码与测试，以及 `training/analysis/rl004_offline.py`。
- RL004、Wash、Test-in-Loop、RTMC、Portfolio、受控 Continuation 的报告与紧凑证据；已有历史失败报告一并保留。

## 原位保留在本地，不上传

| 范围 | 原因 |
|---|---|
| `data/`、`runs/` | 历史原始轨迹、Sandbox 文件、Token/行为概率、完整执行日志和大型 GPU 归档 |
| `training/artifacts/`、`training/outputs/`、`training/cache/`、`.venv*/` | 权重、Optimizer/训练 Checkpoint、中间输出、缓存与环境 |
| `reports/mini-coder-calibration-001/user-stop-evidence.tar.gz` | 约 71 MB 的原始校准导出 |
| `reports/rtmc-offline/run-*/*.jsonl` | 约 193 MB 的逐决策/状态/优势与前缀树产物；保留三轮紧凑 JSON 汇总与正式报告 |
| `reports/trajectory-wash/run-*/evaluation.jsonl`、`selected-*/selected.jsonl` | 大型、重复的逐条评价与选集；保留统计、政策、对照与案例 |
| 历史 `*.gz` / `*.tar` / `*.zip` 等归档、原始运行日志 | 原始内容可能包含任意执行输出，作为本地研究证据保存；保留报告和校验收据 |
| 其他大于 2 MB 的历史逐条中间文件 | 发布采用紧凑证据；具体清单记录于发布 manifest |

排除只是未复制/未暂存，不删除原文件。发布 manifest 记录候选文件中被排除的路径、字节数和原因；原本已忽略的 `data/`、`runs/` 等大目录维持原状，不逐字节重新遍历归档。既有冷存状态未改变，历史恢复入口见原 `COLD_STORAGE.md`（本地文件）。

## 敏感内容

`secrets.env`、`.env`、私人 SSH/云配置、凭据日志与任何密钥均不进入发布树。源码对外部凭据文件的路径引用不等于上传凭据文件；原 `COLD_STORAGE.md` 含私人存储定位信息，仅保留本地。发布前对选定文本与可达历史做凭据模式检查，发布副本额外替换已识别的第三方 Key；不将扫描到的完整凭据写入交付日志。

## 2026-11-11 公开前复审

经仓库所有者明确授权，公开 `main` 的历史副本进一步替换个人 Git 邮箱为 GitHub noreply 地址；真实 SSH 地址、临时 Cloudflare 模型服务域名和 `cpod` 实例定位信息改为稳定的不可连接占位标识。同一原始实例/域名在各文件中仍使用同一标识；任务、模型、Seed、Reward、训练轮次、参数更新和故障事实均保留。

这会改变 Git 提交 SHA 及部分证据副本的字节哈希。原 `publication-manifest.json` 保留为 2026-11-02 首次快照的来源清单，不伪装成二次脱敏后文件的当前哈希；新增 `publication-redactions-20261111.json` 记录原始/脱敏后 Git 树、替换计数及逐文件 SHA256 审计清单的摘要。完整逐文件前后 SHA256 清单作为本地审计材料保留。实验内部的原始输入 SHA 仍指原研究输入。原始研究分支、归档、重要日志和未提交工作在原工作区保留。

历史第三方 Last.fm API Key 字面量位于本地旧研究历史的 `training/analysis/strict-pair-audit/CASE_EVIDENCE.zh-CN.md` 等轨迹摘录；公开快照已经脱敏。未验证密钥有效性，也未向服务发送密钥验证请求。历史脱敏不等于撤销凭据，原密钥所有者仍应撤销或轮换；不要推送未审查的旧研究分支。

上游测试文件保留原版权头，第三方许可证与来源另见根目录 `THIRD_PARTY_NOTICES.md`。模型权重与完整原始训练/评测数据不随仓库发布，完整重现仍需原始输入及有偿 GPU/Sandbox 环境。

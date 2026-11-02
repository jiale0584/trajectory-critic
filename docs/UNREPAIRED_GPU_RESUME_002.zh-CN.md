# 用户启动原GPU后：002连续执行入口

> **2026-10-27执行完成更新：本页下述为历史恢复协议，禁止据此重复采样。** 原实例已完成24/24真实续跑（10成功/14失败），终局Critic开发排序.25、测试.5、等长度测试0，未准入/未执行B/C。完整原始包含raw common已回Mac核验全部3,095文件；18:30:38北京时间确认原GPU Stopped/0小时。详见[`UNREPAIRED_TERMINAL_002`](../reports/UNREPAIRED_TERMINAL_002.zh-CN.md)。新实例由用户手动关闭，正式实验复用原实例环境，没有重新安装或下载模型。

**本Session已按用户要求结束。** 不再等待或检查GPU，不再扩展准备。用户成功启动原RTX4090后，开启新Session，从现有`research/local-credit-critic`分支和固定inputs继续；无需重跑本轮离线验证或重新构造候选。

当前尚未启动任何002真实7B轨迹或B/C。用户要求先完成离线工作，等待用户启动原实例；不得自建新实例或循环开机。

## 固定依赖

- 原实例`gpu-instance-f7cfb46e`；原持久盘、`/workspace/p2-v2-venv/bin/python`、`/workspace/p2-v2-jail`、`/workspace/models/Qwen2.5-Coder-7B-Instruct`。
- common：`/workspace/trajectory-critic/training/artifacts/local-v31-001-recovery-2/common/checkpoint`，manifest SHA `51cc6f0ee8de6614a6ae73bc0b6729535c23b8e0e405e171291c91f6a6e1b3b0`。
- 本地`training/artifacts/unrepaired-controls-002b/`已包含4个真实未修复状态、12动作、173个左右去重blob及原source freeze；不是旧4.9GB包的完整恢复。
- 新代码采用独立远端目录`/workspace/trajectory-critic-unrepaired-002`，不覆盖001和v3.1。
- 本轮终局采样Seed`20312001/20312002`，24条；训练bytes/singular、开发Bits、测试split。即时修复验证模型禁止用于C。

## 1. 用户通知GPU启动后，由执行Session完成部署

更新该实例的临时SSH连接信息，不写入Git。只确认既有依赖存在、模型/common身份与实际设备可用；不重跑任务校准/公式审计或下载模型。将固定inputs、actor代码及需要的training分析模块部署到新目录。

在启动前确认平台定时关机覆盖本次执行窗口（旧设置为北京时间2026-10-27 19:00，不可在剩余时间不足时直接启动长任务）。定时关机只是兜底，完成后主动提前关机。

若后续B/C可执行，给新代码目录的三个`source_cache`建立指向原项目既有缓存的只读使用链接；不复制仓库/模型，不改任务dict。缺少缓存则按真实依赖阻塞处理，不自动重下载。

## 2. 真实7B受控续跑（原工具协议）

```sh
export TC_REPO_SANDBOX=chroot_seccomp
export TC_JAIL_RUNTIME=/workspace/p2-v2-jail
export TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

/workspace/p2-v2-venv/bin/python -B -m actor.local_credit_controlled \
  --inputs inputs --freeze inputs/source-freeze.json \
  --checkpoint /workspace/trajectory-critic/training/artifacts/local-v31-001-recovery-2/common/checkpoint \
  --model-path /workspace/models/Qwen2.5-Coder-7B-Instruct \
  --output controlled-002
```

部署后通过原持久启动器运行，不能让进程依赖Mac SSH常驻。启动时用原tokenizer一次生成干预Token并写`runtime-controls.json`。每条分支动作前断言完整anchor相同；即时私测在后缀结束后对保存的文件树独立评分，不反馈Actor、不改变续跑预算。

保留12动作全部状态/变化/私测/终局回报：即时正确不等于后续策略终局正确；错误候选被后续修好也是结果，不能替换或追加Seed到显著。

## 3. 终局Critic选择及测试（只用新终局标签）

```sh
/workspace/p2-v2-venv/bin/python -B -m training.analysis.unrepaired_critic \
  --split-results controlled-002/results.json --split-output terminal-splits-002

/workspace/p2-v2-venv/bin/python -B -m training.analysis.unrepaired_critic \
  --controls inputs/controls.json \
  --train terminal-splits-002/train.json --dev terminal-splits-002/dev.json \
  --test terminal-splits-002/test.json \
  --selection terminal-selection-002.json --output terminal-critic-002.json
```

选择文件在读取test文件之前不可覆盖地写出。比较state-only、length-only、操作符BCE及BCE+pair；模型由dev排序/Brier固定规则选定。报告等长度对、独立任务/状态数及样本依赖，不能把共享正动作的两个pair当两次独立任务实验。

只有终局独立动作排序、等长度比较及真实Actor支持证据成立，才写`terminal-admission-002.json`（包含selection SHA和真实研究理由，`admitted_for_exploratory_BC=true`）。不得为了跑C而改即时修复模型的endpoint或伪造准入字段。当前不存在该凭证。

## 4. 仅信号成立时连续执行最小B/C

`actor/unrepaired_bc.py`已离线接线，但未GPU执行。它在采样/加载GPU前拒绝即时模型或缺失准入；两臂相同raw common、独立LoRA/optimizer/RNG，2轮×24条/臂，dev0/dev2共48条，最终独立toolz共16条。核心mask/图生命周期沿用原实现。

```sh
/workspace/p2-v2-venv/bin/python -B -m actor.unrepaired_bc \
  --source-freeze inputs/source-freeze.json \
  --common /workspace/trajectory-critic/training/artifacts/local-v31-001-recovery-2/common/checkpoint \
  --model-path /workspace/models/Qwen2.5-Coder-7B-Instruct \
  --selection terminal-selection-002.json --validation terminal-admission-002.json \
  --credit-protocol plans/UNREPAIRED_BC_CREDIT_002.zh-CN.md \
  --hourly-cost 2.15 --output bc-002
```

报价按实际实例填写。没有准入时不执行此命令。新C信用定义及lambda=1见固定协议；不用最终toolz测试调参，也不把人工参考动作注入Actor训练。

## 5. 归档止费

运行结束（包括机制失败或中断）→持久盘保存全部输入/原始轨迹/即时及终局评分/模型选择/Checkpoint/日志→逐文件manifest与压缩包SHA/gzip核验→立即平台关机并刷新确认Stopped/0小时。不要以Mac下载完成为GPU关机前置条件。

必要的Mac原始包回取可在无卡模式或后续手动存储流程完成；不调用已被用户停止的网盘API。不得覆盖001包、原始失败或源Checkpoint。

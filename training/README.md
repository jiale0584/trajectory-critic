# GPU 操作手册：第一次 Trajectory Critic 训练

## 已固定的实验

- 模型：`Qwen/Qwen2.5-Coder-1.5B-Instruct`，revision
  `2e1fd397ee46e1388853d2af2c993145b0f1098a`。
- 数据版本：`8702da81749d0851`，来自历史快照 `0b543e15ef46e1a5`。
- 主输入：Checkpoint 可见上下文＋首动作，尚未观察首动作的工具返回。
- NF4 double-quant QLoRA，rank=8，七类线性层，scalar score head；任务等权 BCE。
- 8192 tokens，3 epochs / 102 optimizer updates，验证任务宏平均 Brier 选择最佳 epoch。
- 默认单 GPU，microbatch=1，accumulation=16；`roomy` 为2/8，有效batch仍为16。
- 不依赖项目一、Sandbox、API Key 或外部 secrets 文件来训练。

完整设计、限制、显存拆账见项目根目录 `TRAINING_READINESS_REPORT.md`。

## 1. 租赁规格

**首选 RTX 4090 24GB 单卡，32GB CPU RAM、6 vCPU、50GB 可用SSD。**
经济档最低：独占24GB显存、16GB RAM、4 vCPU、30GB可用SSD。推荐RAM32GB以容纳数据、框架和安装缓存。
充裕档：A100 80GB单卡，32–64GB RAM、8 vCPU、50GB SSD，使用 `--profile roomy`。

Linux x86_64 / Ubuntu22.04，Python3.11，NVIDIA driver >=550，CUDA12.4兼容驱动。
采用 PyTorch cu124 wheels；不需要手工编译 FlashAttention，也不需要本机安装完整CUDA Toolkit。
8K SDPA＋gradient checkpointing 已写入入口。不要选MIG小分区、共享显存或16GB卡代替默认规格。

预计4090从安装到首次评估2–8小时，建议先按8小时做预算；GPU费约USD0.68–7.12，
另计存储、流量和税。**这些是规划值，没有实测GPU吞吐或显存峰值。**

## 2. 本机准备传输

数据包已经生成在（Git忽略）：

```
training/artifacts/critic-v1-8702da81749d0851.tar.gz
sha256: 2028eea1b106cbf4b76c9d63fb926c8f153eb57d9ce807df26e97c6fbe7083e5
```

将本仓库源码和上述数据包传到GPU机器；源码可通过Git获取，数据包单独使用 `scp`/`rsync`。
数据包解压后可独立训练，不需要搬运历史Harbor jobs或所有原始快照。文件里的绝对来源路径只是审计元数据，
不会在GPU加载阶段被解引用。不要复制 `/Users/Apple/secrets.env`。

可在本机从保留的历史证据重新构建（仅需分词器，不下载模型权重）：

```bash
python -m training.build_dataset --config training/config.json
```

版本目录只创建一次；相同版本已存在会明确退出，不覆盖它。`--skip-evidence-verification`仅用于开发，
不能作为正式数据验收。构建需要原有外部证据路径；GPU使用已打包数据，无需重新构建。

## 3. GPU安装与数据就绪

以下命令从GPU机器的项目根目录执行。先将数据包放在该目录：

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r training/requirements-gpu.txt
python -m pip check
nvidia-smi
mkdir -p training/artifacts/critic-v1
sha256sum critic-v1-8702da81749d0851.tar.gz
tar -xzf critic-v1-8702da81749d0851.tar.gz -C training/artifacts/critic-v1
export DATASET=training/artifacts/critic-v1/8702da81749d0851
python -m training.preflight --dataset "$DATASET" --gpu --output training/artifacts/gpu-preflight.json
```

核对上面的数据包sha256。Preflight检查16份文件hash、855条主输入、标签、划分、真实分词长度、
BF16、显存规格和bitsandbytes NF4内核的最小反向传播。它不等于1.5B训练验收。

## 4. 下载固定版本权重

这是公开、非gated模型，不需要API密钥。仅在GPU机器执行：

```bash
python -c 'from huggingface_hub import snapshot_download; snapshot_download("Qwen/Qwen2.5-Coder-1.5B-Instruct", revision="2e1fd397ee46e1388853d2af2c993145b0f1098a", allow_patterns=["*.json", "*.safetensors", "*.txt"])'
```

模型磁盘权重约3.1GB（十进制BF16文件），下载后可设置 `HF_HUB_OFFLINE=1` 防止运行中访问网络。

## 5. 真实GPU最小验收（必须先执行）

```bash
bash training/launch.sh --dataset "$DATASET" --output training/outputs/gpu-smoke --smoke
```

此处使用实际1.5B NF4模型及真实8K输入，执行2次反向传播/优化、验证和checkpoint保存。
`training/outputs/gpu-smoke/run-summary.json` 应存在，loss有限、无OOM，且记录真实显存峰值。
查看 `checkpoint-1/` 的 optimizer、scheduler、RNG、adapter及Trainer状态。
如需要现场验收恢复路径，可继续同一smoke到第二步：

```bash
bash training/launch.sh --dataset "$DATASET" --output training/outputs/gpu-smoke --smoke --resume training/outputs/gpu-smoke/checkpoint-1
```

充裕档在所有smoke、正式训练及恢复命令加 `--profile roomy`。smoke不访问独立测试集，
不能把smoke adapter用于正式测试。只在smoke成功后启动正式训练。
如默认24GB机器仍OOM，保留日志和实际峰值，改用充裕档；不要临时缩短上下文或换模型后仍把它记为同一实验。

## 6. 正式训练

```bash
bash training/launch.sh --dataset "$DATASET" --output training/outputs/critic-first-001
```

训练固定seed，AdamW、cosine LR、10% warmup，梯度裁剪1，BF16＋SDPA，gradient checkpointing。
训练loader每epoch额外放入1个单token、零loss的padding sentinel，使543条记录的累积窗口补齐到544，
保证固定102步和Trainer恢复位置一致；它不复制轨迹、不增加监督，实际样本权重作等比例归一化。
每epoch验证/保存，保留最多两份完整恢复checkpoint（最佳及最近），结束后输出：

- `experiment.json`：模型revision、数据manifest、配置、源码hash、依赖、CUDA/GPU信息。
- `checkpoint-*/`：LoRA/head、optimizer、scheduler、RNG、Trainer状态。
- `final-adapter/`：验证集选出的最佳adapter＋标量头＋分词器。
- `trainer_state.json`、`run-summary.json`：训练/验证指标、最佳checkpoint及真实显存/时间。

中断时恢复（替换真实checkpoint编号；相同profile和源码）：

```bash
bash training/launch.sh --dataset "$DATASET" --output training/outputs/critic-first-001 --resume training/outputs/critic-first-001/checkpoint-34
```

恢复不接受仅含 `final-adapter/` 的目录。数据manifest、配置、源码不一致会拒绝恢复。
不要用smoke的输出目录进行正式训练。

## 7. 验证、独立测试与基线比较

```bash
python -m training.evaluate --dataset "$DATASET" --run training/outputs/critic-first-001 --split validation --output training/outputs/critic-first-001/validation.json
python -m training.evaluate --dataset "$DATASET" --run training/outputs/critic-first-001 --split test --output training/outputs/critic-first-001/test.json
```

测试只在最佳epoch由验证集冻结后执行一次，不根据测试结果切换checkpoint或模型。
输出包含 pooled/macro-task Brier、log loss、AUROC/AP、ECE、逐任务指标、严格对照排序、
task-cluster bootstrap区间和逐条预测JSONL。单一标签任务的AUROC为null。

本机已完成简单基线，见 `reports/training-baselines.json`，GPU也可直接重算：

```bash
python -m training.baselines --dataset "$DATASET" --output training/outputs/critic-first-001/baselines.json
```

仅比较constant prior和visible_shallow作为可部署基线。
`POSTERIOR_ORACLE_NOT_VALID_INPUT` 故意使用最终patch存在、最终调用数和终止状态，只说明后验捷径有多强，
绝不能作为合法Critic输入或报告中的模型成绩。

验收结果同时区分：①工程训练成功；②有无超过浅层基线的独立任务预测/排序信号。
模型即便正常训练，也可能没有超越基线；这仍是需要诚实记录的第一次实验结果。

## 8. 本阶段本机验收

```bash
python -m training.tests
python -m training.preflight --dataset "$DATASET"
```

`training.tests` 读取本机原始快照用于未来信息污染测试，因此GPU若只传了便携数据包，
使用preflight＋真实GPU smoke即可。本机测试包括一个随机初始化、极小Qwen网络的Trainer/LoRA/head保存恢复契约测试，
没有下载基础模型权重，没有在CPU训练1.5B模型。

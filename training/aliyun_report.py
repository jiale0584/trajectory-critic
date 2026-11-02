"""Chinese evidence report and original archive packager reuse; no training."""
import json
from pathlib import Path
import re
import shutil
import subprocess
import time

from training.aliyun_verified import ROOT,P1,OUT,RUN,OLD,OLD_RUN
from training.verified_calibration import sha,write_new


def load(path,default=None):
    return json.loads(path.read_text()) if path.exists() else default


def source_snapshot():
    directory=RUN/'source-snapshot'
    directory.mkdir(exist_ok=False)
    paths=list((ROOT/'training').glob('aliyun_*.py'))
    hashes={}
    for path in paths:
        target=directory/path.name;target.write_bytes(path.read_bytes())
        hashes[str(path.relative_to(ROOT))]=sha(path)
    helpers=directory/'project1';helpers.mkdir()
    expected=load(OUT/'provider-audit.json')['reused_sources']
    for filename,digest in expected.items():
        path=P1/'src/adaptive_rollout'/filename
        assert sha(path)==digest,'Project-one reused source changed during preparation'
        (helpers/filename).write_bytes(path.read_bytes())
    write_new(OUT/'source-manifest.json',{'epoch':time.time(),'files':hashes,
        'parent_native_model_source_sha256':sha(ROOT/'training/verified_swebench.py'),
        'source_commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()})


def report():
    diagnostics=load(OUT/'credit-diagnostics.json')
    session=load(OUT/'session-result.json',{})
    shutdown=load(OUT/'shutdown-confirmation.json',{})
    adoption=load(OUT/'gpu-adoption.json')
    start=({'epoch':adoption['official_start_epoch']} if adoption else load(OUT/'gpu-start.json'))
    intent=load(OUT/'gpu-start-intent.json')
    ready=list((RUN/'preparation').glob('*/template-ready.json'))
    admitted=[p for p in (RUN/'admission').glob('*/result.json') if load(p,{}).get('passed')]
    generations=[]
    for path in (RUN/'rollouts').glob('*/generations.jsonl'):
        generations.extend(json.loads(line) for line in path.read_text().splitlines())
    output=sum(g.get('response',{}).get('usage',{}).get('completion_tokens',0) for g in generations)
    inputs=sum(g.get('response',{}).get('usage',{}).get('prompt_tokens',0) for g in generations)
    span=max((g['ended_epoch'] for g in generations),default=0)-min((g['started_epoch'] for g in generations),default=0)
    peak=[]
    memory=RUN/'gpu/evidence/gpu-memory.jsonl'
    if memory.exists():
        for line in memory.read_text().splitlines():
            try:peak.append(float(json.loads(line)['values'].split(',')[0]))
            except (ValueError,IndexError):pass
    target=next((r for r in shutdown.get('instances',[]) if r['UHostId']=='gpu-instance-38e4d58d'),None)
    owns_window=bool((start or intent) and target and target.get('StartTime',0)>=(start or intent)['epoch']-30)
    gpu_seconds=max(0,target.get('StopTime',0)-target.get('StartTime',0)) if owns_window else 0
    hourly=load(OUT/'execution-budget-admission.json',{}).get('gpu_cny_hour',3.8)
    sandbox_seconds=0
    for p in RUN.rglob('sandbox-stop-request.json'):sandbox_seconds+=load(p,{}).get('seconds',0)
    for p in RUN.rglob('lifecycle.json'):sandbox_seconds+=load(p,{}).get('seconds',0)
    costs={'gpu_seconds_official_window':gpu_seconds,'gpu_hourly_quote_cny':hourly,'new_gpu_estimated_cny':gpu_seconds/3600*hourly,
        'recorded_sandbox_seconds':sandbox_seconds,'recorded_sandbox_reference_cny':sandbox_seconds/3600*.36,
        'sandbox_kind':'Pro reference upper rate for 1 CPU / 4GiB; interrupted preparation without lifecycle receipt is covered by preparation reserve',
        'sandbox_provider_invoice_cny':None,'registry_actual_invoice_cny':None,'relay_actual_invoice_cny':None,
        'model_api_cny':0,'prior_accounted_with_reserves_cny':load(OUT/'budget-admission.json')['previous_accounted_plus_reserves_cny'],
        'project_limit_cny':200,'new_gpu_max_cny':6*hourly,'actor_and_verifier_ttl_reserve_cny':21.6,
        'preparation_reserve_cny':7.2,'registry_and_other_reserve_cny':15}
    costs['cumulative_admitted_upper_with_reserves_cny']=costs['prior_accounted_with_reserves_cny']+6*hourly+21.6+7.2+15
    metrics={'epoch':time.time(),'templates_ready':len(ready),'tasks_equivalence_admitted':len(admitted),
        'model_requests':len(generations),'prompt_tokens':inputs,'completion_tokens':output,
        'generation_window_seconds':span,'output_tokens_per_wall_second':output/span if span>0 else None,
        'gpu_peak_sampled_mib':max(peak) if peak else None,'costs':costs,
        'gpu_stopped_confirmed':bool(target and target['State']=='Stopped'),'training_steps':0,
        'observed_parallel_sandboxes':load(OUT/'sandbox-concurrency-admission.json',{}).get('simultaneously_live_independent_sandboxes'),
        'cohort_statistics':diagnostics,'session':session}
    write_new(OUT/'experiment-results.json',metrics)
    old_valid=[r for r in load(OLD/'results.json')['rows'] if r['evaluation'].get('valid')]
    original={r['instance_id']:r['evaluation']['reward'] for r in old_valid}
    continued={r['task_id']:r for r in diagnostics['rows'] if r['cohort']=='verified_remaining_eight'}
    frozen=load(OLD/'freeze.json')['task_ids']
    success_rate=diagnostics['verified_success_rate']
    lines=['# 项目二：阿里云 Verified 续跑与 SymPy 多 Seed 研究 003','',
        f"- 模板 READY {len(ready)}/10；官方基线/正对照验收 {len(admitted)}/10。",
        '- 复用项目一 AlibabaE2BEnvironment、ReadyAlibabaEnvironment、sandbox_lifecycle、checkpoint.create_checkpoint 与 restore.restore_repository；未修改项目一。',
        '- 模型固定 ricdomolm/mini-coder-4b / c87892d046a62415a349a6b3aa244bb630fb7417，BF16，65,536 上下文，4096 最大生成，temperature .7 / top-p .8 / top-k 20，60 次 Bash，4 Worker。',
        '- 正式 Actor 开始前已完成全部环境准入；GPU 按 gpu-adoption.json 接管用户手动启动实例，Agent 启动接口调用为 0。本地 Docker 只做镜像传输，正式 Bash 与独立评分在阿里云执行。',
        '- 传输修正：杭州 Sandbox 无法连接 Docker Hub，改用可达的本地 pull/tag/push；临时 Docker 配置用插件绝对路径，凭证来自仓库外 secrets.env。',
        '- 官方镜像存在 SWE-bench 包装提交：仅在逐条验证 Git blob ID 相同、差异仅可执行位后，才初始化到冻结 base_commit；否则不准入。历史成功保留，新 Seed 之间都使用同一规范初态；不能将历史 Git 元数据与新初态说成完整决策状态完全相同。',
        '- 评分修正：在 Sandbox 进程内 stderr 重定向 stdout，保留官方 set -x 边界标记与测试结果顺序；官方测试脚本、测试补丁与评分器均不改。旧的分离流验收失败独立留痕，不是模型失败。',
        f"- 新增剩余任务有效评分 {diagnostics['verified_valid_scored']-4}/8；完整冻结集有效评分 {diagnostics['verified_valid_scored']}/12，成功 {diagnostics['verified_successes']}。正式成功率：{format(success_rate,'.2%') if success_rate is not None else '未完成，不能报告完整冻结集成功率'}。",'',
        '## 冻结 12 任务','', '| 任务 | 结果 | 来源 |','|---|---|---|']
    for iid in frozen:
        reward=original[iid] if iid in original else continued.get(iid,{}).get('reward')
        lines.append(f"| {iid} | {'成功' if reward==1 else '失败' if reward==0 else '未评分'} | {'原002有效结果，不重跑' if iid in original else continued.get(iid,{}).get('status','not_started')} |")
    lines+=['','## 定向多 Seed：不作为无偏 Verified 成绩','',
        '| SymPy 任务 | 新成功 | 新失败 | 新未评分 | 新组混合回报 | 新组非零 A_E 轨迹 |','|---|---:|---:|---:|---|---:|']
    for iid,g in diagnostics['targeted_sympy'].items():
        lines.append(f"| {iid} | {g['new_successes']} | {g['new_failures']} | {g['new_unscored']} | {g['new_only_mixed_rewards']} | {g['new_only_nonzero_A_E']} |")
    lines+=['','## 局部信用分配','',
        f"- 新组混合回报任务数 {diagnostics['same_task_mixed_groups_new_only']}；加入历史选中成功后的描述性混合组数 {diagnostics['same_task_mixed_groups_with_selected_history']}。历史不并入新 on-policy batch 的优势。",
        '- CISPO 轨迹优势按既有代码 R − 同任务新批次均值，每 Episode 只计一次；不按 Token 或访问次数重复加权。非零优势只表示轨迹级区分，不等于局部动作因果价值。',
        f"- Git 仓库投影重复：{diagnostics['repository_projection_repeats']}。",
        f"- Agent 可见完整消息/预算/策略上下文重复：{diagnostics['visible_decision_context_repeats']}。",
        f"- 包括采样 RNG 的完整决策指纹重复：{diagnostics['complete_state_including_rng_repeats']}。",
        f"- 容易误合并的仓库投影组 {diagnostics['repository_projection_groups_with_different_decision_contexts']}；文件名/命令文本或仓库未改不能证明 Agent 状态相同。",
        f"- GiGPO 仓库投影经验诊断：{diagnostics['GiGPO_repository_projection_A_S']}。非初态投影诊断：{diagnostics['GiGPO_noninitial_repository_projection_A_S']}。这些不认证整个 OS/进程状态等价，不冒充严格局部监督。",
        '- 严格完整环境状态等价尚未认证，严格局部非零比例为 null（未认证分母），不是用未知写成零。RTMC 已执行的受控状态—动作分支为 0。',
        f"- 受控 Continuation 候选 {len(diagnostics['continuation_candidates'])} 组；详见 continuation-candidates.json。最多 2 状态×2真实动作×2配对后缀 Seed 的未来计划，本轮不执行。",
        f"- 下一步：{diagnostics['next_step']}。不预设 Critic 有效，不执行 RL/SFT/GiGPO/RTMC/Critic 训练。",'',
        '## 资源、费用与归档','',
        f"- 原始模型请求 {len(generations)}；输入/生成 Token {inputs:,}/{output:,}；含排队、Bash 与 Checkpoint 间隔的窗口吞吐 {metrics['output_tokens_per_wall_second']} Token/s；显存采样峰值 {metrics['gpu_peak_sampled_mib']} MiB。",
        f"- GPU 官方开关机窗口 {gpu_seconds} 秒，按报价估算 ¥{costs['new_gpu_estimated_cny']:.4f}；已记录 Sandbox {sandbox_seconds:.2f} 秒，Pro 参考估算 ¥{costs['recorded_sandbox_reference_cny']:.4f}。模板/镜像、Sandbox 与中转实付账单不可见的部分保留 unknown，不冒充实付。",
        f"- 含既有 ¥100 中转/未知准备金的前期记账 ¥{costs['prior_accounted_with_reserves_cny']:.4f}；本阶段最高资源及其他预留后累计 ¥{costs['cumulative_admitted_upper_with_reserves_cny']:.4f}/¥200。",
        f"- GPU Stopped 确认：{metrics['gpu_stopped_confirmed']}；GPU 最多启动一次，不自动重启；Sandbox 清理结果见 sandbox-cleanup.json。",
        '- 证据：runs/mini-coder-verified-aliyun-003/rollouts/（完整消息、原 Token/Logprob、Bash、反馈、真实 Checkpoint、终局 Patch 和独立 Verifier）；checkpoint-canary/、quota-canary/ 与 admission/ 保存真实无 GPU 验收。',
        '- 原始载荷包与逐成员 SHA/gzip 校验：local-evidence-verification.json；GPU 回传校验：gpu-export-verification.json（若未启动 GPU 则不应存在）。',
        '- 本报告、experiment-results.json、credit-diagnostics.json 为汇总，未评分不计模型失败。']
    if session.get('error'):lines+=['','## 异常／阻塞','',session['error']]
    (OUT/'REPORT.zh-CN.md').write_text('\n'.join(lines)+'\n')
    return metrics


def package():
    from training import verified_session as original
    original.ROOT=ROOT;original.RUN=RUN;original.OUT=OUT
    # Original packager hashes every member, checks gzip and known secrets.
    # New code has already been snapshotted under RUN/source-snapshot/.
    original.package()

"""Evidence-based RL004 summaries, continuation candidates, hashes and report."""
from collections import defaultdict
import json
import math
from pathlib import Path
import subprocess
import time

from training.agentic_rl import ROOT, RUN, OUT, CACHE, load
from training.verified_calibration import sha, write_new


def wilson(successes, total):
    if not total:return None
    z = 1.959963984540054
    p = successes/total
    center = (p+z*z/(2*total))/(1+z*z/total)
    width = z*math.sqrt(p*(1-p)/total+z*z/(4*total*total))/(1+z*z/total)
    return [max(0., center-width), min(1., center+width)]


def snapshot():
    protocol = load(OUT/'protocol.json')
    results = [load(p) for p in (RUN/'rollouts').glob('*/result.json')]
    updates = [dict(checkpoint=p.name.removesuffix('-update.json'), **load(p)) for p in OUT.glob('*-update.json')]
    by_arm = {}
    for arm in ('A','B','M','eval'):
        selected = [r for r in results if r['entry']['batch_id'].startswith(arm+'-')]
        by_arm[arm] = dict(attempted=len(selected), valid_scored=sum(r['reward'] is not None for r in selected),
                           successes=sum(r['reward'] == 1 for r in selected))
    return dict(epoch=time.time(), rollout_totals=by_arm, optimizer_steps=sum(bool(r['optimizer_step']) for r in updates),
        effective_steps_by_arm={arm:sum(bool(r['optimizer_step']) for r in updates if r['checkpoint'].startswith(arm+'-')) for arm in ('A','B','M')},
        latest_model_versions={arm: [load(p)['actor_version'] for p in sorted(OUT.glob(arm+'-*-identity.json'))][-1:]
                               for arm in ('A','B','M')},
        prepared_environments=sum((CACHE/'admission'/iid/'result.json').exists() and
            load(CACHE/'admission'/iid/'result.json')['passed'] for iid in protocol['train_tasks']+protocol['evaluation_tasks']),
        target_environments=44,
        actual_training_tokens=sum(r.get('valid_tokens',0) for r in updates),
        recorded_trainer_gpu_seconds=sum(r['gpu_seconds'] for r in updates),
        gpu_time_note='Trainer time only; cloud window/inference costs are reported separately',
        formal_completed=(OUT/'formal-completion.json').exists(),
        shutdown_confirmed=max((load(p)['epoch'] for p in OUT.glob('shutdown-*.json')),default=0)>
            max((load(p)['epoch'] for p in OUT.glob('gpu-takeover-*.json')),default=0))


def report():
    protocol = load(OUT/'protocol.json')
    assert (OUT/'formal-completion.json').exists(), 'Cannot write a completed study without formal evidence'
    assert load(OUT/'mechanism-acceptance.json')['passed']
    assert (OUT/'gpu-export-verification.json').exists()
    shutdowns = [load(p) for p in OUT.rglob('shutdown-*.json')]
    assert shutdowns and all(r['instance']['State']=='Stopped' for r in shutdowns)
    if (OUT/'evidence-sha256.json').exists():return
    partial=['results.json','evaluation-curves.json','training-curves.json','sample-efficiency-curves.json',
             'controlled-continuation-candidates.json','RESEARCH_REPORT.zh-CN.md']
    if any((OUT/name).exists() for name in partial):
        history=RUN/'report-history'/str(time.time_ns());history.mkdir(parents=True)
        for name in partial:
            if (OUT/name).exists():(OUT/name).rename(history/name)
    summary = snapshot()
    evaluations = []
    tasks = {t['instance_id']:t for t in load(RUN/'frozen-agent-data.json')}
    curves = []
    for path in sorted(OUT.glob('evaluation-*.json')):
        evaluation = load(path)
        by_repo = defaultdict(lambda:dict(successes=0, valid=0, unscored=0))
        by_type = defaultdict(lambda:dict(successes=0, valid=0, unscored=0))
        annotations=load(OUT/'task-type-annotations.json')['tasks']
        for r in evaluation['rows']:
            repo = tasks[r['entry']['instance_id']]['repo']
            by_repo[repo]['successes'] += r['reward'] == 1
            by_repo[repo]['valid'] += r['reward'] is not None
            by_repo[repo]['unscored'] += r['reward'] is None
            label=annotations[r['entry']['instance_id']]
            by_type[label]['successes']+=r['reward']==1
            by_type[label]['valid']+=r['reward'] is not None
            by_type[label]['unscored']+=r['reward'] is None
        row = dict(label=evaluation['label'], successes=evaluation['successes'], valid=evaluation['valid'],
            frozen_tasks=evaluation['frozen_tasks'], pass_at_1=evaluation['pass_at_1_scored'],
            wilson_95=wilson(evaluation['successes'],evaluation['valid']), by_repository=dict(by_repo),
            by_heuristic_task_type=dict(by_type),
            model_version=evaluation['identity']['actor_version'])
        row['frozen_denominator_success_bounds']=[evaluation['successes']/evaluation['frozen_tasks'],
            (evaluation['successes']+evaluation['frozen_tasks']-evaluation['valid'])/evaluation['frozen_tasks']]
        evaluations.append(row); curves.append(row)
    summary['evaluations'] = evaluations
    results_by_batch=defaultdict(lambda:dict(rollouts=0,valid=0,successes=0,generated_tokens=0,prompt_tokens=0,model_requests=0,tool_calls=0))
    for path in (RUN/'rollouts').glob('*/result.json'):
        result=load(path);batch=result['entry']['batch_id'];aggregate=results_by_batch[batch]
        aggregate['rollouts']+=1;aggregate['valid']+=result['reward'] is not None;aggregate['successes']+=result['reward']==1
        aggregate['tool_calls']+=result.get('tool_calls',0)
        ledger=path.parent/'generations.jsonl'
        if ledger.exists():
            for line in ledger.read_text().splitlines():
                generation=json.loads(line);usage=generation.get('response',{}).get('usage',{})
                aggregate['generated_tokens']+=usage.get('completion_tokens',0)
                aggregate['prompt_tokens']+=usage.get('prompt_tokens',0)
                aggregate['model_requests']+=1
    summary['actual_resource_counts_by_batch']=dict(results_by_batch)
    efficiency=[]
    for arm in ('A','B'):
        cumulative=dict(rollouts=0,generated_tokens=0,model_requests=0,tool_calls=0)
        for stage in range(1,7):
            batch=f'{arm}-{stage}'
            if batch not in results_by_batch:break
            for key in cumulative:cumulative[key]+=results_by_batch[batch][key]
            evaluation=next(r for r in evaluations if r['label']==batch)
            efficiency.append(dict(arm=arm,stage=stage,**cumulative,pass_at_1=evaluation['pass_at_1'],valid=evaluation['valid']))
    summary['sample_efficiency_curve']=efficiency
    completion=load(OUT/'formal-completion.json')
    final_stage=completion['formal_stages']
    final_a=load(OUT/f'evaluation-A-{final_stage}.json')
    final_b=load(OUT/f'evaluation-B-{final_stage}.json')
    a_by_task={r['entry']['instance_id']:r['reward'] for r in final_a['rows']}
    b_by_task={r['entry']['instance_id']:r['reward'] for r in final_b['rows']}
    paired=[(a_by_task[i],b_by_task[i]) for i in protocol['evaluation_tasks']
            if a_by_task[i] is not None and b_by_task[i] is not None]
    wins_a=sum(a==1 and b==0 for a,b in paired);wins_b=sum(a==0 and b==1 for a,b in paired)
    discordant=wins_a+wins_b
    pvalue=min(1.,2*sum(math.comb(discordant,k)*.5**discordant for k in range(min(wins_a,wins_b)+1))) if discordant else 1.
    summary['final_paired_comparison']=dict(valid_pairs=len(paired),A_only=wins_a,B_only=wins_b,
        paired_success_difference_B_minus_A=(wins_b-wins_a)/len(paired) if paired else None,
        exact_mcnemar_two_sided_p=pvalue)
    training = []
    candidates = []
    for path in sorted(OUT.glob('*-update.json')):
        r = load(path); label = path.name.removesuffix('-update.json')
        diagnostic = load(RUN/(label+'-advantages.json'))
        training.append(dict(checkpoint=label, optimizer_step=r['optimizer_step'],
            loss=r['loss'], gradient_l2=r['gradient_l2_before_clip'], lora_delta_l2=r.get('parameter_delta_l2',0),
            valid_tokens=r.get('valid_tokens',0), generated_tokens=r['generated_tokens'],
            gpu_seconds=r['gpu_seconds'], peak_reserved_bytes=r['gpu_peak_reserved_bytes'],
            token_coverage=r['train_token_coverage'], maximum_sequence=r['maximum_full_sequence_tokens'],
            A_E=diagnostic['statistics']['A_E'], A_S=diagnostic['statistics']['A_S'],
            environment_projection_groups=diagnostic['repository_projection']['signal_groups'],
            context_budget_equivalent_groups=diagnostic['visible_context_and_budget_equivalent']['signal_groups'],
            local_credit_contributions=diagnostic['repository_projection']['contributions'],
            certified_full_state_groups=0))
        training[-1]['training_valid_nonzero_A_S_tokens']=sum(
            decision['total_tokens']-decision['excluded_tokens']
            for decision,advantage in zip(r['per_decision'],diagnostic['A_S']) if advantage!=0)
        steps = [json.loads(line) for line in (RUN/(label+'-steps.jsonl')).read_text().splitlines()]
        for group in diagnostic['repository_projection']['groups']:
            if group['size'] < 2 or group['distinct_actions'] < 2:continue
            members = [steps[i] for i in group['members']]
            candidates.append(dict(checkpoint_batch=label, task_id=group['task_group_id'],
                repository_projection_sha256=group['anchor'], observed_returns=group['returns'],
                nonzero_return_variance=group['return_variance']>0,
                visible_context_signatures=sorted({s['visible_state_sha256'] for s in members}),
                saved_checkpoints=[dict(path=s['checkpoint'], episode=s['episode_id'], step=s['step_id'],
                    manifest_sha256=sha(Path(s['checkpoint'])/'manifest.json'), behavior_version=s['behavior_version']) for s in members],
                controlled_same_full_state_evidence=False,
                suitability='repository-restorable candidate; select one exact saved context/budget and certify runtime before controlled different-action continuations'))
    summary['training_curve'] = training
    summary['continuation_candidates'] = len(candidates)
    windows={}
    additional=[load(p) for p in OUT.glob('second-gpu-shutdown-*.json')]
    additional += [load(p) for p in OUT.glob('secondary-staging-window-*.json')]
    for proof in shutdowns+additional:
        record=proof['instance'];start=record.get('StartTime');end=record.get('StopTime')
        if start and end and end>start:
            windows[(record['UHostId'],start,end)]=dict(instance_id=record['UHostId'],start_epoch=start,stop_epoch=end,seconds=end-start)
    gpu_seconds=sum(row['seconds'] for row in windows.values())
    sandbox_seconds = 0
    sandbox_records = []
    for root in (RUN,CACHE/'admission'):
        for path in root.rglob('sandbox-stop-request.json'):
            row = load(path)
            if row['epoch'] < protocol['created_epoch']:continue
            sandbox_seconds += row['seconds']
            sandbox_records.append(dict(path=str(path), seconds=row['seconds']))
    summary['cost_estimates'] = dict(gpu_seconds=gpu_seconds, gpu_cny=gpu_seconds/3600*3.8,
        gpu_windows=list(windows.values()),
        sandbox_seconds=sandbox_seconds, sandbox_cny=sandbox_seconds/3600*.36,
        total_cny=gpu_seconds/3600*3.8+sandbox_seconds/3600*.36,
        kind='Observed instance window and Sandbox lifetime times quotes; not settled invoice',
        sandbox_lifetimes=sandbox_records, registry_cost_unavailable=True,
        historical_risk_reserve_not_counted_as_actual_spend=True)
    write_new(OUT/'results.json', summary)
    write_new(OUT/'evaluation-curves.json', curves)
    write_new(OUT/'training-curves.json', training)
    write_new(OUT/'sample-efficiency-curves.json', efficiency)
    write_new(OUT/'controlled-continuation-candidates.json', candidates)
    lines = ['# mini-coder-4B Agentic RL：CISPO / GiGPO 正式对照','',
        '## 执行与证据边界','',
        '- Actor/revision、32任务调度、4 Worker、每任务4 Rollout、64K/4096、0.7/0.8/20均预先冻结。',
        '- A/B从同一common checkpoint独立恢复；机制验收权重不进入正式组初始权重。',
        ('- 正式A/B分别在两台独立48GB实例执行；每张卡内部vLLM与Trainer交替，任务、Seed、初始化和预算不变。'
         if completion.get('parallel_gpus')==2 else '- 每批均由该组当前策略新采样、独立官方评分后更新；vLLM与Trainer交替占用原48GB GPU。'),
        '- 行为概率由vLLM的processed_logprobs直接记录，训练计算相同温度与Top-k/Top-p分布的可导概率。',
        '- CISPO权重裁剪并stop-gradient；完整历史不截断，数值过滤及Token覆盖率逐批留证。',
        '- GiGPO采用论文终局回报、gamma=1、F_norm=1的分组中心化；状态键是仓库/环境投影，不能认证完整Agent状态相同。',
        '- 此前12任务及定向SymPy选择单独标记，均不冒充新独立评估。测试仓库与训练仓库隔离。','',
        '## 独立评估曲线','', '| 策略/阶段 | 成功 | 有效评分 | 冻结任务 | Pass@1 | 95% Wilson区间 |',
        '|---|---:|---:|---:|---:|---|']
    for r in evaluations:
        lines.append(f"| {r['label']} | {r['successes']} | {r['valid']} | {r['frozen_tasks']} | {r['pass_at_1']} | {r['wilson_95']} |")
    lines += ['', f'最终有效配对任务{len(paired)}个；仅A成功{wins_a}，仅B成功{wins_b}；双侧精确McNemar p={pvalue:.6f}。',
        '以配对成功差和不确定性评价策略收益；少量任务的单次差异不能推出稳定泛化增益。']
    lines += ['', '评估只有12个任务/4仓库，置信区间较宽；各阶段是同一冻结任务集的重复测量，不能作为相互独立样本相加。',
        '未评分原因保留在各evaluation-*.json；未评分不改写成Reward=0。','',
        '## 实际策略更新','', '| Checkpoint | Step | Loss | 梯度L2 | LoRA变化L2 | Token覆盖率 | 非零局部Token | GPU秒 |',
        '|---|---:|---:|---:|---:|---:|---:|---:|']
    for r in training:
        lines.append(f"| {r['checkpoint']} | {int(r['optimizer_step'])} | {r['loss']} | {r['gradient_l2']} | {r['lora_delta_l2']} | {r['token_coverage']:.4f} | {r['A_S']['nonzero_tokens']} | {r['gpu_seconds']:.1f} |")
    lines += ['', 'Loss下降、非零梯度或LoRA变化只能证明真实训练执行，不能单独证明修复能力提升。',
        'GiGPO局部优势的环境投影、可见上下文/预算等价和完整状态认证分别报告；完整状态认证数为0，不训练Critic。','',
        '## 样本效率与成本','',
        f"- 实际进度：`{json.dumps(summary['rollout_totals'],ensure_ascii=False)}`。",
        f"- 训练GPU时间：{summary['recorded_trainer_gpu_seconds']:.1f}秒；含推理/切换的云窗口：{gpu_seconds/3600:.3f}小时。",
        f"- 新窗口成本估算：GPU ¥{summary['cost_estimates']['gpu_cny']:.3f}；Sandbox ¥{summary['cost_estimates']['sandbox_cny']:.3f}。",
        '- 生成Token、API请求和Sandbox工具交互以原始generations.jsonl、tools.jsonl及逐批记录复核；风险准备金不作为实付费用。','',
        '## 后续受控Continuation','',
        f'- 保存候选组 {len(candidates)}；清单含原始Checkpoint、状态签名、行为版本、动作和终局Reward。',
        '- 候选组只证明仓库投影可恢复/动作不同；真正同状态不同动作实验必须固定其中一个完整上下文和预算，验证恢复及运行时后重新分叉。',
        '- 本轮没有RTMC或Trajectory Critic训练，亦未把未经认证的Critic预测加入策略梯度。','',
        '## 归档与资源','',
        '- GPU原始包：`runs/mini-coder-agentic-rl-004/gpu-evidence.tar.gz`；逐文件SHA256及gzip CRC已核验。',
        '- 本地原始Rollout、官方Verifier、消息、工具反馈、Checkpoint及Token记录保留在本批次runs目录。',
        '- 已确认原实例Stopped，外部自动开机监控已卸载，本控制器没有自动重启路径。','']
    b_training=[r for r in training if r['checkpoint'].startswith('B-')]
    local_tokens=sum(r['A_S']['nonzero_tokens'] for r in b_training)
    noninitial_tokens=sum(r['local_credit_contributions']['noninitial_environment']['nonzero_tokens'] for r in b_training)
    valid_local_tokens=sum(r['training_valid_nonzero_A_S_tokens'] for r in b_training)
    lines += ['## 局部信用分配的实际覆盖','',
        f'- B组非零局部优势共覆盖{local_tokens}个原始动作Token；其中数值过滤后可用{valid_local_tokens}个。',
        f'- 非初始仓库投影的非零局部优势Token为{noninitial_tokens}；其余来自初态/初态投影重访，不能笼统写成复杂中间状态信用分配成功。',
        '- 按仓库及粗任务类型的结果见results.json；类型为冻结的公开问题描述关键词启发式，不是人工金标缺陷分类。','']
    (OUT/'RESEARCH_REPORT.zh-CN.md').write_text('\n'.join(lines))
    evidence_roots=[RUN,OUT]
    for iid in protocol['train_tasks']+protocol['evaluation_tasks']:
        evidence_roots.extend([CACHE/'admission'/iid,CACHE/'preparation'/iid])
    manifest = {str(p.relative_to(ROOT)):dict(sha256=sha(p),bytes=p.stat().st_size)
                for root in evidence_roots for p in root.rglob('*')
                if p.is_file() and p.name not in ('evidence-sha256.json','publication.json')
                and p.name not in ('session.log','live-status.json','live-status.tmp')}
    write_new(OUT/'evidence-sha256.json',manifest)


def publish():
    """User-authorized final commit, refusing unrelated staging or branch changes."""
    expected=load(OUT/'launch.json')['git_head']
    assert subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()==expected
    assert not subprocess.check_output(['git','diff','--cached','--name-only'],cwd=ROOT,text=True).strip(), 'Unrelated staging must not be committed'
    sources=['actor/schema.py','actor/train_step.py','actor/transport.py','actor/sampling_policy.py',
        'training/verified_swebench.py','training/verified_platform.py','training/aliyun_verified_backend.py','training/agentic_rl.py','training/agentic_rl_gpu.py',
        'training/agentic_rl_rollout.py','training/agentic_rl_session.py','training/agentic_rl_lease.py','training/agentic_rl_report.py',
        'training/agentic_rl_dual.py','training/agentic_rl_parallel.py',
        'training/test_agentic_rl.py','docs/AGENTIC_RL_004.zh-CN.md']
    reports=[str(p.relative_to(ROOT)) for p in OUT.iterdir() if p.is_file()
        and p.name not in ('live-status.json','session-status.json','acquisition.json','preparation-progress.json','publication.json')
        and p.suffix!='.tmp']
    status=subprocess.check_output(['git','status','--short'],cwd=ROOT,text=True)
    diff=subprocess.check_output(['git','diff','--',*sources],cwd=ROOT,text=True)
    log=subprocess.check_output(['git','log','--oneline','-10'],cwd=ROOT,text=True)
    (RUN/'precommit-review.json').write_text(json.dumps(dict(status=status,diff=diff,log=log),ensure_ascii=False))
    subprocess.run(['git','diff','--check'],cwd=ROOT,check=True)
    subprocess.run(['git','add','--',*sources,*reports],cwd=ROOT,check=True)
    subprocess.run(['git','commit','-m','Record mini-coder on-policy CISPO and GiGPO comparison'],cwd=ROOT,check=True)
    write_new(OUT/'publication.json',dict(epoch=time.time(),commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()))


if __name__ == '__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=['status','report'])
    args=parser.parse_args()
    if args.command=='status':print(json.dumps(snapshot(),ensure_ascii=False,indent=2))
    else:report()

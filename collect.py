"""Resumable collector using ARE's existing paid execution chain."""
from __future__ import annotations

import argparse
import fcntl
import os
import signal
import time
import threading
import re
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
from pathlib import Path

from critic_data import ROOT, ARE, build, read, write, validate, digest
from adaptive_rollout.checkpoint import load_checkpoint
from adaptive_rollout.runner import run_checkpoint_continuation, validate_sandbox_provider, _load_rollout_state
from adaptive_rollout.sandbox_lifecycle import cleanup_alibaba_sandboxes
from adaptive_rollout import runner
from recovery import prepare_template_retry, prepare_setup_retry, prepare_regrade_retry, safe_template_failure
import recovery

# Collection-local admission fix; shared ARE sources remain read-only.
runner.HARBOR_ENVIRONMENTS['alibaba-e2b'] = 'template_ready:ReadyAlibabaEnvironment'

RUN = ROOT/'runs/night-001'
EXPERIMENT = 'trajectory-critic-night-001'
STOP_REQUESTED = False
LEDGER_LOCK = threading.RLock()
BASELINE_LEDGER = ARE/'datasets/expanded-comparison-trace-v0.7.1-r3/multisuite-v0.7-state/execution_ledger.json'
BASELINE_PROTOCOL = ARE/'configs/expanded-comparison-trace-v0.7.1.json'
CONCURRENCY = (read(BASELINE_LEDGER)['active_config_limit'] *
               read(BASELINE_PROTOCOL)['execution']['max_concurrent_rollouts_per_config'])


def configure_batch(batch):
    """Select paths/identity only; the existing execution scheduler is reused."""
    global RUN, EXPERIMENT
    if not re.fullmatch(r'[a-z0-9][a-z0-9-]*', batch):
        raise ValueError('Invalid batch identifier')
    RUN = ROOT/'runs'/batch
    EXPERIMENT = 'trajectory-critic-' + batch
    if not (RUN/'ledger.json').exists() or not (RUN/'queue.json').exists():
        raise ValueError('Batch must be prepared and offline-validated first')
    recovery.RUN, recovery.EXPERIMENT = RUN, EXPERIMENT
    os.environ['TC_RUN_DIR'] = str(RUN)


def review_boundary(config, queue):
    """A data-derived task coverage cohort, not a per-checkpoint sample cap."""
    review = config.get('admission_review')
    if not review:
        return len(queue)
    assert review['kind'] == 'first_task_coverage'
    n = len({c['task_id'] for c in queue})
    assert review['state_ids'] == [c['state_id'] for c in queue[:n]]
    assert len({c['task_id'] for c in queue[:n]}) == n
    return n


def stop(*_):
    global STOP_REQUESTED
    STOP_REQUESTED = True


def progress(status, ledger):
    write(RUN/'status.json', {'pid':os.getpid(), 'updated_at':time.time(), 'status':status,
          'admitted_continuations':len(ledger['attempts']),
          'completed':sum(a['status']=='completed' for a in ledger['attempts']),
          'failed':sum(a['status']=='failed' for a in ledger['attempts']),
          'deadline_epoch':None, 'queue_size':len(read(RUN/'queue.json')),
          'pending':len(read(RUN/'queue.json'))-len(ledger['attempts']),
          'active':[a['id'] for a in ledger['attempts'] if a['status']=='running'],
           'concurrency':CONCURRENCY, 'stop_file':str(ROOT/'STOP')})
    current = read(ROOT/'data/CURRENT.json')
    (RUN/'progress.md').write_text(f'''# Trajectory Critic — {RUN.name}

本批次目录：`{RUN}`。先核对本目录status、Ledger、acceptance及真实PID；不要重复启动Runner。项目分析与阶段结论见根目录PROGRESS.md及SAMPLING_ANALYSIS.md。

## 已完成
- 只读复用项目一 `{ARE}`；未改动其源代码、实验或已有工作树修改。
- 实际读取并核验历史原始消息、Checkpoint payload hashes、patch hash、Restore 和 Pristine Regrade。
- 当前有效 Continuation：{current['validated_continuations']}；成功/失败：{current['reward_counts']}；严格同状态不同动作结果对照组：{current['same_state_distinct_action_outcome_pairs']}。
- 数据快照：`{current['directory']}`；`data/CURRENT.json` 指向最新快照。历史快照保留。

## 真实运行状态
- 状态：{status}；PID：{os.getpid()}；最近更新 epoch：{time.time()}。
- 已准入候选（不等于实际模型执行）：{len(ledger['attempts'])}；完整完成：{sum(a['status']=='completed' for a in ledger['attempts'])}；队列状态数：{len(read(RUN/'queue.json'))}。实际阶段见 `live-cloud-status.json` / `audit-current.json`，注意快照时间。
- 账本：`{RUN}/ledger.json`；费用复用Harbor实际增量，不把缺失请求账本推断为0。
- 日志：`{RUN}/collector.log` 与 `{RUN}/harbor/jobs/*/job.log`。
- 停止：在项目根目录 `touch STOP` 或对上述真实 PID 执行 `kill -TERM PID`，当前动作在原有时限内结束并落盘后退出。

## 下一步/恢复
- 原执行调度上限{CONCURRENCY}；这是配置而非实际有效并发。队列按本批次config中的采样覆盖复核边界领取；无任意固定批次时间或美元停止线。
- 并发依据：项目一r3中央账本30个active configs × 每配置2 rollout；1,980条完成动作的起止时间验证实际重叠峰值60。保留原任务CPU/内存/镜像配置（例如Flipt为1 CPU、4096 MiB、10240 MiB storage）。
- 保留原始单动作调用/执行预算以维持历史可比性和防止挂起，不作为批次结束条件；仅有正向证据证明 Agent 未启动的模板409允许自动重领；已付费Rollout只允许复用并补失败Regrade。
- cf-006 旧失败为 Regrade 超时：付费10调用、USD 0.008946192、patch完整；仅允许一次 regrade-only 恢复，历史失败证据归档保留，不重复模型调用。
- 连续两次执行/认证/Sandbox 故障停止，保留 null reward；验收失败则不进入批次。
- 中断状态只有已有 ARE rollout-state 的任务允许 regrade-only 恢复；缺少安全恢复状态则标记 uncertain 并停止，绝不盲目重跑付费调用。
- 模板就绪：`template_ready.py`，每模板跨进程锁，查询实际build状态，等待READY，终态error停止。保留Harbor目录及environment后置初始化。`recovery.py`在移动失败证据前先持久化恢复意图，归档于history。
- 本次恢复证据：`audit-before-recovery.json`保存原12次409与云端模板时间线；`history/*-regrade-provisioning`记录适配层首次恢复漏目录初始化导致的Regrade基础设施故障，仅恢复Regrade，不重跑模型。
- 离线训练语料不等于可直接 on-policy CISPO 数据：未记录 token IDs/logprobs 或不可变模型权重版本；终局奖励不等于动作因果标签。后续按 task/repository 分割避免泄漏。
''')


def initialize():
    # Only read an explicitly prepared batch; never regenerate its queue/ledger.
    return read(RUN/'ledger.json')


def configure_night(ledger):
    """Resume the existing queue under the user's latest instructions."""
    if RUN.name != 'night-001' or ledger.get('collection_policy_version') == 3:
        return
    write(RUN/'history/ledger-before-resume-v3.json', ledger)
    ledger.update(collection_policy_version=3, resumed_epoch=time.time(), concurrency=CONCURRENCY,
                  collection_goal='Complete existing queue without global time, sample, or spend cutoff; stop on systemic failures or explicit request.')
    ledger['concurrency_baseline'] = {'central_ledger':str(BASELINE_LEDGER), 'protocol':str(BASELINE_PROTOCOL),
                                    'active_config_limit':30, 'rollouts_per_config':2,
                                    'verified_completed_action_intervals':1980,
                                    'observed_peak_overlapping_actions':60,
                                    'peak_at_utc':'2026-10-10T12:56:42.008111+00:00',
                                    'resource_policy':'Unchanged original task.toml CPU/memory/storage/image via same Harbor/Alibaba adapter'}
    for key in ('deadline_epoch', 'model_spend_emergency_stop_usd', 'target_new_comparable_groups', 'max_continuations'):
        ledger.pop(key, None)
    failed = next((a for a in ledger['attempts'] if a['id']=='cf-006' and a['status']=='failed'), None)
    if failed and not failed.get('regrade_retry_count'):
        candidate = failed['candidate']
        _load_rollout_state(RUN/'states/cf-006.json', task_id=candidate['task_id'], branch_id='cf-006',
                            experiment_identity=EXPERIMENT, checkpoint_fingerprint=candidate['checkpoint_fingerprint'])
        previous = read(failed['result'])
        assert previous['stage']=='regrade_failure' and previous['partial_accounting']['rollout_complete']
        archive = RUN/'history/cf-006-original-failure.json'
        write(archive, previous)
        failed['attempt_history'] = [{k:v for k,v in failed.items()}]
        failed.update(status='running', regrade_retry_count=1, retry_kind='regrade_only',
                      previous_failure=str(archive), resumed_at=time.time())
        regrade = RUN/'harbor/jobs/trajectory-critic-night-001-cf-006-regrade'
        if regrade.exists():
            regrade.rename(regrade.with_name(regrade.name+'-original-timeout'))
    write(RUN/'ledger.json', ledger)
    print(f'RESUME policy=v3 queue={len(read(RUN/"queue.json"))} deadline=none concurrency={CONCURRENCY}; cf-006=regrade-only', flush=True)


def execute_once(candidate, index, ledger, attempt=None):
    cp = Path(candidate['checkpoint_path'])
    manifest, _ = load_checkpoint(cp)
    branch = f'cf-{index:03d}'
    job_name = EXPERIMENT
    budget = candidate['budget']
    action_wall = float(budget.get('wall_seconds', 1500))
    budget_config = {'remaining_api_calls':int(budget.get('model_calls', budget.get('remaining_calls', 10))),
                     'remaining_cost_usd':float(budget.get('cost_usd', .025)),
                     'remaining_wall_seconds':max(1, action_wall-300), 'total_wall_seconds':action_wall}
    with LEDGER_LOCK:
        if attempt is not None and attempt['status'] == 'completed':
            return read(attempt['result'])
        if attempt is None:
            attempt = {'id':branch, 'candidate':candidate, 'status':'running', 'started_at':time.time()}
            ledger['attempts'].append(attempt)
            write(RUN/'ledger.json', ledger)  # admission before spending
        attempt.update(status='running', worker_started_at=time.time())
        write(RUN/'ledger.json', ledger)
        progress('running_'+branch, ledger)
    print(f"START {branch} checkpoint={cp} calls={budget_config['remaining_api_calls']}", flush=True)
    state_path = RUN/'states'/f'{branch}.json'
    try:
        summary, job, regrade = run_checkpoint_continuation(
            task_id=candidate['task_id'], model='deepseek/deepseek-flash',
            job_name=job_name, branch_id=branch, checkpoint_path=cp,
            checkpoint_step=manifest['step'], checkpoint_manifest=manifest,
            swebench_root=RUN/'harbor', out_root=RUN/'records', run_root=RUN/'records',
            env=os.environ.copy(), agent_env=['DEEPSEEK_API_KEY=${DEEPSEEK_API_KEY}'],
            sampling_config={'temperature':0.7, 'max_tokens':8192}, budget_config=budget_config,
            continuation_state_path=state_path, experiment_identity=EXPERIMENT,
            checkpoint_fingerprint=candidate['checkpoint_fingerprint'], sandbox_provider='alibaba-e2b')
        ob = {**summary, 'task_id':candidate['task_id'], 'checkpoint_path':str(cp),
              'checkpoint_fingerprint':candidate['checkpoint_fingerprint'],
              'rollout_job':str(job), 'regrade_job':str(regrade), 'reward':summary['regrade_reward'],
              'budget':budget}
        row = validate(ob, str(RUN/'results'/f'{branch}.json'), budget)
        result = {'status':'completed', 'observation':ob, 'budget':budget,
                  'sample_id':row['sample_id'], 'state_id':row['state_id'],
                  'matches_historical_decision_state':row['state_id']==candidate['state_id'],
                  'model_cost_usd':summary['incremental_cost'],
                  'sandbox_reference_cny':(.234/3600)*(summary['timing']['rollout_wall_seconds']+summary['timing']['regrade_wall_seconds']),
                  'sandbox_cost_kind':'reference_rate_estimate_not_provider_invoice'}
        with LEDGER_LOCK:
            write(RUN/'results'/f'{branch}.json', result)
            attempt.update(status='completed', finished_at=time.time(), result=str(RUN/'results'/f'{branch}.json'))
        print(f"DONE {branch} reward={ob['reward']} model_usd={summary['incremental_cost']} comparable={result['matches_historical_decision_state']}", flush=True)
    except Exception as exc:
        partial = getattr(exc, 'partial', {})
        result = {'status':'failed', 'reward':None, 'error_type':type(exc).__name__,
                  'stage':getattr(exc, 'stage', None), 'error':str(exc), 'partial_accounting':partial,
                  'checkpoint_path':str(cp), 'automatic_retry':False}
        proof = safe_template_failure(RUN/'harbor/jobs'/f'{EXPERIMENT}-{branch}')
        result['failure_kind'] = 'infrastructure_template' if proof else 'execution_or_artifact_failure'
        result['pre_agent_proof'] = proof
        with LEDGER_LOCK:
            write(RUN/'results'/f'{branch}.json', result)
            attempt.update(status='failed', finished_at=time.time(), result=str(RUN/'results'/f'{branch}.json'))
        print(f"FAILED {branch} stage={result['stage']} type={type(exc).__name__}", flush=True)
    with LEDGER_LOCK:
        write(RUN/'ledger.json', ledger)
        progress(attempt['status']+'_'+branch, ledger)
    return result


def execute(candidate, index, ledger, attempt=None):
    while True:
        result = execute_once(candidate, index, ledger, attempt)
        if result['status'] != 'failed' or STOP_REQUESTED or (ROOT/'STOP').exists():
            return result
        with LEDGER_LOCK:
            if not prepare_template_retry(attempt, ledger):
                return result
            progress('recovering_template_'+attempt['id'], ledger)
        print('RETRY_READY '+attempt['id']+' proof=zero_model_calls', flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=['acceptance', 'night'])
    parser.add_argument('--batch', default='night-001')
    args = parser.parse_args()
    configure_batch(args.batch)
    RUN.mkdir(parents=True, exist_ok=True)
    with (RUN/'collector.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit('Collector already running; refusing duplicate')
        signal.signal(signal.SIGTERM, stop)
        signal.signal(signal.SIGINT, stop)
        os.environ['ARE_CONTROLLER_EXPERIMENT_ID'] = EXPERIMENT
        os.environ['ARE_SANDBOX_TIMEOUT_SECONDS'] = '1800'
        os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
        tooling = ARE.parent/'SWE-bench_Pro-os/v2/tooling'
        os.environ['PYTHONPATH'] = f'{ROOT}:{ARE}/src:{tooling}'
        os.environ['PATH'] = f'/Users/Apple/.local/bin:{os.environ["PATH"]}'
        assert os.environ.get('DEEPSEEK_API_KEY'), 'Missing DeepSeek authentication'
        validate_sandbox_provider('alibaba-e2b', os.environ)
        harbor = RUN/'harbor'
        harbor.mkdir(exist_ok=True)
        if not (harbor/'v2').exists():
            (harbor/'v2').symlink_to(ARE.parent/'SWE-bench_Pro-os/v2', target_is_directory=True)
        ledger = initialize()
        queue = read(RUN/'queue.json')
        if args.mode == 'acceptance':
            if (RUN/'acceptance.json').exists():
                raise SystemExit('Acceptance already attempted; inspect existing result')
            assert not ledger['attempts'], 'Existing admissions require inspection'
            result = execute(queue[0], 0, ledger)
            write(RUN/'acceptance.json', result)
            progress('acceptance_'+result['status'], ledger)
            return
        acceptance = read(RUN/'acceptance.json')
        config = read(RUN/'config.json') if (RUN/'config.json').exists() else {}
        admission_boundary = review_boundary(config, queue)
        assert acceptance['status'] in ('completed', 'offline_validated'), 'Batch acceptance is required'
        if RUN.name != 'night-001':
            assert acceptance['queue_digest'] == digest(queue), 'Queue changed since offline validation'
            assert acceptance['reused_chain_acceptance'] == str(ROOT/'runs/night-001/recovery-acceptance.json')
            assert acceptance['admission_review_digest'] == digest(config['admission_review'])
            if config.get('execution_policy'):
                assert acceptance['execution_policy_digest'] == digest(config['execution_policy'])
        configure_night(ledger)
        ledger['recovery_policy'] = {'version': 1, 'template_readiness': 'actual_build_READY',
                                    'coordination': 'per_template_process_lock',
                                    'paid_rollout_retry': False, 'regrade_reuse': True}
        write(RUN/'ledger.json', ledger)
        queue = read(RUN/'queue.json')
        resumable = []
        # Resume only a captured, validated rollout. Uncertain launches never auto-repeat.
        for index, attempt in enumerate(ledger['attempts']):
            result_path = RUN/'results'/f"{attempt['id']}.json"
            if result_path.exists() and read(result_path).get('status') == 'completed':
                saved = read(result_path)
                validate(saved['observation'], str(result_path), saved['budget'])
                attempt.update(status='completed', result=str(result_path))
            if attempt.get('regrade_recovery_intent'):
                prepare_regrade_retry(attempt, ledger)
            elif attempt.get('recovery_intent') or attempt['status'] == 'failed':
                if not prepare_template_retry(attempt, ledger):
                    if not prepare_setup_retry(attempt, ledger):
                        prepare_regrade_retry(attempt, ledger)
            if attempt['status'] == 'retry_pending':
                resumable.append((index, attempt))
            if attempt['status']=='running':
                if not (RUN/'states'/f"{attempt['id']}.json").exists():
                    if prepare_template_retry(attempt, ledger) or prepare_setup_retry(attempt, ledger):
                        resumable.append((index, attempt))
                        continue
                    attempt['status'] = 'uncertain'
                    write(RUN/'ledger.json', ledger)
                    progress('stopped_uncertain_launch', ledger)
                    return
                resumable.append((index, attempt))
            if attempt['status']=='uncertain':
                progress('stopped_uncertain_launch', ledger)
                return
        progress('night_running', ledger)
        reason, consecutive_failures = 'candidates_exhausted', 0
        with ThreadPoolExecutor(max_workers=CONCURRENCY) as pool:
            active = {}
            while True:
                if STOP_REQUESTED or (ROOT/'STOP').exists():
                    reason = 'stop_requested'
                elif consecutive_failures >= 2:
                    reason = 'consecutive_execution_failures'
                halt = reason != 'candidates_exhausted'
                while not halt and len(active) < CONCURRENCY:
                    with LEDGER_LOCK:
                        if resumable:
                            index, attempt = resumable.pop(0)
                        elif len(ledger['attempts']) < len(queue):
                            index = len(ledger['attempts'])
                            if index >= admission_boundary:
                                reason = 'sampling_review_required'
                                break
                            attempt = {'id':f'cf-{index:03d}', 'candidate':queue[index],
                                       'status':'running', 'started_at':time.time()}
                            ledger['attempts'].append(attempt)
                            write(RUN/'ledger.json', ledger)
                        else:
                            break
                        future = pool.submit(execute, attempt['candidate'], index, ledger, attempt)
                        active[future] = attempt['id']
                if not active:
                    break
                done, _ = wait(active, timeout=5, return_when=FIRST_COMPLETED)
                for future in done:
                    active.pop(future)
                    result = future.result()
                    consecutive_failures = consecutive_failures+1 if result['status']=='failed' else 0
                    with LEDGER_LOCK:
                        build()
                        progress('night_running' if not halt else 'draining_'+reason, ledger)
        write(RUN/'cleanup-last.json', cleanup_alibaba_sandboxes(EXPERIMENT, os.environ.copy()))
        progress('stopped_'+reason, ledger)
        print('STOP '+reason, flush=True)


if __name__ == '__main__':
    main()

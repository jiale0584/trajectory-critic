"""Minimal historical-failure audit and frozen Restart/Random/Failure-aware pilot."""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import re
import random
import os
import time

ROOT = Path(__file__).resolve().parent
ARE = ROOT.parent / 'adaptive-rollout-engine'
OUT = ROOT / 'reports/failure-recovery-v2-001'
DATA = ROOT / 'data/0b543e15ef46e1a5/continuations.jsonl'
RUN = ROOT / 'runs/failure-recovery-v2-001'
EXPERIMENT = 'tc-failure-recovery-v2-001'


def read(path):
    return json.loads(Path(path).read_text())


def write(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + '\n')
    tmp.replace(path)


def resolve(value):
    p = Path(value)
    return p if p.is_absolute() else ARE / p


def evidence(messages):
    events = []
    for i, m in enumerate(messages):
        text = str(m.get('content', ''))
        if m.get('role') == 'assistant':
            commands = ' '.join(c.get('function', {}).get('arguments', '') for c in m.get('tool_calls', []))
            if re.search(r'\b(pytest|npm test|go test|tox|make test|unittest)\b', commands):
                events.append({'message': i, 'kind': 'test_command'})
            if re.search(r'(apply_patch|sed -i|write_text|open\(.+[wa][\x27\x22]|cat\s*>|patch\s)', commands):
                events.append({'message': i, 'kind': 'edit_command'})
        if m.get('role') == 'tool':
            try:
                feedback = json.loads(text)
            except (ValueError, TypeError):
                feedback = {}
            failed = isinstance(feedback, dict) and feedback.get('returncode') not in (None, 0)
            if failed or re.search(r'(FAILED |Traceback \(most recent call last\)|SyntaxError:|error: patch failed|ERROR collecting)', text):
                events.append({'message': i, 'kind': 'tool_failure', 'excerpt': text[:600]})
    return events


def view(messages):
    return [{k: m[k] for k in ('role', 'content', 'tool_calls', 'tool_call_id', 'name', 'reasoning_content') if m.get(k) is not None} for m in messages]


def full_messages(row):
    # decision_context may include leading non-assistant suffix messages.
    first = next(i for i, m in enumerate(row['suffix_messages']) if m['role'] == 'assistant')
    return row['decision_context'] + row['suffix_messages'][first:]


def freeze():
    from adaptive_rollout.checkpoint import load_checkpoint
    from adaptive_rollout.dataset import checkpoint_fingerprint
    from adaptive_rollout.runner import _checkpoint_token_usage
    target = OUT / 'freeze.json'
    if target.exists():
        raise SystemExit('Existing freeze is immutable')
    audit_data = read(OUT / 'audit.json')
    rows = [json.loads(line) for line in DATA.read_text().splitlines()]
    states = {}
    for cp in audit_data['checkpoints']:
        if cp['valid']:
            manifest, state = load_checkpoint(cp['path'])
            states[cp['path']] = (manifest, state)
    eligible = {}
    for row in sorted(rows, key=lambda r: r['sample_id']):
        if row['terminal_reward'] != 0 or row['task_id'] in eligible:
            continue
        messages = full_messages(row)
        canonical = view(messages)
        pool = []
        for path, (manifest, state) in states.items():
            if manifest['task_id'] != row['task_id'] or manifest['run_id'] != row['parent_run_id']:
                continue
            prefix = view(state['messages'])
            if prefix != canonical[:len(prefix)] or len(prefix) >= len(canonical):
                continue
            pool.append({'path': path, 'step': manifest['step'], 'message_count': len(prefix),
                         'fingerprint': checkpoint_fingerprint(manifest)})
        pool.sort(key=lambda p: (p['message_count'], p['path']))
        if len(pool) < 2:
            continue
        events = evidence(messages)
        if not events:
            continue
        # Process-only localization: rollback before the first observed failed tool
        # call; absent failures, rollback before the first observed edit. No grader
        # results, reference patches or successful sibling continuations are read.
        event = next((e for e in events if e['kind'] == 'tool_failure'), None)
        if event:
            boundary = max((i for i in range(event['message']) if messages[i]['role'] == 'assistant'), default=0)
        else:
            event = next((e for e in events if e['kind'] == 'edit_command'), None)
            boundary = event['message'] if event else len(messages)
        before = [p for p in pool if p['message_count'] <= boundary]
        chosen = before[-1] if before else pool[0]
        seed = int(hashlib.sha256(('20261027:' + row['task_id']).encode()).hexdigest()[:16], 16)
        random_cp = random.Random(seed).choice(pool)
        original_cp = states.get(str(resolve(row['checkpoint_path'])))
        # Entire historical failure = inherited prefix + observed failed suffix.
        prior_calls = original_cp[0]['agent']['api_calls'] if original_cp else row['checkpoint_step']
        prior_usd = original_cp[0]['agent']['cost_usd'] if original_cp else None
        original_cost = None if prior_usd is None or row['usage']['model_usd'] is None else prior_usd + row['usage']['model_usd']
        eligible[row['task_id']] = {'task_id': row['task_id'], 'repository': row['repository'],
            'sample_id': row['sample_id'], 'parent_run_id': row['parent_run_id'],
            'original_rollout_job': row['lineage']['rollout_job'],
            'original_messages_sha256': hashlib.sha256(json.dumps(canonical, sort_keys=True).encode()).hexdigest(),
            'legal_checkpoints': pool, 'B': random_cp, 'C': chosen, 'random_seed': seed,
            'localization_event': event, 'rollback_boundary_message': boundary,
            'original_failure_cost': {'calls': prior_calls + row['usage']['calls'] if row['usage']['calls'] is not None else None,
                                      'model_usd': original_cost, 'suffix_usage': row['usage'],
                                      'prefix_tokens': _checkpoint_token_usage(original_cp[1]) if original_cp else None}}
    # One task per repository first, then deterministic rounds. Availability and
    # sample identity only determine the cohort, never historical success rates.
    by_repo = defaultdict(list)
    for task in sorted(eligible.values(), key=lambda t: t['task_id']):
        by_repo[task['repository']].append(task)
    cohort = []
    while len(cohort) < 8 and any(by_repo.values()):
        for repo in sorted(by_repo):
            if by_repo[repo] and len(cohort) < 8:
                cohort.append(by_repo[repo].pop(0))
    if not cohort:
        raise SystemExit('No prefix-verified multi-position failures available')
    protocol = {'experiment': EXPERIMENT, 'base_commit': '8f529691400258d90dd1bb5839d70121ac0a2450',
        'frozen_at_epoch': time.time(), 'model': 'deepseek/deepseek-flash',
        'sampling': {'temperature': 0.7, 'max_tokens': 8192},
        'budget': {'remaining_api_calls': 20, 'remaining_cost_usd': 0.10,
                   'remaining_wall_seconds': 1500, 'total_wall_seconds': 1800},
        'arms': {'A': 'pristine Restart', 'B': 'uniform random from legal checkpoints', 'C': 'latest legal checkpoint before first failed tool action; else before first edit; else latest; earliest if none before'},
        'seed_rule': 'random.Random(int(sha256("20261027:" + task_id)[:16],16)).choice(ordered_legal_checkpoints)',
        'cohort_rule': 'smallest failed sample_id with >=2 prefix-verified local checkpoints and process evidence per task; repository round-robin, 8 tasks',
        'stop_rule': 'one execution per arm/task, all results retained; infrastructure failure stops new admissions; no result-based replacement or expansion',
        'budget_caveat': 'equal appended API/cost/wall caps, not equal consumed tokens; restored history gives different input lengths; service revision and server sampling RNG unavailable',
        'state_scope': 'validated Git staged/unstaged/untracked tree + exact model-visible messages + serialized runtime counters; fresh original task environment; no live-process snapshot',
        'tasks': cohort}
    write(target, protocol)
    print(json.dumps({'tasks': len(cohort), 'repositories': [t['repository'] for t in cohort], 'checkpoints': sum(len(t['legal_checkpoints']) for t in cohort), 'eligible_tasks': len(eligible)}, indent=2))


def run(task_index=None):
    import fcntl
    from adaptive_rollout import runner
    from adaptive_rollout.checkpoint import load_checkpoint
    from adaptive_rollout.runner import run_root_rollout, run_checkpoint_continuation
    from adaptive_rollout.ingest import find_trial
    frozen = read(OUT / 'freeze.json')
    RUN.mkdir(parents=True, exist_ok=True)
    os.environ.update(TC_RUN_DIR=str(RUN), ARE_CONTROLLER_EXPERIMENT_ID=EXPERIMENT,
                      ARE_SANDBOX_TIMEOUT_SECONDS='2100', PYTHONDONTWRITEBYTECODE='1')
    os.environ['PYTHONPATH'] = f'{ROOT}:{ARE}/src:{ROOT.parent}/SWE-bench_Pro-os/v2/tooling'
    os.environ['PATH'] = '/Users/Apple/.local/bin:' + os.environ['PATH']
    runner.HARBOR_ENVIRONMENTS['alibaba-e2b'] = 'template_ready:ReadyAlibabaEnvironment'
    runner.validate_sandbox_provider('alibaba-e2b', os.environ)
    assert os.environ.get('DEEPSEEK_API_KEY'), 'Missing DEEPSEEK_API_KEY'
    harbor = RUN / 'harbor'
    harbor.mkdir(exist_ok=True)
    if not (harbor / 'v2').exists():
        (harbor / 'v2').symlink_to(ROOT.parent / 'SWE-bench_Pro-os/v2', target_is_directory=True)
    lock_name = 'runner.lock' if task_index is None else f'runner-t{task_index:02d}.lock'
    with (RUN / lock_name).open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for index, task in enumerate(frozen['tasks']):
            if task_index is not None and index != task_index:
                continue
            if task_index is None:
                # Coordinate default and per-task entrypoints on the same lock.
                task_lock = (RUN / f'runner-t{index:02d}.lock').open('a')
                try:
                    fcntl.flock(task_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    task_lock.close()
                    print(f'SKIP active worker t{index:02d}', flush=True)
                    continue
            # Interleave arm order to reduce fixed service-time/order confounding.
            order = ['A', 'B', 'C'][index % 3:] + ['A', 'B', 'C'][:index % 3]
            for arm in order:
                identity = f't{index:02d}-{arm.lower()}'
                result_path = OUT / 'results' / f'{identity}.json'
                if result_path.exists():
                    previous = read(result_path)
                    if previous['status'] == 'completed':
                        continue
                    raise SystemExit(f'Inspect existing incomplete result: {result_path}')
                journal = RUN / 'admissions' / f'{identity}.json'
                state_path = RUN / 'states' / f'{identity}.json'
                if journal.exists() and not state_path.exists():
                    raise SystemExit(f'Ambiguous prior admission; inspect {journal}')
                write(journal, {'arm': arm, 'task_id': task['task_id'], 'epoch': time.time(),
                               'freeze_sha256': hashlib.sha256((OUT / 'freeze.json').read_bytes()).hexdigest()})
                kwargs = dict(task_id=task['task_id'], model=frozen['model'], job_name=EXPERIMENT,
                    swebench_root=harbor, out_root=RUN / 'records', run_root=RUN / 'records',
                    env=os.environ.copy(), agent_env=['DEEPSEEK_API_KEY=${DEEPSEEK_API_KEY}'],
                    sampling_config=frozen['sampling'], budget_config=frozen['budget'],
                    experiment_identity=EXPERIMENT, sandbox_provider='alibaba-e2b')
                print(f'START {identity} {task["repository"]}', flush=True)
                started = time.time()
                try:
                    prefix = []
                    if arm == 'A':
                        summary, job, regrade = run_root_rollout(**kwargs, run_id=identity, rollout_state_path=state_path)
                    else:
                        cp = task[arm]
                        manifest, state = load_checkpoint(cp['path'])
                        prefix = state['messages']
                        summary, job, regrade = run_checkpoint_continuation(**kwargs, branch_id=identity,
                            checkpoint_path=Path(cp['path']), checkpoint_step=manifest['step'],
                            checkpoint_manifest=manifest, checkpoint_fingerprint=cp['fingerprint'],
                            continuation_state_path=state_path)
                    # Existing runner validates canonical patch + independent pristine
                    # replay/reward. Only add the indispensable context restore check.
                    raw_path = find_trial(job) / 'agent/mini-swe-agent.trajectory.json'
                    raw = read(raw_path)
                    assert view(raw['messages'][:len(prefix)]) == view(prefix), 'Restored context differs'
                    assert regrade is not None, 'Missing independent regrade'
                    suffix = raw['messages'][len(prefix):]
                    usage = summary.get('incremental_usage') or {}
                    appended_cost = summary['incremental_cost']
                    original_cost = task['original_failure_cost']['model_usd']
                    result = {'status': 'completed', 'arm': arm, 'task_id': task['task_id'],
                        'repository': task['repository'], 'reward': summary['regrade_reward'],
                        'summary': summary, 'raw_trajectory': str(raw_path), 'regrade_job': str(regrade),
                        'prefix_matches': True, 'tool_calls': sum(len(m.get('tool_calls', [])) for m in suffix),
                        'appended_cost': {'model_usd': appended_cost, 'model_calls': summary['incremental_calls'],
                                          'usage': usage},
                        'end_to_end_model_usd': None if original_cost is None else original_cost + appended_cost,
                        'sandbox_reference_cny': .234 / 3600 * (summary['timing']['rollout_wall_seconds'] + summary['timing']['regrade_wall_seconds']),
                        'sandbox_cost_kind': 'reference estimate, not invoice',
                        'started_at_epoch': started, 'finished_at_epoch': time.time(),
                        'new_process_events': evidence(suffix)}
                except Exception as exc:
                    result = {'status': 'blocked', 'arm': arm, 'task_id': task['task_id'], 'reward': None,
                              'error_type': type(exc).__name__, 'error': str(exc),
                              'stage': getattr(exc, 'stage', None), 'partial': getattr(exc, 'partial', {}),
                              'started_at_epoch': started, 'finished_at_epoch': time.time()}
                    write(result_path, result)
                    print(f'BLOCKED {identity}: {type(exc).__name__}: {exc}', flush=True)
                    return
                write(result_path, result)
                print(f'DONE {identity} reward={result["reward"]} usd={appended_cost}', flush=True)


def audit():
    from adaptive_rollout.checkpoint import load_checkpoint
    rows = [json.loads(line) for line in DATA.read_text().splitlines()]
    cp_cache = {}
    for r in rows:
        p = resolve(r['checkpoint_path'])
        if str(p) in cp_cache:
            continue
        missing = [name for name in ('manifest.json', 'agent_state.json', 'staged.patch', 'unstaged.patch', 'untracked.tar.gz', 'git_status.txt') if not (p / name).is_file()]
        entry = {'path': str(p), 'missing': missing, 'valid': False}
        if not missing:
            try:
                manifest, state = load_checkpoint(p)
                entry.update(valid=True, step=manifest['step'], task_id=manifest['task_id'],
                             parent=manifest['run_id'], message_count=len(state['messages']),
                             staged_patch_bytes=(p / 'staged.patch').stat().st_size,
                             unstaged_patch_bytes=(p / 'unstaged.patch').stat().st_size,
                             untracked_files=manifest['repo']['untracked_files'])
            except Exception as exc:
                entry['error'] = str(exc)
        cp_cache[str(p)] = entry
    failed = []
    for r in rows:
        if r['terminal_reward'] != 0:
            continue
        cp = cp_cache[str(resolve(r['checkpoint_path']))]
        job = resolve(r['lineage']['rollout_job'])
        raw = sorted(job.glob('*/agent/mini-swe-agent.trajectory.json'))
        messages = read(raw[0])['messages'] if raw else full_messages(r)
        events = evidence(messages)
        task_dir = ROOT.parent / 'SWE-bench_Pro-os/v2/tasks' / r['task_id']
        failed.append({'sample_id': r['sample_id'], 'task_id': r['task_id'], 'repository': r['repository'],
                       'parent_run_id': r['parent_run_id'], 'checkpoint_path': cp['path'],
                       'checkpoint_valid': cp['valid'], 'checkpoint_missing': cp['missing'],
                       'rollout_job': str(job), 'raw_trajectory': str(raw[0]) if raw else None,
                       'task_files_present': task_dir.is_dir(), 'events': events,
                       'tool_feedback_count': sum(m.get('role') == 'tool' for m in messages),
                       'code_state_present': bool(cp.get('staged_patch_bytes') or cp.get('unstaged_patch_bytes') or cp.get('untracked_files')),
                       'usage': r['usage']})
    tasks = []
    for task in sorted({r['task_id'] for r in failed}):
        group = [r for r in failed if r['task_id'] == task]
        tasks.append({'task_id': task, 'repository': group[0]['repository'], 'failed_continuations': len(group),
                      'parents': sorted({r['parent_run_id'] for r in group}),
                      'valid_checkpoints': sorted({r['checkpoint_path'] for r in group if r['checkpoint_valid']}),
                      'raw_trajectories': sum(bool(r['raw_trajectory']) for r in group),
                      'task_files_present': group[0]['task_files_present']})
    summary = {'continuations': len(rows), 'failed': len(failed),
               'all_checkpoints': len(cp_cache), 'valid_checkpoints': sum(c['valid'] for c in cp_cache.values()),
               'failed_with_checkpoint': sum(r['checkpoint_valid'] for r in failed),
               'failed_with_raw': sum(bool(r['raw_trajectory']) for r in failed),
               'failed_with_process_evidence': sum(bool(r['events']) for r in failed),
               'failed_with_tool_feedback': sum(r['tool_feedback_count'] > 0 for r in failed),
               'failed_with_edit_command': sum(any(e['kind'] == 'edit_command' for e in r['events']) for r in failed),
               'failed_with_test_command': sum(any(e['kind'] == 'test_command' for e in r['events']) for r in failed),
               'failed_with_tool_failure': sum(any(e['kind'] == 'tool_failure' for e in r['events']) for r in failed),
               'failed_with_local_changed_code_state': sum(r['code_state_present'] for r in failed),
               'failure_tasks': len(tasks), 'failure_repositories': len({t['repository'] for t in tasks}),
               'recoverable_tasks': sum(bool(t['valid_checkpoints']) and t['task_files_present'] for t in tasks),
               'recoverable_repositories': len({t['repository'] for t in tasks if t['valid_checkpoints'] and t['task_files_present']})}
    index_path = ROOT.parent / 'research-storage-audit-20261027/trajectory-research-index.jsonl'
    index_ids = {json.loads(line)['id']['sample_id'] for line in index_path.read_text().splitlines()}
    assert {r['sample_id'] for r in rows} == index_ids
    write(OUT / 'audit.json', {'summary': summary, 'source_index': str(index_path),
          'source_index_sample_ids_match': True, 'canonical_sha256': hashlib.sha256(DATA.read_bytes()).hexdigest(),
          'tasks': tasks, 'failures': failed, 'checkpoints': list(cp_cache.values())})
    print(json.dumps(summary, indent=2))


def inspect_states():
    from adaptive_rollout.checkpoint import load_checkpoint
    items = []
    for task in read(OUT / 'freeze.json')['tasks']:
        for cp in task['legal_checkpoints']:
            manifest, state = load_checkpoint(cp['path'])
            commands = [c['function']['arguments'] for m in state['messages'] for c in m.get('tool_calls', [])]
            items.append({'task_id': task['task_id'], 'path': cp['path'], 'step': cp['step'],
                'B': cp['path'] == task['B']['path'], 'C': cp['path'] == task['C']['path'],
                'staged_patch_bytes': (Path(cp['path']) / 'staged.patch').stat().st_size,
                'unstaged_patch_bytes': (Path(cp['path']) / 'unstaged.patch').stat().st_size,
                'untracked_files': manifest['repo']['untracked_files'],
                'runtime_keys': sorted(state.get('runtime_state', {})), 'commands': commands})
    write(OUT / 'selected-state-evidence.json', items)
    for item in items:
        if item['B'] or item['C']:
            print(json.dumps(item, ensure_ascii=False))


def summarize():
    """Read durable results; never turn missing evaluation into reward zero."""
    from adaptive_rollout.runner import _checkpoint_token_usage, _validate_regrade_replay
    frozen = read(OUT / 'freeze.json')
    originals = {r['sample_id']: r for r in (json.loads(line) for line in DATA.read_text().splitlines())}
    arms = {a: {'planned_tasks': len(frozen['tasks']), 'completed': 0, 'successes': 0,
                'blocked': 0, 'input_tokens': 0, 'output_tokens': 0, 'cached_tokens': 0,
                'model_calls': 0, 'tool_calls': 0, 'appended_model_usd': 0,
                'end_to_end_model_usd': 0, 'end_to_end_cost_missing': 0, 'sandbox_reference_cny': 0,
                'blocked_paid_usage': []} for a in 'ABC'}
    records, files = [], []
    successful = []
    for index, task in enumerate(frozen['tasks']):
        for arm in 'ABC':
            identity = f't{index:02d}-{arm.lower()}'
            path = OUT / 'results' / f'{identity}.json'
            if not path.exists():
                records.append({'id': identity, 'task_id': task['task_id'], 'arm': arm, 'status': 'not_executed'})
                continue
            result = read(path)
            aggregate = arms[arm]
            if result['status'] != 'completed':
                aggregate['blocked'] += 1
                if result.get('paid_usage'):
                    aggregate['blocked_paid_usage'].append({**result['paid_usage'],
                        'sandbox_reference_cny': result['paid_usage'].get('sandbox_reference_cny', .234 / 3600 * (result['finished_at_epoch'] - result['started_at_epoch']))})
                    state_file = Path(result['paid_usage']['evidence'])
                    agent_dir = state_file.parents[2]
                    incomplete_files = [path] + [p for p in state_file.parent.iterdir() if p.is_file()]
                    incomplete_files += [agent_dir / name for name in ('checkpoint-phase.json', 'model.patch', 'mini-swe-agent.trajectory.json')]
                    for p in incomplete_files:
                        if p.is_file():
                            files.append({'path': str(p), 'sha256': hashlib.sha256(p.read_bytes()).hexdigest(),
                                          'bytes': p.stat().st_size, 'scope': 'incomplete-export evidence, not validated terminal state'})
                records.append({'id': identity, **result})
                continue
            raw = read(result['raw_trajectory'])
            prefix_n = 0 if arm == 'A' else task[arm]['message_count']
            suffix = raw['messages'][prefix_n:]
            tokens = _checkpoint_token_usage({'messages': suffix})
            assert _validate_regrade_replay(Path(result['regrade_job'])) == result['reward']
            aggregate['completed'] += 1
            aggregate['successes'] += result['reward'] == 1
            for k in ('input_tokens', 'output_tokens', 'cached_tokens'):
                aggregate[k] += tokens[k]
            aggregate['model_calls'] += result['summary']['incremental_calls']
            aggregate['tool_calls'] += result['tool_calls']
            aggregate['appended_model_usd'] += result['appended_cost']['model_usd']
            original = task['original_failure_cost']
            original_row = originals[task['sample_id']]
            prefix_messages = original_row['decision_context']
            original_cost = original['model_usd']
            cost_source = 'checkpoint manifest + suffix usage'
            if original_cost is None:
                assistant = [m for m in prefix_messages if m['role'] == 'assistant']
                costs = [(m.get('extra') or {}).get('cost') for m in assistant]
                if costs and all(isinstance(c, (int, float)) for c in costs) and original_row['usage']['model_usd'] is not None:
                    original_cost = sum(costs) + original_row['usage']['model_usd']
                    cost_source = 'canonical original prefix per-response extra.cost + suffix usage'
            end_to_end_cost = None if original_cost is None else original_cost + result['appended_cost']['model_usd']
            if end_to_end_cost is None:
                aggregate['end_to_end_cost_missing'] += 1
            else:
                aggregate['end_to_end_model_usd'] += end_to_end_cost
            aggregate['sandbox_reference_cny'] += result['sandbox_reference_cny']
            prefix_tokens = original['prefix_tokens'] or _checkpoint_token_usage({'messages': prefix_messages})
            prior_tokens = {k: prefix_tokens[k] + (original['suffix_usage']['tokens'] or {}).get(k, 0) for k in tokens}
            record = {'id': identity, 'task_id': task['task_id'], 'repository': task['repository'],
                      'arm': arm, 'status': 'completed', 'reward': result['reward'], 'tokens': tokens,
                      'original_failure_tokens': prior_tokens,
                      'end_to_end_tokens': {k: tokens[k] + prior_tokens[k] for k in tokens},
                      'model_calls': result['summary']['incremental_calls'], 'tool_calls': result['tool_calls'],
                      'appended_model_usd': result['appended_cost']['model_usd'],
                      'end_to_end_model_usd': end_to_end_cost, 'original_cost_source': cost_source,
                      'termination': result['summary']['termination_reason'], 'prefix_matches': result['prefix_matches']}
            if arm == 'C' and result['reward'] == 0:
                record['failure_attribution'] = 'undetermined_localization_vs_actor; repository/context restore passed; no oracle counterfactual'
            records.append(record)
            job = RUN / 'harbor/jobs' / result['summary']['harbor_job']
            evidence_paths = [path, Path(result['raw_trajectory'])]
            evidence_paths += list(job.glob('*/agent/model.patch')) + list(job.glob('*/agent/checkpoint-phase.json'))
            regrade = Path(result['regrade_job'])
            evidence_paths += list(regrade.glob('*/agent/replay.json'))
            evidence_paths += [p for p in regrade.glob('*/verifier/*') if p.is_file()]
            evidence_paths += list(regrade.glob('*/result.json'))
            for p in evidence_paths:
                files.append({'path': str(p), 'sha256': hashlib.sha256(p.read_bytes()).hexdigest(), 'bytes': p.stat().st_size})
            if arm in 'BC' and result['reward'] == 1:
                successful.append({'id': identity, 'task_id': task['task_id'], 'repository': task['repository'],
                    'arm': arm, 'checkpoint': task[arm], 'context': raw['messages'][:prefix_n],
                    'suffix': suffix, 'reward': 1, 'raw_trajectory': result['raw_trajectory'],
                    'regrade_job': result['regrade_job'], 'sft_status': 'verified success candidate; requires task/repository split; no training performed'})
    for arm, aggregate in arms.items():
        n = aggregate['completed']
        aggregate['success_rate_valid'] = aggregate['successes'] / n if n else None
        aggregate['unexecuted'] = aggregate['planned_tasks'] - n - aggregate['blocked']
        if aggregate['end_to_end_cost_missing']:
            aggregate['end_to_end_model_usd'] = None
        aggregate['end_to_end_input_tokens'] = sum(r.get('end_to_end_tokens', {}).get('input_tokens', 0) for r in records if r['arm'] == arm)
        aggregate['end_to_end_output_tokens'] = sum(r.get('end_to_end_tokens', {}).get('output_tokens', 0) for r in records if r['arm'] == arm)
        aggregate['confirmed_success_per_admission'] = aggregate['successes'] / aggregate['planned_tasks']
        aggregate['all_attempts_observed_model_usd'] = aggregate['appended_model_usd'] + sum(u['model_usd'] for u in aggregate['blocked_paid_usage'])
        aggregate['all_attempts_observed_calls'] = aggregate['model_calls'] + sum(u['calls'] for u in aggregate['blocked_paid_usage'])
        aggregate['all_attempts_tool_calls'] = aggregate['tool_calls'] + sum(u['tool_calls'] for u in aggregate['blocked_paid_usage'])
        aggregate['all_attempts_sandbox_reference_cny'] = aggregate['sandbox_reference_cny'] + sum(u.get('sandbox_reference_cny', 0) for u in aggregate['blocked_paid_usage'])
        aggregate['all_attempts_observed_input_tokens'] = aggregate['input_tokens'] + sum(u['tokens']['input_tokens'] for u in aggregate['blocked_paid_usage'])
        aggregate['all_attempts_observed_output_tokens'] = aggregate['output_tokens'] + sum(u['tokens']['output_tokens'] for u in aggregate['blocked_paid_usage'])
        aggregate['all_attempts_end_to_end_model_usd'] = (aggregate['end_to_end_model_usd'] + sum(u['end_to_end_model_usd'] for u in aggregate['blocked_paid_usage'])) if aggregate['end_to_end_model_usd'] is not None else None
    paired_ids = [t['task_id'] for t in frozen['tasks'] if all(any(r['task_id'] == t['task_id'] and r['arm'] == a and r['status'] == 'completed' for r in records) for a in 'ABC')]
    paired = {a: {'successes': sum(r['reward'] == 1 for r in records if r['arm'] == a and r['task_id'] in paired_ids), 'tasks': len(paired_ids)} for a in 'ABC'}
    for arm in 'ABC':
        selected = [r for r in records if r['arm'] == arm and r['task_id'] in paired_ids]
        for key in ('model_calls', 'tool_calls', 'appended_model_usd', 'end_to_end_model_usd'):
            paired[arm][key] = sum(r[key] for r in selected)
        paired[arm]['input_tokens'] = sum(r['tokens']['input_tokens'] for r in selected)
        paired[arm]['output_tokens'] = sum(r['tokens']['output_tokens'] for r in selected)
        paired[arm]['end_to_end_input_tokens'] = sum(r['end_to_end_tokens']['input_tokens'] for r in selected)
        paired[arm]['end_to_end_output_tokens'] = sum(r['end_to_end_tokens']['output_tokens'] for r in selected)
    freeze_sha = hashlib.sha256((OUT / 'freeze.json').read_bytes()).hexdigest()
    admission_hashes = {read(p)['freeze_sha256'] for p in (RUN / 'admissions').glob('*.json')}
    assert admission_hashes <= {freeze_sha}, 'Freeze changed after admission'
    audit_data = read(OUT / 'audit.json')
    write(OUT / 'summary.json', {'arms': arms, 'records': records, 'new_successful_recoveries': len(successful),
        'available_data': {'failed_records_with_local_checkpoint': audit_data['summary']['failed_with_checkpoint'],
            'unique_local_checkpoints_referenced_by_failures': len({r['checkpoint_path'] for r in audit_data['failures'] if r['checkpoint_valid']}),
            'pilot_legal_checkpoints': sum(len(t['legal_checkpoints']) for t in frozen['tasks']),
            'pilot_selected_unique_checkpoints': len({t[a]['path'] for t in frozen['tasks'] for a in 'BC'})},
        'successful_recovery_tasks': len({r['task_id'] for r in successful}),
        'successful_recovery_repositories': len({r['repository'] for r in successful}),
        'freeze_sha256': freeze_sha, 'all_admissions_match_freeze': True,
        'cost_definition': 'Appended=new run only; end-to-end=entire original failed trajectory (prefix+failed suffix) + appended run for every arm including Restart. Model USD is recorded API estimate, not provider invoice. Sandbox estimate excludes unavailable original sandbox cost.',
        'paired_complete_tasks': len(paired_ids), 'paired_results': paired,
        'paired_task_ids': paired_ids})
    # Keep full successful recovery data alongside canonical raw evidence, separate
    # from historical snapshots and outside the Git reports payload.
    write(RUN / 'successful-recoveries.json', successful)
    export = RUN / 'successful-recoveries.json'
    files.append({'path': str(export), 'sha256': hashlib.sha256(export.read_bytes()).hexdigest(), 'bytes': export.stat().st_size})
    write(OUT / 'evidence-manifest.json', files)
    print(json.dumps(arms, indent=2))


def diagnose():
    items = []
    for index, task in enumerate(read(OUT / 'freeze.json')['tasks']):
        result_path = OUT / 'results' / f't{index:02d}-c.json'
        if not result_path.exists():
            continue
        result = read(result_path)
        item = {'task_id': task['task_id'], 'repository': task['repository'],
                'status': result['status'], 'reward': result['reward'],
                'selected_step': task['C']['step'], 'B_step': task['B']['step'],
                'localization_event': task['localization_event']}
        if result['status'] == 'completed':
            messages = read(result['raw_trajectory'])['messages'][task['C']['message_count']:]
            patch_path = Path(result['raw_trajectory']).parent / 'model.patch'
            item.update(restore_context_matches=result['prefix_matches'],
                        restore_seconds=result['summary']['restore_seconds'],
                        termination=result['summary']['termination_reason'],
                        patch_bytes=patch_path.stat().st_size,
                        events=evidence(messages),
                        final_messages=[{'role': m['role'], 'content': str(m.get('content', ''))[-1600:],
                                         'tool_calls': m.get('tool_calls', [])} for m in messages[-4:]])
            item['regrade_outputs'] = [{'path': str(p), 'tail': p.read_text(errors='replace')[-3000:]} for p in Path(result['regrade_job']).glob('*/verifier/*') if p.is_file() and p.suffix in ('.txt', '.json')]
        items.append(item)
    write(OUT / 'failure-analysis.json', items)
    print(json.dumps([{k: v for k, v in i.items() if k not in ('final_messages', 'regrade_outputs', 'events')} for i in items], indent=2))


def reconcile_duplicate_regrade():
    """One observed t01-a scheduling incident; no network or paid execution."""
    from datetime import datetime
    from adaptive_rollout.runner import _validate_rollout_artifacts, _validate_regrade_replay
    from adaptive_rollout.ingest import find_trial, ingest
    identity = 't01-a'
    path = OUT / 'results' / f'{identity}.json'
    failed = read(path)
    assert failed['status'] == 'blocked' and 'found 2' in failed['error']
    state = read(RUN / 'states' / f'{identity}.json')
    job = Path(state['job_dir'])
    artifacts = _validate_rollout_artifacts(job)
    assert artifacts['patch_sha256'] == state['patch_sha256'] == failed['partial']['patch_sha256']
    regrade = RUN / 'harbor/jobs' / f'{EXPERIMENT}-{identity}-regrade'
    trials = sorted((p.parent for p in regrade.glob('*/result.json')),
                    key=lambda p: read(p / 'result.json')['started_at'])
    assert len(trials) == 2
    views, rewards, seconds, incomplete = [], [], 0.0, []
    for i, trial in enumerate(trials):
        timing = read(trial / 'result.json')
        seconds += (datetime.fromisoformat(timing['finished_at']) - datetime.fromisoformat(timing['started_at'])).total_seconds()
        if not (trial / 'agent/replay.json').is_file():
            incomplete.append({'trial': str(trial), 'reason': 'missing replay artifact',
                               'unvalidated_reward': (trial / 'verifier/reward.txt').read_text().strip()})
            continue
        replay = read(trial / 'agent/replay.json')
        patch = RUN / 'harbor' / replay['patch']
        assert hashlib.sha256(patch.read_bytes()).hexdigest() == state['patch_sha256']
        view_path = RUN / 'regrade-views' / f'{identity}-{i}'
        view_path.mkdir(parents=True, exist_ok=False)
        (view_path / trial.name).symlink_to(trial, target_is_directory=True)
        rewards.append(_validate_regrade_replay(view_path))
        views.append(str(view_path))
    assert rewards and len(set(rewards)) == 1, 'Missing or conflicting complete regrades remain unscored'
    record_path = ingest(job, RUN / 'records', regrade_job_dir=Path(views[0]),
        checkpoint_restore={'enabled': False, 'origin': 'root'},
        record_dir=RUN / 'records/roots' / identity, record_filename='root.json', run_id=identity)
    phase = artifacts['phase_result']
    raw_path = find_trial(job) / 'agent/mini-swe-agent.trajectory.json'
    raw = read(raw_path)
    summary = {'branch_id': identity, 'harbor_job': state['harbor_job'],
        'incremental_calls': phase['api_calls'], 'incremental_cost': phase['cost_usd'],
        'regrade_reward': rewards[0], 'termination_reason': phase['exit_status'],
        'restore_seconds': None, 'patch_sha256': state['patch_sha256'],
        'branch_record_path': str(record_path), 'regrade_only_retry': True,
        'timing': {'rollout_wall_seconds': state['rollout_wall_seconds'],
                   'regrade_wall_seconds': seconds,
                   'regrade_timing_kind': 'sum of both observed trial wall durations; includes duplicate overhead, excludes unobserved host gaps'}}
    write(OUT / 'incidents/t01-a-original-regrade-failure.json', failed)
    task = read(OUT / 'freeze.json')['tasks'][1]
    original_cost = task['original_failure_cost']['model_usd']
    write(path, {'status': 'completed', 'arm': 'A', 'task_id': state['task_id'], 'repository': task['repository'],
        'reward': rewards[0], 'summary': summary, 'raw_trajectory': str(raw_path), 'regrade_job': views[0],
        'prefix_matches': True, 'tool_calls': sum(len(m.get('tool_calls', [])) for m in raw['messages']),
        'appended_cost': {'model_usd': phase['cost_usd'], 'model_calls': phase['api_calls'], 'usage': {}},
        'end_to_end_model_usd': original_cost + phase['cost_usd'],
        'sandbox_reference_cny': .234 / 3600 * (state['rollout_wall_seconds'] + seconds),
        'sandbox_cost_kind': 'reference estimate; both duplicate regrades included, not invoice',
        'reconciliation': {'no_new_model_calls': True, 'no_new_regrade_calls': True, 'views': views,
                           'validated_rewards': rewards, 'incomplete_trials': incomplete,
                           'selected': 'earliest started complete replay + scored trial, independent of reward'},
        'new_process_events': evidence(raw['messages']), 'finished_at_epoch': time.time()})
    write(OUT / 'incidents/duplicate-regrade-reconciliation.json', {
        'identity': identity, 'source_patch_sha256': state['patch_sha256'],
        'raw_rollout_trials': len(list(job.glob('*/agent/model.patch'))),
        'regrade_trials': [str(t) for t in trials], 'validated_rewards': rewards, 'incomplete_trials': incomplete,
        'model_calls': phase['api_calls'], 'new_model_calls_for_reconciliation': 0,
        'new_regrade_calls_for_reconciliation': 0, 'duplicate_regrade_seconds': seconds,
        'fix': 'default coordinator now takes the same per-task lock as a task worker'})
    print(json.dumps({'identity': identity, 'rewards': rewards, 'new_model_calls': 0}))


def record_export_failure():
    """Account for the observed core-dump export failure without inventing reward."""
    from adaptive_rollout.checkpoint import load_checkpoint
    from adaptive_rollout.runner import _checkpoint_token_usage
    from adaptive_rollout.snapshot import export_checkpoint_patch
    path = OUT / 'results/t02-b.json'
    result = read(path)
    assert result['status'] == 'blocked'
    if result.get('paid_usage'):
        print('Export failure already accounted; original incident preserved')
        return
    task = read(OUT / 'freeze.json')['tasks'][2]
    job = RUN / 'harbor/jobs' / f'{EXPERIMENT}-t02-b'
    agent = next(job.glob('*/agent'))
    latest = sorted((agent / 'checkpoints').glob('step-*'))[-1]
    state_path = latest / 'agent_state.json'
    state = read(state_path)
    initial_manifest, initial = load_checkpoint(task['B']['path'])
    assert view(state['messages'][:len(initial['messages'])]) == view(initial['messages'])
    try:
        export_checkpoint_patch(latest, RUN / 'export-recovery/t02-b-final.patch')
    except Exception as exc:
        export_error = {'type': type(exc).__name__, 'error': str(exc)}
    else:
        raise SystemExit('Export is now available; inspect before any regrade admission')
    # API cost comes from observed complete response history, not from a claim
    # that the unfinished repository snapshot has been validated.
    suffix = state['messages'][len(initial['messages']):]
    cost = state['info']['model_stats']['instance_cost'] - initial_manifest['agent']['cost_usd']
    original = next(json.loads(line) for line in DATA.read_text().splitlines() if json.loads(line)['sample_id'] == task['sample_id'])
    prefix_costs = [(m.get('extra') or {}).get('cost') for m in original['decision_context'] if m['role'] == 'assistant']
    assert all(isinstance(c, (int, float)) for c in prefix_costs)
    original_cost = sum(prefix_costs) + original['usage']['model_usd']
    write(OUT / 'incidents/t02-b-original-export-failure.json', result)
    usage = {'calls': state['info']['model_stats']['api_calls'] - initial_manifest['agent']['api_calls'],
             'model_usd': cost, 'tokens': _checkpoint_token_usage({'messages': suffix}),
             'tool_calls': sum(len(m.get('tool_calls', [])) for m in suffix),
             'end_to_end_model_usd': original_cost + cost,
             'sandbox_reference_cny': .234 / 3600 * (result['finished_at_epoch'] - result['started_at_epoch']),
             'evidence': str(state_path), 'evidence_sha256': hashlib.sha256(state_path.read_bytes()).hexdigest(),
             'scope': 'observed model-response cost; repository snapshot incomplete; no terminal grade'}
    result.update(paid_usage=usage, prefix_matches=True, snapshot_export_attempt=export_error,
                  missing_final_snapshot_manifest=str(latest / 'manifest.json'),
                  incomplete_archive=str(latest / 'untracked.tar.gz'),
                  archive_check='tar -tvzf returned 1: core expected 2248503296 bytes, truncated input',
                  comparison_status='retained in frozen 8-task admissions; excluded only from complete-case paired grading; reward remains null')
    write(path, result)
    write(OUT / 'incidents/t02-b-export-resource-blocker.json', {
        'export_error': export_error, 'paid_usage': usage, 'last_complete_checkpoint': str(agent / 'checkpoints/step-0018'),
        'why_not_grade_earlier_checkpoint': 'step 19 executed an additional test-file write; step 18 is not the final file tree. No post-hoc rollback, file exclusion or replacement sample.',
        'required': 'original complete terminal snapshot manifest and untracked archive, or an intact canonical final patch; none exists locally for this failed export',
        'new_model_calls': 0, 'new_grading_calls': 0})
    print(json.dumps({'reward': None, 'paid_usage': usage, 'export_error': export_error}, indent=2))


def status():
    """Read-only probe reused from live_status.py's E2B inspection path."""
    import asyncio
    import httpx
    from e2b import AsyncSandbox
    from e2b.connection_config import ConnectionConfig
    from packaging.version import Version

    async def probe():
        async with httpx.AsyncClient(base_url=os.environ['E2B_API_URL'],
                headers={'X-API-Key': os.environ['E2B_API_KEY']}, timeout=30, trust_env=False) as client:
            response = await client.get('/sandboxes')
            response.raise_for_status()
            rows = []
            for item in response.json():
                if item.get('metadata', {}).get('are_experiment_id') != EXPERIMENT:
                    continue
                info = await client.get('/sandboxes/' + item['sandboxID'])
                if info.status_code == 404:
                    continue
                info.raise_for_status()
                data = info.json()
                sandbox = AsyncSandbox(sandbox_id=item['sandboxID'], envd_version=Version(data['envdVersion']),
                    envd_access_token=data.get('envdAccessToken'), sandbox_domain=data.get('domain'),
                    connection_config=ConnectionConfig(extra_sandbox_headers={
                        'X-Access-Token': data.get('envdAccessToken') or '',
                        'E2b-Sandbox-Id': item['sandboxID'], 'E2b-Sandbox-Port': str(ConnectionConfig.envd_port)}))
                row = {'sandbox_id': item['sandboxID'], 'session': item.get('metadata', {}).get('session_id'), 'state': item['state']}
                try:
                    raw = json.loads(await sandbox.files.read('/logs/agent/mini-swe-agent.trajectory.json', request_timeout=10))
                    row['api_calls'] = raw.get('info', {}).get('model_stats', {}).get('api_calls')
                    row['messages'] = len(raw['messages'])
                    row['last_role'] = raw['messages'][-1]['role']
                    last_action = next((m for m in reversed(raw['messages']) if m.get('tool_calls')), {})
                    row['last_tool_command'] = [c.get('function', {}).get('arguments', '')[:700] for c in last_action.get('tool_calls', [])]
                except Exception as exc:
                    row['trajectory_read'] = type(exc).__name__
                finally:
                    await sandbox._envd_api.aclose()
                rows.append(row)
        write(OUT / 'live-status.json', {'epoch': time.time(), 'sandboxes': rows})
        print(json.dumps(rows, indent=2))
    asyncio.run(probe())


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('command', choices=['audit', 'freeze', 'run', 'summarize', 'inspect', 'status', 'diagnose', 'reconcile', 'record-export-failure'])
    parser.add_argument('--task-index', type=int, choices=range(8))
    args = parser.parse_args()
    if args.command == 'run':
        run(args.task_index)
    else:
        {'audit': audit, 'freeze': freeze, 'summarize': summarize, 'inspect': inspect_states, 'status': status, 'diagnose': diagnose, 'reconcile': reconcile_duplicate_regrade, 'record-export-failure': record_export_failure}[args.command]()

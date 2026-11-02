"""Frozen multi-round fresh on-policy A/B, sharing only the RAW initial checkpoint."""
import argparse
import gc
import json
import math
import os
import platform
import random
import signal
import subprocess
import time
import traceback
from pathlib import Path

import numpy as np
import peft
import torch
import transformers

from .ab_prepare import code_hashes
from .checkpoint import restore, rng_state, save, state_sha, verify
from .gigpo import estimate
from .multistep import audit_context, collect_episode
from .pilot_7b import timeout
from .repo_environment import ROOT, RepositoryEnvironment
from .schema import digest, file_sha, write_new
from .smoke import parity
from .train_step import make_optimizer, update
from .transport import Actor


def verify_freeze(path):
    frozen = json.loads(path.read_text())
    protocol = frozen['protocol']
    protocol_path = ROOT / frozen.get('protocol_path', 'actor/ab_protocol.json')
    expected_config = json.loads((ROOT / protocol['base_config']).read_text())
    expected_config.update(protocol['config_overrides'])
    if (protocol != json.loads(protocol_path.read_text())
        or frozen['tasks'] != json.loads((ROOT / protocol['task_manifest']).read_text())['tasks']
        or frozen['protocol_sha256'] != file_sha(protocol_path)
        or frozen['task_manifest_sha256'] != file_sha(ROOT / protocol['task_manifest'])
        or frozen['config'] != expected_config
        or frozen['gigpo'] != json.loads((ROOT / protocol['gigpo']).read_text())
        or frozen['code_sha256'] != code_hashes()):
        raise ValueError('code/config/tasks/protocol changed after freeze')
    if protocol.get('definition_manifest') and frozen.get('definition_sha256') != file_sha(ROOT / protocol['definition_manifest']):
        raise ValueError('reviewed definition freeze changed')
    if protocol.get('runtime_versions') and protocol['runtime_versions'] != {
        'torch': torch.__version__, 'cuda': torch.version.cuda, 'transformers': transformers.__version__, 'peft': peft.__version__}:
        raise ValueError('runtime library versions differ from v2 protocol')
    if platform.system() != 'Linux' or not frozen['gpu_ready'] or not all(frozen['linux_isolation_probe'].values()):
        raise ValueError('formal training requires Linux preflight; no Mac 7B fallback')
    if frozen['sandbox_backend'] != os.environ.get('TC_REPO_SANDBOX', 'bubblewrap'):
        raise ValueError('sandbox changed')
    if frozen['sandbox_backend'] == 'chroot_seccomp' and frozen['sandbox_runtime_sha256'] != file_sha(Path(os.environ['TC_JAIL_RUNTIME']) / 'runtime.json'):
        raise ValueError('sandbox runtime changed')
    return frozen


def check_cursor(cursor, *, arm, seed, freeze_sha, common_sha):
    expected = {'seed': seed, 'freeze_sha256': freeze_sha, 'common_manifest_sha256': common_sha,
                'arm': arm, 'batch_consumed': True}
    if any(cursor.get(k) != v for k, v in expected.items()):
        raise ValueError('resume arm/seed/protocol/common-origin/consumed boundary mismatch')
    if not isinstance(cursor.get('next_round'), int) or cursor['next_round'] < 1:
        raise ValueError('invalid fresh-round cursor')


def collect(actor, frozen, split, output, seed, round_id, count):
    output.mkdir(parents=True, exist_ok=False)
    steps, episodes = [], []
    budget = frozen['protocol']['budget']
    for task in (t for t in frozen['tasks'] if t['split'] == ('train' if split == 'calibration' else split)):
        env = RepositoryEnvironment(task, output, frozen['frozen_tasks'][task['task_id']])
        env.budget = budget
        for _ in range(count):
            i = len(episodes)
            base_seed = (seed + 20000000 if split == 'calibration' else
                         seed + round_id * 100000 if split == 'train' else
                         seed + 10000000 + (1000000 if split == 'test' else 0))
            remaining = signal.getitimer(signal.ITIMER_REAL)[0]
            begin = time.monotonic()
            # v3.1 uses collect_episode's between-decision episode deadline.
            # An episode budget must not fire the global session abort handler.
            boundary_deadline = (frozen['protocol'].get('schema') == 'tc-cispo-gigpo-local-v3.1-001'
                                 or frozen['protocol'].get('episode_deadline_at_decision_boundary', False))
            if remaining > 0 and not boundary_deadline:
                signal.setitimer(signal.ITIMER_REAL, min(remaining, budget['episode_timeout_seconds']))
            records, summary = collect_episode(actor, task, output,
                batch_id=f'{split}-{seed}-{round_id}', episode_id=f'e{i:03d}',
                seed=base_seed + i * 100, max_steps=budget['max_steps'],
                max_tokens=budget['max_new_tokens'], environment=env)
            if remaining > 0:
                left = remaining - (time.monotonic() - begin)
                if left <= 0:
                    timeout()
                signal.setitimer(signal.ITIMER_REAL, left)
            if not records:
                raise RuntimeError('zero-decision episode invalid for this fixed contract')
            steps.extend(records)
            episodes.append(summary)
            write_new(output / f'episode-{i:03d}.json', summary)
    write_new(output / 'episodes.json', episodes)
    return steps, episodes


def evaluate(actor, optimizer, frozen, split, output, seed, round_id):
    # Held-out sampling must not advance training RNG or touch optimizer/weights.
    rng = rng_state()
    before_actor, before_optimizer = actor.version(), state_sha(optimizer.state_dict())
    actor.snapshot_behavior()
    count = frozen['protocol'][split + '_samples_per_task']
    steps, episodes = collect(actor, frozen, split, output, seed, round_id, count)
    write_new(output / 'context-audit.json', audit_context(actor, steps))
    random.setstate(rng['python'])
    np.random.set_state(rng['numpy'])
    torch.set_rng_state(rng['torch'])
    if rng['cuda'] is not None:
        torch.cuda.set_rng_state_all(rng['cuda'])
    if before_actor != actor.version() or before_optimizer != state_sha(optimizer.state_dict()):
        raise RuntimeError('evaluation changed Actor/Optimizer')
    task_scores = {task: sum(e['reward'] for e in episodes if e['task_id'] == task) /
                   sum(e['task_id'] == task for e in episodes) for task in {e['task_id'] for e in episodes}}
    write_new(output / 'metrics.json', {'split': split, 'round': round_id, 'seed': seed,
        'actor_version': actor.version(), 'optimizer_sha256': before_optimizer,
        'task_pass_at_1': task_scores, 'macro_pass_at_1': sum(task_scores.values()) / len(task_scores),
        'episodes': len(episodes), 'optimizer_unchanged': True, 'rng_restored': True,
        'parse_failures': sum(s['actual_tool_arguments'] is None for s in steps)})


def completed_dev(checkpoint, round_id, seed, actor_version):
    """Do not double the fixed eval budget at a successful staged resume."""
    if checkpoint is None:
        return False
    path = checkpoint.parent.parent / f'dev-{round_id:03d}' / 'metrics.json'
    if not path.exists():
        return False  # Interrupted evaluation is retained separately, then retried.
    metrics = json.loads(path.read_text())
    if any(metrics.get(k) != v for k, v in {'split': 'dev', 'round': round_id,
            'seed': seed, 'actor_version': actor_version}.items()):
        raise ValueError('existing stage evaluation has wrong checkpoint identity')
    return True


def train_round(actor, optimizer, frozen, output, seed, round_id, arm, *, action_value_credit=None):
    if action_value_credit is not None and arm != 'C':
        raise ValueError('extra terminal Critic credit is restricted to explicit C arm')
    if arm == 'C' and action_value_credit is None:
        raise ValueError('C requires an admitted terminal Critic; do not silently run B as C')
    actor.snapshot_behavior()
    behavior = actor.behavior_version
    steps, episodes = collect(actor, frozen, 'train', output, seed, round_id,
                               frozen['protocol']['budget']['samples_per_task'])
    numeric_rule = frozen['protocol'].get('numeric_admission', {})
    filtered = numeric_rule.get('mode') == 'isolate_v2.1'
    if filtered:
        from .ab_v2_audit import probability_audit
        from .numeric_filter import structurally_valid_indices
        probability = probability_audit(actor, steps, output / 'probability-audit.json', numeric_rule)
    # Finite probability outliers do not change reward/group advantage estimates.
    retained = structurally_valid_indices(steps) if filtered else list(range(len(steps)))
    audit_steps = [steps[i] for i in retained]
    audit = estimate(audit_steps, frozen['gigpo'])
    write_new(output / 'gigpo-audit.json', audit)
    context = audit_context(actor, audit_steps)
    if filtered:
        pass
    elif 'numeric_admission' in frozen['protocol']:
        from .ab_v2_audit import probability_audit
        probability = probability_audit(actor, steps, output / 'probability-audit.json', frozen['protocol']['numeric_admission'])
    else:
        probability = parity(actor, steps)
    write_new(output / 'audit.json', {'context': context, 'probability': probability})
    advantages = audit['A_E'] if arm == 'A' else audit['combined']
    if action_value_credit is not None:
        extra, credit_audit = action_value_credit(audit_steps)
        if len(extra) != len(advantages):
            raise ValueError('Critic credit/retained-decision alignment mismatch')
        advantages = [a + c for a, c in zip(advantages, extra)]
        write_new(output / 'critic-credit.json', credit_audit)
    if filtered:
        mapped = dict(zip(retained, advantages))
        advantages = [mapped.get(i, 0.) for i in range(len(steps))]
    write_new(output / 'admission.json', {'batch_hash': digest(steps), 'behavior_version': behavior,
        'arm': arm, 'single_use': True, 'fresh_round': round_id, 'epochs': 1})
    if filtered:
        from .numeric_filter import NumericPause
        try:
            if frozen['protocol'].get('schema') == 'tc-cispo-gigpo-local-v3.1-001' and arm == 'B':
                from .local_v31_gradients import attributed_update
                ae = dict(zip(retained, audit['A_E']))
                result = attributed_update(actor, optimizer, steps,
                    [ae.get(i, 0.) for i in range(len(steps))], advantages,
                    numeric_rule, probability['training_masks'], output)
            else:
                result = update(actor, optimizer, steps, advantages, numeric_rule=numeric_rule,
                                training_masks=probability['training_masks'])
        except NumericPause as exc:
            write_new(output / 'numeric-update-pause.json', exc.report)
            raise
        result['admission_filter'] = probability
    else:
        result = update(actor, optimizer, steps, advantages)
    result.update(round=round_id, arm=arm, episodes=len(episodes),
        reward_counts={str(r): sum(e['reward'] == r for e in episodes) for r in (0., 1.)},
        parse_failures=sum(s['actual_tool_arguments'] is None for s in steps),
        generated_tokens=sum(len(s['generated_token_ids']) for s in steps),
        rollout_peak_allocated_bytes=max((e.get('peak_allocated_bytes', 0) for e in episodes), default=0),
        rollout_peak_reserved_bytes=max((e.get('peak_reserved_bytes', 0) for e in episodes), default=0),
        behavior_version=behavior, batch_hash=digest(steps), gigpo_statistics=audit['statistics'])
    if frozen['protocol'].get('schema') == 'tc-cispo-gigpo-local-v3.1-001':
        # Old calibration criteria are deliberately not consulted by this version.
        from .local_v31 import diagnostics
        write_new(output / 'rollout-diagnostics.json', diagnostics(steps, episodes))
    write_new(output / 'result.json', result)
    return result


def calibration_metrics(steps, episodes, rule):
    tasks = {}
    semantic_failures = 0
    for task in sorted({e['task_id'] for e in episodes}):
        members = [e for e in episodes if e['task_id'] == task]
        effective = 0
        for episode in members:
            records = [s for s in steps if s['episode_id'] == episode['episode_id']]
            read, changed, tested = False, False, False
            for s in records:
                a, evidence = s['actual_tool_arguments'], s['tool_output_evidence'][0]
                if a and evidence['status'] == 'ok':
                    read |= a['name'] in ('read_file', 'read_files')
                    changed |= read and a['name'] == 'edit_function' and bool(evidence['changed_files'])
                    tested |= changed and a['name'] == 'run_tests'
            effective += tested
            semantic_failures += (tested and episode['reward'] == 0 and all(
                s['actual_tool_arguments'] is not None and s['tool_output_evidence'][0]['status'] == 'ok' for s in records))
        rewards = [e['reward'] for e in members]
        tasks[task] = {'rewards': rewards, 'successes': sum(rewards), 'episodes': len(members),
                       'mixed': 0 < sum(rewards) < len(members), 'real_read_change_test_episodes': effective}
    parse_fraction = sum(s['actual_tool_arguments'] is None for s in steps)/len(steps)
    exhausted = sum(e['termination'] in ('context_limit', 'episode_timeout', 'episode_token_limit', 'decision_limit') for e in episodes)/len(episodes)
    passed = (len(episodes) == rule['episodes'] and
        sum(t['mixed'] for t in tasks.values()) >= rule['min_mixed_reward_tasks'] and
        semantic_failures >= rule['min_semantic_failure_episodes'] and
        parse_fraction <= rule['max_parse_failure_fraction'] and exhausted <= rule['max_budget_exhaustion_fraction'] and
        (not rule['require_each_task_real_read_edit_test_episode'] or all(t['real_read_change_test_episodes'] for t in tasks.values())))
    return {'passed': passed, 'tasks': tasks, 'semantic_failure_episodes': semantic_failures,
        'parse_failure_fraction': parse_fraction, 'budget_exhaustion_fraction': exhausted,
        'noninitial_fork_is_gate': False, 'no_replacement_sampling': True}


def calibrate(actor, optimizer, frozen, output, seed):
    from .ab_v2_audit import probability_audit
    rule = frozen['protocol']['calibration']
    before = (actor.version(), state_sha(optimizer.state_dict()), state_sha(rng_state()))
    actor.snapshot_behavior()
    steps, episodes = collect(actor, frozen, 'calibration', output, seed, 0, rule['samples_per_task'])
    numeric_rule = frozen['protocol']['numeric_admission']
    filtered = numeric_rule.get('mode') == 'isolate_v2.1'
    if filtered:
        from .numeric_filter import structurally_valid_indices
        probability = probability_audit(actor, steps, output / 'probability-audit.json', numeric_rule)
    audit_steps = [steps[i] for i in structurally_valid_indices(steps)] if filtered else steps
    write_new(output / 'context-audit.json', audit_context(actor, audit_steps))
    audit = estimate(audit_steps, frozen['gigpo'])
    write_new(output / 'gigpo-audit.json', audit)
    if not filtered:
        probability_audit(actor, steps, output / 'probability-audit.json', numeric_rule)
    after = (actor.version(), state_sha(optimizer.state_dict()), state_sha(rng_state()))
    if before != after:
        raise RuntimeError('calibration changed raw Actor/Optimizer/RNG')
    result = calibration_metrics(steps, episodes, rule)
    result.update(optimizer_steps=0, actor_optimizer_rng_unchanged=True,
        generated_tokens=sum(len(s['generated_token_ids']) for s in steps),
        gigpo_statistics=audit['statistics'], noninitial_diagnostics=audit['scopes']['noninitial_environment']['statistics'])
    write_new(output / 'metrics.json', result)
    if not result['passed']:
        raise RuntimeError('fixed 32-episode calibration failed; no top-up; retain results')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('command', choices=['init', 'calibrate', 'train', 'test'])
    p.add_argument('--freeze', type=Path, required=True)
    p.add_argument('--model-path', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--seed', type=int, required=True)
    p.add_argument('--arm', choices=['A', 'B'])
    p.add_argument('--common', type=Path)
    p.add_argument('--resume-from', type=Path)
    p.add_argument('--until-round', type=int, help='Operational pause at a consumed boundary; cannot exceed frozen final round')
    p.add_argument('--hourly-cost', type=float, required=True)
    args = p.parse_args()
    if not math.isfinite(args.hourly_cost) or args.hourly_cost < 0:
        p.error('hourly cost must be finite and nonnegative')
    frozen = verify_freeze(args.freeze)
    protocol = frozen['protocol']
    end_round = args.until_round if args.until_round is not None else protocol['rounds']
    if not 1 <= end_round <= protocol['rounds'] or (args.command != 'train' and args.until_round is not None):
        p.error('--until-round is for training only, inside the frozen round budget')
    if args.seed not in protocol['seeds'] and not (args.command == 'calibrate' and args.seed == protocol.get('calibration', {}).get('seed')):
        p.error('seed outside frozen protocol')
    if args.command in ('train', 'test') and (args.arm is None or args.common is None):
        p.error('train/test require --arm and --common')
    if args.command == 'init' and (args.resume_from or args.common or args.arm):
        p.error('init must load raw base only')
    if args.command == 'test' and args.resume_from is None:
        p.error('test requires final --resume-from checkpoint')
    if args.command == 'calibrate' and (args.common is None or args.arm or args.resume_from):
        p.error('calibrate requires raw --common, no arm or resume')
    args.output.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    signal.signal(signal.SIGALRM, timeout)
    signal.alarm(protocol['calibration']['timeout_seconds'] if args.command == 'calibrate' else protocol['session_timeout_seconds'])
    freeze_sha = file_sha(args.freeze)
    try:
        write_new(args.output / 'experiment.json', {'freeze_sha256': freeze_sha,
            'arguments': {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
            'code_sha256': code_hashes(), 'started_epoch': time.time(),
            'source_commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
            'runtime': {'python': platform.python_version(), 'torch': torch.__version__,
                'cuda': torch.version.cuda, 'transformers': transformers.__version__, 'peft': peft.__version__,
                'gpu': torch.cuda.get_device_name(), 'gpu_total_bytes': torch.cuda.get_device_properties(0).total_memory}})
        if args.command == 'init':
            random.seed(args.seed)
            np.random.seed(args.seed)
            torch.manual_seed(args.seed)
            actor = Actor.load(frozen['config'], model_path=args.model_path, device='cuda', dtype='bfloat16')
            optimizer = make_optimizer(actor)
            if actor.update_index != 0 or optimizer.state_dict()['state']:
                raise ValueError('common origin must be raw unupdated Actor/Optimizer')
            save(actor, optimizer, args.output / 'checkpoint', cursor={'role': 'raw_ab_common',
                'seed': args.seed, 'freeze_sha256': freeze_sha, 'batch_consumed': True, 'next_round': 0})
            write_new(args.output / 'result.json', {'role': 'raw_ab_common', 'optimizer_steps': 0})
            return
        common = verify(args.common)
        common_seed = protocol['seeds'][0] if args.command == 'calibrate' else args.seed
        if (common['update_index'] != 0 or common['config'] != frozen['config'] or
            common['cursor'] != {'role': 'raw_ab_common', 'seed': common_seed,
                'freeze_sha256': freeze_sha, 'batch_consumed': True, 'next_round': 0}):
            raise ValueError('not the frozen raw common origin; pilot B checkpoint is inadmissible')
        common_sha = file_sha(args.common / 'manifest.json')
        actor, optimizer, cursor = restore(args.resume_from or args.common,
            model_path=args.model_path, device='cuda', dtype='bfloat16')
        if actor.config != frozen['config']:
            raise ValueError('checkpoint config differs from frozen experiment')
        if args.resume_from:
            check_cursor(cursor, arm=args.arm, seed=args.seed, freeze_sha=freeze_sha, common_sha=common_sha)
        else:
            cursor = {'next_round': 0}
            write_new(args.output / 'initial-state.json', {'actor': actor.version(),
                'optimizer_sha256': state_sha(optimizer.state_dict()), 'rng_sha256': state_sha(rng_state()),
                'common_manifest_sha256': common_sha})
        if args.command == 'calibrate':
            calibrate(actor, optimizer, frozen, args.output / 'calibration', args.seed)
        elif args.command == 'test':
            if cursor['next_round'] != protocol['rounds']:
                raise ValueError('test only admits final round; no best-checkpoint selection')
            evaluate(actor, optimizer, frozen, 'test', args.output / 'test', args.seed, protocol['rounds'])
        else:
            if cursor['next_round'] > end_round:
                raise ValueError('requested stop precedes consumed rounds')
            if (cursor['next_round'] in protocol['dev_evaluation_rounds'] and not
                completed_dev(args.resume_from, cursor['next_round'], args.seed, actor.version())):
                evaluate(actor, optimizer, frozen, 'dev', args.output / f"dev-{cursor['next_round']:03d}", args.seed, cursor['next_round'])
            for r in range(cursor['next_round'], end_round):
                begin = time.monotonic()
                torch.cuda.reset_peak_memory_stats()
                output = args.output / f'round-{r:03d}'
                result = train_round(actor, optimizer, frozen, output, args.seed, r, args.arm)
                next_cursor = {'seed': args.seed, 'freeze_sha256': freeze_sha,
                    'common_manifest_sha256': common_sha, 'arm': args.arm, 'batch_consumed': True,
                    'next_round': r + 1, 'batch_hash': result['batch_hash'],
                    'optimizer_step_executed': result['optimizer_step']}
                save(actor, optimizer, output / 'checkpoint', cursor=next_cursor)
                write_new(output / 'resources.json', {'elapsed_seconds': time.monotonic() - begin,
                    'peak_allocated_bytes': max(result['rollout_peak_allocated_bytes'], torch.cuda.max_memory_allocated()),
                    'peak_reserved_bytes': max(result['rollout_peak_reserved_bytes'], torch.cuda.max_memory_reserved()),
                    'estimated_cost': (time.monotonic() - begin) / 3600 * args.hourly_cost})
                if r + 1 in protocol['dev_evaluation_rounds']:
                    evaluate(actor, optimizer, frozen, 'dev', args.output / f'dev-{r+1:03d}', args.seed, r+1)
                gc.collect()
        write_new(args.output / 'result.json', {'status': 'complete', 'command': args.command,
            'elapsed_seconds': time.monotonic() - started,
            'estimated_cost': (time.monotonic() - started) / 3600 * args.hourly_cost})
    except Exception as exc:
        write_new(args.output / 'failure.json', {'type': type(exc).__name__, 'error': str(exc),
            'traceback': traceback.format_exc(), 'no_automatic_replay': True})
        raise
    finally:
        signal.alarm(0)


if __name__ == '__main__':
    main()

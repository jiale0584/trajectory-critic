"""Fresh 7B development rollouts and optional bounded on-policy A/B training."""
import argparse
import gc
import json
import os
import platform
import random
import resource
import signal
import subprocess
import time
import traceback
from pathlib import Path

import numpy as np
import peft
import torch
import transformers

from .checkpoint import restore, save, rng_state, state_sha
from .gradient_compare import GradientCapture, compare
from .gigpo import config as gigpo_config, estimate
from .multistep import audit_context, collect_episode
from .repo_environment import ROOT, HARNESS, PUBLIC_HARNESS, RepositoryEnvironment
from .schema import digest, file_sha, write_new
from .smoke import parity
from .train_step import make_optimizer, update
from .transport import Actor


class PilotDeadline(RuntimeError):
    pass


def timeout(*_):
    raise PilotDeadline('bounded pilot session/episode deadline reached')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--freeze', type=Path, required=True)
    p.add_argument('--model-path', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--mode', choices=['capability', 'train'], default='capability')
    p.add_argument('--advantage', choices=['episode', 'gigpo'], default='episode')
    p.add_argument('--rounds', type=int, default=1)
    p.add_argument('--seed', type=int, default=20261025)
    p.add_argument('--resume-from', type=Path)
    p.add_argument('--compare-gradients', action='store_true', help='Gradient-only A then B from hash-verified identical initial state; one B optimizer step only')
    p.add_argument('--verify-recovery', action='store_true')
    p.add_argument('--stop-after-update', action='store_true', help='Bounded signal search: stop after first actual optimizer step; all tie rounds remain recorded')
    p.add_argument('--hourly-cost', type=float, required=True, help='Actual rental price, same currency in results')
    args = p.parse_args()
    if not 1 <= args.rounds <= 20 or not np.isfinite(args.hourly_cost) or args.hourly_cost < 0:
        p.error('require 1..20 rounds and finite nonnegative hourly cost')
    if platform.system() != 'Linux':
        p.error('7B pilot requires Linux/CUDA; no Mac pretrained fallback')
    if args.compare_gradients and (args.mode != 'train' or args.advantage != 'gigpo'):
        p.error('gradient comparison requires --mode train --advantage gigpo')
    frozen = json.loads(args.freeze.read_text())
    if not frozen.get('linux_isolation_probe') or not all(frozen['linux_isolation_probe'].values()):
        raise ValueError('run repo_prepare --pilot on the Linux target before sampling')
    config = json.loads((ROOT / 'actor/config-7b.json').read_text())
    for key, path in [('source_manifest_sha256', ROOT / frozen.get('source_manifest_path', 'actor/repo_tasks.json')),
                      ('executor_sha256', ROOT / 'actor/repo_environment.py'),
                      ('harness_sha256', HARNESS), ('public_harness_sha256', PUBLIC_HARNESS),
                      ('actor_config_sha256', ROOT / 'actor/config-7b.json')]:
        if frozen[key] != file_sha(path):
            raise ValueError('changed after preflight: ' + key)
    if frozen['gigpo'] != gigpo_config() or frozen['budget'] != frozen['pilot']['budget']:
        raise ValueError('GiGPO/budget changed after freeze')
    if frozen['collection_code_sha256'] != {f.name: file_sha(f) for f in (ROOT / 'actor').glob('*.py')}:
        raise ValueError('collection/training code changed after preflight')
    if frozen['sandbox_backend'] != os.environ.get('TC_REPO_SANDBOX', 'bubblewrap'):
        raise ValueError('sandbox backend differs from preflight')
    if frozen['sandbox_backend'] == 'chroot_seccomp' and frozen['sandbox_runtime_sha256'] != file_sha(Path(os.environ['TC_JAIL_RUNTIME']) / 'runtime.json'):
        raise ValueError('sandbox runtime differs from preflight')
    budget = frozen['budget']
    args.output.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    signal.signal(signal.SIGALRM, timeout)
    session_limit = frozen['pilot']['session_timeout_seconds']
    signal.alarm(session_limit)
    write_new(args.output / 'experiment.json', {'scope': '7B development only; capability is not RL evidence',
        'config': config, 'freeze': frozen, 'freeze_sha256': file_sha(args.freeze),
        'device': 'cuda', 'dtype': 'bfloat16', 'python': platform.python_version(),
        'torch': torch.__version__, 'transformers': transformers.__version__, 'peft': peft.__version__,
        'arguments': {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        'source_commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
        'code_sha256': {f.name: file_sha(f) for f in (ROOT / 'actor').glob('*.py')},
        'started_epoch': time.time()})
    phase = 'load'
    try:
        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        start_round = 0
        if args.resume_from:
            actor, optimizer, cursor = restore(args.resume_from, model_path=args.model_path,
                                               device='cuda', dtype='bfloat16')
            if not cursor.get('batch_consumed') or actor.config != config:
                raise ValueError('resume requires consumed 7B boundary and identical config')
            if cursor.get('rollout_seed') != args.seed or 'next_rollout_round' not in cursor:
                raise ValueError('resume requires the saved rollout seed and next fresh round cursor')
            start_round = cursor['next_rollout_round']
        else:
            actor = Actor.load(config, model_path=args.model_path, device='cuda', dtype='bfloat16')
            optimizer = make_optimizer(actor)
        results = []
        for round_id in range(start_round, start_round + args.rounds):
            output = args.output / f'round-{round_id:03d}'
            output.mkdir()
            actor.snapshot_behavior()
            save(actor, optimizer, output / 'before', cursor={'batch_consumed': False,
                'rollout_seed': args.seed, 'next_rollout_round': round_id})
            torch.cuda.reset_peak_memory_stats()
            begin = time.monotonic()
            steps, episodes = [], []
            phase = 'collect'
            for task in frozen['tasks']:
                env = RepositoryEnvironment(task, output, frozen['frozen_tasks'][task['task_id']])
                env.budget = budget
                for _ in range(budget['samples_per_task']):
                    i = len(episodes)
                    # A hung generation also terminates the session; partial evidence is retained.
                    remaining = session_limit - (time.monotonic() - started)
                    if remaining <= 0:
                        timeout()
                    signal.alarm(max(1, int(min(budget['episode_timeout_seconds'], remaining))))
                    collected, summary = collect_episode(actor, task, output,
                        batch_id=f'{args.output.name}-{round_id}', episode_id=f'e{i:03d}',
                        seed=args.seed + round_id * 100000 + i * 100,
                        max_steps=budget['max_steps'], max_tokens=budget['max_new_tokens'], environment=env)
                    signal.alarm(max(1, int(session_limit - (time.monotonic() - started))))
                    steps.extend(collected)
                    episodes.append(summary)
                    write_new(output / f'episode-{i:03d}.json', summary)
            write_new(output / 'episodes.json', episodes)
            if not steps:
                raise RuntimeError('no decisions: no numerical or training signal')
            audit = estimate(steps, frozen['gigpo'])
            write_new(output / 'gigpo-audit.json', audit)
            phase = 'context_and_probability_audit'
            write_new(output / 'audit.json', {'context': audit_context(actor, steps), 'probability': parity(actor, steps)})
            advantages = audit['combined'] if args.advantage == 'gigpo' else audit['A_E']
            write_new(output / 'update-admission.json', {'batch_hash': digest(steps),
                'behavior_version': actor.behavior_version, 'no_automatic_replay': True,
                'apply_optimizer': args.mode == 'train'})
            phase = 'backward_update'
            capture = None
            if args.compare_gradients:
                initial_actor, initial_optimizer = actor.version(), state_sha(optimizer.state_dict())
                capture = GradientCapture(actor, steps)
                result_a = update(actor, optimizer, steps, audit['A_E'], gradient_observer=capture, apply_optimizer=False)
                capture.save(actor, output / 'gradient-A.pt')
                del capture
                gc.collect()
                if actor.version() != initial_actor or state_sha(optimizer.state_dict()) != initial_optimizer:
                    raise RuntimeError('gradient-only A modified initial Actor/Optimizer')
                write_new(output / 'A-result.json', {**result_a, 'initial_actor_optimizer_unchanged': True})
                capture = GradientCapture(actor, steps)
            training = update(actor, optimizer, steps, advantages, gradient_observer=capture) if args.mode == 'train' else {
                'status': 'capability_only', 'optimizer_step': False}
            if args.compare_gradients:
                capture.save(actor, output / 'gradient-B.pt')
                del capture
                capture = None
                comparison = compare(output / 'gradient-A.pt', output / 'gradient-B.pt', steps, audit['A_E'], audit['combined'])
                comparison.update(same_initial_actor_optimizer_separate_restores=False,
                    same_initial_actor_optimizer_hash_verified_no_intervening_update=True,
                    initial_actor_version=initial_actor, initial_optimizer_sha256=initial_optimizer)
                write_new(output / 'gradient-comparison.json', comparison)
            phase = 'checkpoint_save'
            saved = save(actor, optimizer, output / 'checkpoint', cursor={'batch_consumed': True,
                'batch_hash': digest(steps), 'batch_file_sha': file_sha(output / 'steps.jsonl'),
                'optimizer_step_executed': training['optimizer_step'], 'advantage': args.advantage,
                'rollout_seed': args.seed, 'next_rollout_round': round_id + 1})
            recovery = None
            if args.verify_recovery:
                phase = 'checkpoint_restore'
                reference = actor.score_step(steps[0]).cpu()
                optimizer_sha, rng_sha = state_sha(optimizer.state_dict()), state_sha(rng_state())
                del actor, optimizer
                gc.collect()
                torch.cuda.empty_cache()
                actor, optimizer, cursor = restore(output / 'checkpoint', model_path=args.model_path, device='cuda', dtype='bfloat16')
                recovery = {'optimizer_exact': optimizer_sha == state_sha(optimizer.state_dict()),
                    'rng_exact': rng_sha == state_sha(rng_state()), 'cursor_exact': cursor == saved['cursor'],
                    'actor_version_exact': actor.version() == saved['actor_version'],
                    'behavior_version_exact': actor.version('behavior') == saved['behavior_version'],
                    'first_step_logprobs_exact': torch.equal(reference, actor.score_step(steps[0]).cpu())}
                write_new(output / 'recovery.json', recovery)
                if not all(recovery.values()):
                    raise RuntimeError('checkpoint exact recovery failed')
            if args.mode == 'train':
                write_new(output / 'old-first-step-audit-after-update.json', parity(actor, steps[:1]))
            elapsed = time.monotonic() - begin
            generated = sum(len(s['generated_token_ids']) for s in steps)
            generation_seconds = sum(s['execution_cost']['generation_wall_seconds'] for s in steps)
            result = {'round': round_id, **training, 'episodes': len(episodes), 'decisions': len(steps),
                'reward_counts': {str(r): sum(e['reward'] == r for e in episodes) for r in (0., 1.)},
                'parse_failures': sum(s['actual_tool_arguments'] is None for s in steps),
                'tool_errors': sum(s['tool_output_evidence'][0]['status'] == 'tool_error' for s in steps),
                'tool_counts': {name: sum(s['actual_tool_arguments'] is not None and s['actual_tool_arguments']['name'] == name
                    for s in steps) for name in ('read_file', 'read_files', 'edit_function', 'run_tests', 'finish', 'list_files')},
                'changed_paths': sorted({path for s in steps for path in s['tool_output_evidence'][0]['changed_files']}),
                'underlying_read_operations': sum(
                    int(s['actual_tool_arguments']['name'] == 'read_file') + len(s['actual_tool_arguments']['arguments'].get('reads', []))
                    for s in steps if s['actual_tool_arguments'] is not None),
                'nonzero_advantage_steps': sum(a != 0 for a in advantages),
                'A_nonzero': sum(a != 0 for a in audit['A_E']), 'B_nonzero': sum(a != 0 for a in audit['combined']),
                'gpu': torch.cuda.get_device_name(), 'gpu_total_bytes': torch.cuda.get_device_properties(0).total_memory,
                'peak_allocated_bytes': torch.cuda.max_memory_allocated(), 'peak_reserved_bytes': torch.cuda.max_memory_reserved(),
                'host_peak_rss_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
                'generated_tokens': generated, 'generation_tokens_per_second': generated / generation_seconds,
                'elapsed_seconds': elapsed, 'estimated_round_compute_cost': elapsed / 3600 * args.hourly_cost,
                'budget': budget, 'gigpo_statistics': audit['statistics']}
            result['recovery'] = recovery
            for key in ('peak_allocated_bytes', 'peak_reserved_bytes'):
                result[key] = max(result[key], *(e.get(key, 0) for e in episodes))
            write_new(output / 'result.json', result)
            results.append(result)
            print(json.dumps(result), flush=True)
            if args.stop_after_update and training['optimizer_step']:
                break
        write_new(args.output / 'result.json', {'rounds': results, 'elapsed_seconds': time.monotonic() - started,
            'estimated_session_compute_cost': (time.monotonic() - started) / 3600 * args.hourly_cost})
    except Exception as exc:
        write_new(args.output / 'failure.json', {'type': type(exc).__name__, 'error': str(exc),
            'elapsed_seconds': time.monotonic() - started, 'no_automatic_replay': True,
            'phase': phase, 'traceback': traceback.format_exc(),
            'peak_allocated_bytes': torch.cuda.max_memory_allocated() if torch.cuda.is_initialized() else None,
            'peak_reserved_bytes': torch.cuda.max_memory_reserved() if torch.cuda.is_initialized() else None})
        raise
    finally:
        signal.alarm(0)


if __name__ == '__main__':
    main()

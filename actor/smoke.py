"""Bounded pretrained-model acceptance. CUDA/BF16 and CPU/FP32 are distinct results."""
from __future__ import annotations

import argparse
import gc
import json
import platform
import random
import time
from pathlib import Path

import numpy as np
import torch
import transformers
import peft

from .checkpoint import restore, save, state_sha, rng_state
from .rewards import grade
from .schema import append_step, digest, file_sha, write_new
from .train_step import episode_advantages, make_optimizer, update
from .transport import Actor

ROOT = Path(__file__).resolve().parents[1]


def parity(actor, steps):
    errors, current_errors, gaps = [], [], []
    for s in steps:
        actual = actor.score_step(s, policy='behavior')
        recorded = torch.tensor(s['behavior_token_logprobs'], device=actor.device)
        gaps.append((actual - recorded).detach().cpu())
        errors.append(gaps[-1].abs().max().item())
        current_errors.append((actor.score_step(s) - recorded).abs().max().item())
    tolerance = actor.config['bf16_logprob_parity_atol' if actor.base_identity['dtype'] == 'bfloat16'
                             else 'fp32_logprob_parity_atol']
    if max(errors, default=0) > tolerance:
        raise RuntimeError(f'cached-generation vs old teacher-force parity failed: {max(errors)} > {tolerance}')
    gap = torch.cat(gaps)
    if not torch.isfinite(gap).all():
        raise RuntimeError('nonfinite cached/teacher-force probability')
    return {'max_absolute_error': max(errors, default=0), 'tolerance': tolerance,
            'mean_absolute_error': gap.abs().mean().item(),
            'max_ratio_deviation': (gap.exp() - 1).abs().max().item(),
            'current_vs_recorded_max_absolute_error': max(current_errors, default=0),
            'scored_tokens': len(gap),
            'compares': 'actual sampled cached logprob vs frozen-old teacher force on exact token IDs'}


def collect(actor, stage, output, cached=None):
    steps, advantages, grading = [], [], []
    if stage == 'numerical':
        sampling = {**actor.config['sampling'], 'max_new_tokens': 4}
        start = time.monotonic()
        s = actor.generate([{'role': 'system', 'content': 'You write Python code.'},
            {'role': 'user', 'content': 'Write a function add(a, b) that returns a + b. Code only.'}],
            batch_id='numerical-1', episode_id='numerical-1-e1', task_id='numerical-fixture',
            step_id=0, environment_state_id=digest({'fixture': 'no-environment'}),
            seed=actor.config['seed'], sampling=sampling)
        s['execution_cost'] = {'generation_wall_seconds': time.monotonic() - start,
                               'input_tokens': len(s['prompt_token_ids']), 'output_tokens': len(s['generated_token_ids'])}
        append_step(output / 'steps.jsonl', s)
        steps, advantages = [s], [1.]
    else:
        tasks = json.loads((ROOT / 'actor/tasks.json').read_text())['tasks']
        pilot = actor.config['reward_pilot']
        if {t['task_id'] for t in tasks} != set(pilot['tasks']):
            raise ValueError('task manifest differs from frozen pilot roster')
        # All samples remain in one old-policy batch. No update during search.
        # Bound is preregistered before seeing outcomes: at most 16 functions.
        for round_index in range(pilot['max_rounds']):
            for task in tasks:
                for repeat in range(pilot['samples_per_task_per_round']):
                    index = len(steps)
                    begin = time.monotonic()
                    if cached and index < len(cached):
                        s = cached[index]
                        if s['task_id'] != task['task_id'] or s['behavior_version'] != actor.behavior_version or s['episode_id'] != f'reward-1-e{index:03d}':
                            raise ValueError('cached generation does not match frozen sampling schedule')
                        generated_seconds = s['execution_cost']['generation_wall_seconds']
                    else:
                        s = actor.generate([{'role': 'system', 'content': 'You write correct Python functions.'},
                            {'role': 'user', 'content': task['prompt']}], batch_id='reward-1',
                            episode_id=f'reward-1-e{index:03d}', task_id=task['task_id'], step_id=0,
                            environment_state_id=digest({'task': task['task_id'], 'task_sha': digest(task),
                                                         'environment': 'python-function-evaluator-v1'}),
                            seed=actor.config['seed'] + index,
                            budget_before={'max_new_tokens': actor.config['sampling']['max_new_tokens']})
                        generated_seconds = time.monotonic() - begin
                    begin = time.monotonic()
                    graded = grade(s['raw_assistant_text'], task)
                    s.update(terminal_reward=graded['reward'], reward_source=graded['evidence'],
                        execution_cost={'generation_wall_seconds': generated_seconds,
                            'grading_wall_seconds': time.monotonic() - begin,
                            'input_tokens': len(s['prompt_token_ids']), 'output_tokens': len(s['generated_token_ids'])})
                    append_step(output / 'steps.jsonl', s)
                    steps.append(s)
                    grading.append({'episode_id': s['episode_id'], 'round': round_index,
                        'repeat': repeat, 'task': task['task_id'], **graded})
                    if graded['status'] != 'graded':
                        write_new(output / 'grading.json', grading)
                        raise RuntimeError('grading infrastructure invalid; null reward, no update')
            advantages = episode_advantages(steps)
            if any(a != 0 for a in advantages):
                break
        write_new(output / 'grading.json', grading)
    return steps, advantages


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--stage', choices=['numerical', 'reward'], required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--model-path', type=Path)
    parser.add_argument('--device', choices=['cuda', 'cpu'], default='cuda')
    parser.add_argument('--cpu-real', action='store_true', help='Explicit real 1.5B CPU/FP32 acceptance, never GPU/BF16')
    parser.add_argument('--recover-from', type=Path, help='Reuse persisted generations from a failed reward run; never resample them')
    args = parser.parse_args()
    if args.device == 'cpu' and not args.cpu_real:
        parser.error('CPU execution of pretrained 1.5B requires --cpu-real; algorithm-only tests use actor.tests')
    if args.device == 'cuda' and not torch.cuda.is_available():
        raise SystemExit('CUDA unavailable. No GPU run created; run actor.tests and prepare a GPU host.')
    args.output.mkdir(parents=True, exist_ok=False)
    config = json.loads((ROOT / 'actor/config.json').read_text())
    cached = None
    if args.recover_from:
        if args.stage != 'reward' or not (args.recover_from / 'failure.json').exists():
            raise ValueError('recovery requires a failed reward run')
        if (args.recover_from / 'checkpoint').exists() or (args.recover_from / 'update-admission.json').exists():
            raise ValueError('optimizer update already admitted/uncertain; use checkpoint restore, never replay batch')
        previous = json.loads((args.recover_from / 'experiment.json').read_text())
        if previous['stage'] != 'reward':
            raise ValueError('only failed reward generation can be reused')
        if previous['code_sha256']['actor/tasks.json'] != file_sha(ROOT / 'actor/tasks.json'):
            raise ValueError('cannot change coding tasks/tests during recovery')
        old_config, new_config = dict(previous['config']), dict(config)
        # Explicitly calibrated CPU cache-vs-full-prefix roundoff threshold is
        # not the policy/sampling budget. Preserve and report the old failure.
        if args.device == 'cpu':
            old_config.pop('fp32_logprob_parity_atol')
            new_config.pop('fp32_logprob_parity_atol')
        if old_config != new_config or previous['device'] != args.device:
            raise ValueError('cannot change policy/budget while reusing generations')
        cached = [json.loads(line) for line in (args.recover_from / 'steps.jsonl').read_text().splitlines()]
    dtype = 'bfloat16' if args.device == 'cuda' else 'float32'
    random.seed(config['seed'])
    np.random.seed(config['seed'])
    torch.manual_seed(config['seed'])
    if args.device == 'cpu':
        torch.set_num_threads(4)
    else:
        torch.cuda.manual_seed_all(config['seed'])
        torch.cuda.reset_peak_memory_stats()
        torch.backends.cuda.matmul.allow_tf32 = False
    code_files = list((ROOT / 'actor').glob('*.py')) + [ROOT / 'actor/config.json', ROOT / 'actor/tasks.json']
    manifest = {'stage': args.stage, 'config': config, 'device': args.device, 'dtype': dtype,
        'scope': 'artificial-advantage parameter-update acceptance' if args.stage == 'numerical'
                 else 'single-turn real coding-test reward RL; not multi-step Coding Agent RL',
        'code_sha256': {str(p.relative_to(ROOT)): file_sha(p) for p in code_files},
        'python': platform.python_version(), 'platform': platform.platform(), 'torch': torch.__version__,
        'transformers': transformers.__version__, 'peft': peft.__version__,
        'cuda_version': torch.version.cuda, 'gpu': torch.cuda.get_device_name() if args.device == 'cuda' else None,
        'started_epoch': time.time(), 'num_cuda_devices_used': int(args.device == 'cuda')}
    if cached is not None:
        manifest['recovery'] = {'source': str(args.recover_from), 'reused_samples': len(cached),
            'source_steps_sha256': file_sha(args.recover_from / 'steps.jsonl'),
            'kind': 'regrade persisted tokens and continue original finite schedule; source unchanged',
            'previous_fp32_parity_atol': previous['config']['fp32_logprob_parity_atol'],
            'current_fp32_parity_atol': config['fp32_logprob_parity_atol'],
            'calibration_evidence': 'reports/actor-cispo-fp32-calibration.json'}
    write_new(args.output / 'experiment.json', manifest)
    started = time.monotonic()
    try:
        actor = Actor.load(config, model_path=args.model_path, device=args.device, dtype=dtype)
        trainable = sum(p.numel() for p in actor.model.parameters() if p.requires_grad)
        optimizer = make_optimizer(actor)
        steps, advantages = collect(actor, args.stage, args.output, cached=cached)
        alignment = parity(actor, steps)
        write_new(args.output / 'advantages.json', {'kind': 'artificial_unit_test' if args.stage == 'numerical'
            else 'task-group_centered_real_terminal_rewards', 'values': advantages,
            'episode_ids': [s['episode_id'] for s in steps], 'batch_hash': digest(steps)})
        before = actor.score_step(steps[0]).cpu().tolist()
        write_new(args.output / 'update-admission.json', {'batch_hash': digest(steps),
            'actor_version_before': actor.version(), 'behavior_version': actor.behavior_version,
            'status': 'optimizer_update_admitted_no_automatic_replay'})
        result = update(actor, optimizer, steps, advantages)
        after = actor.score_step(steps[0]).cpu().tolist()
        # Confirm the independent old snapshot can still reproduce sampled logs.
        parity_after = parity(actor, steps)
        checkpoint = args.output / 'checkpoint'
        saved = save(actor, optimizer, checkpoint, cursor={'stage': args.stage, 'batch_hash': digest(steps),
            'batch_file_sha': file_sha(args.output / 'steps.jsonl'), 'batch_consumed': True,
            'optimizer_step_executed': result['optimizer_step']})
        optimizer_sha = state_sha(optimizer.state_dict())
        saved_rng_sha = state_sha(rng_state())
        expected_rng_draws = [random.random(), float(np.random.random()), torch.rand(4).tolist(),
                              torch.rand(4, device=actor.device).cpu().tolist()]
        del actor, optimizer
        gc.collect()
        if args.device == 'cuda':
            torch.cuda.empty_cache()
        restored, resumed_optimizer, cursor = restore(checkpoint, model_path=args.model_path,
                                                      device=args.device, dtype=dtype)
        restored_rng_sha = state_sha(rng_state())
        actual_rng_draws = [random.random(), float(np.random.random()), torch.rand(4).tolist(),
                            torch.rand(4, device=restored.device).cpu().tolist()]
        recovery_checks = {'optimizer_state_sha256': optimizer_sha,
            'optimizer_state_exact': optimizer_sha == state_sha(resumed_optimizer.state_dict()),
            'rng_state_sha256': saved_rng_sha, 'rng_state_exact': saved_rng_sha == restored_rng_sha,
            'next_rng_draws_exact': expected_rng_draws == actual_rng_draws,
            'cursor_exact': cursor == saved['cursor'],
            'update_index_exact': restored.update_index == saved['update_index'],
            'behavior_version_exact': restored.version('behavior') == saved['behavior_version']}
        if not all(v for k, v in recovery_checks.items() if not k.endswith('sha256')):
            raise RuntimeError(f'training state recovery failed: {recovery_checks}')
        reloaded = restored.score_step(steps[0]).cpu().tolist()
        atol = config['bf16_logprob_parity_atol' if dtype == 'bfloat16' else 'fp32_logprob_parity_atol']
        if max(abs(a - b) for a, b in zip(after, reloaded)) > atol:
            raise RuntimeError('adapter reload logprob mismatch')
        if restored.version() != saved['actor_version'] or cursor['batch_file_sha'] != file_sha(args.output / 'steps.jsonl'):
            raise RuntimeError('reload version/cursor mismatch')
        result.update(stage=args.stage, device=args.device, dtype=dtype, scope=manifest['scope'],
            pretrained_model=True, trainable_parameters=trainable, behavior_logprob_parity=alignment,
            old_snapshot_parity_after_update=parity_after,
            first_action_logprobs_before=before, first_action_logprobs_after=after,
            first_action_logprobs_reloaded=reloaded, reload_verified=True,
            recovery_checks=recovery_checks,
            reload_logprob_max_absolute_error=max(abs(a - b) for a, b in zip(after, reloaded)),
            policy_logprob_max_change=max(abs(a - b) for a, b in zip(before, after)),
            actual_sample_count=len(steps), reward_counts={str(r): sum(s['terminal_reward'] == r for s in steps)
                for r in (0., 1.)} if args.stage == 'reward' else None,
            nonzero_advantage_steps=sum(a != 0 for a in advantages),
            elapsed_seconds=time.monotonic() - started,
            peak_cuda_allocated_gib=torch.cuda.max_memory_allocated() / 2**30 if args.device == 'cuda' else None,
            peak_cuda_reserved_gib=torch.cuda.max_memory_reserved() / 2**30 if args.device == 'cuda' else None,
            gpu_acceptance=args.device == 'cuda' and result['optimizer_step'],
            environment_reward_rl_update=args.stage == 'reward' and result['optimizer_step'],
            multistep_agent_rl_verified=False)
        write_new(args.output / 'result.json', result)
        print(json.dumps(result, indent=2))
    except Exception as exc:
        write_new(args.output / 'failure.json', {'error_type': type(exc).__name__, 'error': str(exc),
            'elapsed_seconds': time.monotonic() - started, 'gpu_acceptance': False})
        raise


if __name__ == '__main__':
    main()

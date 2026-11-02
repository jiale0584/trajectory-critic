"""Fixed 2x4 real-repository rollout batch, A/B gradients and one original CISPO B step."""
import argparse
import gc
import json
import random
import time
from pathlib import Path

import numpy as np
import torch

from .checkpoint import restore, rng_state, save, state_sha
from .gigpo import config as gigpo_config, estimate
from .gradient_compare import GradientCapture, compare
from .multistep import collect_episode, audit_context
from .repo_environment import ROOT, HARNESS, PUBLIC_HARNESS, RepositoryEnvironment
from .schema import digest, file_sha, write_new
from .smoke import parity
from .train_step import update


def release():
    gc.collect()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--freeze', type=Path, required=True)
    parser.add_argument('--model-path', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    frozen = json.loads(args.freeze.read_text())
    if (frozen['source_manifest_sha256'] != file_sha(ROOT / 'actor/repo_tasks.json')
        or frozen['executor_sha256'] != file_sha(ROOT / 'actor/repo_environment.py')
        or frozen['harness_sha256'] != file_sha(HARNESS)
        or frozen['public_harness_sha256'] != file_sha(PUBLIC_HARNESS)
        or frozen['gigpo'] != gigpo_config()):
        raise ValueError('environment/reward/GiGPO definition changed after freeze')
    checkpoint = ROOT / frozen['policy_checkpoint']
    if file_sha(checkpoint / 'manifest.json') != frozen['policy_checkpoint_manifest_sha256']:
        raise ValueError('collection Actor checkpoint changed')
    if frozen['budget'] != {'samples_per_task': 4, 'max_steps': 6, 'max_new_tokens': 256,
        'tool_timeout_seconds': 8, 'max_tool_output_chars': 6000, 'max_file_bytes': 1048576}:
        raise ValueError('only the preregistered fixed 2x4 budget is admitted')
    torch.set_num_threads(4)
    write_new(args.output / 'experiment.json', {'scope': 'real multifile on-policy GiGPO/CISPO with independent A/B gradients',
        'freeze': frozen, 'freeze_sha256': file_sha(args.freeze), 'config': json.loads((ROOT / 'actor/config.json').read_text()),
        'tasks': frozen['tasks'], 'arguments': {k: str(v) for k, v in vars(args).items()},
        'code_sha256': {p.name: file_sha(p) for p in (ROOT / 'actor').glob('*.py')},
        'started_epoch': time.time(), 'device': 'cpu', 'dtype': 'float32', 'paid_compute_cost': 0})
    started = time.monotonic()
    try:
        actor, optimizer, cursor = restore(checkpoint, model_path=args.model_path, device='cpu', dtype='float32')
        if not cursor.get('batch_consumed'):
            raise ValueError('collection must start after an already consumed checkpoint boundary')
        actor.snapshot_behavior()
        random.seed(frozen['rollout_seed'])
        np.random.seed(frozen['rollout_seed'])
        torch.manual_seed(frozen['rollout_seed'])
        before = save(actor, optimizer, args.output / 'before', cursor={'batch_consumed': False,
            'freeze_sha256': file_sha(args.freeze), 'gigpo': frozen['gigpo']})
        steps, episodes = [], []
        for task in frozen['tasks']:
            env = RepositoryEnvironment(task, args.output, frozen['frozen_tasks'][task['task_id']])
            env.budget = frozen['budget']
            for _ in range(4):
                index = len(episodes)
                decision_steps, episode = collect_episode(actor, task, args.output,
                    batch_id=args.output.name, episode_id=f'e{index:03d}',
                    seed=frozen['rollout_seed'] + index * 100, max_steps=6, max_tokens=256, environment=env)
                steps.extend(decision_steps)
                episodes.append(episode)
                write_new(args.output / f'episode-{index:03d}.json', episode)
        write_new(args.output / 'episodes.json', episodes)
        sampling_seconds = time.monotonic() - started
        audit = estimate(steps, frozen['gigpo'])
        write_new(args.output / 'gigpo-audit.json', audit)
        alignment, probabilities = audit_context(actor, steps), parity(actor, steps)
        write_new(args.output / 'audit.json', {'context': alignment, 'behavior_logprob_parity': probabilities})
        reference = actor.score_step(steps[0]).cpu()
        del actor, optimizer
        release()
        # A and B each restore the SAME pre-batch policy/optimizer/RNG boundary.
        actor, optimizer, _ = restore(args.output / 'before', model_path=args.model_path, device='cpu', dtype='float32')
        initial_optimizer_sha = state_sha(optimizer.state_dict())
        capture = GradientCapture(actor, steps)
        result_a = update(actor, optimizer, steps, audit['A_E'], gradient_observer=capture, apply_optimizer=False)
        capture.save(actor, args.output / 'gradient-A.pt')
        if initial_optimizer_sha != state_sha(optimizer.state_dict()) or actor.version() != before['actor_version']:
            raise RuntimeError('gradient-only A changed the initial policy/optimizer')
        write_new(args.output / 'A-result.json', {**result_a, 'optimizer_state_unchanged': True})
        del actor, optimizer, capture
        release()
        actor, optimizer, _ = restore(args.output / 'before', model_path=args.model_path, device='cpu', dtype='float32')
        if initial_optimizer_sha != state_sha(optimizer.state_dict()) or actor.version() != before['actor_version']:
            raise RuntimeError('B did not start from identical independent policy/optimizer state')
        capture = GradientCapture(actor, steps)
        write_new(args.output / 'update-admission.json', {'batch_hash': digest(steps),
            'behavior_version': actor.behavior_version, 'A_optimizer_step': False, 'no_automatic_replay': True})
        result_b = update(actor, optimizer, steps, audit['combined'], gradient_observer=capture)
        capture.save(actor, args.output / 'gradient-B.pt')
        after = actor.score_step(steps[0]).cpu()
        old_after = parity(actor, steps)
        saved = save(actor, optimizer, args.output / 'checkpoint', cursor={'batch_consumed': True,
            'batch_file_sha': file_sha(args.output / 'steps.jsonl'), 'batch_hash': digest(steps),
            'gigpo': frozen['gigpo'], 'optimizer_step_executed': result_b['optimizer_step']})
        opt_sha, rng_sha = state_sha(optimizer.state_dict()), state_sha(rng_state())
        del actor, optimizer, capture
        release()
        comparison = compare(args.output / 'gradient-A.pt', args.output / 'gradient-B.pt',
                             steps, audit['A_E'], audit['combined'])
        write_new(args.output / 'gradient-comparison.json', comparison)
        actor, optimizer, cursor = restore(args.output / 'checkpoint', model_path=args.model_path, device='cpu', dtype='float32')
        recovery = {'optimizer_exact': opt_sha == state_sha(optimizer.state_dict()),
            'rng_exact': rng_sha == state_sha(rng_state()), 'cursor_exact': cursor == saved['cursor'],
            'actor_version_exact': actor.version() == saved['actor_version'],
            'behavior_version_exact': actor.version('behavior') == saved['behavior_version'],
            'logprobs_exact': torch.equal(after, actor.score_step(steps[0]).cpu())}
        if not all(recovery.values()):
            raise RuntimeError(f'recovery failed: {recovery}')
        result = {**result_b, 'A': result_a, 'device': 'cpu', 'dtype': 'float32',
            'episodes': len(episodes), 'decisions': len(steps),
            'dispatches': sum(e['dispatches'] for e in episodes),
            'reward_counts': {str(r): sum(e['reward'] == r for e in episodes) for r in (0., 1.)},
            'context_audit': alignment, 'behavior_logprob_parity': probabilities,
            'old_snapshot_parity_after_update': old_after, 'recovery': recovery,
            'first_action_logprob_max_change': (after-reference).abs().max().item(),
            'gigpo_statistics': audit['statistics'], 'gradient_comparison': comparison,
            'independent_A_B_initial_optimizer_sha256': initial_optimizer_sha,
            'sampling_seconds': sampling_seconds, 'elapsed_seconds': time.monotonic()-started,
            'gradient_payload_sha256': {name: file_sha(args.output / name) for name in ('gradient-A.pt', 'gradient-B.pt')},
            'paid_compute_cost': 0, 'single_batch_mechanism_only': True}
        write_new(args.output / 'result.json', result)
        print(json.dumps({k: result[k] for k in ('status', 'episodes', 'decisions', 'reward_counts', 'gradient_comparison', 'elapsed_seconds')}, indent=2), flush=True)
    except Exception as exc:
        write_new(args.output / 'failure.json', {'type': type(exc).__name__, 'error': str(exc),
            'elapsed_seconds': time.monotonic()-started, 'no_automatic_replay': True})
        raise


if __name__ == '__main__':
    main()

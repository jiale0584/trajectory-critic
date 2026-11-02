"""Read-only diagnosis of a rejected on-policy batch using its true checkpoint.

No generation, reward recomputation, probability replacement, backward or update.
The output is evidence only and never admits a rejected batch for training.
"""
import argparse
import json
from pathlib import Path
import time

import torch

from actor.checkpoint import restore, rng_state, state_sha
from actor.multistep import audit_context
from actor.schema import file_sha, write_new


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--steps', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--model-path', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    started = time.monotonic()
    source_sha = file_sha(args.steps)
    checkpoint_sha = file_sha(args.checkpoint / 'manifest.json')
    actor, optimizer, cursor = restore(args.checkpoint, model_path=args.model_path,
                                       device='cuda', dtype='bfloat16')
    steps = [json.loads(line) for line in args.steps.open()]
    if not steps or any(s['behavior_version'] != actor.behavior_version for s in steps):
        raise ValueError('checkpoint is not the actual original behavior')
    before = (actor.version(), actor.version('behavior'), state_sha(optimizer.state_dict()), state_sha(rng_state()))
    context = audit_context(actor, steps)
    differences, rows, largest = [], [], []
    for step in steps:
        current = actor.score_step(step, policy='behavior').detach().cpu()
        recorded = torch.tensor(step['behavior_token_logprobs'], dtype=torch.float32)
        gap = current - recorded
        if not torch.isfinite(gap).all():
            raise ValueError('nonfinite difference')
        differences.append(gap)
        top = torch.topk(gap.abs(), min(3, len(gap))).indices.tolist()
        for index in top:
            largest.append({'episode_id': step['episode_id'], 'task_id': step['task_id'],
                'step_id': step['step_id'], 'generated_token_index': index,
                'token_id': step['generated_token_ids'][index],
                'token_text': actor.tokenizer.decode([step['generated_token_ids'][index]]),
                'actual_sampled_cached_logprob': recorded[index].item(),
                'diagnostic_teacher_force_logprob': current[index].item(),
                'difference': gap[index].item(),
                'prompt_tokens': len(step['prompt_token_ids']), 'generated_tokens': len(gap)})
        rows.append({'episode_id': step['episode_id'], 'step_id': step['step_id'],
            'task_id': step['task_id'], 'prompt_tokens': len(step['prompt_token_ids']),
            'generated_tokens': len(gap), 'max_absolute_error': gap.abs().max().item(),
            'mean_absolute_error': gap.abs().mean().item()})
    gap = torch.cat(differences)
    tolerance = actor.config['bf16_logprob_parity_atol']
    after = (actor.version(), actor.version('behavior'), state_sha(optimizer.state_dict()), state_sha(rng_state()))
    if before != after or file_sha(args.steps) != source_sha or file_sha(args.checkpoint / 'manifest.json') != checkpoint_sha:
        raise RuntimeError('read-only diagnostic changed source or restored state')
    result = {'scope': 'diagnostic only; original batch remains rejected; no corrected history probabilities',
        'source_steps_sha256': source_sha, 'checkpoint_manifest_sha256': checkpoint_sha,
        'behavior_version': actor.behavior_version, 'checkpoint_cursor': cursor,
        'model_identity': actor.base_identity, 'config': actor.config,
        'context_audit': context, 'episodes': len({s['episode_id'] for s in steps}),
        'decisions': len(steps), 'generated_tokens': len(gap),
        'max_absolute_error': gap.abs().max().item(), 'mean_absolute_error': gap.abs().mean().item(),
        'p99_absolute_error': torch.quantile(gap.abs(), .99).item(),
        'max_ratio_deviation': (gap.exp() - 1).abs().max().item(),
        'frozen_tolerance': tolerance, 'tokens_over_tolerance': int((gap.abs() > tolerance).sum()),
        'decisions_over_tolerance': sum(r['max_absolute_error'] > tolerance for r in rows),
        'largest_errors': sorted(largest, key=lambda r: abs(r['difference']), reverse=True)[:20],
        'per_decision': rows, 'actor_behavior_optimizer_rng_unchanged': True,
        'source_files_unchanged': True, 'new_samples': 0, 'optimizer_steps': 0,
        'elapsed_seconds': time.monotonic() - started}
    write_new(args.output, result)
    print(json.dumps({k: result[k] for k in ('episodes', 'decisions', 'generated_tokens',
        'max_absolute_error', 'mean_absolute_error', 'p99_absolute_error', 'tokens_over_tolerance',
        'decisions_over_tolerance', 'max_ratio_deviation', 'elapsed_seconds')}, indent=2))


if __name__ == '__main__':
    main()

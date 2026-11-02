"""One optimizer step per frozen on-policy batch, token-exact microbatch accumulation."""
import math
from collections import defaultdict

from .schema import digest, validate


def make_optimizer(actor):
    import torch
    actor._activate('default', training=False)
    config = actor.config
    return torch.optim.AdamW([p for p in actor.model.parameters() if p.requires_grad],
        lr=config['learning_rate'], betas=tuple(config['betas']), eps=config['adam_eps'],
        weight_decay=config['weight_decay'])


def episode_advantages(steps):
    """Conventional trajectory-level centered terminal reward (A baseline only).

    Each episode counts once, irrespective of its step/token length. This is
    deliberately not GiGPO; future step advantages enter the same update API.
    """
    episodes, groups = {}, defaultdict(list)
    for s in steps:
        validate(s)
        if s['terminal_reward'] is None or not s.get('reward_source'):
            raise ValueError('independent environment reward evidence required')
        identity = (s['task_group_id'], s['terminal_reward'])
        key = (s['batch_id'], s['episode_id'])
        if key in episodes and episodes[key] != identity:
            raise ValueError('inconsistent episode reward/group')
        episodes[key] = identity
    for key, (group, reward) in episodes.items():
        groups[(key[0], group)].append(reward)
    return [float(s['terminal_reward'] - sum(groups[(s['batch_id'], s['task_group_id'])]) /
                  len(groups[(s['batch_id'], s['task_group_id'])])) for s in steps]


def update(actor, optimizer, steps, advantages, *, gradient_observer=None, apply_optimizer=True,
            numeric_rule=None, training_masks=None):
    import torch
    from .cispo import cispo_loss
    from .transport import adapter_sha
    if numeric_rule is not None:
        return filtered_update(actor, optimizer, steps, advantages, numeric_rule,
            training_masks=training_masks, gradient_observer=gradient_observer,
            apply_optimizer=apply_optimizer)
    if len(steps) != len(advantages):
        raise ValueError('advantage/step alignment mismatch')
    if not steps:
        return {'status': 'skipped_no_generated_tokens', 'optimizer_step': False}
    if len({s['batch_id'] for s in steps}) != 1:
        raise ValueError('one on-policy batch at a time')
    for s in steps:
        validate(s)
        if s['behavior_version'] != actor.behavior_version or s['lora_sha256'] != adapter_sha(actor.model, 'behavior'):
            raise ValueError('stale/mismatched behavior snapshot')
        if s['base_weight_sha256'] != actor.base_identity['weight_sha256']:
            raise ValueError('foreign base model')
    valid_tokens = sum(sum(s['generated_token_mask']) for s in steps)
    targets = []
    for s, a in zip(steps, advantages):
        a = torch.as_tensor(a, dtype=torch.float32, device=actor.device)
        if a.ndim == 0:
            a = a.expand(len(s['generated_token_ids']))
        if a.shape != (len(s['generated_token_ids']),) or not torch.isfinite(a).all():
            raise ValueError('invalid per-step or per-token advantage')
        targets.append(a.detach())
    if valid_tokens == 0 or not any(torch.count_nonzero(a).item() for a in targets):
        # Do not let Adam momentum/weight decay manufacture a tie-batch update.
        optimizer.zero_grad(set_to_none=True)
        return {'status': 'skipped_no_generated_tokens' if not valid_tokens else 'skipped_zero_advantage',
                'optimizer_step': False, 'valid_tokens': valid_tokens,
                'actor_version': actor.version(), 'behavior_version': actor.behavior_version}
    old_sha = adapter_sha(actor.model, 'behavior')
    before = {n: p.detach().clone() for n, p in actor.model.named_parameters() if p.requires_grad}
    version_before = actor.version()
    immutable = digest([s['behavior_record_hash'] for s in steps])
    optimizer.zero_grad(set_to_none=True)
    losses, diagnostics = [], []
    # microbatch=one decision; accumulate SUM/token_count, never mean/num_steps.
    for index, (s, a) in enumerate(zip(steps, targets)):
        if not len(a) or not torch.count_nonzero(a):
            continue
        current = actor.score_step(s, differentiable=True)
        old = torch.tensor(s['behavior_token_logprobs'], device=actor.device)
        loss, info = cispo_loss(current, old, a, torch.ones_like(a, dtype=torch.bool),
            epsilon_low=actor.config['epsilon_low'], epsilon_high=actor.config['epsilon_high'],
            denominator=valid_tokens)
        loss.backward()
        if gradient_observer is not None:
            gradient_observer('step', index, actor)
        losses.append(loss.item())
        diagnostics.append(info)
    params = [p for p in actor.model.parameters() if p.requires_grad]
    if not all(p.grad is None or torch.isfinite(p.grad).all() for p in params):
        optimizer.zero_grad(set_to_none=True)
        raise ValueError('nonfinite gradient; optimizer not executed')
    if gradient_observer is not None:
        gradient_observer('final', None, actor)
    norm = torch.nn.utils.clip_grad_norm_(params, actor.config['max_grad_norm'] if apply_optimizer else float('inf'), error_if_nonfinite=True).item()
    if not apply_optimizer:
        if old_sha != adapter_sha(actor.model, 'behavior') or actor.version() != version_before:
            raise RuntimeError('gradient-only A changed policy weights')
        optimizer.zero_grad(set_to_none=True)
        return {'status': 'gradient_only', 'optimizer_step': False, 'valid_tokens': valid_tokens,
            'loss': sum(losses), 'microbatches': len(diagnostics), 'gradient_l2_before_clip': norm,
            'actor_version_before': version_before, 'actor_version_after': actor.version(),
            'behavior_version': actor.behavior_version, 'diagnostics': diagnostics}
    if norm == 0:
        optimizer.zero_grad(set_to_none=True)
        return {'status': 'skipped_zero_gradient', 'optimizer_step': False, 'valid_tokens': valid_tokens}
    optimizer.step()
    delta_squared, max_delta = 0., 0.
    for n, p in actor.model.named_parameters():
        if n in before:
            d = (p.detach() - before[n]).float()
            if not torch.isfinite(d).all():
                raise ValueError('nonfinite parameter after step')
            delta_squared += d.square().sum().item()
            max_delta = max(max_delta, d.abs().max().item())
    if max_delta == 0:
        raise RuntimeError('optimizer executed but no numerical LoRA change')
    actor.update_index += 1
    for s in steps:
        validate(s)
    if old_sha != adapter_sha(actor.model, 'behavior') or immutable != digest([s['behavior_record_hash'] for s in steps]):
        raise RuntimeError('behavior snapshot/data changed during update')
    optimizer.zero_grad(set_to_none=True)
    return {'status': 'updated', 'optimizer_step': True, 'valid_tokens': valid_tokens,
        'microbatches': len(diagnostics), 'normalization': 'sum_loss_over_all_generated_tokens_in_window',
        'loss': sum(losses), 'gradient_l2_before_clip': norm,
        'parameter_delta_l2': math.sqrt(delta_squared), 'parameter_delta_max': max_delta,
        'actor_version_before': version_before, 'actor_version_after': actor.version(),
        'behavior_version': actor.behavior_version, 'behavior_adapter_sha_unchanged': old_sha,
        'diagnostics': diagnostics}


def filtered_update(actor, optimizer, steps, advantages, rule, *, training_masks=None,
                    gradient_observer=None, apply_optimizer=True):
    """Accumulate isolated decision gradients, then divide by FINAL valid-token count.

    autograd.grad keeps a poisoned decision out of previously accepted gradients.
    Selection happens before CISPO weighting/loss; zero * NaN is never a mask.
    """
    import torch
    from .cispo import cispo_loss
    from .transport import adapter_sha
    from .numeric_filter import token_mask, summary, enforce, NumericPause
    if len(steps) != len(advantages) or (training_masks is not None and len(training_masks) != len(steps)):
        raise ValueError('training input alignment mismatch')
    if len({s['batch_id'] for s in steps}) > 1:
        raise ValueError('one on-policy batch at a time')
    actor._activate('default', training=False)
    params = [p for p in actor.model.parameters() if p.requires_grad]
    old_sha, version_before = adapter_sha(actor.model, 'behavior'), actor.version()
    before = [p.detach().clone() for p in params]
    immutable = [s['behavior_record_hash'] for s in steps]
    masks, paths, losses = [], [], []
    optimizer.zero_grad(set_to_none=True)
    try:
        for index, (s, advantage) in enumerate(zip(steps, advantages)):
            n = len(s['generated_token_ids'])
            mask = torch.ones(n, dtype=torch.bool, device=actor.device)
            if training_masks is not None:
                if len(training_masks[index]) != n:
                    raise ValueError('audit mask alignment mismatch')
                mask &= torch.tensor(training_masks[index], dtype=torch.bool, device=actor.device)
            try:
                validate(s)
            except (ValueError, KeyError, TypeError) as exc:
                mask.zero_()
                paths.append({'episode_id': s['episode_id'], 'step_id': s['step_id'],
                    'path': 'record_alignment_or_integrity', 'reason': str(exc)})
            if mask.any():
                if (s['behavior_version'] != actor.behavior_version or s['lora_sha256'] != old_sha or
                    s['base_weight_sha256'] != actor.base_identity['weight_sha256']):
                    raise ValueError('untrustworthy batch policy/base identity')
                a = torch.as_tensor(advantage, dtype=torch.float32, device=actor.device).detach()
                if a.ndim == 0:
                    a = a.expand(n)
                if a.shape != (n,):
                    mask.zero_()
                else:
                    current = actor.score_step(s, differentiable=True)
                    old = torch.tensor(s['behavior_token_logprobs'], device=actor.device)
                    good = token_mask(current, old, rule, a)
                    mask &= good if good is not None else torch.zeros_like(mask)
                    if mask.any() and torch.count_nonzero(a[mask]):
                        # SUM now, normalize all accepted gradients once below.
                        loss, info = cispo_loss(current, old, a, mask,
                            epsilon_low=actor.config['epsilon_low'], epsilon_high=actor.config['epsilon_high'])
                        loss = loss * int(mask.sum())
                        paths.append({'episode_id': s['episode_id'], 'step_id': s['step_id'],
                            'path': 'cispo_diagnostics', **info,
                            'current_logprob_min': current[mask].detach().min().item(),
                            'current_logprob_max': current[mask].detach().max().item(),
                            'old_logprob_min': old[mask].min().item(),
                            'old_logprob_max': old[mask].max().item()})
                        grads = torch.autograd.grad(loss, params, allow_unused=True)
                        if not torch.isfinite(loss) or any(g is not None and not torch.isfinite(g).all() for g in grads):
                            mask.zero_()
                            paths.append({'episode_id': s['episode_id'], 'step_id': s['step_id'],
                                'path': 'decision_loss_or_backward_nonfinite'})
                        else:
                            losses.append(loss.item())
                            for p, g in zip(params, grads):
                                if g is not None:
                                    if p.grad is None:
                                        p.grad = g.detach()
                                    else:
                                        p.grad.add_(g.detach())
                            if getattr(gradient_observer, 'capture_decisions', False):
                                gradient_observer('step', index, actor)
                        del loss, grads
                    # A zero-advantage decision has no backward to release its
                    # saved activations. Drop the graph before the next forward.
                    del current
            masks.append(mask.cpu().tolist())
            paths.append({'episode_id': s['episode_id'], 'step_id': s['step_id'],
                'path': 'optimizer_train', 'excluded_token_indices': (~mask).nonzero().flatten().tolist()})
        report = summary(steps, masks, paths)
        report.update(optimizer_step=False, loss=None, gradient_l2_before_clip=None,
                      rule=rule, actor_version_before=version_before)
        enforce(report, rule)
        count = report['valid_tokens_after']
        if count == 0:
            return dict(report, status='skipped_no_generated_tokens', valid_tokens=0)
        for p in params:
            if p.grad is not None:
                p.grad.div_(count)
        report['loss'] = sum(losses)/count
        if not all(p.grad is None or torch.isfinite(p.grad).all() for p in params):
            raise NumericPause(dict(report, status='paused_unisolatable_gradient'))
        if gradient_observer is not None:
            gradient_observer('final', None, actor)
        try:
            norm = torch.nn.utils.clip_grad_norm_(params,
                actor.config['max_grad_norm'] if apply_optimizer else float('inf'), error_if_nonfinite=True).item()
        except RuntimeError as exc:
            raise NumericPause(dict(report, status='paused_unisolatable_gradient_norm')) from exc
        report.update(valid_tokens=count, gradient_l2_before_clip=norm,
            normalization='sum_loss_over_final_valid_training_tokens', gradients_finite=True)
        if not apply_optimizer or norm == 0:
            return dict(report, status='gradient_only' if not apply_optimizer else 'skipped_zero_gradient')
        optimizer.step()
        report['optimizer_step'] = True
        if any(not torch.isfinite(p).all() for p in params):
            raise NumericPause(dict(report, status='paused_nonfinite_parameter_after_step'))
        if old_sha != adapter_sha(actor.model, 'behavior') or immutable != [s['behavior_record_hash'] for s in steps]:
            raise NumericPause(dict(report, status='paused_policy_or_evidence_mutation'))
        actor.update_index += 1
        delta = sum((p.detach()-b).float().square().sum().item() for p, b in zip(params, before))
        return dict(report, status='updated', parameter_delta_l2=math.sqrt(delta),
                    actor_version_after=actor.version(), behavior_version=actor.behavior_version)
    finally:
        optimizer.zero_grad(set_to_none=True)

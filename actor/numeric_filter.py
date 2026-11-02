"""v2.1 training-only exclusion. Never repair or replace sampled evidence."""
import torch

from .schema import validate, write_new

RULE = {'mode': 'isolate_v2.1', 'max_absolute_logprob_error': .1,
        'review_fraction': .02, 'pause_fraction': .20}


class NumericPause(RuntimeError):
    def __init__(self, report):
        self.report = report
        super().__init__('v2.1 numerical pause; training evidence retained')


def token_mask(current, old, rule, advantage=None):
    if current.shape != old.shape or current.ndim != 1:
        return None
    valid = torch.isfinite(current) & torch.isfinite(old)
    valid &= (current <= 1e-5) & (old <= 1e-5)
    valid &= (current - old).abs() <= rule['max_absolute_logprob_error']
    if advantage is not None:
        valid &= torch.isfinite(advantage)
    return valid.detach()


def summary(steps, masks, paths):
    counts = [len(s['generated_token_ids']) for s in steps]
    kept = [sum(m) for m in masks]
    total, valid = sum(counts), sum(kept)
    affected = {s['episode_id'] for s, n, k in zip(steps, counts, kept) if k < n}
    excluded = {s['episode_id'] for s, k in zip(steps, kept) if k == 0}
    retained = {s['episode_id'] for s, k in zip(steps, kept) if k > 0}
    fraction = (total-valid)/total if total else 0.
    return {'total_tokens': total, 'anomalous_tokens': total-valid,
        'anomaly_fraction': fraction, 'valid_tokens_before': total, 'valid_tokens_after': valid,
        'excluded_decisions': sum(n > 0 and k == 0 for n, k in zip(counts, kept)),
        'affected_episodes': len(affected), 'episodes_with_excluded_decisions': len(excluded),
        'excluded_episodes': len(excluded-retained), 'paths': paths,
        'concentration_review': fraction > RULE['review_fraction'],
        'per_decision': [{'episode_id': s['episode_id'], 'step_id': s['step_id'],
            'total_tokens': n, 'excluded_tokens': n-k} for s, n, k in zip(steps, counts, kept)]}


def enforce(report, rule):
    if report['anomaly_fraction'] >= rule['pause_fraction']:
        report.update(status='paused_large_scale_anomaly', optimizer_step=False)
        raise NumericPause(report)


def structurally_valid_indices(steps):
    indices = []
    for i, step in enumerate(steps):
        try:
            validate(step)
        except (ValueError, KeyError, TypeError):
            continue
        indices.append(i)
    return indices


def probability_audit(actor, steps, output, rule):
    masks, paths = [], []
    for s in steps:
        n = len(s['generated_token_ids'])
        mask = torch.ones(n, dtype=torch.bool)
        try:
            validate(s)
        except (ValueError, KeyError, TypeError) as exc:
            mask.zero_()
            paths.append({'episode_id': s['episode_id'], 'step_id': s['step_id'],
                'path': 'record_alignment_or_integrity', 'reason': str(exc), 'excluded_tokens': n})
        if mask.any():
            old = torch.tensor(s['behavior_token_logprobs'])
            for name, kwargs in [('behavior_eval', {'policy': 'behavior'}),
                                 ('current_train', {'differentiable': True})]:
                value = actor.score_step(s, **kwargs).detach().cpu()
                good = token_mask(value, old, rule)
                if good is None:
                    good = torch.zeros(n, dtype=torch.bool)
                mask &= good
                paths.append({'episode_id': s['episode_id'], 'step_id': s['step_id'],
                    'path': name, 'excluded_token_indices': (~good).nonzero().flatten().tolist(),
                    'excluded_tokens': int((~good).sum())})
        masks.append(mask.tolist())
    result = summary(steps, masks, paths)
    result.update(rule=rule, training_masks=masks, no_old_probability_replacement=True,
                  passed=result['anomaly_fraction'] < rule['pause_fraction'])
    write_new(output, result)
    enforce(result, rule)
    return result

"""V2 admission: retain .1 envelope, include the actual differentiable train path."""
import torch

from .schema import write_new


def probability_audit(actor, steps, output, rule):
    if rule.get('mode') == 'isolate_v2.1':
        from .numeric_filter import probability_audit as filtered_audit
        return filtered_audit(actor, steps, output, rule)
    rows, gaps = [], []
    tolerance = rule['max_absolute_logprob_error']
    if tolerance != actor.config['bf16_logprob_parity_atol']:
        raise ValueError('numerical admission not bound to Actor config')
    for step in steps:
        old = torch.tensor(step['behavior_token_logprobs'])
        behavior = actor.score_step(step, policy='behavior').detach().cpu()
        # Same mode/autograd/checkpoint forward used by update; no backward here.
        current = actor.score_step(step, differentiable=True).detach().cpu()
        for name, value in (('behavior_eval', behavior), ('current_train', current)):
            gap = value-old
            finite = bool(torch.isfinite(gap).all())
            gaps.append(gap)
            worst = gap.abs().argmax().item() if finite else None
            rows.append({'episode_id': step['episode_id'], 'step_id': step['step_id'], 'path': name,
                'finite': finite, 'max_absolute_error': gap.abs().max().item() if finite else None,
                'worst_generated_token_index': worst,
                'worst_signed_log_ratio': gap[worst].item() if finite else None})
    finite = all(r['finite'] for r in rows)
    joined = torch.cat(gaps)
    ratio = joined.double().exp()
    passed = finite and all(r['max_absolute_error'] <= tolerance for r in rows)
    result = {'passed': passed, 'rule': rule, 'paths_per_token': 2,
        'generated_tokens': sum(len(s['generated_token_ids']) for s in steps),
        'mean_absolute_error': joined.abs().mean().item() if finite else None,
        'max_absolute_error': joined.abs().max().item() if finite else None,
        'ratio_min': ratio.min().item() if finite else None, 'ratio_max': ratio.max().item() if finite else None,
        'cispo_upper_clip_fraction': (ratio > 1.2).double().mean().item() if finite else None,
        'rows': rows, 'no_old_probability_replacement': True}
    write_new(output, result)
    if not passed:
        raise RuntimeError('v2 sampled/behavior/train probability admission failed; evidence saved')
    return result

"""Token-mean CISPO, not the PPO min-surrogate. Old/advantage/weights detached."""
import math

import torch


def cispo_loss(log_probs, old_log_probs, advantages, mask, *, epsilon_low=1.,
               epsilon_high=.2, denominator=None):
    if not math.isfinite(epsilon_low) or not math.isfinite(epsilon_high) or epsilon_low < 0 or epsilon_high < 0:
        raise ValueError('invalid clip epsilon')
    if not (log_probs.shape == old_log_probs.shape == advantages.shape == mask.shape):
        raise ValueError('CISPO target-position shapes disagree')
    if not torch.all((mask == 0) | (mask == 1)):
        raise ValueError('mask must be binary')
    valid = mask.bool()
    current = log_probs[valid].float()
    old, adv = old_log_probs[valid].detach().float(), advantages[valid].detach().float()
    if not all(torch.isfinite(x).all() for x in (current, old, adv)):
        raise ValueError('nonfinite active probability/advantage')
    count = int(valid.sum())
    denom = count if denominator is None else denominator
    if not math.isfinite(denom) or denom < count:
        raise ValueError('denominator must cover all valid tokens in accumulation window')
    if count == 0:
        # Empty selection keeps a valid zero gradient; masked NaNs cannot leak.
        return current.sum() * 0., {'valid_tokens': 0, 'clip_fraction': 0., 'ratio_mean': None}
    with torch.no_grad():
        log_ratio = current.detach() - old
        # Clip in log-space to avoid overflow before clipping the IS weight.
        weight = log_ratio.clamp(max=math.log1p(epsilon_high)).exp()
        weight = weight.clamp(min=max(0., 1. - epsilon_low), max=1. + epsilon_high)
        clipped = (log_ratio > math.log1p(epsilon_high))
        if epsilon_low < 1:
            clipped |= log_ratio < math.log1p(-epsilon_low)
    loss = -(adv * weight * current).sum() / denom
    ratio_mean = log_ratio.double().exp().mean().item()
    return loss, {'valid_tokens': count, 'clip_fraction': clipped.float().mean().item(),
                  'ratio_mean': ratio_mean if math.isfinite(ratio_mean) else None,
                  'log_ratio_max': log_ratio.max().item(),
                  'weight_min': weight.min().item(), 'weight_max': weight.max().item()}

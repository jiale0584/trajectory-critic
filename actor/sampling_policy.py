"""Explicit likelihood of the declared temperature -> top-k -> top-p sampler.

Support selection is discrete/detached; gradients flow through the normalized
retained logits. Tokens outside the CURRENT support have -inf likelihood and
must be isolated by the existing numerical token filter before CISPO.
"""
import math

SEMANTICS = 'temperature_top_k_top_p_v1'


def validate_sampling(sampling):
    return (math.isfinite(sampling['temperature']) and sampling['temperature'] > 0
            and 0 < sampling['top_p'] <= 1 and type(sampling['top_k']) is int
            and sampling['top_k'] >= 0)


def selected_logprobs(logits, targets, *, temperature, top_k, top_p):
    import torch
    scores = logits.float() / temperature
    if top_k:
        boundary = torch.topk(scores.detach(), min(top_k, scores.shape[-1]), dim=-1).values[..., -1:]
        scores = scores.masked_fill(scores.detach() < boundary, -torch.inf)
    if top_p < 1:
        # Ascending form matches vLLM's probability-mass removal convention.
        sorted_scores, indices = torch.sort(scores.detach(), descending=False, dim=-1)
        remove = torch.softmax(sorted_scores, dim=-1).cumsum(dim=-1) <= (1 - top_p)
        remove[..., -1] = False
        mask = torch.zeros_like(remove).scatter(-1, indices, remove)
        scores = scores.masked_fill(mask, -torch.inf)
    return scores.gather(-1, targets[..., None]).squeeze(-1) - torch.logsumexp(scores, dim=-1)


def token_id(token):
    if not isinstance(token, str) or not token.startswith('token_id:'):
        raise ValueError('vLLM must return original token IDs; rendered text is inadmissible')
    return int(token.split(':', 1)[1])


def from_vllm_content(content, sampling):
    """Convert raw vLLM top-k model probabilities to actual sampling probabilities.

    vLLM's returned logprobs are unwarped model probabilities. Request at least
    top_k+1 entries so ties at the top-k boundary can be detected, never guessed.
    Full normalizer cancels when renormalizing retained raw logprobs.
    """
    k = sampling['top_k']
    if not k:
        raise ValueError('Finite recorded top-k required to reconstruct sampler likelihood')
    tokens, old, raw = [], [], []
    for item in content:
        tid = token_id(item['token'])
        candidates = {token_id(x['token']): x['logprob'] for x in item['top_logprobs']}
        candidates[tid] = item['logprob']
        ordered = sorted(candidates.items(), key=lambda x: (-x[1], x[0]))
        if len(ordered) < k + 1 or ordered[k-1][1] == ordered[-1][1]:
            raise ValueError('Insufficient top-k evidence or ambiguous top-k boundary tie')
        ids = [x[0] for x in ordered]
        if candidates[tid] < ordered[k-1][1]:
            raise ValueError('Sample outside declared top-k support')
        kept = [(i, p / sampling['temperature']) for i, p in ordered if p >= ordered[k-1][1]]
        maximum = max(p for _, p in kept)
        normalizer = sum(math.exp(p-maximum) for _, p in kept)
        cumulative, retained = 0., []
        for i, p in sorted(kept, key=lambda x: (x[1], x[0])):
            cumulative += math.exp(p-maximum) / normalizer
            if cumulative > 1 - sampling['top_p']:
                retained.append((i, p))
        if tid not in {i for i, _ in retained}:
            raise ValueError('Sample outside declared nucleus support')
        denominator = maximum + math.log(sum(math.exp(p-maximum) for _, p in retained))
        value = candidates[tid] / sampling['temperature'] - denominator
        if not math.isfinite(value):
            raise ValueError('Sample outside declared nucleus support')
        tokens.append(tid)
        old.append(value)
        raw.append(item['logprob'])
    return tokens, old, raw

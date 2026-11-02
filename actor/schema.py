"""Auditable per-decision JSONL: full target-position alignment, no retokenizing actions."""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path

SCHEMA = 'tc-actor-step-v1'
BASH_TOOL = {'type': 'function', 'function': {'name': 'bash',
    'description': 'Execute a bash command in the task sandbox.',
    'parameters': {'type': 'object', 'properties': {'command': {'type': 'string'}},
                   'required': ['command'], 'additionalProperties': False}}}


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                    separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def file_sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def write_new(path, value):
    with Path(path).open('x') as stream:
        stream.write(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
        stream.flush()
        os.fsync(stream.fileno())


def append_step(path, step):
    validate(step)
    with Path(path).open('a') as stream:
        stream.write(json.dumps(step, ensure_ascii=False, allow_nan=False) + '\n')
        stream.flush()
        os.fsync(stream.fileno())


def validate(s):
    if s.get('schema') != SCHEMA or s.get('origin') != 'actor_sampled':
        raise ValueError('Only actual samples from this Actor protocol are admitted')
    for key in ('batch_id', 'episode_id', 'task_id', 'task_group_id', 'actor_version',
                'behavior_version', 'tokenizer_sha', 'environment_state_id', 'context_hash'):
        if not isinstance(s.get(key), str) or not s[key]:
            raise ValueError(f'missing {key}')
    if type(s.get('step_id')) is not int or s['step_id'] < 0:
        raise ValueError('invalid step index')
    if s['actor_version'] != s['behavior_version']:
        raise ValueError('collection Actor must match behavior snapshot')
    p, g = s['prompt_token_ids'], s['generated_token_ids']
    if not p or any(type(x) is not int or x < 0 for x in p + g):
        raise ValueError('invalid/empty prompt token IDs')
    n = len(p) + len(g)
    if s['input_ids'] != p + g or s['attention_mask'] != [1] * n:
        raise ValueError('sequence/attention alignment mismatch')
    if s['generated_token_mask'] != [0] * len(p) + [1] * len(g):
        raise ValueError('prompt/tool/history cannot receive action gradient')
    if s['action_token_span'] != [len(p), n]:
        raise ValueError('action span mismatch')
    lp = s['behavior_token_logprobs']
    if len(lp) != len(g) or any(not math.isfinite(x) or x > 1e-5 for x in lp):
        raise ValueError('behavior logprob alignment/value mismatch')
    if s['behavior_record_hash'] != behavior_hash(s):
        raise ValueError('sampled tokens/old probabilities/policy identity changed')
    sampling = s['sampling']
    from .sampling_policy import SEMANTICS, validate_sampling
    if s.get('logprob_semantics') == SEMANTICS:
        if not validate_sampling(sampling):
            raise ValueError('invalid explicitly declared truncated sampling policy')
    elif not math.isfinite(sampling['temperature']) or sampling['temperature'] <= 0 or sampling['top_p'] != 1 or sampling['top_k'] != 0:
        raise ValueError('v1 requires positive temperature and full-support categorical sampling')
    if s['context_hash'] != digest({'messages': s['context_messages'], 'tools': s['tools'],
                                    'prompt_token_ids': p}):
        raise ValueError('visible context identity mismatch')
    if s['strict_state_anchor'] != digest({'environment': s['environment_state_id'],
        'prompt_ids': p, 'policy': s['behavior_version'], 'budget': s['budget_before']}):
        raise ValueError('state anchor/context/budget mismatch')
    if s['terminal_reward'] is not None and not math.isfinite(s['terminal_reward']):
        raise ValueError('invalid terminal reward')


def behavior_hash(s):
    # Fields immutable throughout optimizer updates and subsequent reward attachment.
    keys = ('batch_id', 'episode_id', 'task_id', 'task_group_id', 'step_id', 'actor_version',
            'behavior_version', 'model_id', 'model_revision', 'base_weight_sha256', 'lora_sha256',
            'tokenizer_sha', 'context_hash', 'environment_state_id', 'sampling', 'seed',
            'prompt_token_ids', 'generated_token_ids', 'behavior_token_logprobs')
    payload = {k: s[k] for k in keys}
    if 'logprob_semantics' in s:
        payload['logprob_semantics'] = s['logprob_semantics']
    return digest(payload)


def collate(steps, pad_token_id):
    """Masks/logprobs use *target token positions*, before the causal shift."""
    import torch
    if not steps:
        raise ValueError('empty batch')
    for s in steps:
        validate(s)
    width = max(len(s['input_ids']) for s in steps)
    ids, attn, mask, old = [], [], [], []
    for s in steps:
        p = len(s['prompt_token_ids'])
        padding = width - len(s['input_ids'])
        ids.append(s['input_ids'] + [pad_token_id] * padding)
        attn.append(s['attention_mask'] + [0] * padding)
        mask.append(s['generated_token_mask'] + [0] * padding)
        old.append([0.] * p + s['behavior_token_logprobs'] + [0.] * padding)
    return {'input_ids': torch.tensor(ids), 'attention_mask': torch.tensor(attn),
            'generated_token_mask': torch.tensor(mask, dtype=torch.bool),
            'old_log_probs': torch.tensor(old, dtype=torch.float32)}

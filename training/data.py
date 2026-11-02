"""The only model-input boundary. Never serialize a complete source row to a prompt."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VIEWS = ('state', 'first_action', 'prefix3', 'full_suffix')


def load_json(path):
    return json.loads(Path(path).read_text())


def load_rows(path):
    with Path(path).open() as f:
        return [json.loads(line) for line in f if line.strip()]


def dump(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')


def dump_rows(path, rows):
    with Path(path).open('w') as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + '\n')


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def clean_message(m):
    # No provider extra, response metadata, usage, timestamps, exit or evaluator fields.
    out = {'role': m['role'], 'content': m.get('content') or ''}
    if m.get('reasoning_content'):
        out['reasoning_content'] = m['reasoning_content']
    if m.get('tool_calls'):
        out['tool_calls'] = [
            {'name': c['function']['name'], 'arguments': c['function']['arguments']}
            for c in m['tool_calls']]
    # Tool call IDs are nonsemantic random identifiers; order aligns calls and results.
    return out


def visible(row, view):
    assert view in VIEWS
    context = [clean_message(m) for m in row['decision_context']]
    suffix = [m for m in row['suffix_messages'] if m['role'] in ('assistant', 'tool', 'user')]
    observed = []
    if view == 'first_action':
        observed = [clean_message(row['action'])]
    elif view == 'prefix3':
        # Cut immediately after the third assistant action, BEFORE its feedback.
        # If fewer than three actions exist, this view is unavailable, never backfill
        # with a terminal partial suffix (which would reveal early termination).
        indices = [i for i, m in enumerate(suffix) if m['role'] == 'assistant']
        if len(indices) < 3:
            return None
        observed = [clean_message(m) for m in suffix[:indices[2] + 1]]
    elif view == 'full_suffix':
        observed = [clean_message(m) for m in suffix]
    return {'budget_at_checkpoint': row['budget'], 'context': context,
            'observed_continuation': observed, 'prediction_point': view}


def sections(inp):
    anchor = [m for m in inp['context'] if m['role'] in ('system', 'user')]
    history = [m for m in inp['context'] if m['role'] not in ('system', 'user')]
    observed = inp['observed_continuation']
    # Keep the proposed/current action separate so history truncation never drops it.
    if observed and observed[-1]['role'] == 'assistant':
        history += observed[:-1]
        action = observed[-1:]
    else:
        history += observed
        action = []
    serialize = lambda x: json.dumps(x, ensure_ascii=False, sort_keys=True)
    return (
        'Estimate terminal task success under the recorded continuation policy and budget.\n'
        + 'Prediction point: ' + inp['prediction_point'] + '\n'
        + 'Initial continuation budget: ' + serialize(inp['budget_at_checkpoint']) + '\n'
        + 'Task and instructions:\n' + serialize(anchor),
        '\nAlready observed history (chronological):\n' + serialize(history),
        '\nProposed/latest action (no future feedback):\n' + serialize(action),
        '\nPredict success probability from available evidence.\n')


def encode(inp, tokenizer, config):
    parts = [tokenizer.encode(s, add_special_tokens=False) for s in sections(inp)]
    original = sum(map(len, parts))
    cap = config['max_length']
    marker = tokenizer.encode('\n[...omitted by token budget...]\n', add_special_tokens=False)

    def clip(ids, limit, head_fraction):
        if len(ids) <= limit:
            return ids
        n = max(0, limit - len(marker))
        h = int(n * head_fraction)
        t = n - h
        return ids[:h] + marker + (ids[-t:] if t else [])

    anchor = clip(parts[0], config['anchor_tokens'], 0.75)
    action = clip(parts[2], config['action_tokens'], 0.5)
    available = cap - len(anchor) - len(action) - len(parts[3])
    assert available > len(marker), 'invalid token budget'
    history = clip(parts[1], available, 0.2)
    ids = anchor + history + action + parts[3]
    assert len(ids) <= cap
    return {'input_ids': ids, 'attention_mask': [1] * len(ids),
            'original_tokens': original, 'kept_tokens': len(ids),
            'anchor_truncated': len(parts[0]) > len(anchor),
            'action_truncated': len(parts[2]) > len(action)}


def tokenizer_for(config):
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(config['model_name'], revision=config['revision'])


class CriticDataset:
    def __init__(self, rows, tokenizer, config):
        self.items = []
        for row in rows:
            encoded = encode(row['input'], tokenizer, config)
            self.items.append({k: encoded[k] for k in ('input_ids', 'attention_mask')} |
                              {'labels': float(row['label']), 'sample_weight': row['sample_weight']})

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        return self.items[i]


class Collator:
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer

    def __call__(self, items):
        import torch
        batch = self.tokenizer.pad(
            [{k: x[k] for k in ('input_ids', 'attention_mask')} for x in items],
            padding=True, pad_to_multiple_of=8, return_tensors='pt')
        batch['labels'] = torch.tensor([x['labels'] for x in items], dtype=torch.float32)
        batch['sample_weight'] = torch.tensor([x['sample_weight'] for x in items], dtype=torch.float32)
        return batch

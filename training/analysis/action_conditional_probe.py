"""Small fixed Q(s,a,b) probes on historical 855 continuations, not causal labels.

No hyperparameter search. Task/repository held-out splits are inherited unchanged.
Uses shared full-state features per pair, without action-dependent truncation.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re

import numpy as np

from actor.schema import file_sha, write_new
from training.metrics import evaluate, probabilities


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def features(row, action=True):
    inp = row['input']
    state = json.dumps(inp['context'], ensure_ascii=False, sort_keys=True)
    budget = inp['budget_at_checkpoint']
    shared = [np.log1p(len(state)), len(inp['context']),
        sum(m['role'] == 'tool' for m in inp['context']),
        float(budget.get('model_calls', 0)), float(budget.get('wall_seconds', 0)),
        float(budget.get('output_tokens', 0))]
    if not action:
        return shared
    calls = [c for m in inp['observed_continuation'] for c in m.get('tool_calls', [])]
    text = json.dumps(calls, ensure_ascii=False, sort_keys=True)
    hashed = np.zeros(128)
    for word in re.findall(r'[A-Za-z_][A-Za-z_0-9]+', text.lower()):
        h = int(hashlib.sha256(word.encode()).hexdigest()[:8], 16)
        hashed[h % len(hashed)] += 1
    hashed /= max(1., np.linalg.norm(hashed))
    return shared + [np.log1p(len(text)), len(calls)] + hashed.tolist()


def fit(train, pairs, action=True, pair_weight=0., feature_fn=None):
    feature_fn = feature_fn or features
    x = np.array([feature_fn(r, action) for r in train])
    mean, std = x.mean(0), x.std(0)
    std[std < 1e-6] = 1
    x = np.column_stack([np.ones(len(x)), (x-mean)/std])
    y = np.array([r['label'] for r in train])
    weights = np.array([r['sample_weight'] for r in train])
    weights /= weights.sum()
    index = {r['sample_id']: i for i, r in enumerate(train)}
    delta = np.array([x[index[p['chosen']]]-x[index[p['rejected']]] for p in pairs])
    beta = np.zeros(x.shape[1])
    for _ in range(600):
        gradient = x.T @ ((probabilities(x @ beta)-y)*weights)
        if pair_weight:
            gradient += pair_weight * delta.T @ (probabilities(delta @ beta)-1)/len(delta)
        reg = .02 * beta
        reg[0] = 0
        beta -= .03 * (gradient+reg)
    return {'mean': mean.tolist(), 'std': std.tolist(), 'beta': beta.tolist(),
            'action_conditioned': action, 'pair_weight': pair_weight}


def predict(model, examples, feature_fn=None):
    feature_fn = feature_fn or features
    x = np.array([feature_fn(r, model['action_conditioned']) for r in examples])
    x = np.column_stack([np.ones(len(x)), (x-model['mean'])/model['std']])
    return probabilities(x @ model['beta'])


def contribution(examples, scores):
    between, within = [], []
    for i, r in enumerate(examples):
        if r['label'] != 1:
            continue
        for j, other in enumerate(examples):
            if other['label'] != 0:
                continue
            credit = float(scores[i] > scores[j]) + .5*float(scores[i] == scores[j])
            (within if r['state_id'] == other['state_id'] else between).append(credit)
    return {'cross_state_positive_negative_comparisons': len(between),
            'cross_state_auc_descriptive': float(np.mean(between)) if between else None,
            'within_state_positive_negative_comparisons': len(within),
            'within_state_auc_descriptive': float(np.mean(within)) if within else None,
            'note': 'comparison counts are dependent; these AUC partitions are not causal variance fractions'}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    data = {s: rows(a.dataset / f'{s}.first_action.jsonl') for s in ('train', 'validation', 'test')}
    pairs = {s: rows(a.dataset / f'{s}.pairs.jsonl') for s in data}
    assert [len(data[s]) for s in data] == [543, 120, 192]
    assert [len(pairs[s]) for s in pairs] == [52, 21, 9]
    for left, right in (('train', 'validation'), ('train', 'test'), ('validation', 'test')):
        for key in ('task_id', 'repository', 'parent_run_id', 'state_id'):
            assert not {r[key] for r in data[left]} & {r[key] for r in data[right]}, key
    for split, ps in pairs.items():
        by_id = {r['sample_id']: r for r in data[split]}
        for pair in ps:
            c, r = by_id[pair['chosen']], by_id[pair['rejected']]
            assert c['input']['context'] == r['input']['context']
            assert c['input']['budget_at_checkpoint'] == r['input']['budget_at_checkpoint']
            assert features(c, False) == features(r, False)
    models = {'state_only': fit(data['train'], pairs['train'], False),
              'state_action_bce': fit(data['train'], pairs['train']),
              'state_action_bce_pair': fit(data['train'], pairs['train'], pair_weight=1.)}
    result = {'schema': 'tc-action-conditional-probe-v1', 'models': models,
        'inputs': {f.name: file_sha(f) for f in a.dataset.glob('*.first_action.jsonl')},
        'historical_observational_labels_not_causal': True,
        'fixed_hyperparameters': {'iterations': 600, 'lr': .03, 'l2': .02, 'pair_weight': 1., 'hash_dims': 128},
        'independence_limit': '82 candidate groups, 11 tasks; held-out validation/test each only two paired tasks; model RNG/revision/runtime not fully controlled historically; test already inspected in prior research',
        'evaluations': {}}
    for split in ('validation', 'test'):
        result['evaluations'][split] = {}
        for name, model in models.items():
            scores = predict(model, data[split])
            metrics = evaluate(data[split], scores, pairs[split])
            metrics['contribution_diagnostic'] = contribution(data[split], scores)
            result['evaluations'][split][name] = metrics
    write_new(a.output, result)
    print(json.dumps({s: {n: {'pairs': e['pairs'], 'pooled': e['pooled'],
        'contribution': e['contribution_diagnostic']} for n, e in values.items()}
        for s, values in result['evaluations'].items()}, indent=2))


if __name__ == '__main__':
    main()

"""Small semantic-free controls; posterior oracle is explicitly non-deployable."""
import argparse
import json

import numpy as np

from .data import ROOT, dump, load_json, load_rows
from .metrics import evaluate, probabilities


def features(row, posterior=False):
    inp = row['input']
    messages = inp['context'] + inp['observed_continuation']
    text = json.dumps(messages)
    budget = inp['budget_at_checkpoint']
    values = [np.log1p(len(text)), len(inp['context']), len(inp['observed_continuation']),
              sum(m['role'] == 'tool' for m in messages),
              sum(len(m.get('tool_calls', [])) for m in messages),
              float('diff --git' in text), float('apply_patch' in text),
              float('pytest' in text or 'go test' in text or 'npm test' in text),
              float(budget.get('model_calls', budget.get('remaining_calls', 0)) or 0)]
    if posterior:
        d = row['diagnostics_only']
        values += [float(d['final_patch_present']), float(d['final_calls'] or 0), float(d['termination'] == 'Submitted')]
    return values


def fit(train, posterior=False):
    x = np.asarray([features(r, posterior) for r in train])
    mean, std = x.mean(0), x.std(0)
    std[std < 1e-6] = 1
    x = np.column_stack([np.ones(len(x)), (x - mean) / std])
    y = np.array([r['label'] for r in train])
    weights = np.array([r['sample_weight'] for r in train])
    beta = np.zeros(x.shape[1])
    for _ in range(600):
        reg = 0.02 * beta
        reg[0] = 0
        beta -= 0.05 * (x.T @ ((probabilities(x @ beta) - y) * weights) / len(y) + reg)
    return {'mean': mean.tolist(), 'std': std.tolist(), 'beta': beta.tolist(), 'posterior': posterior}


def predict(model, rows):
    x = np.asarray([features(r, model['posterior']) for r in rows])
    x = np.column_stack([np.ones(len(x)), (x - model['mean']) / model['std']])
    return probabilities(x @ model['beta'])


def run(dataset, view, output):
    train = load_rows(dataset / f'train.{view}.jsonl')
    weight = np.array([r['sample_weight'] for r in train])
    prior = float(np.average([r['label'] for r in train], weights=weight))
    models = {'visible_shallow': fit(train), 'POSTERIOR_ORACLE_NOT_VALID_INPUT': fit(train, True)}
    report = {'view': view, 'train_task_weighted_prior': prior, 'models': models, 'evaluations': {}}
    for split in ('validation', 'test'):
        rows = load_rows(dataset / f'{split}.{view}.jsonl')
        pairs = load_rows(dataset / f'{split}.pairs.jsonl')
        report['evaluations'][split] = {'constant_prior': evaluate(rows, [prior] * len(rows), pairs)}
        for name, model in models.items():
            report['evaluations'][split][name] = evaluate(rows, predict(model, rows), pairs)
    dump(output, report)
    print(output)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--dataset', required=True, type=__import__('pathlib').Path)
    p.add_argument('--view', default='first_action')
    p.add_argument('--output', default='reports/training-baselines.json')
    a = p.parse_args()
    run(a.dataset, a.view, a.output)

"""Fixed train/dev/test small Q probes. Operator tokens, no source-kind features.

Selection is written before loading test outcomes. Immediate repair pretraining is
explicitly separate from actual fixed-policy terminal value supervision.
"""
import argparse
import ast
from collections import defaultdict
import hashlib
import io
import itertools
import json
from pathlib import Path
import tokenize

import numpy as np

from actor.schema import file_sha, write_new
from training.metrics import binary_metrics
from .action_conditional_probe import features, fit, predict


def action_content(row):
    calls = [c for m in row['input']['observed_continuation'] for c in m.get('tool_calls', [])]
    assert len(calls) == 1
    args = calls[0]['function']['arguments']
    args = json.loads(args) if isinstance(args, str) else args
    return args['content']


def operator_features(row, action=True):
    shared = features(row, False)
    if not action:
        return shared
    content = action_content(row)
    hashed = np.zeros(128)
    try:
        tokens = tokenize.generate_tokens(io.StringIO(content).readline)
        for token in tokens:
            if token.type not in (tokenize.NAME, tokenize.OP, tokenize.NUMBER, tokenize.STRING):
                continue
            text = f'{token.type}:{token.string}'
            h = int(hashlib.sha256(text.encode()).hexdigest()[:8], 16)
            hashed[h % 128] += 1
    except (tokenize.TokenError, IndentationError):
        pass
    hashed /= max(1., np.linalg.norm(hashed))
    return shared + [np.log1p(len(content))] + hashed.tolist()


def length_features(row, action=True):
    return features(row, False) + ([np.log1p(len(action_content(row)))] if action else [])


def example(state, candidate, label, sample_id):
    budget = state['anchor']['budget']
    return {'sample_id': sample_id, 'state_id': state['id'], 'task_id': state['task_id'],
        'action_id': candidate['action_sha256'], 'label': label, 'sample_weight': 1.,
        'input': {'context': state['anchor']['visible']['messages'],
            'budget_at_checkpoint': {'model_calls': budget['decisions_remaining'],
                'wall_seconds': budget['episode_wall_seconds_remaining'],
                'output_tokens': budget['episode_generated_tokens_remaining']},
            'observed_continuation': [{'role': 'assistant', 'content': '', 'tool_calls': [{'function': {
                'name': candidate['action']['name'], 'arguments': json.dumps(candidate['action']['arguments'], sort_keys=True)}}]}]}}


def from_results(controls, document, split):
    states = {s['id']: s for s in controls['states'] if s['research_split'] == split}
    examples = []
    for r in document['results']:
        assert r['state_id'] in states and r['research_split'] == split
        s = states[r['state_id']]
        assert r['initial_anchor_sha256'] == s['anchor_sha256']
        c = next(c for c in s['candidates'] if c['action_sha256'] == r['action_sha256'])
        examples.append(example(s, c, r['reward'], f"{s['id']}:{c['action_sha256']}:{r['seed']}"))
    return examples


def ranking(examples, scores):
    grouped = defaultdict(dict)
    for r, score in zip(examples, scores):
        grouped[r['state_id']].setdefault(r['action_id'], {'rows': [], 'score': float(score), 'example': r})['rows'].append(r['label'])
    rows = []
    ties = 0
    for state, actions in grouped.items():
        for a, b in itertools.combinations(actions.values(), 2):
            delta = float(np.mean(a['rows'])-np.mean(b['rows']))
            if delta == 0:
                ties += 1
                continue
            margin = (a['score']-b['score']) * np.sign(delta)
            rows.append({'state_id': state, 'task_id': a['example']['task_id'],
                'action_a': a['example']['action_id'], 'action_b': b['example']['action_id'],
                'empirical_return_difference': delta, 'signed_score_margin': float(margin),
                'equal_code_length': len(action_content(a['example'])) == len(action_content(b['example'])),
                'credit': .5 if abs(margin) <= 1e-8 else float(margin > 0)})
    def acc(selected):
        return float(np.mean([r['credit'] for r in selected])) if selected else None
    return {'states': len(grouped), 'available_non_tied_action_pairs': len(rows),
        'empirical_tied_pairs': ties, 'accuracy': acc(rows), 'rows': rows,
        'equal_length_accuracy': acc([r for r in rows if r['equal_code_length']]),
        'independence_note': 'action pairs share states; repeat seeds and pairs are not independent tasks'}


def training_pairs(examples):
    by_state = defaultdict(dict)
    for r in examples:
        by_state[r['state_id']].setdefault(r['action_id'], []).append(r)
    result = []
    for state, actions in by_state.items():
        for a, b in itertools.combinations(actions.values(), 2):
            ma, mb = np.mean([r['label'] for r in a]), np.mean([r['label'] for r in b])
            if ma == mb:
                continue
            good, bad = (a[0], b[0]) if ma > mb else (b[0], a[0])
            result.append({'state_id': state, 'task_id': good['task_id'],
                           'chosen': good['sample_id'], 'rejected': bad['sample_id']})
    return result


def assess(model, rows, feature_fn):
    scores = predict(model, rows, feature_fn=feature_fn)
    return {'pooled_auxiliary': binary_metrics([r['label'] for r in rows], np.round(scores, 8)),
            'ranking': ranking(rows, scores), 'predictions': {r['sample_id']: float(s) for r,s in zip(rows,scores)}}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--split-results', type=Path)
    p.add_argument('--split-output', type=Path)
    p.add_argument('--controls', type=Path)
    p.add_argument('--train', type=Path)
    p.add_argument('--dev', type=Path)
    p.add_argument('--test', type=Path)
    p.add_argument('--selection', type=Path)
    p.add_argument('--output', type=Path)
    a = p.parse_args()
    if a.split_results:
        if not a.split_output:
            p.error('--split-results requires --split-output')
        source = json.loads(a.split_results.read_text())
        assert source['completed'] and source['continuations'] == 24
        a.split_output.mkdir(parents=True, exist_ok=False)
        counts = {}
        for split in ('train','dev','test'):
            members = [r for r in source['results'] if r['research_split'] == split]
            counts[split] = len(members)
            write_new(a.split_output/f'{split}.json',{'completed':True,'results':members,
                'continuations':len(members),'source_sha256':file_sha(a.split_results)})
        assert counts == {'train':12,'dev':6,'test':6}
        print(json.dumps({'split_counts_only':counts,'test_labels_not_printed':True}))
        return
    if not all((a.controls,a.train,a.dev,a.test,a.selection,a.output)):
        p.error('evaluation requires --controls --train --dev --test --selection --output')
    controls = json.loads(a.controls.read_text())
    train = from_results(controls, json.loads(a.train.read_text()), 'train')
    dev = from_results(controls, json.loads(a.dev.read_text()), 'dev')
    pairs = training_pairs(train)
    definitions = [('state_only', False, 0., operator_features),
        ('action_length_only', True, 0., length_features),
        ('state_action_bce', True, 0., operator_features), ('state_action_bce_pair', True, 1., operator_features)]
    models, dev_results = {}, {}
    for name, use_action, weight, feature_fn in definitions:
        models[name] = fit(train, pairs, use_action, weight if pairs else 0., feature_fn=feature_fn)
        dev_results[name] = assess(models[name], dev, feature_fn)
    candidates = ['state_action_bce', 'state_action_bce_pair']
    selected = max(candidates, key=lambda n: (dev_results[n]['ranking']['accuracy']
        if dev_results[n]['ranking']['accuracy'] is not None else -1.,
        -dev_results[n]['pooled_auxiliary']['brier'], -candidates.index(n)))
    selection = {'schema': 'tc-unrepaired-q-selection-v1', 'selected': selected, 'models': models,
        'endpoint': 'terminal_7b_continuation_Q',
        'dev': dev_results, 'test_outcomes_loaded': False, 'controls_sha256': file_sha(a.controls),
        'train_sha256': file_sha(a.train), 'dev_sha256': file_sha(a.dev),
        'feature_version': 'python-name-operator-number-string-hash128-v2', 'critic_weight_lambda': 1.,
        'selection_rule': 'dev action ranking; then dev Brier; then fixed model order',
        'test_candidates_or_rewards_used_in_training': False}
    write_new(a.selection, selection)
    # Only after immutable model selection is saved do we load the reserved test.
    test = from_results(controls, json.loads(a.test.read_text()), 'test')
    tests = {name: assess(models[name], test, feature_fn) for name,_,_,feature_fn in definitions}
    write_new(a.output, {'selection_sha256': file_sha(a.selection), 'selected': selected,
        'train_rows': len(train), 'dev_rows': len(dev), 'test_rows': len(test),
        'training_non_tied_action_pairs': len(pairs), 'dev': dev_results, 'test': tests,
        'independence': 'two training tasks, one dev task, one test task; held-out task is previously inspected historically; new terminal labels reserved; one state per task, two repeats per action; not population significance'})
    print(json.dumps({'selected': selected, 'dev': {k:v['ranking'] for k,v in dev_results.items()},
                      'test': {k:v['ranking'] for k,v in tests.items()}}, indent=2))


if __name__ == '__main__':
    main()

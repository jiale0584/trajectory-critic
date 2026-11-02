"""Evaluate conditional signal and leave-one-task-out small Critic on actual controls.

Repeat seeds remain nested in one state/action. No iid repeat confidence claims.
"""
import argparse
from collections import defaultdict
import itertools
import json
import math
from pathlib import Path

import numpy as np

from actor.schema import digest, file_sha, write_new
from training.metrics import binary_metrics
from .action_conditional_probe import contribution, fit, predict


def exact_binomial_interval(k, n):
    """Clopper-Pearson interval for conditional seed repetitions, not task transfer."""
    def solve(tail, increasing):
        low, high = 0., 1.
        for _ in range(60):
            mid = (low+high)/2
            value = sum(math.comb(n, j)*mid**j*(1-mid)**(n-j) for j in tail)
            if (value < .025) == increasing:
                low = mid
            else:
                high = mid
        return (low+high)/2
    return [solve(range(k, n+1), True) if k else 0.,
            solve(range(k+1), False) if k < n else 1.]


def auxiliary_intervals(examples, predictions):
    tasks = sorted({r['task_id'] for r in examples})
    rng = np.random.default_rng(20311005)
    collected = defaultdict(list)
    for _ in range(1000):
        ids = [i for task in rng.choice(tasks, len(tasks), replace=True)
               for i, row in enumerate(examples) if row['task_id'] == task]
        values = binary_metrics([examples[i]['label'] for i in ids],
                                [round(predictions[examples[i]['sample_id']], 8) for i in ids])
        for key in ('auroc', 'average_precision', 'brier', 'ece_10'):
            if values[key] is not None:
                collected[key].append(values[key])
    return {key: {'interval_95': list(map(float, np.percentile(values, [2.5, 97.5]))),
                  'defined_bootstrap_replicates': len(values)} for key, values in collected.items()}


def dataset(controls, results):
    by_action = {(s['id'], c['action_sha256']): (s, c) for s in controls['states'] for c in s['candidates']}
    examples = []
    counts = defaultdict(list)
    for result in results:
        s, c = by_action[result['state_id'], result['action_sha256']]
        assert result['initial_anchor_sha256'] == s['anchor_sha256']
        assert result['actor_version'] == controls['actor_version']
        assert result['reward'] in (0., 1.)
        budget = s['anchor']['budget']
        example = {'sample_id': f"{s['id']}:{c['action_sha256']}:{result['seed']}",
            'task_id': s['task_id'], 'state_id': s['id'], 'action_id': c['action_sha256'],
            'label': result['reward'], 'sample_weight': 1.,
            'input': {'context': s['anchor']['visible']['messages'],
                'budget_at_checkpoint': {'model_calls': budget['decisions_remaining'],
                    'wall_seconds': budget['episode_wall_seconds_remaining'],
                    'output_tokens': budget['episode_generated_tokens_remaining']},
                'observed_continuation': [{'role': 'assistant', 'content': '', 'tool_calls': [
                    {'function': {'name': c['action']['name'],
                                  'arguments': json.dumps(c['action']['arguments'], sort_keys=True)}}]}]}}
        examples.append(example)
        counts[s['id'], c['action_sha256']].append(result)
    states = []
    for s in controls['states']:
        branches = [counts[s['id'], c['action_sha256']] for c in s['candidates']]
        assert all(len(b) == len(controls['continuation_seeds']) for b in branches)
        assert all({r['seed'] for r in b} == set(controls['continuation_seeds']) for b in branches)
        means = [float(np.mean([r['reward'] for r in b])) for b in branches]
        by_seed = [{r['seed']: r['reward'] for r in b} for b in branches]
        paired = [by_seed[1][seed]-by_seed[0][seed] for seed in controls['continuation_seeds']]
        # Exact sign flips of paired differences are a descriptive small-n test.
        permutations = [abs(np.mean(np.array(paired)*signs)) for signs in itertools.product((-1, 1), repeat=len(paired))]
        states.append({'state_id': s['id'], 'task_id': s['task_id'],
            'action_ids': [c['action_sha256'] for c in s['candidates']],
            'action_successes': [sum(r['reward'] for r in b) for b in branches],
            'action_denominators': [len(b) for b in branches], 'empirical_Q': means,
            'conditional_seed_binomial_95': [exact_binomial_interval(int(sum(r['reward'] for r in b)), len(b))
                                             for b in branches],
            'delta_Q_a1_minus_a0': means[1]-means[0], 'paired_seed_reward_differences': paired,
            'paired_sign_flip_two_sided_p_descriptive': float(np.mean(np.array(permutations) >= abs(np.mean(paired))-1e-12)),
            'within_action_return_variances': [float(np.var([r['reward'] for r in b])) for b in branches],
            'controlled_centered_returns_nonzero': int(sum(r['reward'] != np.mean(means) for b in branches for r in b)),
            'on_policy_GiGPO_training_tokens': 0})
    return examples, states


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--controls', type=Path, required=True)
    p.add_argument('--results', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    controls, raw = json.loads(a.controls.read_text()), json.loads(a.results.read_text())
    assert raw['completed'] and raw['continuations'] == controls['max_continuations']
    examples, states = dataset(controls, raw['results'])
    pairs = []
    for state in states:
        if state['delta_Q_a1_minus_a0'] == 0:
            continue
        winner = state['action_ids'][int(state['delta_Q_a1_minus_a0'] > 0)]
        first = next(r for r in examples if r['state_id'] == state['state_id'] and r['action_id'] == winner)
        other = next(r for r in examples if r['state_id'] == state['state_id'] and r['action_id'] != winner)
        pairs.append({'state_id': state['state_id'], 'task_id': state['task_id'],
                      'chosen': first['sample_id'], 'rejected': other['sample_id']})
    tasks = sorted({r['task_id'] for r in examples})
    evaluations = {}
    for name, use_action, pair_weight in [('state_only', False, 0.), ('state_action_bce', True, 0.),
                                          ('state_action_bce_pair', True, 1.)]:
        predictions, folds, ranked = {}, [], []
        for task in tasks:
            train = [r for r in examples if r['task_id'] != task]
            test = [r for r in examples if r['task_id'] == task]
            train_pairs = [p for p in pairs if p['task_id'] != task]
            model = fit(train, train_pairs, use_action, pair_weight if train_pairs else 0.)
            scores = predict(model, test)
            predictions.update({r['sample_id']: float(score) for r, score in zip(test, scores)})
            folds.append({'held_out_task': task, 'train_tasks': sorted({r['task_id'] for r in train}),
                          'train_repeat_rows': len(train), 'test_repeat_rows': len(test),
                          'train_contrast_states': len(train_pairs), 'model': model})
        for pair in pairs:
            margin = predictions[pair['chosen']]-predictions[pair['rejected']]
            ranked.append({'state_id': pair['state_id'], 'task_id': pair['task_id'], 'margin': margin,
                           'credit': .5 if abs(margin) <= 1e-8 else 1. if margin > 0 else 0.})
        rng = np.random.default_rng(20311004)
        scores_by_task = [[r['credit'] for r in ranked if r['task_id'] == task] for task in tasks]
        nonempty = [v for v in scores_by_task if v]
        bootstrap = [np.mean([v for i in rng.choice(len(nonempty), len(nonempty), replace=True) for v in nonempty[i]])
                     for _ in range(1000)] if nonempty else []
        auxiliary_scores = [round(predictions[r['sample_id']], 8) for r in examples]
        evaluations[name] = {'pooled_auxiliary': binary_metrics([r['label'] for r in examples],
            auxiliary_scores), 'held_out_task_folds': folds,
            'contribution_diagnostic': contribution(examples, auxiliary_scores),
            'auxiliary_task_cluster_95_descriptive': auxiliary_intervals(examples, predictions),
            'same_state_pairs': {'available_states': len(states), 'non_tied_empirical_value_states': len(pairs),
                'empirical_tied_states': len(states)-len(pairs), 'rows': ranked,
                'accuracy': float(np.mean([r['credit'] for r in ranked])) if ranked else None,
                'task_cluster_bootstrap_95_descriptive': list(map(float, np.percentile(bootstrap, [2.5, 97.5]))) if bootstrap else None},
            'predictions': predictions}
    result = {'schema': 'tc-controlled-action-probe-v1', 'states': states, 'evaluations': evaluations,
        'controls_sha256': file_sha(a.controls), 'results_sha256': file_sha(a.results),
        'continuations': len(examples), 'tasks': tasks, 'on_policy_training_tokens': 0,
        'probability_margin_numeric_tie_tolerance': 1e-8,
        'auxiliary_probability_rounding_decimals': 8,
        'limitations': ['three paired seeds per fixed state/action; empirical Q not known expected Q',
            'leave-one-task-out predictions reuse training tasks across folds; folds are not independent experiments',
            'all four source tasks belong to boltons; task-held-out, not repository-held-out',
            'non-tied empirical states form a conditional ranking denominator; all tied states retained above',
            'historical action interventions must never enter fresh on-policy CISPO batches']}
    write_new(a.output, result)
    print(json.dumps({'states': states, 'ranking': {n: v['same_state_pairs'] for n, v in evaluations.items()}}, indent=2))


if __name__ == '__main__':
    main()

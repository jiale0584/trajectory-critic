"""Probability metrics with task-cluster uncertainty, not iid trajectory intervals."""
from collections import defaultdict

import numpy as np


def probabilities(logits):
    x = np.clip(np.asarray(logits, dtype=float).reshape(-1), -40, 40)
    return 1 / (1 + np.exp(-x))


def binary_metrics(y, p):
    y, p = np.asarray(y, dtype=float), np.asarray(p, dtype=float)
    p = np.clip(p, 1e-7, 1 - 1e-7)
    pos, neg = p[y == 1], p[y == 0]
    auc = float(((pos[:, None] > neg).sum() + 0.5 * (pos[:, None] == neg).sum()) / (len(pos) * len(neg))) if len(pos) and len(neg) else None
    # Threshold-grouped AP handles tied constant predictions without order artifacts.
    ap, previous = 0.0, 0
    if len(pos):
        for threshold in sorted(set(p), reverse=True):
            mask = p >= threshold
            tp = y[mask].sum()
            ap += (tp - previous) / len(pos) * tp / mask.sum()
            previous = tp
    ece = 0.0
    bins = np.minimum((p * 10).astype(int), 9)
    for bin_id in range(10):
        mask = bins == bin_id
        if mask.any():
            ece += mask.mean() * abs(y[mask].mean() - p[mask].mean())
    return {'n': len(y), 'positives': int(y.sum()), 'brier': float(np.mean((p - y) ** 2)),
            'log_loss': float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))),
            'accuracy_at_0.5': float(np.mean((p >= 0.5) == y)), 'auroc': auc,
            'average_precision': float(ap) if len(pos) else None, 'ece_10': float(ece)}


def evaluate(rows, predictions, pairs, seed=20261021):
    assert len(rows) == len(predictions)
    by_task = defaultdict(list)
    scores = {}
    for i, row in enumerate(rows):
        by_task[row['task_id']].append(i)
        scores[row['sample_id']] = float(predictions[i])
    result = {'pooled': binary_metrics([r['label'] for r in rows], predictions), 'per_task': {}}
    for task, indices in sorted(by_task.items()):
        result['per_task'][task] = binary_metrics([rows[i]['label'] for i in indices], [predictions[i] for i in indices])
    result['macro_task_brier'] = float(np.mean([m['brier'] for m in result['per_task'].values()]))
    result['macro_task_log_loss'] = float(np.mean([m['log_loss'] for m in result['per_task'].values()]))
    ranked = []
    for pair in pairs:
        if pair['chosen'] not in scores or pair['rejected'] not in scores:
            continue
        margin = scores[pair['chosen']] - scores[pair['rejected']]
        ranked.append({'state_id': pair['state_id'], 'task_id': pair['task_id'], 'margin': margin,
                       'credit': 1.0 if margin > 0 else 0.0 if margin < 0 else 0.5})
    result['pairs'] = {'n': len(ranked), 'ties': sum(p['margin'] == 0 for p in ranked),
                       'accuracy_ties_half': float(np.mean([p['credit'] for p in ranked])) if ranked else None,
                       'mean_probability_margin': float(np.mean([p['margin'] for p in ranked])) if ranked else None,
                       'by_task': {t: {'n': len(g), 'accuracy_ties_half': float(np.mean([p['credit'] for p in g]))}
                                   for t in sorted({p['task_id'] for p in ranked})
                                   for g in [[p for p in ranked if p['task_id'] == t]]}}
    rng = np.random.default_rng(seed)
    briers = [m['brier'] for m in result['per_task'].values()]
    boot = [np.mean(rng.choice(briers, len(briers), replace=True)) for _ in range(1000)]
    result['macro_brier_task_bootstrap_95'] = list(map(float, np.percentile(boot, [2.5, 97.5])))
    if ranked:
        pair_tasks = sorted({p['task_id'] for p in ranked})
        grouped = [[p['credit'] for p in ranked if p['task_id'] == t] for t in pair_tasks]
        pair_boot = [np.mean([credit for i in rng.choice(len(grouped), len(grouped), replace=True) for credit in grouped[i]])
                     for _ in range(1000)]
        result['pairs']['task_cluster_bootstrap_95'] = list(map(float, np.percentile(pair_boot, [2.5, 97.5])))
    result['uncertainty_note'] = 'Task-cluster bootstrap descriptive only; few tasks and only two held-out repositories. No iid-trajectory significance claim.'
    return result

"""Posthoc representation diagnosis of the frozen 002 terminal Critic; no fitting."""
import argparse
import json
from pathlib import Path

import numpy as np

from actor.schema import file_sha, write_new
from .unrepaired_critic import example, operator_features


def diagnose(controls, selection):
    model = selection['models'][selection['selected']]
    beta, std = np.array(model['beta'][1:]), np.array(model['std'])
    train = np.array([operator_features(example(s, c, None, 'feature-only'))
        for s in controls['states'] if s['research_split'] == 'train' for c in s['candidates']])
    rows = []
    for s in controls['states']:
        reference = next(c for c in s['candidates'] if c['source_locator']['kind'] == 'upstream_reference')
        mutation = next(c for c in s['candidates'] if c['source_locator']['kind'] == 'offline_semantic_mutation')
        x = np.array(operator_features(example(s, reference, None, 'feature-only')))
        y = np.array(operator_features(example(s, mutation, None, 'feature-only')))
        delta = x-y
        where = np.where(abs(delta) > 1e-12)[0]
        rows.append({'state_id': s['id'], 'research_split': s['research_split'],
            'feature_vectors_identical': bool(np.array_equal(x, y)),
            'nonidentical_feature_indices': where.tolist(), 'difference_l2': float(np.linalg.norm(delta)),
            'selected_model_reference_minus_mutation_logit': float((delta/std)@beta),
            'differing_features': [{'index': int(i), 'delta': float(delta[i]),
                'coefficient': float(beta[i]), 'train_feature_std': float(train[:, i].std())} for i in where]})
    return {'posthoc_analysis_only': True, 'no_model_or_feature_changes': True,
            'no_new_training_or_gpu': True, 'rows': rows}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--controls', type=Path, required=True)
    p.add_argument('--selection', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    result = diagnose(json.loads(a.controls.read_text()), json.loads(a.selection.read_text()))
    result.update(controls_sha256=file_sha(a.controls), selection_sha256=file_sha(a.selection))
    write_new(a.output, result)


if __name__ == '__main__':
    main()

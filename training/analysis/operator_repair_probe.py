"""Train/dev-only immediate-repair probe while terminal-policy runs are pending.

This is NOT a terminal Q critic and is never a B/C admission substitute.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from actor.schema import file_sha, write_new
from .action_conditional_probe import features, fit
from .unrepaired_critic import example, operator_features, length_features, training_pairs, assess


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--controls', type=Path, required=True)
    p.add_argument('--validation', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    controls = json.loads(a.controls.read_text())
    protocol_path = Path('plans/UNREPAIRED_ACTION_CONTROLS_002.zh-CN.md')
    candidate_protocol = ''.join(line for line in protocol_path.read_text().splitlines(keepends=True)
                                 if not line.startswith('- 新标签揭示前'))
    assert hashlib.sha256(candidate_protocol.encode()).hexdigest() == controls['protocol_sha256']
    valid = json.loads(a.validation.read_text())
    assert valid['controls_sha256'] == file_sha(a.controls)
    states = {s['id']:s for s in controls['states']}
    data = {'train': [], 'dev': []}
    for r in valid['rows']:
        if r['split'] == 'test':
            assert r['new_labels_not_inspected']
            continue
        s = states[r['state_id']]
        c = next(c for c in s['candidates'] if c['action_sha256'] == r['candidate_sha256'])
        data[r['split']].append(example(s, c, r['post_grade']['reward'], f"{s['id']}:{c['action_sha256']}"))
    aliases = []
    for s in controls['states']:
        candidates = [c for c in s['candidates'] if c['source_locator']['kind'] != 'upstream_parent']
        rows = [example(s,c,None,'feature-only') for c in candidates]
        aliases.append({'state_id':s['id'],'task_id':s['task_id'], 'labels_read':False,
            'old_word_features_equal': features(rows[0]) == features(rows[1]),
            'new_operator_features_equal': operator_features(rows[0]) == operator_features(rows[1]),
            'new_feature_difference_l2': float(np.linalg.norm(np.array(operator_features(rows[0]))-operator_features(rows[1])))})
    assert not any(r['new_operator_features_equal'] for r in aliases)
    pairs = training_pairs(data['train'])
    results, models = {}, {}
    for name, use_action, weight, fn in [('state_only',False,0.,operator_features),
        ('length_only',True,0.,length_features), ('operator_bce',True,0.,operator_features),
        ('operator_bce_pair',True,1.,operator_features)]:
        models[name] = fit(data['train'], pairs, use_action, weight, feature_fn=fn)
        results[name] = {'train':assess(models[name],data['train'],fn),'dev':assess(models[name],data['dev'],fn)}
    write_new(a.output, {'endpoint':'immediate_private_repair_not_terminal_Q',
        'not_eligible_for_BC':True, 'test_labels_read':False, 'train_unique_actions':len(data['train']),
        'dev_unique_actions':len(data['dev']), 'controls_sha256':file_sha(a.controls),
        'input_alias_audit':aliases, 'models':models, 'results':results,
        'candidate_protocol_at_freeze':candidate_protocol,
        'candidate_protocol_sha256':controls['protocol_sha256'],
        'operator_feature_addendum_protocol_sha256':file_sha(protocol_path),
        'limitations':'two train tasks and one dev task, one state each; labels are immediate frozen-tree repair, not fixed-policy terminal returns'})
    print(json.dumps({'feature_aliases':aliases,'dev':{n:r['dev']['ranking'] for n,r in results.items()}},indent=2))


if __name__ == '__main__':
    main()

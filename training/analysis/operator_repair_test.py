"""Freeze immediate-repair model on dev, then validate/evaluate the held-out task.

This endpoint is intentionally NOT Q under a 7B continuation policy.
"""
import argparse
import json
from pathlib import Path
import tempfile

from actor.local_credit_controlled import restore_tree
from actor.repo_environment import RepositoryEnvironment, grade
from actor.schema import digest, file_sha, write_new
from .unrepaired_critic import example, operator_features, length_features, assess


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--inputs', type=Path, required=True)
    p.add_argument('--probe', type=Path, required=True)
    p.add_argument('--selection', type=Path, required=True)
    p.add_argument('--validation', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    prior = json.loads(a.probe.read_text())
    assert prior['test_labels_read'] is False
    candidates = ['operator_bce', 'operator_bce_pair']
    selected = max(candidates, key=lambda name: (prior['results'][name]['dev']['ranking']['accuracy'],
        -prior['results'][name]['dev']['pooled_auxiliary']['brier'], -candidates.index(name)))
    write_new(a.selection, {'endpoint': 'immediate_repair_only', 'not_eligible_for_BC': True,
        'selected': selected, 'models': prior['models'], 'probe_sha256': file_sha(a.probe),
        'selection_rule': 'dev ranking then dev Brier then fixed order', 'test_labels_read': False,
        'lambda_for_any_future_terminal_critic': 1., 'no_terminal_critic_selected': True})
    # The first use of new test repair outcomes occurs below this immutable file.
    controls = json.loads((a.inputs / 'controls.json').read_text())
    frozen = json.loads((a.inputs / 'source-freeze.json').read_text())
    tasks = {t['task_id']:t for t in frozen['tasks']}
    rows, examples = [], []
    for state in controls['states']:
        if state['research_split'] != 'test':
            continue
        assert digest(state['anchor']) == state['anchor_sha256']
        task = tasks[state['task_id']]
        for candidate in state['candidates']:
            with tempfile.TemporaryDirectory(prefix='tc-reserved-repair-test-') as d:
                out = Path(d); work = out / 'repo'; work.mkdir()
                env = RepositoryEnvironment(task, out, frozen['frozen_tasks'][task['task_id']])
                restore_tree(work, state['anchor']['environment']['worktree'], a.inputs / 'blobs')
                pre = grade(work, task, 'private')
                before = env.observe(work)
                tool = env.dispatch(work, candidate['action'])
                after = env.observe(work)
                post = grade(work, task, 'private')
                rows.append({'state_id':state['id'], 'task_id':task['task_id'],
                    'candidate_sha256':candidate['action_sha256'], 'source':candidate['source_locator'],
                    'pre_grade':pre, 'tool':tool, 'changed_files':before != after, 'post_grade':post})
                assert post['reward'] is not None and pre['reward'] == 0.
                examples.append(example(state,candidate,post['reward'],f"{state['id']}:{candidate['action_sha256']}"))
    write_new(a.validation, {'selection_sha256':file_sha(a.selection), 'rows':rows,
        'platform':'Mac pristine immediate repair; no 7B continuation', 'test_outcomes_not_used_for_training_or_selection':True})
    results = {name:assess(model,examples,length_features if name=='length_only' else operator_features)
               for name,model in prior['models'].items()}
    out = {'endpoint':'immediate_repair_not_terminal_Q', 'selected':selected,
        'selection_sha256':file_sha(a.selection), 'test_validation_sha256':file_sha(a.validation),
        'test_models':results, 'test_unique_actions':len(examples),
        'confidence_interval_for_new_task_transfer':None,
        'uncertainty_note':'Only one held-out task/state; its two positive-negative pairs share one positive action. No valid independent-task transfer CI or causal terminal-Q inference.',
        'not_eligible_for_BC':True, 'no_7B_calls':True}
    write_new(a.output,out)
    print(json.dumps({'selected':selected,'test':{k:v['ranking'] for k,v in results.items()}},indent=2))


if __name__ == '__main__':
    main()

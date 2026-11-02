"""Freeze a small actual-action intervention set from v3.1, without selecting rewards.

Input actions are historical interventions, NOT new on-policy Actor training samples.
"""
import argparse
import hashlib
import json
from pathlib import Path
import tarfile

from actor.schema import digest, write_new
from .local_credit_diagnosis import PREFIX, read_members


def build(archive, output, candidate_policy='original-first-two'):
    docs, provenance = read_members(archive)
    base = PREFIX + 'B/round-000/'
    steps = docs[base + 'steps.jsonl']
    initials = {s['episode_id']: s['environment_only_sha256'] for s in steps if s['step_id'] == 0}
    states = []
    for task in dict.fromkeys(s['task_id'] for s in steps):
        eligible = [s for s in steps if s['task_id'] == task and s['step_id'] > 0
                    and s['environment_only_sha256'] != initials[s['episode_id']]
                    and s['budget_before']['decisions_remaining'] >= 2]
        assert eligible, task
        state = eligible[0]  # Fixed collection order; no reward inspection.
        actions = {}
        for s in steps:
            a = s['actual_tool_arguments']
            if s['task_id'] == task and a and a['name'] == 'edit_function':
                if candidate_policy == 'successful-changing-edit':
                    evidence = s['tool_output_evidence'][0]
                    if (not evidence.get('dispatched') or evidence['status'] != 'ok'
                            or s['environment_before'] == s['environment_after']):
                        continue
                actions.setdefault(digest(a), s)
        assert len(actions) >= 2, (task, len(actions))
        candidates = []
        for key, s in list(actions.items())[:2]:
            candidates.append({'action_sha256': key, 'action': s['actual_tool_arguments'],
                'token_ids': s['generated_token_ids'], 'raw_text': s['raw_assistant_text'],
                'source_locator': {'episode_id': s['episode_id'], 'step_id': s['step_id']}})
        states.append({'id': f's{len(states):02d}', 'task_id': task,
            'source_locator': {'episode_id': state['episode_id'], 'step_id': state['step_id']},
            'anchor': state['decision_anchor_payload'], 'anchor_sha256': state['decision_anchor_sha256'],
            'candidates': candidates})
    required = {entry['sha256'] for s in states for entry in s['anchor']['environment']['worktree']['files'].values()
                if entry['type'] == 'file'}
    manifest = docs[PREFIX + 'artifact-manifest.json']['files']
    output.mkdir(parents=True, exist_ok=False)
    blobs = output / 'blobs'
    blobs.mkdir()
    with tarfile.open(archive, mode='r|gz') as tar:
        for member in tar:
            if not member.name.startswith(base + 'blobs/') or Path(member.name).name not in required:
                continue
            raw = tar.extractfile(member).read()
            sha = hashlib.sha256(raw).hexdigest()
            assert sha == Path(member.name).name == manifest[member.name[len(PREFIX):]]
            with (blobs / sha).open('xb') as f:
                f.write(raw)
            required.remove(sha)
    assert not required, sorted(required)
    config = {'schema': 'tc-local-credit-controls-v1', 'source': provenance,
        'selection': 'B round0; first noninitial decision with >=2 remaining decisions per task; first two unique dispatched edit_function actions per task in original order; no reward-based selection',
        'states': states, 'continuation_seeds': [20311001, 20311002, 20311003],
        'actor_version': steps[0]['behavior_version'], 'max_continuations': len(states) * 2 * 3,
        'training_steps': 0, 'historical_interventions_not_on_policy': True,
        'budget_rule': 'restore exact predecision budget including wall remaining; injected action consumes one decision and its recorded token count; actual elapsed execution and suffix generation consume remaining wall budget',
        'first_branch_state_must_equal_frozen_anchor': True}
    if candidate_policy != 'original-first-two':
        config['schema'] = 'tc-local-credit-controls-v2'
        config['selection'] += '; candidate policy: original dispatched status=ok AND changed repository, no terminal-reward filtering'
        config['candidate_policy'] = candidate_policy
    write_new(output / 'controls.json', config)
    print(json.dumps({'states': len(states), 'continuations': config['max_continuations'],
        'blobs': len(list(blobs.iterdir())), 'bytes': sum(p.stat().st_size for p in output.rglob('*') if p.is_file())}))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--archive', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--candidate-policy', choices=['original-first-two', 'successful-changing-edit'],
                   default='original-first-two', help='v2 only filters action execution validity, never terminal success')
    a = p.parse_args()
    build(a.archive, a.output, a.candidate_policy)

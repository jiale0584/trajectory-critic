"""Analytical Mac pristine grading of frozen pre/post-intervention trees.

Separate from Linux continuation rewards. Does not replace any original labels.
"""
import argparse
import hashlib
import json
from pathlib import Path
import tempfile
import tarfile

from actor.repo_environment import grade, private_harness, safe_path, snapshot
from actor.schema import digest, file_sha, write_new


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--archive', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    blobs, firsts, freeze, controls, linux = {}, [], None, None, None
    with tarfile.open(a.archive, mode='r|gz') as tar:
        for m in tar:
            if not m.isfile():
                continue
            if '/blobs/' in m.name:
                raw = tar.extractfile(m).read()
                sha = hashlib.sha256(raw).hexdigest()
                assert sha == Path(m.name).name
                if sha in blobs:
                    assert blobs[sha] == raw
                else:
                    blobs[sha] = raw
            elif m.name.endswith('/source-freeze.json'):
                freeze = json.load(tar.extractfile(m))
            elif m.name.endswith('/inputs/controls.json'):
                controls = json.load(tar.extractfile(m))
            elif m.name.endswith('/controlled-001/results.json'):
                linux = json.load(tar.extractfile(m))
            elif m.name.endswith('/continuation.jsonl') and '-r20311001-' in m.name:
                firsts.append(json.loads(tar.extractfile(m).readline()))
    assert len(firsts) == 8 and freeze and controls and linux
    tasks = {t['task_id']: t for t in freeze['tasks']}
    state_tasks = {s['id']: s['task_id'] for s in controls['states']}
    for r in linux['results']:
        assert r['evidence']['harness_sha256'] == file_sha(private_harness(tasks[r['task_id']]))
    rows, seen_before = [], set()
    for first in firsts:
        state_id = first['state_id']
        task_id = state_tasks[state_id]
        task = tasks[task_id]
        action_sha = digest(first['actual_tool_arguments'])
        views = [('post_intervention', first['environment_after'])]
        if state_id not in seen_before:
            views.insert(0, ('pre_intervention', first['environment_before']))
            seen_before.add(state_id)
        for view, tree in views:
            with tempfile.TemporaryDirectory(prefix='tc-injection-regrade-') as td:
                work = Path(td)
                for name, entry in tree['files'].items():
                    assert entry['type'] == 'file'
                    target = safe_path(work, name)
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_bytes(blobs[entry['sha256']])
                    target.chmod(entry['mode'])
                assert snapshot(work) == tree
                result = grade(work, task, 'private')
                assert result['reward'] is not None, result
                rows.append({'state_id': state_id, 'task_id': task_id, 'action_sha256': action_sha,
                    'view': view, 'tree_sha256': digest(tree), **result})
    write_new(a.output, {'schema': 'tc-injection-analytical-regrade-v1', 'platform': 'Mac analytical pristine grading; not Linux continuation labels',
        'archive_sha256': file_sha(a.archive), 'harness_sha256': file_sha(private_harness(tasks[state_tasks[firsts[0]['state_id']]])),
        'original_rewards_modified': False, 'actor_calls': 0, 'rows': rows})
    print(json.dumps([{k:r[k] for k in ('state_id','view','action_sha256','reward')} for r in rows],indent=2))


if __name__ == '__main__':
    main()

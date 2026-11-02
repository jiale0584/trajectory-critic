"""Build source-declared repair/nonrepair interventions from existing real states.

No historical archive restoration or Actor calls. Test candidates are frozen but
their new repair/terminal labels are not inspected by this builder.
"""
import argparse
import ast
import copy
import hashlib
import json
from pathlib import Path
import subprocess
import tarfile
import tempfile
import textwrap

from actor.anchors import payload
from actor.local_credit_controlled import restore_tree
from actor.repo_environment import RepositoryEnvironment, grade, symbol_node
from actor.schema import digest, file_sha, write_new


SPLITS = {'local3-bytes-boundary': 'train', 'local3-singular-ss': 'train',
          'local3-bits-negative': 'dev', 'local3-split-zero': 'test'}
MUTATIONS = {'local3-bytes-boundary': ('abs_bytes < next_size', 'abs_bytes > next_size'),
    'local3-singular-ss': ("word.endswith('ss')", "word.endswith('zz')"),
    'local3-split-zero': ('yield list(src)', 'yield list(sep)'),
    'local3-bits-negative': ('k += self.len', 'k -= self.len')}


def function(cache, revision, path, symbol):
    raw = subprocess.check_output(['git', '-C', str(cache), 'show', f'{revision}:{path}'], text=True)
    node = copy.deepcopy(symbol_node(raw, symbol))
    if node.body and isinstance(node.body[0], ast.Expr) and isinstance(node.body[0].value, ast.Constant) and isinstance(node.body[0].value.value, str):
        node.body.pop(0)
    return ast.unparse(node)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--prior-inputs', type=Path, required=True)
    p.add_argument('--archive', type=Path, required=True)
    p.add_argument('--source-cache', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--validation', type=Path, required=True)
    a = p.parse_args()
    archive_sha = file_sha(a.archive)
    assert archive_sha == '3048f57143ac701c3887abf3fde33a8fa78cb55f247dcad676447094f934137f'
    prior = json.loads((a.prior_inputs / 'controls.json').read_text())
    freeze_raw, bytes_step, available = None, None, {}
    with tarfile.open(a.archive, mode='r|gz') as tar:
        for m in tar:
            if not m.isfile():
                continue
            if m.name.endswith('/source-freeze.json'):
                freeze_raw = tar.extractfile(m).read()
            elif m.name == 'trajectory-critic-credit-001/controlled-001/s00-r20311001-a1/continuation.jsonl':
                records = [json.loads(line) for line in tar.extractfile(m)]
                bytes_step = records[1]
            elif '/blobs/' in m.name:
                sha = Path(m.name).name
                if sha not in available:
                    raw = tar.extractfile(m).read()
                    assert hashlib.sha256(raw).hexdigest() == sha
                    available[sha] = raw
    assert freeze_raw and bytes_step
    frozen = json.loads(freeze_raw)
    tasks = {t['task_id']: t for t in frozen['tasks']}
    a.output.mkdir(parents=True, exist_ok=False)
    (a.output / 'blobs').mkdir()
    with (a.output / 'source-freeze.json').open('xb') as f:
        f.write(freeze_raw)
    states = copy.deepcopy(prior['states'])
    old = states[0]['anchor']
    s = bytes_step
    assert s['origin'] == 'actor_sampled' and s['task_id'] == 'local3-bytes-boundary'
    new = payload({'environment_before': s['environment_before'], 'budget_before': s['budget_before'],
        'prompt_token_ids': s['prompt_token_ids'], 'context_messages': s['context_messages'], 'tools': s['tools'],
        'executor_tools': old['visible']['executor_tools'], 'tokenizer_sha': s['tokenizer_sha'],
        'behavior_version': s['behavior_version'], 'sampling': s['sampling']},
        task=tasks[s['task_id']], initial=old['environment']['worktree'], runtime=old['environment']['runtime'],
        context_limit=7168, repository_identity=old['environment']['repository'])
    states[0].update(anchor=new, anchor_sha256=digest(new), source_locator={
        'archive': archive_sha, 'member': 'controlled-001/s00-r20311001-a1/continuation.jsonl',
        'decision': 1, 'origin': 'real_actor_boundary_after_historical_regression_intervention'})
    for state in states:
        task = tasks[state['task_id']]
        state['research_split'] = SPLITS[task['task_id']]
        path = task['editable_paths'][0]
        reference = function(a.source_cache, task['upstream_fix'], path, task['target_symbol'])
        parent = function(a.source_cache, task['revision'], path, task['target_symbol'])
        find, replace = MUTATIONS[task['task_id']]
        assert reference.count(find) == 1, task['task_id']
        mutant = reference.replace(find, replace)
        assert len(mutant) == len(reference)
        candidates = []
        for kind, content, revision in [('upstream_reference', reference, task['upstream_fix']),
                ('upstream_parent', parent, task['revision']), ('offline_semantic_mutation', mutant, task['upstream_fix'])]:
            ast.parse(content)
            action = {'name': 'edit_function', 'arguments': {'path': path, 'symbol': task['target_symbol'], 'content': content}}
            text = f"EDIT {path} {task['target_symbol']}\n{content}"
            assert RepositoryEnvironment.parse(None, text) == action
            candidates.append({'action_sha256': digest(action), 'action': action, 'raw_text': text,
                'token_ids': None, 'source_locator': {'kind': kind, 'revision': revision, 'path': path,
                    'symbol': task['target_symbol'], 'transform': 'strip function docstring/comments; ast.unparse',
                    'mutation': [find, replace] if kind == 'offline_semantic_mutation' else None},
                'actor_natural_sample': False})
        state['candidates'] = sorted(candidates, key=lambda c: c['action_sha256'])
        assert len({c['action_sha256'] for c in candidates}) == 3
        for entry in state['anchor']['environment']['worktree']['files'].values():
            assert entry['type'] == 'file'
            sha = entry['sha256']
            target = a.output / 'blobs' / sha
            if not target.exists():
                raw = available[sha]
                with target.open('xb') as f:
                    f.write(raw)
    controls = {'schema': 'tc-unrepaired-controls-v2', 'source_archive_sha256': archive_sha,
        'actor_version': prior['actor_version'], 'states': states, 'continuation_seeds': [20312001, 20312002],
        'max_continuations': 24, 'training_steps': 0, 'historical_interventions_not_on_policy': True,
        'tokenization': 'fixed original 7B tokenizer encode raw_text plus EOS once before branches; retain runtime tokenized controls',
        'budget_rule': prior['budget_rule'], 'first_branch_state_must_equal_frozen_anchor': True,
        'protocol_sha256': file_sha(Path('plans/UNREPAIRED_ACTION_CONTROLS_002.zh-CN.md'))}
    # Freeze ALL candidates and splits before inspecting any new repair outcomes.
    write_new(a.output / 'controls.json', controls)
    validation = []
    for state in states:
        if state['research_split'] == 'test':
            validation.append({'state_id': state['id'], 'split': 'test', 'new_labels_not_inspected': True})
            continue
        task = tasks[state['task_id']]
        with tempfile.TemporaryDirectory() as td:
            out = Path(td)
            env = RepositoryEnvironment(task, out, frozen['frozen_tasks'][task['task_id']])
            work = out / 'repo'; work.mkdir()
            restore_tree(work, state['anchor']['environment']['worktree'], a.output / 'blobs')
            pre = grade(work, task, 'private')
            assert pre['reward'] == 0., (state['id'], 'not unrepaired', pre)
        for candidate in state['candidates']:
            with tempfile.TemporaryDirectory() as td:
                out = Path(td); work = out / 'repo'; work.mkdir()
                env = RepositoryEnvironment(task, out, frozen['frozen_tasks'][task['task_id']])
                restore_tree(work, state['anchor']['environment']['worktree'], a.output / 'blobs')
                before = env.observe(work)
                tool = env.dispatch(work, candidate['action'])
                after = env.observe(work)
                post = grade(work, task, 'private')
                expected = float(candidate['source_locator']['kind'] == 'upstream_reference')
                validation.append({'state_id': state['id'], 'task_id': task['task_id'], 'split': state['research_split'],
                    'candidate_sha256': candidate['action_sha256'], 'source': candidate['source_locator'],
                    'pre_reward': pre['reward'], 'tool': tool, 'changed_files': before != after,
                    'post_grade': post, 'matches_reference_prediction': post['reward'] == expected})
    write_new(a.validation, {'controls_sha256': file_sha(a.output / 'controls.json'), 'rows': validation,
        'platform': 'Mac repair validation, not continuation labels', 'test_labels_used_for_selection': False})
    assert all(r.get('new_labels_not_inspected') or (r['tool']['status'] == 'ok' and r['changed_files']
        and r['matches_reference_prediction']) for r in validation), 'retain failed validation; no automatic replacement'
    print(json.dumps([{k: r[k] for k in ('state_id', 'split', 'changed_files', 'matches_reference_prediction') if k in r}
                      for r in validation], indent=2))


if __name__ == '__main__':
    main()

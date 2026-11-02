"""Lightweight research-design evidence, not a repeat of the strict-pair audit.

Reads 855 source rows once, counts lexical stage flags, and checks TWO later
checkpoint boundaries from an already audited case. No execution or training.
Project one is read as bytes only; none of its modules are imported.
"""
import argparse
import csv
import hashlib
import json
import os
import re
import subprocess
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ONE = ROOT.parent / 'adaptive-rollout-engine'
HERE = Path(__file__).resolve().parent
OUT = HERE / 'research-direction-evidence.json'
SOURCE = ROOT / 'data/0b543e15ef46e1a5/continuations.jsonl'
ONE_FILES = [
    'README.md', 'docs/formal-three-strategy-results.md',
    'configs/agentic-rl-three-strategy-v1.json',
    'evidence/posthoc-prefix-estimator-v1/REPORT.md',
    'evidence/estimator-controller-validation-v1/REPORT.md',
    'src/adaptive_rollout/features.py', 'src/adaptive_rollout/estimator.py',
    'src/adaptive_rollout/budget_estimator.py', 'src/adaptive_rollout/controller.py',
    'src/adaptive_rollout/controller_runtime.py', 'src/adaptive_rollout/checkpoint_agent.py',
]


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def git_one(*args):
    return subprocess.check_output(['git', *args], cwd=ONE,
        env={**os.environ, 'GIT_OPTIONAL_LOCKS': '0'})


def snapshot_one():
    return dict(head=git_one('rev-parse', 'HEAD').decode().strip(),
        status_sha256=hashlib.sha256(git_one('status', '--porcelain=v1', '--untracked-files=all')).hexdigest(),
        files={p: sha(ONE / p) for p in ONE_FILES},
        note='Current local working tree, including pre-existing user edits; not an inferred formal-experiment source revision.')


def flags(message):
    aa = [{'name': c['function']['name'], 'arguments': json.loads(c['function']['arguments'])}
          for c in message.get('tool_calls', [])]
    text = '\n'.join(a['arguments'].get('command', '') for a in aa)
    return dict(
        write_like=bool(re.search(r'write_text\s*\(|write_bytes\s*\(|apply_patch|\bsed\s+-i|\bcat\s*>|open\([^\n]+[\"\x27][wa][\"\x27]', text)),
        test_like=bool(re.search(r'(^|[;&|\s])(?:python[23]?\s+-m\s+)?(?:pytest|go test|npm test|yarn test|cargo test)(?:[\s;&|]|$)', text)),
        submit_like='COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT' in text), text


def message_view(m):
    return {k: m[k] for k in ('role', 'content', 'tool_calls', 'tool_call_id', 'name', 'reasoning_content')
            if m.get(k) is not None}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--verify-project-one', action='store_true')
    args = p.parse_args()
    before = snapshot_one()
    if args.verify_project_one:
        assert before == json.loads(OUT.read_text())['project_one_read_only_snapshot']
        print(f'Project-one HEAD, working-tree status and all {len(ONE_FILES)} referenced file hashes unchanged.')
        return
    counts = {k: Counter() for k in ('first_action', 'third_action', 'any_suffix')}
    steps, examples = Counter(), []
    n = 0
    source_hash = hashlib.sha256()
    with SOURCE.open('rb') as f:
        for line in f:
            source_hash.update(line)
            r = json.loads(line)
            n += 1
            steps[r['checkpoint_step']] += 1
            assistant = [m for m in r['suffix_messages'] if m['role'] == 'assistant']
            first, text = flags(r['action'])
            counts['first_action']['available'] += 1
            counts['first_action'].update(k for k, yes in first.items() if yes)
            if len(assistant) >= 3:
                third, _ = flags(assistant[2])
                counts['third_action']['available'] += 1
                counts['third_action'].update(k for k, yes in third.items() if yes)
            union = {k: False for k in first}
            for m in assistant:
                ff, _ = flags(m)
                for k in union:
                    union[k] |= ff[k]
            counts['any_suffix']['available'] += 1
            counts['any_suffix'].update(k for k, yes in union.items() if yes)
            if first['write_like'] and len(examples) < 6:
                examples.append(dict(sample_id=r['sample_id'], task_id=r['task_id'],
                                     command_excerpt=text[:500]))
    assert n == 855
    with (HERE / 'strict-pair-audit/inputs.csv').open() as f:
        frozen_hash = next(r['sha256'] for r in csv.DictReader(f)
                           if r['path'] == str(SOURCE.relative_to(ROOT)))
    assert source_hash.hexdigest() == frozen_hash
    with (HERE / 'strict-pair-audit/branches.csv').open() as f:
        branches = {r['sample_id']: r for r in csv.DictReader(f)}
    # Preselected audited T09 success. This proves existence, not population coverage.
    sid = 'd6e9fa033781930c8cc1944658500285824622a880a39c8790314c8c32561936'
    trace_path = Path(branches[sid]['trace_path'])
    trace = json.loads(trace_path.read_text())
    cases = []
    for step in (6, 7):
        cp = trace_path.parent / 'checkpoints' / f'step-{step:04}'
        manifest = json.loads((cp / 'manifest.json').read_text())
        state = json.loads((cp / 'agent_state.json').read_text())
        messages = state['messages']
        prefix_ok = ([message_view(m) for m in messages] ==
                     [message_view(m) for m in trace['messages'][:len(messages)]])
        next_action = next(m for m in trace['messages'][len(messages):] if m['role'] == 'assistant')
        ff, command = flags(next_action)
        payload_ok = all(sha(cp / name) == h for name, h in manifest['files'].items())
        assert prefix_ok and payload_ok
        cases.append(dict(sample_id=sid, checkpoint_path=str(cp), step=step,
            api_calls=manifest['agent']['api_calls'], messages=len(messages),
            prefix_matches_raw_trace=prefix_ok, payload_hashes_ok=payload_ok,
            manifest_sha256=sha(cp / 'manifest.json'), next_action_flags=ff,
            next_action_excerpt=command[:800],
            provenance='post-action periodic checkpoint; next assistant action and its feedback are not in this saved prefix'))
    assert cases[0]['next_action_flags']['write_like']
    assert cases[1]['next_action_flags']['test_like']
    assert snapshot_one() == before
    result = dict(schema='tc-research-direction-evidence-v1', source_rows=n,
        source_snapshot=str(SOURCE.relative_to(ROOT)), source_sha256=source_hash.hexdigest(),
        lexical_flags={k: dict(v) for k, v in counts.items()},
        checkpoint_step_histogram=dict(sorted(steps.items())),
        write_like_first_action_examples=examples, later_checkpoint_spot_checks=cases,
        limitations=[
            'Lexical flags are nonexclusive inspection aids, not semantic stage labels. Temporary reproduction code and matching command text may be flagged.',
            'any_suffix reports whether a row contains a flag anywhere; it is not an independent-decision count or valid advantage label.',
            'Two reward-exposed historical spot checks establish artifact existence only, not restore-in-cloud success, candidate alternatives, fresh confirmation data or a new counterfactual experiment.',
            'No rerun of predictions, full evidence audit, checkpoint restoration, model fitting or paid execution.'
        ], project_one_read_only_snapshot=before)
    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps(dict(source_rows=n, lexical_flags=result['lexical_flags'],
                          checked_later_checkpoint_boundaries=len(cases)), ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()

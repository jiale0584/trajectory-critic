"""Round-two evaluation using the unchanged 003 executor, tools and Regrade.

The existing periodic checkpoint option records repository-state changes for
all three arms. This is logging, not an extra Actor action or protocol probe.
"""
import argparse
import time
from collections import Counter
import json
import hashlib
from pathlib import Path
import re
import tarfile

from training.recovery_sft_round2 import ROOT, OUT, REPORT, RUN_ID, read, sha, write
from training.recovery_sft_recipe import tracked_state


def checkpoint_state(directory):
    state = tracked_state(directory)
    verification = set()
    if read(directory / 'manifest.json')['repo']['untracked_files']:
        with tarfile.open(directory / 'untracked.tar.gz', 'r:gz') as archive:
            for m in archive:
                if not m.isfile() or m.size > 1_000_000:
                    continue
                name = m.name.removeprefix('./')
                data = archive.extractfile(m).read()
                state[name] = hashlib.sha256(data).hexdigest()
                if re.search(rb'RSpec\.describe|unittest\.TestCase|from pytest import|import pytest\b', data):
                    verification.add(name)
    return state, verification


def is_production(path, verification):
    return (path not in verification and not re.search(r'test|repro|verify|debug|backup', path, re.I)
            and Path(path).suffix.lower() in {'.go', '.py', '.js', '.jsx', '.ts', '.tsx', '.rb', '.rs',
                '.c', '.cpp', '.h', '.java', '.kt', '.swift', '.php', '.yml', '.yaml', '.json', '.toml', '.ini', '.cfg'})


def evaluate(endpoint):
    from training import recovery_sft_eval_v2 as evaluator
    evaluator.OUT = OUT
    evaluator.EXPERIMENT = f'tc-failure-aware-sft-v2-{RUN_ID}'
    runner, env, harbor = evaluator.configure(endpoint)
    original = runner.run_root_rollout

    def logged_rollout(**kwargs):
        return original(**kwargs, checkpoint_every=1)

    runner.run_root_rollout = logged_rollout
    frozen = read(OUT / 'freeze.json')
    write(OUT / 'evaluation-definition.json', {
        'tasks': frozen['evaluation_tasks'], 'revision': frozen['revision'],
        'max_calls': 20, 'max_new_tokens': 2048, 'temperature': 0,
        'actor_wall_seconds': 1500, 'total_wall_seconds': 1800,
        'checkpoint_every': 1, 'base_reused': False,
        'reason_for_new_base': 'same periodic state-change logging in all three groups',
        'protocol': '003 unchanged: aligned example, mandatory sole-bash prefill, complete JSON stopping',
        'source_hashes': {str(p.relative_to(ROOT)): sha(p) for p in (
            ROOT / 'training/recovery_sft_serve.py', ROOT / 'training/recovery_sft_eval_v2.py',
            ROOT / 'training/recovery_sft_protocol_diagnostic.py', ROOT / 'template_ready.py')},
    })
    for i, task in enumerate(frozen['evaluation_tasks']):
        order = ['base', 'A', 'B']
        order = order[i % 3:] + order[:i % 3]
        for arm in order:
            row = evaluator.execute(runner, env, harbor, endpoint, task, i, arm, False)
            if row['status'] != 'completed':
                raise SystemExit('Execution interrupted; preserve result before further admission')


def audit_committed_terminal(endpoint):
    """Recover the one observed commit-only export gap, without replaying Actor.

    Only valid when a single HEAD change follows a fully captured staged delta,
    all later snapshots are clean, and the only later Actor action is FINISH.
    Never substitute an arbitrary earlier checkpoint for an unfinished terminal.
    """
    from training import recovery_sft_eval_v2 as evaluator
    evaluator.OUT = OUT
    evaluator.EXPERIMENT = f'tc-failure-aware-sft-v2-{RUN_ID}'
    runner, env, harbor = evaluator.configure(endpoint)
    row = read(OUT / 'results/t01-a.json')
    agent = Path(row['raw_trajectory']).parent
    assert (agent / 'model.patch').stat().st_size == 0
    snapshots = sorted((agent / 'checkpoints').glob('*/manifest.json'))
    boundaries = [i for i in range(1, len(snapshots)) if read(snapshots[i])['repo']['base_commit'] != read(snapshots[i - 1])['repo']['base_commit']]
    assert len(boundaries) == 1
    i = boundaries[0]
    before, after = snapshots[i - 1].parent, snapshots[i].parent
    patch = (before / 'staged.patch').read_bytes()
    assert patch and not (before / 'unstaged.patch').read_bytes()
    assert b'diff --git a/internal/ext/testdata/export.yml b/internal/ext/testdata/export.yml' in patch
    assert patch.count(b'diff --git ') == 1
    info = read(snapshots[i])
    new_head = info['repo']['base_commit']
    for manifest in snapshots[i:]:
        current = read(manifest)
        assert current['repo']['base_commit'] == new_head
        assert not current['repo']['untracked_files']
        assert not (manifest.parent / 'staged.patch').read_bytes()
        assert not (manifest.parent / 'unstaged.patch').read_bytes()
    messages = read(row['raw_trajectory'])['messages']
    last = next(m for m in reversed(messages[:info['agent']['message_count']]) if m['role'] == 'assistant' and m.get('tool_calls'))
    args = last['tool_calls'][0]['function']['arguments']
    command = (json.loads(args) if isinstance(args, str) else args)['command']
    assert 'git commit' in command and '&&' not in command.removeprefix('cd /app && ')
    observation = next(m for m in messages[:info['agent']['message_count']] if m['role'] == 'tool' and m['tool_call_id'] == last['tool_calls'][0]['id'])
    response = json.loads(observation['content'])
    assert response['returncode'] == 0 and new_head[:7] in response['output']
    for message in messages[info['agent']['message_count']:]:
        for call in message.get('tool_calls') or []:
            args = call['function']['arguments']
            assert (json.loads(args) if isinstance(args, str) else args)['command'].strip() == 'echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT'
    destination = agent / 'committed-terminal.patch'
    if destination.exists():
        assert destination.read_bytes() == patch
    else:
        destination.write_bytes(patch)
    job_name = f'tc-failure-aware-sft-v2-{RUN_ID}-t01-a-committed-regrade'
    job = harbor / 'jobs' / job_name
    started = time.time()
    if not job.exists():
        job = runner._run_harbor(swebench_root=harbor, env=env, task_id=row['task_id'],
            model='replay', job_name=job_name, agent='patch_replay:PatchReplayAgent',
            agent_kwargs=[f"source_job=jobs/{row['summary']['harbor_job']}", 'patch_name=committed-terminal.patch'],
            sandbox_provider='alibaba-e2b', timeout_seconds=2100)
    reward = runner._validate_regrade_replay(job)
    write(REPORT / 'committed-terminal-audit.json', {
        'original_model_patch_sha256': sha(agent / 'model.patch'), 'original_regrade_reward': row['reward'],
        'task_id': row['task_id'], 'arm': 'A', 'before_checkpoint': str(before),
        'before_manifest_sha256': sha(before / 'manifest.json'),
        'commit_checkpoint': str(after), 'commit_manifest_sha256': sha(after / 'manifest.json'),
        'original_HEAD': read(snapshots[i - 1])['repo']['base_commit'], 'terminal_HEAD': new_head,
        'terminal_patch': str(destination), 'terminal_patch_sha256': sha(destination),
        'terminal_patch_bytes': len(patch), 'committed_files': ['internal/ext/testdata/export.yml'],
        'all_post_commit_snapshots_clean_and_only_FINISH_afterward': True,
        'regrade_job': str(job), 'pristine_regrade_reward': reward,
        'new_actor_calls': 0, 'new_gpu_calls': 0, 'audit_wall_seconds': time.time() - started})
    print(json.dumps({'committed_terminal_patch_bytes': len(patch), 'pristine_regrade_reward': reward}))


def summarize():
    from adaptive_rollout.runner import _validate_regrade_replay
    records = []
    frozen = read(OUT / 'freeze.json')
    for i, task in enumerate(frozen['evaluation_tasks']):
        for arm in ('base', 'A', 'B'):
            p = OUT / 'results' / f't{i:02d}-{arm.lower()}.json'
            if not p.exists():
                records.append({**task, 'arm': arm, 'status': 'not_executed', 'reward': None})
                continue
            r = read(p)
            if r['status'] != 'completed':
                records.append(r)
                continue
            raw = read(r['raw_trajectory'])
            messages = raw['messages']
            feedback = {m['tool_call_id']: json.loads(m['content']) for m in messages if m['role'] == 'tool'}
            previous = {}
            previous_verification = set()
            previous_head = None
            changes = {}
            production_changes = {}
            commit_boundaries = []
            for manifest in sorted((Path(r['raw_trajectory']).parent / 'checkpoints').glob('*/manifest.json')):
                info = read(manifest)
                after, verification = checkpoint_state(manifest.parent)
                modified = sorted(k for k in set(previous) | set(after) if previous.get(k) != after.get(k))
                if modified:
                    last = max(j for j, m in enumerate(messages[:info['agent']['message_count']])
                               if m['role'] == 'assistant' and m.get('tool_calls'))
                    commands = []
                    for call in messages[last]['tool_calls']:
                        args = call['function']['arguments']
                        commands.append((json.loads(args) if isinstance(args, str) else args)['command'])
                    # A git commit moves HEAD and clears a working-tree diff;
                    # that disappearance is not a second file-content edit.
                    commit_only = len(commands) == 1 and bool(re.fullmatch(
                        r'(?:cd\s+\S+\s*&&\s*)?git\s+commit\s+[^\n]+', commands[0].strip()))
                    if previous_head and previous_head != info['repo']['base_commit'] and commit_only:
                        commit_boundaries.append({'message_index': last, 'old_HEAD': previous_head,
                            'new_HEAD': info['repo']['base_commit'], 'diff_projection_files': modified})
                    else:
                        changes.setdefault(last, []).extend(modified)
                        production_changes.setdefault(last, []).extend(
                            f for f in modified if is_production(f, verification | previous_verification))
                previous = after
                previous_verification = verification
                previous_head = info['repo']['base_commit']
            actions = []
            failure_observed = False
            for j, message in enumerate(messages):
                for call in message.get('tool_calls') or []:
                    args = call['function']['arguments']
                    if isinstance(args, str):
                        args = json.loads(args)
                    command = args['command']
                    response = feedback.get(call['id'])
                    executed = response is not None and response.get('exception_info') != 'action was not executed'
                    production = production_changes.get(j, [])
                    test = bool(re.search(r'pytest|python[\d.]* -m unittest|go (?:test|build|run)|yarn (?:jest|test|lint)|npm (?:run )?test|\brspec\b|py_compile|compileall|\bassert[ (]|git diff --check', command))
                    script = bool(re.search(r'(?:^|&&|;)\s*(?:(?:node|python[\d.]*|bash|sh)\s+\S*(?:test|repro|verify|check)\S*|\./\S*(?:test|repro|verify|check)\S*)', command))
                    git_commit = bool(re.search(r'(?:^|&&|;)\s*git commit\b', command))
                    actions.append({'message_index': j, 'tool_call_id': call['id'], 'command': command,
                        'actually_executed': executed, 'returncode': response.get('returncode') if response else None,
                        'changed_files': changes.get(j, []), 'production_files': production,
                        'TEST': executed and test, 'FINISH': command.strip() == 'echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT',
                        'test_named_script_execution': executed and script,
                        'git_commit_attempt': executed and git_commit,
                        'git_commit_succeeded': executed and git_commit and response.get('returncode') == 0,
                        'after_observed_failure': failure_observed})
                    observed_text = '\n'.join(str(response.get(k, '')) for k in ('output', 'output_head', 'output_tail')) if response else ''
                    failure_observed |= bool(executed and (response.get('returncode') != 0 or re.search(
                        r'(?m)^Traceback|^FAILED\b|^AssertionError|^target (?:block )?not found|^.*(?:command not found|No such file or directory)',
                        observed_text)))
            patch = Path(r['raw_trajectory']).parent / 'model.patch'
            grade = _validate_regrade_replay(Path(r['regrade_job']))
            assert grade == r['reward']
            records.append({**r, 'actions': actions, 'executed_bash_calls': sum(x['actually_executed'] for x in actions),
                'actual_production_change_turns': sum(bool(files) for files in production_changes.values()),
                'actual_any_repository_change_turns': len(changes),
                'TEST': sum(x['TEST'] for x in actions), 'FINISH': sum(x['FINISH'] for x in actions),
                'test_named_script_executions': sum(x['test_named_script_execution'] for x in actions),
                'git_commit_attempts': sum(x['git_commit_attempt'] for x in actions),
                'git_commits_succeeded': sum(x['git_commit_succeeded'] for x in actions),
                'tool_nonzero': sum(x['actually_executed'] and x['returncode'] != 0 for x in actions),
                'HEAD_commit_boundaries_not_counted_as_content_changes': commit_boundaries,
                'post_failure_edit_turns': len({x['message_index'] for x in actions if x['after_observed_failure'] and x['production_files']}),
                'format_errors': sum((m.get('extra') or {}).get('interrupt_type') == 'FormatError' for m in messages),
                'patch_bytes': patch.stat().st_size, 'patch_sha256': sha(patch),
                'pristine_regrade_reward': grade})
    audit_path = REPORT / 'committed-terminal-audit.json'
    if audit_path.exists():
        audit = read(audit_path)
        assert _validate_regrade_replay(Path(audit['regrade_job'])) == audit['pristine_regrade_reward']
        row = next(r for r in records if r['task_id'] == audit['task_id'] and r['arm'] == 'A')
        row['committed_terminal_audit'] = audit
        row['terminal_patch_bytes'] = audit['terminal_patch_bytes']
        row['terminal_patch_sha256'] = audit['terminal_patch_sha256']
        row['pristine_regrade_reward'] = audit['pristine_regrade_reward']
    arms = {}
    for arm in ('base', 'A', 'B'):
        rs = [r for r in records if r['arm'] == arm]
        arms[arm] = {'completed': sum(r['status'] == 'completed' for r in rs),
                     'successes': sum(r.get('pristine_regrade_reward') == 1 for r in rs),
                     'unknown': sum(r.get('pristine_regrade_reward') not in (0, 1) for r in rs),
                     'model_calls': sum(r.get('model_calls', 0) for r in rs),
                     **{k: sum(r.get(k, 0) for r in rs) for k in (
                         'executed_bash_calls', 'actual_production_change_turns', 'actual_any_repository_change_turns',
                         'TEST', 'FINISH', 'post_failure_edit_turns', 'format_errors',
                         'test_named_script_executions', 'git_commit_attempts', 'git_commits_succeeded', 'tool_nonzero')},
                     'nonempty_terminal_patches': sum(r.get('patch_bytes', 0) > 0 for r in rs),
                     'nonempty_true_terminal_patches_including_committed': sum(r.get('terminal_patch_bytes', r.get('patch_bytes', 0)) > 0 for r in rs),
                     'termination_counts': dict(Counter(r.get('summary', {}).get('termination_reason', r['status']) for r in rs))}
    write(REPORT / 'evaluation-summary.json', {'arms': arms, 'per_task': records,
        'complete': all(r['completed'] == 4 and r['unknown'] == 0 for r in arms.values()),
        'production_change_definition': 'recorded checkpoint tracked diffs and small untracked file hashes; production source/config paths exclude test/debug/backup paths and explicit test-framework content in untracked files; not correctness',
        'TEST_definition': 'actual repository test/build/assert/check invocation; Hello World test.js and a recursive reproduce shell are separately recorded script executions, not effective verification',
        'post_failure_definition': 'production-path change after observed nonzero tool execution or explicit failure stdout; format interrupts are reported separately, not counted in this proxy',
        'mixed_turn_policy': 'changed files are Actor-turn-level; multi-call changes not causally assigned to an individual concurrent command'})
    print(json.dumps(arms, indent=2))


def archive_evidence():
    """Save exact transcripts, state proofs, final patches and pristine outputs."""
    allowed = {'mini-swe-agent.trajectory.json', 'model.patch', 'replay.json',
               'manifest.json', 'agent_state.json', 'staged.patch', 'unstaged.patch',
               'untracked.tar.gz', 'git_status.txt', 'checkpoint-phase.json',
               'are-execution-telemetry.json', 'result.json', 'committed-terminal.patch'}
    files = [p for p in (OUT / 'harbor/jobs').rglob('*') if p.is_file()
             and (p.name in allowed or 'verifier' in p.parts)]
    files += list((OUT / 'results').glob('*.json'))
    files += [OUT / n for n in ('evaluate.log', 'evaluation-launch.json', 'evaluation-definition.json') if (OUT / n).exists()]
    manifest = {str(p.relative_to(ROOT)): {'sha256': sha(p), 'bytes': p.stat().st_size} for p in sorted(files)}
    destination = REPORT / 'evaluation-evidence.tar.gz'
    with tarfile.open(destination, 'w:gz') as archive:
        for p in sorted(files):
            archive.add(p, arcname=str(p.relative_to(ROOT)), recursive=False)
    with tarfile.open(destination, 'r:gz') as archive:
        for member in archive:
            assert hashlib.sha256(archive.extractfile(member).read()).hexdigest() == manifest[member.name]['sha256']
    write(REPORT / 'evaluation-evidence-manifest.json', {
        'archive_sha256': sha(destination), 'archive_bytes': destination.stat().st_size,
        'members': manifest, 'job_and_trial_configs_excluded': True})
    print(json.dumps({'files': len(manifest), 'bytes': destination.stat().st_size, 'sha256': sha(destination)}))


def main():
    global OUT, REPORT, RUN_ID
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('command', choices=['evaluate', 'summarize', 'archive', 'audit-committed'])
    p.add_argument('--endpoint')
    p.add_argument('--run-id', choices=['004', '005'], default=RUN_ID)
    a = p.parse_args()
    RUN_ID = a.run_id
    OUT = ROOT / f'runs/failure-aware-sft-v2-{RUN_ID}'
    REPORT = ROOT / f'reports/failure-aware-sft-v2-{RUN_ID}'
    if a.command == 'evaluate':
        evaluate(a.endpoint)
    elif a.command == 'audit-committed':
        audit_committed_terminal(a.endpoint)
    elif a.command == 'summarize':
        summarize()
    else:
        archive_evidence()


if __name__ == '__main__':
    main()

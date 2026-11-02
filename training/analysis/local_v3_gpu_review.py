"""Read-only local-v3 GPU evidence review; no model, sampling or reward recomputation."""
import argparse
from collections import Counter
import json
from pathlib import Path

from actor.local_v3 import signal_metrics
from actor.schema import digest, file_sha, write_new


def load(path):
    return json.loads(path.read_text())


def batch(directory):
    steps = [json.loads(line) for line in (directory/'steps.jsonl').read_text().splitlines()]
    episodes = load(directory/'episodes.json')
    assert len(steps) == sum(e['decisions'] for e in episodes)
    assert all(s['terminal_reward'] == next(e['reward'] for e in episodes if e['episode_id'] == s['episode_id']) for s in steps)
    statuses, errors, examples = Counter(), Counter(), []
    parsed_edits, applied, changed, public_calls, public_passes = 0, 0, 0, 0, 0
    for line, s in enumerate(steps, 1):
        action, ev = s['actual_tool_arguments'], s['tool_output_evidence'][0]
        name = action['name'] if action else 'parse_failure'
        statuses[name, ev['status']] += 1
        if name == 'edit_function':
            parsed_edits += 1
            applied += ev['status'] == 'ok'
            changed += bool(ev['changed_files'])
        if name == 'run_tests':
            public_calls += 1
            public_passes += ev.get('test_evidence', {}).get('reward') == 1
        if ev['status'] != 'ok':
            errors[ev['stderr']] += 1
        examples.append({'episode_id': s['episode_id'], 'task_id': s['task_id'], 'step_id': s['step_id'],
            'line': line, 'tool': name, 'status': ev['status'], 'changed_files': ev['changed_files'],
            'raw_response_sha256': digest(s['raw_assistant_text']),
            'raw_assistant_text': s['raw_assistant_text'], 'stderr': ev['stderr'],
            'public_reward': ev.get('test_evidence', {}).get('reward'),
            'before': ev['environment_before'], 'after': ev['environment_after']})
    task_rewards = {task: [e['reward'] for e in episodes if e['task_id'] == task] for task in sorted({e['task_id'] for e in episodes})}
    return steps, episodes, {'episodes': len(episodes), 'decisions': len(steps),
        'task_rewards': task_rewards, 'successes': sum(e['reward'] == 1 for e in episodes),
        'mixed_reward_tasks': sum(0 < sum(rs) < len(rs) for rs in task_rewards.values()),
        'generated_tokens': sum(len(s['generated_token_ids']) for s in steps),
        'episode_wall_seconds': sum(e['elapsed_seconds'] for e in episodes),
        'parser_valid': sum(s['actual_tool_arguments'] is not None for s in steps),
        'parsed_edits': parsed_edits, 'applied_edits': applied, 'changed_edits': changed,
        'idempotent_edits': applied-changed, 'public_calls': public_calls, 'public_passes': public_passes,
        'terminations': dict(Counter(e['termination'] for e in episodes)),
        'tool_status_counts': [{'tool': k[0], 'status': k[1], 'count': v} for k, v in sorted(statuses.items())],
        'common_errors': errors.most_common(), 'actions': examples,
        'terminal_evidence': [{'episode_id': e['episode_id'], 'task_id': e['task_id'],
            'reward': e['reward'], 'termination': e['termination'], 'decisions': e['decisions'],
            'evidence': e['evidence']} for e in episodes]}


def numeric(path):
    if not path.exists():
        return None
    report = load(path)
    return {k: report[k] for k in ('total_tokens', 'anomalous_tokens', 'anomaly_fraction',
        'valid_tokens_before', 'valid_tokens_after', 'excluded_decisions', 'affected_episodes',
        'excluded_episodes', 'passed') if k in report}


def scopes(path):
    if not path.exists():
        return None
    report = load(path)
    return {'statistics': report['statistics'], 'scopes': {name: {
        k: scope[k] for k in ('statistics', 'matched_groups', 'cross_episode_groups',
            'signal_groups', 'contributions') if k in scope}
        for name, scope in report['scopes'].items()}}


def review(export):
    artifacts = export/'trajectory-critic/training/artifacts'
    ops = export/'p2-v3-001-ops'
    cal, paired = artifacts/'local-v3-001-calibration', artifacts/'local-v3-001-paired'
    frozen = load(artifacts/'local-v3-linux-freeze-001/freeze.json')
    result = {'schema': 'tc-local-v3-gpu-readonly-review-v1', 'source_commit': load(ops/'environment.json')['source_commit'],
        'session': load(ops/'session-exit.json'), 'independent_test_episodes': 0,
        'calibration': None, 'paired': {}, 'checkpoints_verified': []}
    if (cal/'calibration/episodes.json').exists():
        steps, episodes, data = batch(cal/'calibration')
        actual = signal_metrics(steps, episodes, frozen['protocol'])
        report = load(cal/'results.json') if (cal/'results.json').exists() else None
        if report:
            assert all(report[k] == actual[k] for k in actual)
        data.update(frozen_signal_metrics=actual, gpu_result=report,
            numeric=numeric(cal/'probability-audit.json'), gigpo=scopes(cal/'gigpo-audit.json'),
            gradient_probe=load(cal/'fresh-numeric-path.json') if (cal/'fresh-numeric-path.json').exists() else None,
            raw_actor=load(cal/'raw-actor.json'))
        result['calibration'] = data
    for arm in ('A', 'B'):
        folder = paired/arm
        if not folder.exists():
            continue
        data = {'rounds': [], 'dev': [], 'initial_state': load(folder/'initial-state.json') if (folder/'initial-state.json').exists() else None}
        for directory in sorted(folder.glob('round-*')):
            if not (directory/'episodes.json').exists():
                continue
            _, _, summary = batch(directory)
            raw = load(directory/'result.json') if (directory/'result.json').exists() else None
            summary.update(round=directory.name, update=raw,
                numeric=numeric(directory/'probability-audit.json'), gigpo=scopes(directory/'gigpo-audit.json'),
                resources=load(directory/'resources.json') if (directory/'resources.json').exists() else None)
            data['rounds'].append(summary)
        for directory in sorted(folder.glob('dev-*')):
            if (directory/'episodes.json').exists():
                _, _, summary = batch(directory)
                summary.update(stage=directory.name, metrics=load(directory/'metrics.json') if (directory/'metrics.json').exists() else None)
                data['dev'].append(summary)
        data['optimizer_steps'] = sum(bool(r['update'] and r['update']['optimizer_step']) for r in data['rounds'])
        data['training_episodes'] = sum(r['episodes'] for r in data['rounds'])
        data['dev_episodes'] = sum(r['episodes'] for r in data['dev'])
        result['paired'][arm] = data
    for p in sorted(paired.rglob('manifest.json')) if paired.exists() else []:
        manifest = load(p)
        if manifest.get('schema') != 'tc-actor-checkpoint-v1':
            continue
        for name, sha in manifest['files'].items():
            assert not Path(name).is_absolute() and '..' not in Path(name).parts
            assert file_sha(p.parent/name) == sha
        result['checkpoints_verified'].append({'path': str(p.parent.relative_to(export)),
            'update_index': manifest['update_index'], 'actor_version': manifest['actor_version'],
            'behavior_version': manifest['behavior_version'], 'cursor': manifest['cursor'],
            'payload_files': len(manifest['files'])})
    telemetry = [json.loads(line) for line in (ops/'telemetry.jsonl').read_text().splitlines()]
    result['resources'] = {'telemetry_samples': len(telemetry), 'sample_period_seconds': 30,
        'sampled_peak_disk_used_bytes': max(t['disk']['used'] for t in telemetry),
        'minimum_sampled_disk_free_bytes': min(t['disk']['free'] for t in telemetry),
        'first_utc': telemetry[0]['utc'], 'last_utc': telemetry[-1]['utc'],
        'cloud_start': load(ops/'cloud-start.json'), 'launch': load(ops/'launch.json')}
    if set(result['paired']) == {'A', 'B'}:
        assert result['paired']['A']['initial_state']['actor'] == result['paired']['B']['initial_state']['actor']
        assert result['paired']['A']['initial_state']['optimizer_sha256'] == result['paired']['B']['initial_state']['optimizer_sha256']
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--export', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    result = review(args.export)
    write_new(args.output, result)
    print(json.dumps({'calibration': {k: result['calibration'][k] for k in ('episodes', 'successes', 'task_rewards', 'mixed_reward_tasks', 'numeric', 'gradient_probe')}
        if result['calibration'] else None,
        'paired': {arm: {k: v[k] for k in ('training_episodes', 'dev_episodes', 'optimizer_steps')} for arm, v in result['paired'].items()},
        'resources': result['resources'], 'checkpoints_verified': len(result['checkpoints_verified'])},ensure_ascii=False,indent=2))


if __name__ == '__main__':
    main()

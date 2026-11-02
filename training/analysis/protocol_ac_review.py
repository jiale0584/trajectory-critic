"""Read-only evidence review of the frozen sixteen-episode interface comparison."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

from actor.protocol_compare import metrics, screen


def review(directory):
    frozen = json.loads((directory/'freeze.json').read_text())
    reported = json.loads((directory/'results.json').read_text())
    results, details, episodes = {}, {}, []
    for label in ('A', 'C'):
        steps, members = [], []
        for row in frozen['schedule']:
            if row['protocol_label'] != label:
                continue
            folder = directory/row['episode_id']
            episode = json.loads((folder/'episode.json').read_text())
            assert all(episode[k] == row[k] for k in row if k != 'episode_id')
            assert episode['episode_id'] == row['episode_id']
            data = [json.loads(line) for line in (folder/'steps.jsonl').read_text().splitlines()]
            assert len(data) == episode['decisions']
            assert all(s['terminal_reward'] == episode['reward'] for s in data)
            steps.extend(data)
            members.append(episode)
            episodes.append({k: episode[k] for k in ('episode_id', 'task_id', 'seed',
                'protocol_label', 'decisions', 'reward', 'termination', 'generated_tokens', 'elapsed_seconds')})
        results[label] = metrics(steps, members)
        assert results[label] == reported['protocol_results'][label]
        tools, errors = Counter(), Counter()
        evidence, edit_sizes = [], []
        for s in steps:
            action = s['actual_tool_arguments']
            ev = s['tool_output_evidence'][0]
            name = action['name'] if action else 'parse_failure'
            tools[name, ev['status']] += 1
            error = ev.get('error', {}).get('code') or ev['stderr']
            if ev['status'] != 'ok':
                errors[str(error)] += 1
            if name in ('edit_text', 'edit_function'):
                edit_sizes.append({'episode': s['episode_id'], 'step': s['step_id'],
                    'tokens': len(s['generated_token_ids']), 'status': ev['status'],
                    'changed_files': ev['changed_files']})
            evidence.append({'episode': s['episode_id'], 'step': s['step_id'], 'tool': name,
                'status': ev['status'], 'error': ev.get('error'), 'stderr': ev['stderr'],
                'changed_files': ev['changed_files'], 'before': ev['environment_before'],
                'after': ev['environment_after'], 'public_reward': ev.get('test_evidence', {}).get('reward'),
                'raw_assistant_text': s['raw_assistant_text'],
                'source': f"{s['episode_id']}/steps.jsonl", 'source_line': s['step_id']+1})
        details[label] = {'tool_status_counts': [{'tool': k[0], 'status': k[1], 'count': v}
            for k, v in sorted(tools.items())], 'errors': errors.most_common(), 'edits': edit_sizes,
            'action_evidence': evidence,
            'episodes_with_changed_files': sum(any(s['tool_output_evidence'][0]['changed_files']
                for s in steps if s['episode_id'] == e['episode_id']) for e in members),
            'terminal_evidence': [{'episode': e['episode_id'], 'reward': e['reward'],
                'evidence': e['evidence']} for e in members]}
    assert len(episodes) == 16 and reported['optimizer_steps'] == 0 and reported['raw_actor_unchanged']
    return {'schema': 'tc-agent-protocol-ac-readonly-review-v1', 'protocol_results': results,
        'screening_recomputed': screen(frozen['protocol'], results), 'episodes': episodes,
        'details': details, 'numeric_pauses': reported['numeric_pauses'],
        'source_results_sha256': hashlib.sha256((directory/'results.json').read_bytes()).hexdigest(),
        'optimizer_steps': 0, 'sampling_added': 0, 'reported_metrics_match_raw_trajectories': True}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--directory', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    result = review(args.directory)
    with args.output.open('x') as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2)
    print(json.dumps({k: v for k, v in result.items() if k != 'details'}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()

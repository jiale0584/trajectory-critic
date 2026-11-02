"""Read historical raw trajectories directly from the immutable local tar archive."""
import argparse
import hashlib
import json
import tarfile
from collections import Counter

from .schema import write_new
from .repo_environment import RepositoryEnvironment


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--archive', required=True)
    p.add_argument('--output', required=True)
    args = p.parse_args()
    suffix = '7b-boundary-reference-001/round-000/steps.jsonl'
    with tarfile.open(args.archive, 'r:gz') as archive:
        matches = [m for m in archive.getmembers() if m.name.endswith(suffix)]
        if len(matches) != 1:
            raise ValueError('expected exactly one final raw batch')
        raw = archive.extractfile(matches[0]).read()
    steps = [json.loads(line) for line in raw.splitlines()]
    failures = []
    groups = {}
    initial = {s['task_id']: s['environment_only_sha256'] for s in steps if s['step_id'] == 0}
    for s in steps:
        key = (s['task_id'], s['environment_only_sha256'])
        groups.setdefault(key, []).append(s)
        if s['actual_tool_arguments'] is None:
            text = s['raw_assistant_text']
            try:
                parsed = object.__new__(RepositoryEnvironment).parse(text)
            except ValueError:
                parsed = None
            failures.append({'episode': s['episode_id'], 'step': s['step_id'],
                'raw': text, 'error': s['tool_output_evidence'][0]['stderr'],
                'new_parser_diagnostic_only': parsed})
    rows = []
    for (task, sha), members in groups.items():
        rewards = [s['terminal_reward'] for s in members]
        mean = sum(rewards) / len(rewards)
        rows.append({'task': task, 'initial': sha == initial[task], 'state': sha,
            'members': [[s['episode_id'], s['step_id']] for s in members],
            'rewards': rewards, 'mean': mean,
            'local_advantages': [r - mean for r in rewards],
            'tokens': sum(len(s['generated_token_ids']) for s in members),
            'actions': dict(Counter(s['raw_assistant_text'] for s in members))})
    result = {'source_member': matches[0].name, 'steps_sha256': hashlib.sha256(raw).hexdigest(),
        'decisions': len(steps), 'parse_failures': len(failures), 'failures': failures,
        'groups': rows, 'dispatches': dict(Counter(s['actual_tool_arguments']['name']
            for s in steps if s['actual_tool_arguments'])),
        'episodes': [{ 'episode': episode, 'reward': records[0]['terminal_reward'],
            'actions': [s['raw_assistant_text'] for s in records],
            'successful_operations': dict(Counter(s['actual_tool_arguments']['name'] for s in records
                if s['actual_tool_arguments'] and s['tool_output_evidence'][0]['status'] == 'ok'))}
            for episode in sorted({s['episode_id'] for s in steps})
            for records in [[s for s in steps if s['episode_id'] == episode]]],
        'historical_data_modified': False, 'sampled_or_executed': False}
    write_new(args.output, result)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()

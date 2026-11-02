"""Read actual injected/suffix file transitions; distinguish edit failure from overwrite.

No replay, reward recomputation, sampling or model calls.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import tarfile

from actor.schema import digest, file_sha, write_new


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--archive', type=Path, required=True)
    p.add_argument('--results', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    result = json.loads(a.results.read_text())
    by_key = {(r['state_id'],r['seed'],r['action_sha256']): r for r in result['results']}
    rows, hashes = [], {}
    with tarfile.open(a.archive, mode='r|gz') as tar:
        for member in tar:
            if not member.name.endswith('/continuation.jsonl'):
                continue
            raw = tar.extractfile(member).read()
            hashes[member.name] = hashlib.sha256(raw).hexdigest()
            steps = [json.loads(line) for line in raw.splitlines()]
            first, last = steps[0], steps[-1]
            key = (first['state_id'],first['repeat_seed'],digest(first['actual_tool_arguments']))
            r = by_key[key]
            initial, injected, final = (digest(s) for s in (first['environment_before'],first['environment_after'],last['environment_after']))
            rows.append({'member': member.name, 'state_id': key[0], 'seed': key[1], 'action_sha256': key[2],
                'reward': r['reward'], 'intervention_tool_status': first['tool_output_evidence'][0]['status'],
                'intervention_stderr': first['tool_output_evidence'][0]['stderr'],
                'intervention_changed_files': initial != injected,
                'final_tree_equals_injected_tree': final == injected,
                'suffix_dispatched_edits': sum(s['actual_tool_arguments'] is not None and
                    s['actual_tool_arguments']['name'] == 'edit_function' for s in steps[1:]),
                'decisions': len(steps), 'termination': r['termination'],
                'private_grade_returncode': r['evidence']['returncode'],
                'private_test_result': r['evidence']['test_results']})
    assert len(rows) == result['continuations'] == 24
    summary = {}
    for state in sorted({r['state_id'] for r in rows}):
        selected = [r for r in rows if r['state_id'] == state]
        summary[state] = {'continuations': len(selected), 'successes': sum(r['reward'] for r in selected),
            'tool_statuses': dict(Counter(r['intervention_tool_status'] for r in selected)),
            'changed_intervention_trees': sum(r['intervention_changed_files'] for r in selected),
            'final_tree_equal_injected': sum(r['final_tree_equals_injected_tree'] for r in selected),
            'suffix_dispatched_edit_count': sum(r['suffix_dispatched_edits'] for r in selected)}
    write_new(a.output, {'schema': 'tc-controlled-failure-audit-v1', 'archive_sha256': file_sha(a.archive),
        'summary': summary, 'rows': rows, 'selected_member_sha256': hashes, 'new_model_or_reward_calls': 0})
    print(json.dumps(summary,indent=2))


if __name__ == '__main__':
    main()

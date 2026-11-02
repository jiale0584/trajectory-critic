"""Offline integrity audit of the single real unified acceptance task.

Uses original runner outputs and original generation ledger; never calls a model.
Negative checks operate on disposable copies, not on the original evidence.
"""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import tempfile

from training.generation_trace import validate_trace
from training.unified_rollout import export_with_ledger, trajectory_record


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def audit(run, ledger):
    generations = {g['response_id']: g for g in map(json.loads, ledger.read_text().splitlines())}
    root_record = json.loads((run / 'records/root-000.json').read_text())
    root_ids = {g['response_id'] for g in root_record['generations']}
    results = []
    for name in ('root-000', 'restore-000'):
        path = run / 'records' / (name + '.json')
        record = json.loads(path.read_text())
        exported = export_with_ledger(path, ledger)
        joined = json.loads(exported.read_text())
        feedback = [m for m in record['messages'] if m['role'] == 'tool']
        assert {m['tool_call_id'] for m in feedback} == {c['id'] for c in record['tool_calls']}
        for g in joined['generations']:
            assert g['response_id'] in generations
            assert g['trace'] == generations[g['response_id']]
            validate_trace(g['trace'], g['response_id'], g['tool_call_ids'])
            assert all(v == 0 for v in g['trace']['behavior_logprobs'])
        assert any(v < 0 for g in joined['generations'] for v in g['trace']['decoding_model_logprobs'])
        new_generations = joined['generations'] if name == 'root-000' else [g for g in joined['generations'] if g['response_id'] not in root_ids]
        restore_link = None
        if record.get('restored_from_checkpoint'):
            source_value = record['restored_from_checkpoint']
            source = Path(source_value['path'] if isinstance(source_value, dict) else source_value)
            manifest = json.loads((source / 'manifest.json').read_text())
            source_state = json.loads((source / 'agent_state.json').read_text())
            prefix = source_state['messages']
            assert record['messages'][:len(prefix)] == prefix
            assert record['summary']['incremental_calls'] == 1
            restore_link = {
                'original_record_source': str(source), 'source_manifest_sha256': sha(source / 'manifest.json'),
                'restored_message_prefix_exact': True, 'restored_api_calls': manifest['agent']['api_calls'],
                'rl_export_preserves_source_field': joined.get('restored_from_checkpoint', {}).get('path') == str(source),
                'new_generation_checkpoint_links': [g['environment_checkpoint_before'] for g in new_generations],
                'new_generation_root_labels': [g['root_state_identity'] for g in new_generations],
                'generation_origins': [g.get('generation_origin') for g in joined['generations']],
            }
        checkpoint_files = 0
        for cp in record['checkpoints']:
            directory = Path(cp['path'])
            manifest = json.loads((directory / 'manifest.json').read_text())
            assert sha(directory / 'manifest.json') == cp['manifest_sha256']
            for filename, expected in manifest['files'].items():
                assert sha(directory / filename) == expected
                checkpoint_files += 1
        raw = Path(record['raw_trajectory'])
        assert sha(raw) == record['raw_trajectory_sha256']
        patch = raw.parent / 'model.patch'
        assert sha(patch) == record['patch_sha256']
        negative = {}
        with tempfile.TemporaryDirectory(prefix='unified-evidence-negative-') as tmp:
            tmp = Path(tmp)
            # Remove *both* inline and ledger generation sources to test missing data.
            missing_raw = json.loads(raw.read_text())
            for m in missing_raw['messages']:
                ((m.get('extra') or {}).get('response') or {}).pop('tc_generation', None)
            missing_path = tmp / 'trajectory.json'
            missing_path.write_text(json.dumps(missing_raw))
            no_generation = trajectory_record(record['summary'], missing_path,
                Path(record['regrade_job']), task=record, arm=record['arm'], run_id=record['run_id'])
            probe = tmp / 'missing.json'
            probe.write_text(json.dumps(no_generation))
            empty = tmp / 'empty-ledger.jsonl'
            empty.write_text('')
            try:
                export_with_ledger(probe, empty)
            except ValueError as error:
                negative['missing_generation'] = str(error)
            else:
                raise AssertionError('missing generation data admitted')
            # Preserve original hash in a copied envelope, then change only the copy.
            tampered = copy.deepcopy(record)
            tampered['raw_trajectory'] = str(missing_path)
            missing_path.write_bytes(raw.read_bytes() + b'\n')
            probe.write_text(json.dumps(tampered))
            try:
                export_with_ledger(probe, ledger)
            except ValueError as error:
                negative['trajectory_tampering'] = str(error)
            else:
                raise AssertionError('changed trajectory admitted')
        results.append({
            'run_id': name, 'raw_sha256': sha(raw), 'rl_export_sha256': sha(exported),
            'generation_records_in_context': len(joined['generations']),
            'new_generation_count': len(new_generations),
            'new_generated_tokens': sum(len(g['trace']['generated_token_ids']) for g in new_generations),
            'restore_link_audit': restore_link,
            'generated_tokens_in_context': sum(len(g['trace']['generated_token_ids']) for g in joined['generations']),
            'usage': record['usage'], 'tool_calls_in_context': len(record['tool_calls']),
            'paired_feedback': len(feedback),
            'tool_returncodes': [json.loads(m['content'])['returncode'] for m in feedback],
            'format_error_feedback': sum(m['role'] == 'user' and 'error' in m.get('content', '').lower() for m in record['messages']),
            'checkpoint_payloads_verified': checkpoint_files,
            'reward': record['reward'], 'termination': record['termination'],
            'patch_bytes': patch.stat().st_size,
            'restore_seconds': record['summary'].get('restore_seconds'),
            'first_effective_modification': record['summary'].get('first_effective_modification'),
            'rl_metadata': joined['rl_metadata'], 'negative_checks': negative,
        })
    return {'schema': 'tc-unified-acceptance-audit-v1', 'unique_task_count': 1,
            'ledger_records': len(generations), 'ledger_sha256': sha(ledger), 'runs': results,
            'data_integrity_passed': True,
            'full_acceptance_passed': False,
            'continuation_rl_state_link_complete': False,
            'coverage_limits': ['No Actor file edit or nonempty patch occurred.',
                                'No nonzero Bash exit occurred; format-error feedback did occur.',
                                'Greedy traces are not full-support CISPO sampling or legacy BF16 trainer input.',
                                'Continuation RL export loses restored_from_checkpoint and labels its new generation as root state; original record/source manifest remain available.']}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--ledger', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.run.resolve(), args.ledger.resolve())
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + '\n')
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()

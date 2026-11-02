"""Audit the final real-GPU run offline, including fail-closed negative cases."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import sys
import tempfile
from collections import Counter

from training.unified_rollout import PROJECT1, export_with_ledger
from training.recovery_sft import TOOLS
from training.recovery_sft_protocol_diagnostic import parse_required_call
from training.generation_trace import validate_trace


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify(run, tokenizer_path):
    sys.path.insert(0, str(PROJECT1 / 'src'))
    from adaptive_rollout.checkpoint import load_checkpoint
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, local_files_only=True)
    ledger_path = run / 'gpu/evidence/generation-ledger.jsonl'
    ledger = [json.loads(line) for line in ledger_path.read_text().splitlines()]
    assert len({g['response_id'] for g in ledger}) == len(ledger)
    token_results = []
    for trace in ledger:
        ids = trace['generated_token_ids']
        validate_trace(trace, trace['response_id'], trace['tool_call_ids'])
        identity = trace['policy_identity']
        assert sha(tokenizer_path / 'tokenizer.json') == identity['tokenizer_json_sha256']
        prompt = tokenizer.apply_chat_template(trace['visible_messages'], tools=TOOLS,
            tokenize=False, add_generation_prompt=True) + trace['forced_prefix']
        assert tokenizer.encode(prompt, add_special_tokens=False) == trace['prompt_token_ids']
        assert tokenizer.decode(ids, skip_special_tokens=False) == trace['raw_generated_text']
        assert not set(ids).intersection(tokenizer.all_special_ids), 'unexpected generated special token'
        # Every processor invocation precedes a still-incomplete call; stopping occurs
        # immediately after the first suffix accepted by the existing parser.
        for step in range(len(ids)):
            prefix = trace['forced_prefix'] + tokenizer.decode(ids[:step], skip_special_tokens=True)
            try:
                parse_required_call(prefix)
            except (ValueError, TypeError):
                pass
            else:
                raise AssertionError('generation continued beyond first complete JSON')
        parsed = parse_required_call(trace['forced_prefix'] + tokenizer.decode(ids, skip_special_tokens=True))
        assert all(trace['eos_masked_at_decoding_steps'])
        assert len(trace['eos_masked_at_decoding_steps']) == len(ids)
        assert trace['behavior_logprobs'] == [0.] * len(ids)
        assert len(trace['raw_model_logprobs']) == len(trace['decoding_model_logprobs']) == len(ids)
        assert identity['effective_generation']['prompt_example_rewritten'] is False
        assert not trace['full_support_sampling']
        token_results.append({'response_id': trace['response_id'], 'tokens': len(ids),
            'command': parsed['arguments']['command'], 'tool_call_ids': trace['tool_call_ids'],
            'raw_argmax_eos_steps': sum(i in (151643, 151645) for i in trace['raw_model_argmax_token_ids']),
            'max_raw_vs_processed_logprob_difference': max(abs(a-b) for a,b in
                zip(trace['raw_model_logprobs'], trace['decoding_model_logprobs']))})
    records = {}
    for name in ('root-000', 'restore-000'):
        path = run / 'records' / (name + '.json')
        original = json.loads(path.read_text())
        joined = json.loads(export_with_ledger(path, ledger_path).read_text())
        for cp in original['checkpoints']:
            load_checkpoint(Path(cp['path']))
            assert sha(Path(cp['path'])/'manifest.json') == cp['manifest_sha256']
        calls = {c['id']: c for c in original['tool_calls']}
        for g in joined['generations']:
            expected = next(t for t in token_results if t['response_id'] == g['response_id'])
            for call_id in g['tool_call_ids']:
                assert calls[call_id]['arguments']['command'] == expected['command']
        feedback = [m for m in joined['messages'] if m['role'] == 'tool']
        assert Counter(m['tool_call_id'] for m in feedback) == Counter(calls.keys())
        for message in feedback:
            value = json.loads(message['content'])
            assert value['returncode'] == message['extra']['returncode']
            assert value['output'] == message['extra']['raw_output']
        patch = Path(joined['raw_trajectory']).parent/'model.patch'
        assert sha(patch) == joined['patch_sha256']
        grade = next(Path(joined['regrade_job']).glob('*/verifier/reward.txt'))
        assert float(grade.read_text()) == joined['reward']
        tests = json.loads((grade.parent/'output.json').read_text())['tests']
        records[name] = {'reward': joined['reward'], 'termination': joined['termination'],
            'patch_bytes': patch.stat().st_size, 'patch_sha256': sha(patch),
            'origin_counts': dict(Counter(g['generation_origin'] for g in joined['generations'])),
            'tool_feedback_returncodes': [json.loads(m['content'])['returncode'] for m in feedback],
            'private_test_counts': dict(Counter(t['status'] for t in tests)),
            'restore_seconds': joined['summary'].get('restore_seconds'),
            'legacy_trainer_compatible': joined['rl_metadata']['direct_legacy_trainer_compatible']}
    restored = json.loads((run/'records/restore-000.rl.json').read_text())
    source = restored['restored_from_checkpoint']
    manifest, state = load_checkpoint(Path(source['path']))
    assert restored['messages'][:len(state['messages'])] == state['messages']
    new = [g for g in restored['generations'] if g['generation_origin'] == 'continuation']
    assert len(new) == 1 and new[0]['environment_checkpoint_before'] == source
    assert new[0]['root_state_identity'] is None
    assert manifest['files']['unstaged.patch'] == restored['patch_sha256']
    assert not (Path(source['path'])/'staged.patch').read_bytes()
    records['restore-000']['restore_checkpoint'] = source
    records['restore-000']['prefix_and_restored_file_patch_exact'] = True
    negatives = {}
    with tempfile.TemporaryDirectory(prefix='tc-final-negative-') as tmp:
        tmp = Path(tmp)
        def reject(label, record, ledger_file=ledger_path):
            probe = tmp/(label+'.json')
            probe.write_text(json.dumps(record))
            try:
                export_with_ledger(probe, ledger_file)
            except (ValueError, FileNotFoundError) as error:
                negatives[label] = str(error)
            else:
                raise AssertionError(label + ' incorrectly admitted')
        changed = copy.deepcopy(restored)
        changed['restored_from_checkpoint']['manifest_sha256'] = '0'*64
        reject('changed_manifest', changed)
        changed = copy.deepcopy(restored)
        changed['restored_from_checkpoint']['path'] = str(tmp/'missing-checkpoint')
        reject('missing_checkpoint', changed)
        changed = copy.deepcopy(restored)
        changed['restore_source_rollout_sha256'] = '0'*64
        reject('changed_source_record', changed)
        changed = copy.deepcopy(restored)
        raw = tmp/'changed-trajectory.json'
        raw.write_bytes(Path(restored['raw_trajectory']).read_bytes()+b'\n')
        changed['raw_trajectory'] = str(raw)
        reject('changed_trajectory', changed)
        wrong = copy.deepcopy(ledger)
        wrong[-1]['tool_call_ids'] = ['wrong-call']
        bad_ledger = tmp/'wrong-tool-ledger.jsonl'
        bad_ledger.write_text('\n'.join(json.dumps(g) for g in wrong)+'\n')
        reject('wrong_tool_mapping', restored, bad_ledger)
        root = json.loads((run/'records/root-000.json').read_text())
        root_raw = json.loads(Path(root['raw_trajectory']).read_text())
        for m in root_raw['messages']:
            ((m.get('extra') or {}).get('response') or {}).pop('tc_generation', None)
        raw.write_text(json.dumps(root_raw))
        root['raw_trajectory'] = str(raw);root['raw_trajectory_sha256'] = sha(raw)
        empty = tmp/'empty-ledger.jsonl';empty.write_text('')
        reject('missing_generation', root, empty)
    assert all(not r['legacy_trainer_compatible'] for r in records.values())
    return {'environment_acceptance_passed': True, 'task_repair_succeeded': False,
        'ledger_sha256': sha(ledger_path), 'actual_model_calls': len(ledger),
        'actual_generated_tokens': sum(r['tokens'] for r in token_results),
        'single_token_eos_outputs': 0, 'generation_audit': token_results,
        'records': records, 'negative_checks': negatives,
        'limits': ['Actor did not run a test command; private verifier tests did run.',
                   'Submit returncode=-1 is the existing Agent sentinel, not a shell failure.',
                   'Tool observations retain original merged output, not separate fabricated streams.',
                   'NF4 and legacy BF16 training remain numerically unaligned.']}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--tokenizer', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = verify(args.run.resolve(), args.tokenizer.resolve())
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2)+'\n')
    print(json.dumps(result, ensure_ascii=False, indent=2))

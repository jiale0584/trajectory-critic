"""Validate the real rejected-batch evidence on Mac without a pretrained model."""
import argparse
import ast
from collections import Counter
import io
import json
from pathlib import Path
import re
import tarfile

import torch

from actor.ab_prepare import code_hashes
from actor.checkpoint import state_sha
from actor.schema import file_sha, validate, write_new


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', type=Path, required=True)
    parser.add_argument('--reports', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    verification = json.loads((args.reports / 'local-archive-verification.json').read_text())
    assert file_sha(args.archive) == verification['sha256']
    prefix = 'trajectory-critic/training/artifacts/'
    arm = prefix + 'ab-v1/20261026-A-first/'
    common = prefix + 'ab-v1/20261026-common/checkpoint/'
    with tarfile.open(args.archive, 'r:gz') as archive:
        def read(name):
            return archive.extractfile(name).read()
        def load(name):
            return json.loads(read(name))
        train = [json.loads(line) for line in read(arm + 'round-000/steps.jsonl').splitlines()]
        dev = [json.loads(line) for line in read(arm + 'dev-000/steps.jsonl').splitlines()]
        frozen = load(prefix + 'ab-linux-freeze-001/freeze.json')
        assert code_hashes() == frozen['code_sha256']
        m = load(common + 'manifest.json')
        assert m['update_index'] == 0 and m['cursor']['role'] == 'raw_ab_common'
        training_state = torch.load(io.BytesIO(read(common + 'training.pt')), map_location='cpu', weights_only=False)
        assert not training_state['optimizer']['state']
        initial = load(arm + 'initial-state.json')
        assert state_sha(training_state['optimizer']) == initial['optimizer_sha256']
        assert initial['actor'] == m['actor_version']
        assert not any(name.endswith('/round-000/checkpoint/manifest.json') for name in archive.getnames())
        counters = {}
        syntax_examples = []
        for split, steps in (('train', train), ('dev', dev)):
            statuses, tool_statuses = Counter(), Counter()
            source_fence_errors = 0
            for step in steps:
                validate(step)
                assert step['behavior_version'] == m['behavior_version']
                evidence, action = step['tool_output_evidence'][0], step['actual_tool_arguments']
                statuses[evidence['status']] += 1
                name = action['name'] if action else 'parse_failure'
                tool_statuses[(name, evidence['status'])] += 1
                if name != 'edit_function' or evidence['status'] != 'tool_error':
                    continue
                content = action['arguments']['content']
                fence = re.fullmatch(r'```(?:python)?\s*\n(.*?)\n```', content.strip(), re.S)
                if not content.startswith('\n') or not fence or 'invalid syntax' not in evidence['stderr']:
                    continue
                try:
                    nodes = ast.parse(fence.group(1)).body
                except SyntaxError:
                    continue
                if (len(nodes) == 1 and isinstance(nodes[0], ast.FunctionDef) and not nodes[0].decorator_list
                    and nodes[0].name == action['arguments']['symbol'].split('.')[-1]):
                    source_fence_errors += 1
                    if len(syntax_examples) < 2:
                        syntax_examples.append({'split': split, 'episode_id': step['episode_id'],
                            'step_id': step['step_id'], 'raw_assistant_text': step['raw_assistant_text'],
                            'original_error': evidence['stderr'],
                            'offline_syntax_inspection_only': True, 'not_executed_or_regraded': True})
            counters[split] = {'decisions': len(steps), 'generated_tokens': sum(len(s['generated_token_ids']) for s in steps),
                'tool_statuses': dict(statuses),
                'by_tool_status': [{'tool': tool, 'status': status, 'count': count}
                    for (tool, status), count in sorted(tool_statuses.items())],
                'blank_line_single_complete_fence_errors': source_fence_errors}
        assert len(train) == 208 and len(dev) == 76
        assert all(s['terminal_reward'] == 0. for s in train)
        assert len({s['episode_id'] for s in train}) == 24
        summary = load('p2-ab002-ops/final-evidence-summary.json')
        assert summary['all_generated_tokens'] == counters['train']['generated_tokens'] + counters['dev']['generated_tokens']
        numerical = load('p2-ab002-ops/readonly-parity-diagnostic.json')
        assert numerical['max_absolute_error'] > numerical['frozen_tolerance'] == .1
        assert numerical['tokens_over_tolerance'] == 2
        assert numerical['source_files_unchanged'] and numerical['actor_behavior_optimizer_rng_unchanged']
        result = {'archive_sha256': verification['sha256'], 'raw_schema_and_behavior_hashes_validated': 284,
            'frozen_actor_code_matches': True, 'raw_common_checkpoint_update_index': 0,
            'raw_common_optimizer_empty': True, 'A_initial_actor_optimizer_matches_common': True,
            'rejected_batch_has_no_consumed_checkpoint': True, 'counts': counters,
            'original_training_rewards_all_zero': True, 'numerical_rejection_reproduced_read_only': True,
            'no_pretrained_model_loaded_on_Mac': True, 'new_samples': 0, 'optimizer_steps': 0,
            'syntax_examples': syntax_examples}
    write_new(args.output, result)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()

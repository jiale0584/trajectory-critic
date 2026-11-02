"""Run only S0 offline tests and emit small, explicitly mock-only evidence."""
import json
import socket
import sys
import unittest
from collections import Counter
from unittest.mock import patch

from . import tests
from .contract import ARE, ROOT, file_sha
from .development import PLAN
from training.analysis.review_research_direction import snapshot_one

OUT = ROOT / 'training/analysis/s0-acceptance.json'


def main():
    before = snapshot_one()
    extra = {str(p.relative_to(ARE)): file_sha(p) for p in (
        ARE / 'src/adaptive_rollout/checkpoint.py', ARE / 'src/adaptive_rollout/restore.py')}
    tests.HISTORICAL_RECORDS.clear()
    suite = unittest.defaultTestLoader.loadTestsFromModule(tests)
    # No test is allowed to open a paid endpoint, even accidentally.
    with patch.object(socket, 'socket', side_effect=AssertionError('S0 network forbidden')), \
         patch.object(socket, 'create_connection', side_effect=AssertionError('S0 network forbidden')):
        result = unittest.TextTestRunner(verbosity=2).run(suite)
    after = snapshot_one()
    unchanged = before == after and all(file_sha(ARE / p) == h for p, h in extra.items())
    no_paid_imports = not any(m in sys.modules for m in ('adaptive_rollout.runner', 'adaptive_rollout.model_budget', 'collect', 'litellm'))
    plan = json.loads(PLAN.read_text())
    stages = dict(Counter(s['stage'] for s in plan['states']))
    complete_records = len(tests.HISTORICAL_RECORDS) == sum(len(s['candidates']) for s in plan['states'])
    passed = (result.wasSuccessful() and not result.skipped and complete_records and unchanged
              and no_paid_imports and len(stages) >= 2)
    summary = {
        'schema': 'tc-s0-acceptance-v1', 's0_mock_contract_passed': passed,
        'ready_for_16_live_continuations': False,
        'tests_run': result.testsRun, 'test_failures': len(result.failures), 'test_errors': len(result.errors),
        'tests_skipped': len(result.skipped), 'plan_sha256': file_sha(PLAN),
        'implementation_sha256': {p.name: file_sha(p) for p in sorted(PLAN.parent.glob('*.py'))},
        'tokenization_contract': {'state_capacity': 6144, 'action_capacity': 2048, 'pad_id': 151643,
            'tokenizer_sha256': file_sha(ROOT / 'training/artifacts/gpu-execution-gpu-instance-e59af4d7/run-archive/training/outputs/critic-first-001/final-adapter/tokenizer.json'),
            'model_loaded': False, 'state_only_action_region': 'all padding with attention mask zero; independent of candidate'},
        'development_states': len(plan['states']), 'development_tasks': len({s['task_id'] for s in plan['states']}),
        'development_parents': len({s['parent'] for s in plan['states']}), 'stage_counts': stages,
        'candidate_count': len(tests.HISTORICAL_RECORDS),
        'historical_mock_action_attempts': sum(r['mock_repeats'] for r in tests.HISTORICAL_RECORDS),
        'paid_model_calls': 0, 'gpu_runs': 0, 'cloud_sandboxes': 0, 'new_real_rewards': 0,
        'project_one_unchanged': unchanged, 'paid_execution_modules_absent': no_paid_imports,
        'project_one_snapshot': before, 'additional_read_only_source_hashes': extra,
        'historical_representation_and_mock_records': tests.HISTORICAL_RECORDS,
        'synthetic_example': tests.SYNTHETIC_EXAMPLE,
        'supported_scope': [
            'Real ARE repository restore on a synthetic local Git fixture, including staged/unstaged/untracked state.',
            'Historical checkpoint payload/context admission and mock-only frozen action injection, NOT restoration of the four original task repositories.',
            'Fixed state token block; ordered tools; durable at-most-once attempt; no model query; explicit failure and budget records.'
        ],
        'live_gaps': [
            'No historical task-image/base repository restoration or real tool execution acceptance.',
            'No production mini-swe-agent observation formatter and suffix/resume bridge; mock JSON feedback is not claimed template-identical.',
            'No immutable behavior weights/runtime-environment pin or live request-level token/cost reservation and settlement.',
            'Mock timeout contract plus overrun detection is not a real process-tree timeout/cancellation implementation.',
            'No pristine regrade, true terminal reward or 16-run frozen live execution protocol.'
        ]}
    OUT.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + '\n')
    print(f'S0 mock contract passed={passed}; live 16-run readiness=False; evidence={OUT.relative_to(ROOT)}')
    if not passed:
        raise SystemExit(1)


if __name__ == '__main__':
    main()

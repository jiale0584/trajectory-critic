"""Freeze at most four result-exposed development tasks / eight pre-action states.

Select by task roster, visible targets, saved progress and call capacity, NEVER
terminal reward, final patch or model score. This is not a new confirmation set.
"""
import argparse
import json
import re
from pathlib import Path

from .contract import ROOT, Budget, Checkpoint, action_from_commands, canonical, digest, file_sha

PLAN = Path(__file__).with_name('development.json')
# Authored executable alternatives, not winner/loser branches and not final patches.
ROSTER = [
    {'task_prefix': 'instance_ansible__ansible-106909',
     'information': [('inspect multipart implementation', "cd /app && sed -n '1000,1130p' lib/ansible/module_utils/urls.py"),
                     ('locate multipart tests', 'cd /app && grep -R -n "prepare_multipart" test/units/module_utils/urls/')],
     'verification': [('focused multipart behavioral tests', 'cd /app && PYTHONPATH=lib python3 -m pytest test/units/module_utils/urls/test_prepare_multipart.py -q'),
                      ('broader URL module regression tests', 'cd /app && PYTHONPATH=lib python3 -m pytest test/units/module_utils/urls/ -q')],
     'information_evidence': ['lib/ansible/module_utils/urls.py', 'test/units/module_utils/urls/'],
     'verification_evidence': ['test/units/module_utils/urls/test_prepare_multipart.py']},
    {'task_prefix': 'instance_element-hq__element-web-44b988',
     'information': [('inspect integration component', 'cd /app && cat src/components/views/settings/SetIntegrationManager.tsx'),
                     ('inspect general settings container', 'cd /app && cat src/components/views/settings/tabs/user/GeneralUserSettingsTab.tsx')],
     'verification': [('general settings component tests', 'cd /app && yarn jest --runInBand test/components/views/settings/tabs/user/GeneralUserSettingsTab-test.tsx'),
                      ('security settings component tests', 'cd /app && yarn jest --runInBand test/components/views/settings/tabs/user/SecurityUserSettingsTab-test.tsx')],
     'information_evidence': ['SetIntegrationManager.tsx', 'GeneralUserSettingsTab.tsx'],
     'verification_evidence': ['GeneralUserSettingsTab-test.tsx', 'SecurityUserSettingsTab-test.tsx']},
    {'task_prefix': 'instance_future-architect__vuls-cc63',
     'information': [('inspect EOL configuration', "cd /app && sed -n '90,180p' config/os.go"),
                     ('inspect Ubuntu advisory mapping', "cd /app && sed -n '1,180p' gost/ubuntu.go")],
     'verification': [('EOL behavior tests', 'cd /app && go test ./config -run TestEOL -count=1'),
                      ('Ubuntu advisory mapping tests', 'cd /app && go test ./gost -run Ubuntu -count=1')],
     'information_evidence': ['config/os.go', 'gost/ubuntu.go'],
     'verification_evidence': ['config/os_test.go', 'gost/ubuntu_test.go']},
    {'task_prefix': 'instance_qutebrowser__qutebrowser-85b867',
     'information': [('inspect point/rectangle implementation', "cd /app && sed -n '780,870p' qutebrowser/utils/utils.py"),
                     ('inspect utility behavioral tests', 'cd /app && grep -n "parse_rect\\|QPoint\\|parse_point" tests/unit/utils/test_utils.py')],
     'verification': [('utility behavioral test suite', 'cd /app && python3 -m pytest tests/unit/utils/test_utils.py -q'),
                      ('syntax-only compilation check', 'cd /app && python3 -m py_compile qutebrowser/utils/utils.py')],
     'information_evidence': ['qutebrowser/utils/utils.py', 'tests/unit/utils/test_utils.py'],
     'verification_evidence': ['tests/unit/utils/test_utils.py', 'qutebrowser/utils/utils.py']},
]


def view(m):
    return {k: m[k] for k in ('role', 'content', 'reasoning_content', 'tool_calls', 'tool_call_id') if k in m}


def build_plan():
    sources = []
    with (ROOT / 'data/0b543e15ef46e1a5/continuations.jsonl').open() as f:
        for line in f:
            r = json.loads(line)
            if '/counterfactual-002/' not in r['lineage']['rollout_job']:
                continue
            if not any(r['task_id'].startswith(t['task_prefix']) for t in ROSTER):
                continue
            path = next(x['path'] for x in r['verification']['files'] if x['path'].endswith('mini-swe-agent.trajectory.json'))
            # Deliberately do not retain or inspect terminal_reward / final patch.
            sources.append({'task_id': r['task_id'], 'parent': r['parent_run_id'],
                            'sample_id': r['sample_id'], 'trace_path': path})
    selected, gaps = [], []
    for task in ROSTER:
        options = {'information': [], 'verification': []}
        rr = sorted((r for r in sources if r['task_id'].startswith(task['task_prefix'])),
                    key=lambda r: re.search(r'cf-\d+', r['trace_path']).group())
        for r in rr:
            trace_path = Path(r['trace_path'])
            trace = json.loads(trace_path.read_text())
            trace_sha = file_sha(trace_path)
            config = trace['info']['config']
            for cp_path in sorted((trace_path.parent / 'checkpoints').glob('step-*')):
                manifest = json.loads((cp_path / 'manifest.json').read_text())
                state = json.loads((cp_path / 'agent_state.json').read_text())
                n = len(state['messages'])
                if [view(m) for m in state['messages']] != [view(m) for m in trace['messages'][:n]]:
                    continue
                if not state['messages'] or state['messages'][-1]['role'] not in ('tool', 'user'):
                    continue
                remaining = config['agent']['step_limit'] - manifest['agent']['api_calls']
                if remaining < 1:
                    continue
                observed = canonical(state['messages'])
                patch_present = any((cp_path / f).stat().st_size for f in ('staged.patch', 'unstaged.patch'))
                for stage in options:
                    if (stage == 'verification') != bool(patch_present):
                        continue
                    markers = task[stage + '_evidence']
                    if all(marker in observed for marker in markers):
                        options[stage].append({**r, 'trace_sha256': trace_sha, 'checkpoint_path': str(cp_path),
                            'manifest_sha256': file_sha(cp_path / 'manifest.json'),
                            'step': manifest['step'], 'recorded_calls_remaining': remaining,
                            'recorded_agent_wall_limit': config['agent']['wall_time_limit_seconds'],
                            'recorded_elapsed_seconds': state.get('runtime_state', {}).get('elapsed_seconds'),
                            'source_config_sha256': digest(config), 'visible_evidence_markers': markers})
        parent = None
        for stage in ('information', 'verification'):
            pool = options[stage]
            if parent:
                pool = sorted(pool, key=lambda r: r['parent'] == parent)  # Prefer another parent, preserve source order.
            if not pool:
                gaps.append({'task_prefix': task['task_prefix'], 'stage': stage, 'reason': 'no eligible pre-action checkpoint with visible targets and remaining call capacity'})
                continue
            r = pool[0]
            cp = Checkpoint.load(r['checkpoint_path'], expected_manifest_sha=r['manifest_sha256'], expected_task=r['task_id'])
            candidates = []
            for i, (purpose, command) in enumerate(task[stage]):
                a = action_from_commands([command])
                candidates.append({'candidate_id': 'AB'[i], 'purpose': purpose, 'raw_message': a.raw,
                    'executable_hash': a.executable_hash, 'treatment_hash': a.treatment_hash, 'q': .5})
            assert candidates[0]['executable_hash'] != candidates[1]['executable_hash']
            selected.append({**r, 'state_id': f'S0-{len(selected)+1:02}', 'stage': stage,
                'checkpoint_fingerprint': cp.fingerprint, 'visible_prefix_hash': digest([view(m) for m in cp.agent['messages']]),
                'budget': Budget(model_calls=min(2, r['recorded_calls_remaining'])).as_dict(),
                'budget_scope': 'new explicit MOCK action budget, not a reconstructed live suffix envelope',
                'candidates': candidates, 'result_exposed_development_only': True})
            parent = r['parent']
    return {'schema': 'tc-s0-development-v1', 'selection': 'fixed task roster; source cf-ID then checkpoint step; visible targets/current checkpoint progress/remaining calls; prefer different parent; no reward or final-patch selection',
            'mode': 'executable_only', 'live_execution_authorized': False,
            'states': selected, 'gaps': gaps}


def verify_plan(plan):
    assert len(plan['states']) <= 8 and len({r['task_id'] for r in plan['states']}) <= 4
    assert len({r['state_id'] for r in plan['states']}) == len(plan['states'])
    assert len({r['checkpoint_fingerprint'] for r in plan['states']}) == len(plan['states'])
    for r in plan['states']:
        cp = Checkpoint.load(r['checkpoint_path'], expected_manifest_sha=r['manifest_sha256'], expected_task=r['task_id'])
        assert cp.fingerprint == r['checkpoint_fingerprint']
        assert file_sha(Path(r['trace_path'])) == r['trace_sha256']
        trace = json.loads(Path(r['trace_path']).read_text())
        n = len(cp.agent['messages'])
        assert [view(m) for m in cp.agent['messages']] == [view(m) for m in trace['messages'][:n]]
        assert digest(trace['info']['config']) == r['source_config_sha256']
        assert trace['info']['config']['agent']['step_limit'] - cp.manifest['agent']['api_calls'] == r['recorded_calls_remaining']
        assert digest([view(m) for m in cp.agent['messages']]) == r['visible_prefix_hash']
        assert all(marker in canonical(cp.agent['messages']) for marker in r['visible_evidence_markers'])
        assert r['recorded_calls_remaining'] >= r['budget']['model_calls']
        assert len(r['candidates']) == 2 and {c['candidate_id'] for c in r['candidates']} == {'A', 'B'}
        assert len({c['executable_hash'] for c in r['candidates']}) == 2
        for c in r['candidates']:
            from .contract import FrozenAction
            a = FrozenAction(c['raw_message'])
            assert a.executable_hash == c['executable_hash'] and a.treatment_hash == c['treatment_hash']
        assert all(c['q'] == .5 for c in r['candidates'])


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--freeze', action='store_true')
    args = p.parse_args()
    if args.freeze:
        plan = build_plan()
        verify_plan(plan)
        if PLAN.exists():
            if json.loads(PLAN.read_text()) != plan:
                raise ValueError('frozen S0 development plan differs; do not overwrite')
        else:
            PLAN.write_text(json.dumps(plan, ensure_ascii=False, indent=2) + '\n')
    else:
        plan = json.loads(PLAN.read_text())
        verify_plan(plan)
    print(f"Verified {len(plan['states'])} development states, {len(plan['gaps'])} explicit coverage gaps; no action execution.")


if __name__ == '__main__':
    main()

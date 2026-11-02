"""S0 contract tests. Only synthetic Git commands and Python mock handlers execute."""
import copy
import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from .contract import (ROOT, WORK, Budget, Checkpoint, ContractError, FrozenAction, MockModel,
                       MockToolExecutor, action_from_commands, are_modules, canonical,
                       clean_message, digest, execute_once, file_sha, git, parse, restore_local)
from .representation import encode

HISTORICAL_RECORDS = []
SYNTHETIC_EXAMPLE = {}


def run_git(repo, *args):
    return subprocess.check_output(['git', '-c', 'user.name=S0 Fixture',
        '-c', 'user.email=s0-fixture@example.invalid', '-C', str(repo), *args], stderr=subprocess.PIPE)


class TinyTokenizer:
    def encode(self, text, add_special_tokens=False):
        return list(text.encode())


class Clock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now


class ContractTests(unittest.TestCase):
    def setUp(self):
        WORK.mkdir(exist_ok=True)
        self.temp = tempfile.TemporaryDirectory(prefix='contract-', dir=WORK)
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.base = self.root / 'base'
        self.base.mkdir()
        run_git(self.base, 'init', '--quiet')
        (self.base / 'code.txt').write_text('base\n')
        run_git(self.base, 'add', 'code.txt')
        run_git(self.base, 'commit', '--quiet', '-m', 'Synthetic S0 base')
        (self.base / 'code.txt').write_text('staged\n')
        run_git(self.base, 'add', 'code.txt')
        (self.base / 'code.txt').write_text('checkpoint worktree\n')
        (self.base / 'scratch.txt').write_text('checkpoint untracked\n')
        state = {'messages': [{'role': 'system', 'content': 'Synthetic coding task.'},
                              {'role': 'user', 'content': 'Inspect code.txt; no result is known.'}],
                 'info': {'model_stats': {'api_calls': 3, 'instance_cost': .01},
                          'diagnostics_only': {'reward': 1, 'final_patch': 'FORBIDDEN_FUTURE'}},
                 'runtime_state': {'n_calls': 3, 'cost': .01, 'elapsed_seconds': 10}}
        create = are_modules()[0].create_checkpoint
        self.path = create(self.root / 'checkpoint', agent_state=state, step=3, task_id='synthetic-task',
                           run_id='synthetic-parent', repo_root=self.base)
        self.cp = Checkpoint.load(self.path, expected_manifest_sha=file_sha(self.path / 'manifest.json'), expected_task='synthetic-task')

    def run_action(self, commands=('inspect',), **kwargs):
        attempt = kwargs.pop('attempt_dir', self.root / 'attempt')
        w = self.root / (attempt.name + '-mock-workspace')
        w.mkdir(exist_ok=True)
        return execute_once(self.cp, action_from_commands(commands).raw, budget=kwargs.pop('budget', Budget()),
            attempt_dir=attempt, workspace=kwargs.pop('workspace', w),
            model=kwargs.pop('model', MockModel()), executor=kwargs.pop('executor', MockToolExecutor()), **kwargs)

    def test_real_are_restore_and_repeat_isolation(self):
        a = restore_local(self.cp, self.base, self.root / 'branch-a')
        self.assertEqual((a.path / 'code.txt').read_text(), 'checkpoint worktree\n')
        self.assertEqual((a.path / 'scratch.txt').read_text(), 'checkpoint untracked\n')
        self.assertEqual(git(a.path, 'diff', '--binary', '--cached', 'HEAD'), (self.path / 'staged.patch').read_bytes())
        def edit(w, timeout):
            self.assertFalse((w / '.s0-attempt-owner.json').exists())
            self.assertEqual(git(w, 'diff', '--binary'), (self.path / 'unstaged.patch').read_bytes())
            (w / 'code.txt').write_text('mock edit\n')
            (w / 'new.txt').write_text('mock branch file\n')
            return {'returncode': 0, 'output': 'MOCK edited fixture only'}
        result = self.run_action(('edit',), workspace=a, executor=MockToolExecutor({'edit': edit}))
        self.assertEqual(result['status'], 'completed_mock_action')
        b = restore_local(self.cp, self.base, self.root / 'branch-b')
        self.assertEqual((b.path / 'code.txt').read_text(), 'checkpoint worktree\n')
        self.assertFalse((b.path / 'new.txt').exists())
        self.assertEqual((self.base / 'code.txt').read_text(), 'checkpoint worktree\n')
        with self.assertRaises(FileExistsError):
            restore_local(self.cp, self.base, self.root / 'branch-a')

    def test_changed_execution_workspace_rejected(self):
        w = restore_local(self.cp, self.base, self.root / 'branch')
        (w.path / 'code.txt').write_text('unexpected mutation')
        with self.assertRaisesRegex(ContractError, 'no longer matches'):
            self.run_action(workspace=w)

    def test_checkpoint_identity_and_corruption(self):
        with self.assertRaises(ContractError):
            Checkpoint.load(self.path, expected_manifest_sha='bad', expected_task='synthetic-task')
        with self.assertRaises(ContractError):
            Checkpoint.load(self.path, expected_manifest_sha=self.cp.manifest_sha, expected_task='different-task')
        (self.path / 'unstaged.patch').write_text('corrupted')
        with self.assertRaises(ValueError):
            self.run_action()

    def test_restore_base_commit_mismatch(self):
        (self.base / 'code.txt').write_text('new base')
        run_git(self.base, 'add', 'code.txt')
        run_git(self.base, 'commit', '--quiet', '-m', 'Wrong synthetic base')
        with self.assertRaisesRegex(ValueError, 'HEAD does not match'):
            restore_local(self.cp, self.base, self.root / 'wrong-base-branch')

    def test_no_query_message_order_and_accounting(self):
        model, tools = MockModel(), MockToolExecutor()
        result = self.run_action(('first', 'second'), model=model, executor=tools)
        self.assertEqual(model.query_calls, 0)
        self.assertEqual([a['command'] for a in tools.calls], ['first', 'second'])
        self.assertEqual([m['role'] for m in result['messages']], ['system', 'user', 'assistant', 'tool', 'tool'])
        self.assertEqual(result['messages'][:2], self.cp.agent['messages'])
        for call, feedback in zip(result['messages'][2]['tool_calls'], result['messages'][3:]):
            self.assertEqual(call['id'], feedback['tool_call_id'])
        self.assertEqual(result['ledger']['model_calls'], 0)
        self.assertEqual(result['ledger']['remaining_model_calls'], 2)
        self.assertEqual(result['ledger']['tool_attempts'], 2)
        self.assertEqual(result['ledger']['remaining_tool_calls'], 0)
        self.assertEqual(result['ledger']['remaining_action_decisions'], 0)
        self.assertGreaterEqual(result['ledger']['wall_seconds'], 0)
        self.assertEqual(result['handoff_agent_state']['runtime_state']['n_calls'], 3)
        self.assertEqual(result['handoff_agent_state']['info']['model_stats']['api_calls'], 3)
        self.assertIsNone(result['reward'])
        self.assertFalse(result['live_suffix_ready'])
        self.assertTrue((self.root / 'attempt/raw_action.json').exists())
        events = [json.loads(line) for line in (self.root / 'attempt/events.jsonl').read_text().splitlines()]
        self.assertEqual(sum(e['event'] == 'tool_attempt_started' for e in events), 2)
        SYNTHETIC_EXAMPLE.update({'kind': 'synthetic mock example, NOT a task rollout',
            'messages': result['messages'], 'ledger': result['ledger'], 'reward': result['reward'],
            'status': result['status'], 'events': events})

    def test_idempotent_duplicate_and_conflicting_identity(self):
        tools = MockToolExecutor()
        first = self.run_action(executor=tools)
        self.assertEqual(first, self.run_action(executor=tools))
        self.assertEqual(len(tools.calls), 1)
        with self.assertRaisesRegex(ContractError, 'conflicting'):
            self.run_action(('different',), executor=tools)
        path = self.root / 'attempt/result.json'
        saved = json.loads(path.read_text())
        saved['binding'] = 'tampered'
        path.write_text(json.dumps(saved))
        with self.assertRaisesRegex(ContractError, 'result identity'):
            self.run_action(executor=tools)
        self.assertEqual(len(tools.calls), 1)

    def test_interrupted_attempt_never_reexecutes(self):
        def crash(w, timeout):
            (w / 'partial-effect.txt').write_text('partial mock side effect')
            raise KeyboardInterrupt('simulated process interruption')
        tools = MockToolExecutor({'crash': crash})
        with self.assertRaises(KeyboardInterrupt):
            self.run_action(('crash',), executor=tools)
        with self.assertRaisesRegex(ContractError, 'uncertain'):
            self.run_action(('crash',), executor=tools)
        self.assertEqual(len(tools.calls), 1)

    def test_new_attempt_cannot_reuse_previous_workspace(self):
        workspace = self.root / 'shared-workspace'
        workspace.mkdir()
        self.run_action(workspace=workspace)
        with self.assertRaisesRegex(ContractError, 'workspace already used'):
            self.run_action(workspace=workspace, attempt_dir=self.root / 'repeat')

    def test_parameter_bytes_and_treatments(self):
        command = "cd /app && printf '%s\\n' 'x  y' | sed -n '1p'; echo \"$X\" # keep this\n"
        raw = json.dumps({'role': 'assistant', 'content': 'original prose', 'reasoning_content': 'reasoning',
                         'tool_calls': [{'id': 'random', 'function': {'name': 'bash', 'arguments': json.dumps({'command': command})}}]})
        executable, full = FrozenAction(raw), FrozenAction(raw, 'full_assistant')
        self.assertEqual(executable.raw, raw)
        self.assertEqual(executable.message['extra']['actions'][0]['command'], command)
        self.assertEqual(full.executable_hash, executable.executable_hash)
        self.assertNotEqual(full.treatment_hash, executable.treatment_hash)
        self.assertEqual(full.message['reasoning_content'], 'reasoning')
        self.assertNotIn('reasoning_content', executable.message)
        workspace = self.root / 'full-assistant-workspace'
        workspace.mkdir()
        r = execute_once(self.cp, raw, mode='full_assistant', budget=Budget(),
            attempt_dir=self.root / 'full-assistant-attempt', workspace=workspace,
            model=MockModel(), executor=MockToolExecutor())
        self.assertEqual(r['messages'][2]['reasoning_content'], 'reasoning')
        self.assertEqual(r['messages'][2]['content'], 'original prose')

    def test_formats_reject_whole_bundle_and_save_error(self):
        invalid = ['{', '{"role":"assistant","tool_calls":[],"role":"assistant"}',
                   canonical({'role': 'assistant', 'tool_calls': [{'function': None}]})]
        good = parse(action_from_commands(['valid']).raw)
        invalid.append(canonical({**good, 'parallel_tool_calls': True}))
        bad = copy.deepcopy(good['tool_calls'][0])
        bad['function']['name'] = 'unknown'
        invalid.append(canonical({**good, 'tool_calls': good['tool_calls'] + [bad]}))
        for i, raw in enumerate(invalid):
            tools = MockToolExecutor()
            w = self.root / f'format-work-{i}'
            w.mkdir()
            r = execute_once(self.cp, raw, budget=Budget(), attempt_dir=self.root / f'format-{i}',
                             workspace=w, model=MockModel(), executor=tools)
            self.assertEqual(r['status'], 'format_error')
            self.assertEqual(tools.calls, [])
            self.assertEqual(r['messages'], self.cp.agent['messages'])

    def test_tool_and_decision_budget_rejection(self):
        for i, budget in enumerate((Budget(tool_calls=0), Budget(action_decisions=0))):
            r = self.run_action(budget=budget, attempt_dir=self.root / f'budget-{i}')
            self.assertEqual(r['status'], 'budget_rejected')
            self.assertEqual(r['ledger']['tool_attempts'], 0)
        with self.assertRaises(ContractError):
            Budget(model_calls=True)
        with self.assertRaises(ContractError):
            Budget(wall_seconds=float('nan'))

    def test_nonzero_result_is_feedback_not_reward(self):
        tools = MockToolExecutor({'bad-test': lambda w,t: {'returncode': 1, 'output': 'MOCK test failed'}})
        r = self.run_action(('bad-test', 'after-test'), executor=tools)
        self.assertEqual(r['feedback'][0]['status'], 'nonzero_return')
        self.assertEqual(len(tools.calls), 2)
        self.assertIsNone(r['reward'])

    def test_timeout_error_and_malformed_feedback(self):
        def timeout(w, limit):
            raise TimeoutError('mock tool deadline')
        def error(w, limit):
            raise RuntimeError('mock execution error')
        for i, (handler, status) in enumerate(((timeout, 'tool_timeout'), (error, 'tool_error_uncertain'),
                                             (lambda w,t: None, 'feedback_format_error'))):
            tools = MockToolExecutor({'fail': handler})
            r = self.run_action(('fail', 'must-not-run'), executor=tools, attempt_dir=self.root / f'error-{i}')
            self.assertEqual(r['status'], status)
            self.assertEqual(len(tools.calls), 1)
            self.assertEqual(r['feedback'][1]['status'], 'not_executed')
            self.assertEqual(r['ledger']['remaining_tool_calls'], 1)

    def test_wall_and_per_tool_overrun(self):
        for i, advance in enumerate((.6, 2.0)):
            clock = Clock()
            def slow(w, timeout):
                clock.now += advance
                return {'returncode': 0, 'output': 'MOCK delayed'}
            r = self.run_action(('slow', 'skipped'), budget=Budget(wall_seconds=1, tool_timeout=.5),
                executor=MockToolExecutor({'slow': slow}), clock=clock, attempt_dir=self.root / f'wall-{i}')
            self.assertEqual(r['status'], 'tool_timeout' if i == 0 else 'wall_budget_exhausted')
            self.assertEqual(r['ledger']['tool_attempts'], 1)
        self.assertEqual(r['ledger']['remaining_wall_seconds'], 0)

    def test_no_future_fields_and_fixed_state_representation(self):
        visible = self.cp.visible(Budget(), {'kind': 'mock'})
        self.assertNotIn('FORBIDDEN_FUTURE', canonical(visible))
        self.assertNotIn('diagnostics_only', canonical(visible))
        short, long = action_from_commands(['read']), action_from_commands(['read ' + 'x' * 200])
        # Force state clipping to make dynamic-history regressions observable.
        visible['messages'][1]['content'] = 'historical context ' * 100
        opts = dict(state_capacity=256, action_capacity=1500, pad_id=0)
        a, b = encode(visible, short, TinyTokenizer(), **opts), encode(visible, long, TinyTokenizer(), **opts)
        s = encode(visible, None, TinyTokenizer(), state_only=True, **opts)
        self.assertEqual(a.state_ids, b.state_ids)
        self.assertEqual(a.state_ids, s.state_ids)
        self.assertEqual(a.state_mask, s.state_mask)
        self.assertEqual(s.input_ids, encode(visible, long, TinyTokenizer(), state_only=True, **opts).input_ids)
        self.assertEqual(s.attention_mask, encode(visible, short, TinyTokenizer(), state_only=True, **opts).attention_mask)
        self.assertEqual(len(a.input_ids), 1756)
        self.assertEqual(s.attention_mask[256:], (0,) * 1500)
        self.assertGreater(a.state_original_tokens, 256)
        with self.assertRaisesRegex(ContractError, 'never silently truncate'):
            encode(visible, long, TinyTokenizer(), state_capacity=256, action_capacity=8)

    def test_partial_checkpoint_and_protected_output_rejection(self):
        state = self.cp.agent
        state['messages'].append(action_from_commands(['pending']).message)
        create = are_modules()[0].create_checkpoint
        path = create(self.root / 'partial-cp', agent_state=state, step=3, task_id='synthetic-task',
                      run_id='synthetic-parent', repo_root=self.base)
        with self.assertRaises(ContractError):
            Checkpoint.load(path, expected_manifest_sha=file_sha(path / 'manifest.json'), expected_task='synthetic-task')
        with self.assertRaises(ContractError):
            self.run_action(attempt_dir=ROOT / 'must-not-write')


class HistoricalDevelopmentTests(unittest.TestCase):
    def test_frozen_states_tokens_and_two_isolated_mock_repeats(self):
        from tokenizers import Tokenizer
        from .development import PLAN, verify_plan
        plan = json.loads(PLAN.read_text())
        verify_plan(plan)
        token_path = ROOT / 'training/artifacts/gpu-execution-gpu-instance-e59af4d7/run-archive/training/outputs/critic-first-001/final-adapter/tokenizer.json'
        tokenizer = Tokenizer.from_file(str(token_path))
        class OfflineTokenizer:
            def encode(self, text, add_special_tokens=False):
                return tokenizer.encode(text, add_special_tokens=add_special_tokens).ids
        WORK.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(prefix='historical-', dir=WORK) as td:
            for r in plan['states']:
                cp = Checkpoint.load(r['checkpoint_path'], expected_manifest_sha=r['manifest_sha256'], expected_task=r['task_id'])
                budget = Budget(**r['budget'])
                visible = cp.visible(budget, {'source_config_sha256': r['source_config_sha256'], 'mode': 'mock_only'})
                self.assertEqual(visible['messages'], [clean_message(m) for m in cp.agent['messages']])
                state_only = encode(visible, None, OfflineTokenizer(), state_only=True)
                for c in r['candidates']:
                    action = FrozenAction(c['raw_message'])
                    full = encode(visible, action, OfflineTokenizer())
                    self.assertEqual(full.state_ids, state_only.state_ids)
                    self.assertEqual(full.state_mask, state_only.state_mask)
                    self.assertEqual(len(full.input_ids), 8192)
                    for repeat in range(2):
                        directory = Path(td) / f"{r['state_id']}-{c['candidate_id']}-{repeat}"
                        directory.mkdir()
                        workspace = directory / 'workspace'
                        workspace.mkdir()
                        def isolated(w, timeout):
                            self.assertFalse((w / 'mock-marker').exists())
                            (w / 'mock-marker').write_text('mock mutation; not task code')
                            return {'returncode': 0, 'output': 'MOCK fixture, not historical command output'}
                        tools = MockToolExecutor({a['arguments']['command']: isolated for a in action.executable})
                        model = MockModel()
                        # The paid/local-shell execution path must not be entered.
                        with patch('subprocess.Popen', side_effect=AssertionError('no historical shell execution')):
                            result = execute_once(cp, action.raw, budget=budget, attempt_dir=directory / 'attempt',
                                workspace=workspace, model=model, executor=tools)
                        self.assertEqual(result['status'], 'completed_mock_action')
                        self.assertEqual(model.query_calls, 0)
                        self.assertIsNone(result['reward'])
                        self.assertEqual(result['prefix_hash'], digest(cp.agent['messages']))
                    HISTORICAL_RECORDS.append({'state_id': r['state_id'], 'stage': r['stage'],
                        'candidate': c['candidate_id'], 'executable_hash': action.executable_hash,
                        'state_token_hash': digest(full.state_ids), 'state_mask_hash': digest(full.state_mask),
                        'state_original_tokens': full.state_original_tokens,
                        'shared_state_equal': True, 'mock_repeats': 2, 'model_queries': 0,
                        'historical_command_executed': False, 'reward': None,
                        'repository_restore_scope': 'historical messages/identity only; synthetic empty workspace'})

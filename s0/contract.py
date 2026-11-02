"""Frozen actions, read-only ARE checkpoint bridge, and mock-only single-step runner.

This module never imports the paid collector, model provider, agent resume loop,
or local-shell environment. Historical commands are DATA, never shell input.
"""
from __future__ import annotations

import copy
import importlib
import json
import math
import os
import subprocess
import sys
import time
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ARE = ROOT.parent / 'adaptive-rollout-engine'
WORK = ROOT / 'training/artifacts/s0-local'
PAYLOAD = {'agent_state.json', 'staged.patch', 'unstaged.patch', 'untracked.tar.gz', 'git_status.txt'}


class ContractError(ValueError):
    pass


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False)


def digest(value):
    return sha256(canonical(value).encode()).hexdigest()


def file_sha(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def no_duplicates(pairs):
    out = {}
    for k, v in pairs:
        if k in out:
            raise ContractError(f'duplicate JSON key: {k}')
        out[k] = v
    return out


def parse(text):
    try:
        value = json.loads(text, object_pairs_hook=no_duplicates)
        canonical(value)  # Reject nonfinite JSON too.
        return value
    except (ValueError, TypeError) as exc:
        raise ContractError(f'invalid JSON: {exc}') from exc


def write_new(path, value):
    with Path(path).open('x') as f:
        f.write(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
        f.flush()
        os.fsync(f.fileno())


def owned(path):
    path = Path(path).resolve()
    if path == WORK or not path.is_relative_to(WORK):
        raise ContractError('S0 writable paths must be below training/artifacts/s0-local/')
    return path


def are_modules():
    """Import ONLY the empty package + pure-stdlib checkpoint/restore modules."""
    source = ARE / 'src'
    old = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(source))
    try:
        checkpoint = importlib.import_module('adaptive_rollout.checkpoint')
        restore = importlib.import_module('adaptive_rollout.restore')
        for mod in (checkpoint, restore):
            if Path(mod.__file__).resolve().parent != source / 'adaptive_rollout':
                raise ContractError('unexpected ARE module origin')
        return checkpoint, restore
    finally:
        sys.path.pop(0)
        sys.dont_write_bytecode = old


def clean_message(m):
    out = {'role': m['role'], 'content': m.get('content') or ''}
    if not isinstance(out['content'], str):
        raise ContractError('S0 supports text messages only')
    if m.get('reasoning_content'):
        out['reasoning_content'] = m['reasoning_content']
    if m.get('tool_calls'):
        out['tool_calls'] = [
            {'name': c['function']['name'], 'arguments': parse(c['function']['arguments'])}
            for c in m['tool_calls']]
    return out


def closed_boundary(messages):
    if not messages or messages[-1].get('role') not in ('tool', 'user', 'system'):
        raise ContractError('checkpoint is terminal or not a completed action boundary')
    pending = set()
    for m in messages:
        role = m.get('role')
        if role == 'exit':
            raise ContractError('terminal checkpoint')
        if role == 'assistant':
            if pending:
                raise ContractError('unanswered tool calls')
            ids = [c['id'] for c in (m.get('tool_calls') or [])]
            if len(ids) != len(set(ids)):
                raise ContractError('duplicate tool call IDs')
            pending.update(ids)
        elif role == 'tool':
            if m.get('tool_call_id') not in pending:
                raise ContractError('orphan tool feedback')
            pending.remove(m['tool_call_id'])
    if pending:
        raise ContractError('pending action feedback')


@dataclass(frozen=True)
class Checkpoint:
    path: Path
    manifest_json: str
    agent_json: str
    manifest_sha: str

    @classmethod
    def load(cls, path, *, expected_manifest_sha, expected_task):
        path = Path(path).resolve()
        if file_sha(path / 'manifest.json') != expected_manifest_sha:
            raise ContractError('checkpoint manifest identity mismatch')
        manifest = parse((path / 'manifest.json').read_text())
        if manifest.get('checkpoint_version') != 1 or set(manifest.get('files', {})) != PAYLOAD:
            raise ContractError('unsupported/incomplete checkpoint payload schema')
        if manifest['task_id'] != expected_task:
            raise ContractError('checkpoint task mismatch')
        checkpoint, _ = are_modules()
        manifest, state = checkpoint.load_checkpoint(path)
        closed_boundary(state['messages'])
        calls = state.get('runtime_state', {}).get('n_calls', state['info']['model_stats']['api_calls'])
        if calls != manifest['agent']['api_calls'] or calls != state['info']['model_stats']['api_calls'] or len(state['messages']) != manifest['agent']['message_count']:
            raise ContractError('checkpoint runtime counters disagree')
        return cls(path, canonical(manifest), canonical(state), expected_manifest_sha)

    @property
    def manifest(self):
        return parse(self.manifest_json)

    @property
    def agent(self):
        return parse(self.agent_json)

    @property
    def fingerprint(self):
        m = self.manifest
        return digest({k: m.get(k) for k in ('checkpoint_version', 'task_id', 'run_id', 'step', 'repo', 'agent', 'files')})

    def visible(self, budget, policy):
        # No source outcome, current/final patch, trace suffix, provider extras or usage.
        return {'schema': 'tc-s0-visible-v1', 'budget': budget.as_dict(),
                'policy': copy.deepcopy(policy),
                'messages': [clean_message(m) for m in self.agent['messages']]}

    def revalidate(self):
        fresh = self.load(self.path, expected_manifest_sha=self.manifest_sha,
                          expected_task=self.manifest['task_id'])
        if fresh.agent_json != self.agent_json:
            raise ContractError('checkpoint state changed after admission')


@dataclass(frozen=True)
class FrozenAction:
    raw: str
    mode: str = 'executable_only'

    def __post_init__(self):
        m = parse(self.raw)
        if self.mode not in ('executable_only', 'full_assistant') or not isinstance(m, dict) or m.get('role') != 'assistant':
            raise ContractError('invalid treatment/assistant message')
        if set(m) - {'role', 'content', 'reasoning_content', 'tool_calls'}:
            raise ContractError('unsupported assistant envelope (including parallel/execution options)')
        calls = m.get('tool_calls')
        if not isinstance(calls, list) or not calls:
            raise ContractError('nonempty executable tool list required')
        for c in calls:
            if not isinstance(c, dict) or not isinstance(c.get('function'), dict) or set(c['function']) != {'name', 'arguments'}:
                raise ContractError('invalid tool call structure')
            if set(c) - {'id', 'type', 'function'} or c.get('type', 'function') != 'function':
                raise ContractError('unsupported tool-call envelope')
            f = c['function']
            if f['name'] != 'bash' or not isinstance(f['arguments'], str):
                raise ContractError('S0 only supports bash JSON argument strings')
            args = parse(f['arguments'])
            if not isinstance(args, dict) or set(args) != {'command'} or not isinstance(args['command'], str) or not args['command'].strip():
                raise ContractError('unsupported bash arguments')
        for key in ('content', 'reasoning_content'):
            if m.get(key) is not None and not isinstance(m[key], str):
                raise ContractError('assistant content must be text')

    @property
    def executable(self):
        return [{'name': c['function']['name'], 'arguments': parse(c['function']['arguments'])}
                for c in parse(self.raw)['tool_calls']]

    @property
    def executable_hash(self):
        return digest(self.executable)

    @property
    def message(self):
        raw = parse(self.raw)
        m = {'role': 'assistant', 'content': 'Execute the frozen candidate action.'}
        if self.mode == 'full_assistant':
            m['content'] = raw.get('content') or ''
            if raw.get('reasoning_content'):
                m['reasoning_content'] = raw['reasoning_content']
        m['tool_calls'] = []
        m['extra'] = {'actions': []}
        for i, a in enumerate(self.executable):
            call_id = f's0-{self.executable_hash[:16]}-{i}'
            m['tool_calls'].append({'id': call_id, 'type': 'function', 'function': {
                'name': a['name'], 'arguments': canonical(a['arguments'])}})
            m['extra']['actions'].append({**a['arguments'], 'tool_call_id': call_id})
        return m

    @property
    def treatment_hash(self):
        return digest({'mode': self.mode, 'message': clean_message(self.message)})


def action_from_commands(commands, **kwargs):
    return FrozenAction(canonical({'role': 'assistant', 'content': '', 'tool_calls': [
        {'type': 'function', 'function': {'name': 'bash', 'arguments': canonical({'command': c})}}
        for c in commands]}), **kwargs)


@dataclass(frozen=True)
class Budget:
    model_calls: int = 2
    tool_calls: int = 2
    wall_seconds: float = 5.0
    tool_timeout: float = 1.0
    action_decisions: int = 1

    def __post_init__(self):
        for k in ('model_calls', 'tool_calls', 'action_decisions'):
            if type(getattr(self, k)) is not int or getattr(self, k) < 0:
                raise ContractError('invalid integer budget')
        for k in ('wall_seconds', 'tool_timeout'):
            v = getattr(self, k)
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v <= 0:
                raise ContractError('invalid wall/tool budget')

    def as_dict(self):
        return dict(vars(self))


def git(repo, *args):
    return subprocess.check_output(['git', '-C', str(repo), *args],
                                   stderr=subprocess.PIPE)


def repo_snapshot(repo):
    untracked = git(repo, 'ls-files', '--others', '--exclude-standard', '-z').decode().split('\0')
    return digest({'head': git(repo, 'rev-parse', 'HEAD').decode().strip(),
        'index': sha256(git(repo, 'diff', '--no-ext-diff', '--binary', '--cached', 'HEAD')).hexdigest(),
        'worktree': sha256(git(repo, 'diff', '--no-ext-diff', '--binary')).hexdigest(),
        'untracked': {p: file_sha(repo / p) for p in untracked if p}})


@dataclass(frozen=True)
class RestoredWorkspace:
    path: Path
    checkpoint_fingerprint: str
    initial_snapshot: str


def restore_local(cp, base_repo, branch_dir):
    """Fresh owned local clone -> real ARE restore. Never reset an existing target."""
    cp.revalidate()
    base_repo, branch_dir = Path(base_repo).resolve(), owned(branch_dir)
    if branch_dir.is_relative_to(cp.path) or branch_dir.is_relative_to(base_repo):
        raise ContractError('invalid restore destination')
    if not base_repo.is_dir() or git(base_repo, 'rev-parse', '--show-toplevel').decode().strip() != str(base_repo):
        raise ContractError('base source must be a local repository root')
    branch_dir.mkdir(exist_ok=False)
    repo = branch_dir / 'workspace'
    subprocess.run(['git', 'clone', '--no-local', '--no-hardlinks',
                    '--quiet', str(base_repo), str(repo)], check=True, capture_output=True)
    if git(repo, 'rev-parse', '--show-toplevel').decode().strip() != str(repo):
        raise ContractError('restore target is not the owned repository')
    _, restore = are_modules()
    restore.restore_repository(cp.path, repo, clean_target=False)
    for filename, args in [('staged.patch', ('diff', '--no-ext-diff', '--binary', '--cached', 'HEAD')),
                           ('unstaged.patch', ('diff', '--no-ext-diff', '--binary'))]:
        if git(repo, *args) != (cp.path / filename).read_bytes():
            raise ContractError('restored index/worktree patch mismatch')
    return RestoredWorkspace(repo, cp.fingerprint, repo_snapshot(repo))


class MockModel:
    def __init__(self):
        self.query_calls = 0

    def query(self, *args, **kwargs):
        self.query_calls += 1
        raise RuntimeError('S0 must not query a behavior model')


class MockToolExecutor:
    """Exact command dispatch to Python handlers, NEVER subprocess/shell execution."""
    def __init__(self, handlers=None):
        self.handlers = handlers or {}
        self.calls = []

    def execute(self, action, workspace, *, timeout):
        self.calls.append(copy.deepcopy(action))
        handler = self.handlers.get(action['command'])
        if handler:
            return handler(Path(workspace), timeout)
        return {'returncode': 0, 'output': 'MOCK ONLY: command recorded, not executed.'}


def execute_once(cp, raw_action, *, budget, attempt_dir, workspace, model, executor,
                 mode='executable_only', clock=time.monotonic):
    """At-most-once per durable attempt. No resume/query/retry, even after a crash.

    A completed duplicate returns its saved result. An interrupted attempt is
    uncertain and must NOT be replayed. A new repeat requires a new attempt and
    independently restored workspace. This is not a production exactly-once service.
    """
    if not isinstance(model, MockModel) or not isinstance(executor, MockToolExecutor):
        raise ContractError('S0 accepts mock model/tools only')
    cp.revalidate()
    proof = workspace if isinstance(workspace, RestoredWorkspace) else None
    workspace_evidence = 'are_restored_local_repository' if proof else 'messages_only_mock_workspace'
    attempt_dir, workspace = owned(attempt_dir), owned(proof.path if proof else workspace)
    if not workspace.is_dir():
        raise ContractError('workspace must be a disposable local directory')
    # Bind even malformed raw text so repeated invalid attempts are reproducible.
    binding = digest({'checkpoint': cp.fingerprint, 'raw_sha256': sha256(raw_action.encode()).hexdigest(),
                      'manifest_sha256': cp.manifest_sha, 'mode': mode, 'budget': budget.as_dict(), 'workspace_evidence': workspace_evidence})
    if not attempt_dir.exists() and proof and (proof.checkpoint_fingerprint != cp.fingerprint or repo_snapshot(workspace) != proof.initial_snapshot):
        raise ContractError('execution workspace no longer matches admitted checkpoint')
    # Ownership metadata must stay OUTSIDE the task worktree: adding an
    # untracked marker inside it would itself violate pre-action state equality.
    owner_file = owned(workspace.parent / (workspace.name + '.s0-owner.json'))
    if not attempt_dir.exists() and owner_file.exists():
        raise ContractError('workspace already used by another attempt; restore a fresh branch')
    try:
        attempt_dir.mkdir(exist_ok=False)
    except FileExistsError:
        if not (attempt_dir / 'identity.json').exists():
            raise ContractError('interrupted/uncertain attempt admission')
        if parse((attempt_dir / 'identity.json').read_text())['binding'] != binding:
            raise ContractError('conflicting attempt identity')
        if not (attempt_dir / 'result.json').exists():
            raise ContractError('interrupted/uncertain attempt: automatic retry forbidden')
        saved = parse((attempt_dir / 'result.json').read_text())
        if saved.get('binding') != binding or saved.get('checkpoint') != cp.fingerprint or saved.get('mock_only') is not True:
            raise ContractError('saved attempt result identity mismatch')
        return saved
    write_new(attempt_dir / 'identity.json', {'binding': binding, 'checkpoint': cp.fingerprint,
        'manifest_sha256': cp.manifest_sha, 'workspace_evidence': workspace_evidence,
        'initial_budget': budget.as_dict(), 'checkpoint_model_calls': cp.manifest['agent']['api_calls'],
        'restored_repository_snapshot': proof.initial_snapshot if proof else None})
    write_new(attempt_dir / 'raw_action.json', {'text': raw_action, 'sha256': sha256(raw_action.encode()).hexdigest(), 'mode': mode})
    write_new(owner_file, {'attempt': str(attempt_dir), 'binding': binding})
    journal = attempt_dir / 'events.jsonl'

    def event(kind, **fields):
        with journal.open('a') as f:
            f.write(canonical({'event': kind, **fields}) + '\n')
            f.flush()
            os.fsync(f.fileno())

    messages = copy.deepcopy(cp.agent['messages'])
    prefix_hash = digest(messages)
    ledger = {'initial': budget.as_dict(), 'model_calls': 0, 'model_input_tokens': 0,
              'model_output_tokens': 0, 'model_usd': '0', 'action_decisions': 0,
              'tool_attempts': 0, 'wall_seconds': 0.0, 'simulation_only': True}
    start = clock()
    status = 'format_error'
    outputs = []
    error = None
    event('attempt_started', prefix_hash=prefix_hash, ledger=copy.deepcopy(ledger))
    try:
        action = FrozenAction(raw_action, mode)
        event('action_validated', executable=action.executable, executable_hash=action.executable_hash,
              treatment_hash=action.treatment_hash)
        if budget.action_decisions < 1 or len(action.executable) > budget.tool_calls:
            status = 'budget_rejected'
        else:
            ledger['action_decisions'] = 1
            message = action.message
            messages.append(message)
            status = 'completed_mock_action'
            stop = False
            for i, args in enumerate(message['extra']['actions']):
                if stop:
                    output = {'returncode': -1, 'output': '', 'status': 'not_executed'}
                else:
                    remaining = budget.wall_seconds - (clock() - start)
                    if remaining <= 0:
                        output = {'returncode': -1, 'output': '', 'status': 'not_executed_budget'}
                        status, stop = 'wall_budget_exhausted', True
                    else:
                        ledger['tool_attempts'] += 1
                        event('tool_attempt_started', index=i, arguments=args, ledger=copy.deepcopy(ledger))
                        tool_start = clock()
                        timeout = min(remaining, budget.tool_timeout)
                        output = None
                        try:
                            output = executor.execute(copy.deepcopy(args), workspace,
                                timeout=timeout)
                            if not isinstance(output, dict) or type(output.get('returncode')) is not int or not isinstance(output.get('output'), str):
                                raise ContractError('malformed tool feedback')
                            try:
                                canonical(output)
                            except (ValueError, TypeError) as exc:
                                raise ContractError('non-JSON tool feedback') from exc
                            output = {**output, 'status': 'ok' if output['returncode'] == 0 else 'nonzero_return'}
                            if clock() - start > budget.wall_seconds:
                                status, stop = 'wall_budget_exhausted', True
                            elif clock() - tool_start > timeout:
                                output['status'] = 'timeout_overrun'
                                status, stop = 'tool_timeout', True
                        except TimeoutError as exc:
                            output = {'returncode': -1, 'output': '', 'status': 'timeout', 'error': str(exc)}
                            status, stop = 'tool_timeout', True
                        except ContractError as exc:
                            output = {'returncode': -1, 'output': '', 'status': 'feedback_format_error',
                                      'error': str(exc), 'raw_feedback_repr': repr(output)}
                            status, stop = 'feedback_format_error', True
                        except Exception as exc:
                            output = {'returncode': -1, 'output': '', 'status': 'error',
                                      'error_type': type(exc).__name__, 'error': str(exc)}
                            status, stop = 'tool_error_uncertain', True
                        event('tool_attempt_finished', index=i, feedback=output)
                outputs.append(output)
                messages.append({'role': 'tool', 'tool_call_id': args['tool_call_id'],
                    'content': canonical(output), 'extra': {'s0_mock_feedback': True}})
    except ContractError as exc:
        error = str(exc)
        event('format_error', error=error)
    ledger['wall_seconds'] = max(0.0, clock() - start)
    ledger['remaining_model_calls'] = budget.model_calls
    ledger['remaining_tool_calls'] = budget.tool_calls - ledger['tool_attempts']
    ledger['remaining_action_decisions'] = budget.action_decisions - ledger['action_decisions']
    ledger['remaining_wall_seconds'] = max(0.0, budget.wall_seconds - ledger['wall_seconds'])
    handoff = copy.deepcopy(cp.agent)
    handoff['messages'] = messages
    # Physical model counters/cost remain unchanged: injected tools are NOT LM calls.
    result = {'schema': 'tc-s0-attempt-v1', 'binding': binding, 'status': status, 'error': error,
              'checkpoint': cp.fingerprint, 'prefix_hash': prefix_hash,
              'messages': messages, 'feedback': outputs, 'ledger': ledger,
              'query_calls': model.query_calls, 'mock_only': True, 'reward': None,
              'handoff_agent_state': handoff, 'live_suffix_ready': False}
    event('attempt_finished', status=status, ledger=ledger)
    write_new(attempt_dir / 'result.json', result)
    return result

"""Explainable decision identity. Provenance is stored but never used as a match key."""
import copy
import platform

from .schema import digest, file_sha, validate


def runtime_identity(root):
    return {'executor': 'tc-local-file-rpc-v1', 'protocol': 'tc-file-action-lines-v1',
        'executor_source_sha256': file_sha(root / 'actor/multistep.py'),
        'evaluator_source_sha256': file_sha(root / 'actor/rewards.py'),
        'python': platform.python_version(), 'platform': platform.system(), 'machine': platform.machine(),
        'cwd': '$ROLLOUT_ROOT', 'processes': [],
        'candidate_environment': {'PATH': 'os.defpath', 'interpreter': 'python -I',
                                  'network_and_shell_tools': False}}


def payload(step, *, task, initial, runtime, context_limit, repository_identity=None):
    """All match-relevant inputs; no reward, action, seed, step ID or temp path."""
    env = copy.deepcopy(step['environment_before'])
    # This executor has one plain UTF-8 file, no Git index, symlinks or processes.
    expected = ({k: v['sha256'] for k, v in env['files'].items()}
                if env.get('schema') == 'tc-repository-snapshot-v1'
                else {k: digest(v) for k, v in env['files'].items()})
    if env.get('files_sha256') != expected:
        raise ValueError('worktree hash mismatch')
    repository = {'kind': 'isolated-python-file-fixture-v1', 'task_id': task['task_id'],
        'task_sha256': digest(task), 'initial_tree_sha256': digest(initial),
        'git_commit': None, 'git_index': None, 'file_modes': {'solution.py': 'plain-text'},
        'untracked_files': ['solution.py']}
    if repository_identity is not None:
        repository = copy.deepcopy(repository_identity)
    environment = {'repository': repository, 'worktree': env, 'runtime': runtime}
    budget = {**step['budget_before'], 'context_limit': context_limit,
        'context_tokens_remaining': context_limit - len(step['prompt_token_ids']),
        'token_budget_semantics': 'per-decision cap; no shared episode token pool',
        'tool_calls_remaining': step['budget_before']['decisions_remaining'],
        'generation_tokens_remaining_upper_bound': step['budget_before']['decisions_remaining'] * step['budget_before']['max_new_tokens'],
        'tool_seconds_remaining_upper_bound': step['budget_before']['decisions_remaining'] * step['budget_before']['tool_timeout_seconds'],
        'time_budget_semantics': 'per-tool timeout; no shared episode wall deadline'}
    if 'episode_generated_tokens_remaining' in step['budget_before']:
        budget['token_budget_semantics'] = 'per-decision cap AND shared episode generated-token pool'
        budget['generation_tokens_remaining_upper_bound'] = min(
            budget['generation_tokens_remaining_upper_bound'], budget['episode_generated_tokens_remaining'])
    if step['budget_before'].get('episode_timeout_seconds') is not None:
        budget['time_budget_semantics'] = 'per-tool timeout AND shared episode wall deadline; deadline aborts incomplete batch'
    visible = {'messages': step['context_messages'], 'prompt_token_ids': step['prompt_token_ids'],
        'tools': step['tools'], 'executor_tools': step['executor_tools'],
        'tokenizer_sha': step['tokenizer_sha']}
    return {'schema': 'tc-decision-anchor-v1', 'environment': environment, 'visible': visible,
        'behavior_version': step['behavior_version'], 'sampling': step['sampling'], 'budget': budget}


def attach(step, **kwargs):
    state = payload(step, **kwargs)
    # Existing strict_state_anchor is retained for v1 validation/backwards compatibility.
    step['decision_anchor_payload'] = state
    step['decision_anchor_sha256'] = digest(state)
    step['environment_only_sha256'] = digest(state['environment'])
    step['anchor_provenance'] = {k: step[k] for k in ('batch_id', 'episode_id', 'step_id')}


def audit_payload(step):
    validate(step)
    p = step['decision_anchor_payload']
    if digest(p) != step['decision_anchor_sha256'] or digest(p['environment']) != step['environment_only_sha256']:
        raise ValueError('anchor payload hash mismatch')
    visible = p['visible']
    for key, value in [('messages', step['context_messages']), ('prompt_token_ids', step['prompt_token_ids']),
                       ('tools', step['tools']), ('executor_tools', step['executor_tools']),
                       ('tokenizer_sha', step['tokenizer_sha'])]:
        if visible[key] != value:
            raise ValueError('anchor visible context mismatch')
    if (p['environment']['worktree'] != step['environment_before']
        or digest(step['environment_before']) != step['environment_state_id']
        or p['environment']['repository']['task_id'] != step['task_id']
        or p['behavior_version'] != step['behavior_version'] or p['sampling'] != step['sampling']
        or any(p['budget'][k] != v for k, v in step['budget_before'].items())):
        raise ValueError('anchor environment/policy/budget mismatch')
    if p['budget']['context_tokens_remaining'] != p['budget']['context_limit'] - len(step['prompt_token_ids']):
        raise ValueError('anchor context budget mismatch')
    return p

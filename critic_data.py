"""Read-only ARE artifact validation and a small evidence-first training corpus."""
from __future__ import annotations

import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ARE = ROOT.parent / 'adaptive-rollout-engine'
from adaptive_rollout.checkpoint import load_checkpoint
from adaptive_rollout.dataset import checkpoint_fingerprint
from adaptive_rollout.runner import _validate_regrade_replay, _validate_rollout_artifacts
from adaptive_rollout.ingest import find_trial


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(',', ':')).encode()).hexdigest()


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    tmp.replace(path)


def jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    with tmp.open('w') as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + '\n')
    tmp.replace(path)


def resolve(value):
    p = Path(value)
    return p if p.is_absolute() else ARE / p


def message_view(m):
    # Match actual policy-visible messages; usage, provider IDs and timing are metadata.
    return {k: m[k] for k in ('role', 'content', 'tool_calls', 'tool_call_id', 'name', 'reasoning_content') if m.get(k) is not None}


def action_view(m):
    # Tool IDs differ on every sample, and are not different executable actions.
    return [{'name': c['function']['name'], 'arguments': json.loads(c['function']['arguments'])}
            for c in m.get('tool_calls', [])]


def validate(ob, source, budget=None):
    cp = resolve(ob['checkpoint_path'])
    manifest, state = load_checkpoint(cp)
    fingerprint = checkpoint_fingerprint(manifest)
    assert fingerprint == ob['checkpoint_fingerprint'], 'checkpoint fingerprint mismatch'
    assert manifest['task_id'] == ob['task_id'], 'checkpoint task mismatch'
    job = resolve(ob['rollout_job'])
    regrade = resolve(ob['regrade_job'])
    artifacts = _validate_rollout_artifacts(job)
    reward = _validate_regrade_replay(regrade)
    assert reward == ob['reward'], 'reward mismatch'
    assert artifacts['patch_sha256'] == ob['patch_sha256'], 'patch mismatch'
    trial = find_trial(job)
    raw_path = trial / 'agent/mini-swe-agent.trajectory.json'
    raw = read(raw_path)
    messages = raw['messages']
    prefix = state['messages']
    assert [message_view(m) for m in messages[:len(prefix)]] == [message_view(m) for m in prefix], 'restored conversation mismatch'
    assert len(messages) > len(prefix), 'missing suffix'
    suffix = messages[len(prefix):]
    first = next((i for i, m in enumerate(suffix) if m['role'] == 'assistant'), None)
    assert first is not None, 'missing model decision'
    context = messages[:len(prefix)+first]
    response = suffix[first]
    actions = action_view(response)
    assert actions, 'no executable first action'
    phase = artifacts['phase_result']
    assert phase.get('restore_seconds') is not None, 'missing restore evidence'
    assert phase['api_calls'] > manifest['agent']['api_calls'], 'no continuation calls'
    repo = re.split(r'-[0-9a-f]{40}', manifest['task_id'].removeprefix('instance_'))[0]
    record_path = resolve(ob['branch_record_path'])
    record = read(record_path)
    assert record['result']['regrade_reward'] == reward
    assert record['patch']['sha256'] == artifacts['patch_sha256']
    model_config = raw['info']['config']['model']
    # Generation budget is part of the comparison identity, not model prompt.
    limits = raw['info']['config']['agent']
    envelope = budget or ob.get('budget') or {
        'remaining_calls': limits.get('step_limit', 0) - manifest['agent']['api_calls'],
        'wall_seconds': limits.get('wall_time_limit_seconds'),
    }
    state_id = digest({'fingerprint': fingerprint, 'context': [message_view(m) for m in context],
                       'model': model_config, 'budget': envelope})
    row_id = digest({'job': str(job), 'checkpoint': fingerprint})
    evidence_files = [cp/'manifest.json', cp/'agent_state.json', raw_path, record_path,
                      trial/'agent/model.patch', trial/'agent/checkpoint-phase.json']
    evidence_files += list(regrade.glob('*/agent/replay.json')) + list(regrade.glob('*/verifier/reward*')) + list(regrade.glob('*/result.json'))
    return {
        'schema_version': 'trajectory-critic-v1', 'sample_id': row_id, 'source': source,
        'task_id': manifest['task_id'], 'repository': repo, 'base_commit': manifest['repo']['base_commit'],
        'model': model_config, 'task_prompt': next(m['content'] for m in prefix if m['role']=='user'),
        'state_id': state_id, 'checkpoint_fingerprint': fingerprint, 'checkpoint_path': str(cp),
        'checkpoint_step': manifest['step'], 'parent_run_id': manifest['run_id'],
        'decision_context': context, 'action': response, 'executable_actions': actions,
        'action_id': digest(actions), 'suffix_messages': suffix,
        'budget': envelope, 'terminal_reward': reward,
        'reward_scope': 'whole_continuation_terminal_outcome_not_causal_action_credit',
        'termination': raw['info'].get('exit_status'),
        'truncated': raw['info'].get('exit_status') != 'Submitted',
        'usage': {'calls': ob.get('incremental_calls'), 'model_usd': ob.get('incremental_cost_usd', ob.get('incremental_cost')),
                  'tokens': ob.get('incremental_tokens'), 'request_ledger': phase.get('request_budget')},
        'lineage': {'rollout_job': str(job), 'regrade_job': str(regrade), 'source_record': str(record_path),
                    'parent_node_id': ob.get('parent_node_id'), 'contrast_group_id': ob.get('contrast_group_id')},
        'verification': {'checkpoint_payload_hashes_valid': True, 'restored_prefix_matches': True,
                         'pristine_regrade_reward': reward, 'patch_sha256': artifacts['patch_sha256'],
                         'files': [{'path': str(p), 'sha256': sha(p)} for p in evidence_files]},
        'training': {'offline_sft_candidate': reward == 1, 'on_policy_rl_ready': False,
                     'behavior_token_logprobs': None, 'token_ids': None,
                     'note': 'Raw historical behavior only; no immutable weight revision/token logprobs. Re-tokenize/re-score before RL; group by task/repository to avoid split leakage.'},
    }


def observations():
    formal = ARE/'runs/agentic-rl-three-strategy-v1/suite/results'
    paths = set(formal.glob('*/controller_run.json'))
    index = ARE/'evidence/recovery-dataset-r3/continuations.jsonl'
    for line in index.read_text().splitlines():
        item = json.loads(line)
        paths.add(resolve(item['lineage']['controller_run']))
    # Historical groups stay explicitly separated by source suite.
    for path in sorted(paths):
        data = read(path)
        for ob in data.get('observations', []):
            if ob.get('checkpoint_path') and ob.get('regrade_job') and ob.get('reward') in (0, 1):
                yield ob, str(path)


def build():
    rows, rejected, seen = [], [], set()
    for ob, source in observations():
        job = ob.get('rollout_job')
        if job in seen:
            continue
        seen.add(job)
        try:
            rows.append(validate(ob, source))
        except Exception as exc:
            rejected.append({'source': source, 'job': job, 'reason': f'{type(exc).__name__}: {exc}'})
    for result in sorted((ROOT/'runs').glob('*/results/*.json')):
        data = read(result)
        if data.get('status') == 'completed':
            ob = data['observation']
            if ob['rollout_job'] not in seen:
                try:
                    rows.append(validate(ob, str(result), data['budget']))
                except Exception as exc:
                    rejected.append({'source': str(result), 'reason': str(exc)})
    groups = defaultdict(list)
    for row in rows:
        groups[row['state_id']].append(row)
    pairs = []
    for state_id, group in groups.items():
        good = sorted((r for r in group if r['terminal_reward']==1), key=lambda r:r['sample_id'])
        bad = sorted((r for r in group if r['terminal_reward']==0), key=lambda r:r['sample_id'])
        # One contrast per state, never Cartesian-product inflation.
        pair = next(((a,b) for a in good for b in bad if a['action_id'] != b['action_id']), None)
        if pair:
            a,b = pair
            pairs.append({'state_id':state_id, 'chosen':a['sample_id'], 'rejected':b['sample_id'],
                          'task_id':a['task_id'], 'repository':a['repository'],
                          'label_kind':'sampled_suffix_return_preference_not_proven_causal_first_action_effect',
                          'independent_state_count':1})
    from sampling import candidate_pool, POLICY_VERSION
    pool = candidate_pool(rows)
    candidates = [c for c in pool if c['recommended']]
    summary = {'validated_continuations':len(rows), 'reward_counts':dict(Counter(str(r['terminal_reward']) for r in rows)),
               'unique_checkpoints':len({r['checkpoint_fingerprint'] for r in rows}),
               'strict_decision_groups':len(groups), 'same_state_distinct_action_outcome_pairs':len(pairs),
               'pairs_are_independent_causal_labels':False,
               'rejected_count':len(rejected), 'candidate_states':len(candidates),
               'source_counts':dict(Counter('formal' if 'agentic-rl-three-strategy-v1' in r['source'] else 'collected' if str(ROOT/'runs') in r['source'] else 'r3' for r in rows)),
               'candidate_policy':POLICY_VERSION, 'all_candidate_states':len(pool),
               'on_policy_rl_ready':0}
    # Versioned immutable exports; CURRENT.json is only a pointer to newest snapshot.
    version = digest({'samples':[r['sample_id'] for r in rows], 'rejected':rejected,
                      'candidate_policy':POLICY_VERSION})[:16]
    out = ROOT/'data'/version
    if not (out/'summary.json').exists():
        jsonl(out/'continuations.jsonl', rows)
        jsonl(out/'preferences.jsonl', pairs)
        jsonl(out/'rejected.jsonl', rejected)
        jsonl(out/'candidates.jsonl', candidates)
        jsonl(out/'candidate-pool.jsonl', pool)
        write(out/'summary.json', summary)
    write(ROOT/'data/CURRENT.json', {'directory':str(out), **summary})
    print(json.dumps(summary, ensure_ascii=False), flush=True)
    return rows, candidates, summary


if __name__ == '__main__':
    build()

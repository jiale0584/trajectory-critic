"""Run: python3 -B -m analysis.rtmc_offline --output reports/rtmc-offline/run-v1

Read-only raw steps/trajectories + existing GiGPO/optimizer receipts. No models,
regrading, archive extraction, training or optimizer imports.
"""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

from actor.schema import digest
from analysis.trajectory_wash import actions, normalize
from analysis.trajectory_wash_cli import Reader, save, save_lines
from analysis.rtmc import VERSION, MODES, HistorySignature, action_signature, estimate, comparison_summary, nonzero

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT/'runs/mini-coder-agentic-rl-004'
OLD = ROOT/'reports/mini-coder-agentic-rl-004'


def trajectory(reader, episode):
    source = RUN/'rollouts'/episode/'trajectory.json'
    raw = reader.load(source)
    points = {}
    for i,m in enumerate(raw['messages']):
        response = (m.get('extra') or {}).get('response') or {}
        if response.get('id'):
            commands = actions(m)
            text = (response.get('choices') or [{}])[0].get('message',{}).get('content','')
            points[response['id']] = dict(message=i, commands=commands, response_text=text)
    events = normalize(raw['messages'])
    history = []
    event_by_message = defaultdict(list)
    for event in events:
        descriptor = action_signature(event['command'], event['returncode'], invalid=event['format_error'])
        if event.get('feedback_message') is not None:
            history.append((event['feedback_message'], descriptor))
        event_by_message[event.get('message')].append(event)
    history.sort(key=lambda x:x[0])
    return dict(source=str(source.relative_to(ROOT)), points=points, history=history,
                event_by_message=event_by_message, signature=HistorySignature(), cursor=0,
                prefix='root', prefix_edges=[])


def load_decisions(reader):
    ledger = [r for r in reader.csv(OLD/'offline-rollout-ledger.csv')
              if r['batch'] in {f'{a}-{i}' for a in 'AB' for i in range(1,5)}]
    by_episode = {r['run_id']:r for r in ledger}
    # This ledger explicitly retains 115 nulls; no missing rollout gets reward 0.
    coverage = dict(scheduled=len(ledger), scored=sum(r['reward']!='' for r in ledger),
                    unscored=sum(r['reward']=='' for r in ledger))
    protocol = reader.load(OLD/'protocol.json')
    protocol_hash = reader.manifest[str((OLD/'protocol.json').resolve())]['sha256']
    rows, edges, failed_episodes, edit_payloads = [], [], set(), defaultdict(set)
    for batch in (f'{a}-{i}' for a in 'AB' for i in range(1,5)):
        advantage_path = RUN/(batch+'-checkpoint-advantages.json')
        step_path = RUN/(batch+'-checkpoint-steps.jsonl')
        update_path = OLD/(batch+'-checkpoint-update.json')
        adv = reader.load(advantage_path)
        update = reader.load(update_path)
        cache, batch_rows = {}, []
        for line,s in reader.lines(step_path):
            episode = s.get('episode_id')
            try:
                record = by_episode[episode]
                if episode not in cache:
                    cache[episode] = trajectory(reader,episode)
                    result_path = ROOT/record['source']
                    result = reader.load(result_path)
                    cache[episode]['result'] = result
                    cache[episode]['reward_sha'] = reader.manifest[str(result_path.resolve())]['sha256']
                    cache[episode]['initial_repository'] = s['environment_only_sha256']
                c = cache[episode]
                if s['terminal_reward'] is None:
                    raise ValueError('No valid score; excluded, not a negative label')
                if not (c['result']['evaluation']['valid'] and c['result']['reward']==s['terminal_reward']
                        and s['reward_source']['sha256']==c['reward_sha']):
                    raise ValueError('Reward source/hash mismatch')
                if s['batch_id']!=batch or s['behavior_version']!=record['policy'] or s['actor_version']!=s['behavior_version']:
                    raise ValueError('Batch/policy mismatch')
                index = line-1
                pd = update['per_decision'][index]
                if (pd['episode_id'],pd['step_id']) != (episode,s['step_id']):
                    raise ValueError('Original advantage/token receipt alignment mismatch')
                visible = digest(dict(environment=s['environment_only_sha256'], messages=s['context_messages'],
                    prompt=s['prompt_token_ids'],policy=s['actor_version'],budget=s['budget_before']))
                if visible!=s['visible_state_sha256']:
                    raise ValueError('Recorded visible context/budget hash mismatch')
                point = c['points'][s['generation_response_id']]
                h = c['signature']
                while c['cursor'] < len(c['history']) and c['history'][c['cursor']][0] < point['message']:
                    _, prior = c['history'][c['cursor']]
                    old_prefix = c['prefix']
                    h.add(prior)
                    c['prefix'] = digest([old_prefix,prior['pre'],prior['effect']])
                    c['prefix_edges'].append((old_prefix,c['prefix']))
                    c['cursor'] += 1
                prior_text = h.text()  # Strictly BEFORE current action/feedback.
                commands = point['commands']
                command = '\n&&\n'.join(commands) if commands else point['response_text']
                observed = c['event_by_message'].get(point['message'],[])
                rc = observed[0]['returncode'] if len(observed)==1 else None
                descriptor = action_signature(command, rc, invalid=not commands)
                namespace_spec = dict(batch=batch,task=s['task_id'],policy=s['behavior_version'],
                    model=s['model_id'],revision=s['model_revision'],base=s['base_weight_sha256'],
                    sampling=s['sampling'],reward_protocol=protocol_hash,
                    initial_repository=c['initial_repository'])
                namespace = digest(namespace_spec)
                row = dict(id=f'{batch}:{index}', batch=batch, index=index, episode=episode,
                    step=s['step_id'], task=s['task_id'], repository=record['repo'], namespace=namespace,
                    policy=s['behavior_version'], model=s['model_id'], model_revision=s['model_revision'],
                    root_seed=int(record['seed']), sampled_seed=s['seed'], reward=s['terminal_reward'],
                    reward_source=s['reward_source'], source=str(step_path.relative_to(ROOT)), source_line=line,
                    trajectory_source=c['source'], message=point['message'], checkpoint=s['checkpoint'],
                    budget=s['budget_before'], budget_id=digest(s['budget_before']), context_id=s['context_hash'],
                    observable_state=visible, repository_state=s['environment_only_sha256'],
                    initial_repository=c['initial_repository'],
                    modified_repository=s['environment_only_sha256']!=c['initial_repository'],
                    abstract_state=digest(prior_text), abstract_preview=prior_text[:1800],
                    history_events=h.events, recognized_history_events=h.recognized,
                    action_pre=descriptor['pre'], action_effect=descriptor['effect'],
                    action_exact=descriptor['exact'], action_category=descriptor['category'],
                    action_parsed=bool(commands), abstraction_recognized=descriptor['recognized'],
                    command=command[:3000], command_truncated=len(command)>3000, returncode=rc,
                    raw_tokens=len(s['generated_token_ids']), valid_tokens=pd['total_tokens']-pd['excluded_tokens'],
                    A_E=adv['A_E'][index], A_S=adv['A_S'][index], existing_combined=adv['combined'][index],
                    AS_was_used_in_training=batch.startswith('B'),
                    advantage_source=str(advantage_path.relative_to(ROOT)), update_source=str(update_path.relative_to(ROOT)),
                    full_state_certified=False)
                if pd['total_tokens']!=row['raw_tokens']:
                    raise ValueError('Token count mismatch')
                for edit in descriptor['edits']:
                    edit_payloads[descriptor['target'],edit['short']].add(edit['full'])
                batch_rows.append(row)
                # A true prefix trie is separate from merged order-invariant states.
                edges.append(dict(namespace=namespace, episode=episode, step=s['step_id'],
                    parent_prefix=digest([namespace,c['prefix']]),
                    child_prefix=digest([namespace,digest([c['prefix'],descriptor['pre'],descriptor['effect']])]),
                    abstract_state=row['abstract_state'], action=descriptor['pre'], effect=descriptor['effect'],
                    decision_id=row['id']))
            except (KeyError, ValueError, TypeError, IndexError, OSError) as exc:
                failed_episodes.add(episode)
                reader.issues.append(dict(episode=episode, source=str(step_path),line=line,error=str(exc)))
        rows.extend(r for r in batch_rows if r['episode'] not in failed_episodes)
    rows = [r for r in rows if r['episode'] not in failed_episodes]
    edges = [e for e in edges if e['episode'] not in failed_episodes]
    # Reuse recorded A_E/A_S, with inexpensive independent consistency checks.
    task_episodes = defaultdict(dict)
    repo_visits = defaultdict(list)
    for r in rows:
        task_episodes[r['batch'],r['task']][r['episode']] = r['reward']
        repo_visits[r['batch'],r['task'],r['repository_state']].append(r['reward'])
    incomplete_groups = {(by_episode[e]['batch'],by_episode[e]['task']) for e in failed_episodes if e in by_episode}
    for r in rows:
        if (r['batch'],r['task']) in incomplete_groups:
            # Removing a damaged episode changes the group mean. Preserve the
            # original recorded baseline, don't falsely fail all healthy peers.
            r['baseline_recompute'] = 'incomplete_group_original_values_retained'
            continue
        r['baseline_recompute'] = 'matched_original_group'
        center = sum(task_episodes[r['batch'],r['task']].values())/len(task_episodes[r['batch'],r['task']])
        returns = repo_visits[r['batch'],r['task'],r['repository_state']]
        assert abs(r['A_E']-(r['reward']-center))<1e-12
        assert abs(r['A_S']-(r['reward']-sum(returns)/len(returns)))<1e-12
        assert abs(r['existing_combined']-r['A_E']-(r['A_S'] if r['AS_was_used_in_training'] else 0))<1e-12
    coverage.update(included_decisions=len(rows), included_episodes=len({r['episode'] for r in rows}),
                    quarantined_episodes=len(failed_episodes),
                    truncated_md5_alias_groups=sum(len(v)>1 for v in edit_payloads.values()),
                    recorded_reward_protocol_sha256=protocol_hash)
    return rows, edges, coverage


def history_diagnostic(reader):
    snapshot = ROOT/'data/0b543e15ef46e1a5'
    by_id = {}
    for _,r in reader.lines(snapshot/'continuations.jsonl'):
        family = 'formal' if 'agentic-rl-three-strategy' in r['source'] else 'collected' if '/trajectory-critic/runs/' in r['source'] else 'r3'
        by_id[r['sample_id']] = dict(state=r['state_id'],task=r['task_id'],family=family,
            model=digest(r['model']),context=digest(r['decision_context']),budget=digest(r['budget']),
            checkpoint=r['checkpoint_fingerprint'], reward=r['terminal_reward'], action=r['action_id'])
    pairs = [p for _,p in reader.lines(snapshot/'preferences.jsonl')]
    details = []
    for p in pairs:
        a,b = by_id[p['chosen']], by_id[p['rejected']]
        details.append(dict(state_id=p['state_id'], chosen=p['chosen'], rejected=p['rejected'],
            identity_equal={k:a[k]==b[k] for k in ('task','state','model','context','budget','checkpoint')},
            source_families=[a['family'],b['family']], different_actions=a['action']!=b['action'],
            immutable_policy_identity_available=False,full_state_certified=False))
    return dict(rows=len(by_id), states=len({r['state'] for r in by_id.values()}),
        families=dict(Counter(r['family'] for r in by_id.values())), existing_pairs=len(pairs),
        immutable_policy_identity_available=0, certified_full_state_pairs=0,
        pooled_into_formal_RTMC=False, details=details)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--gamma', type=float, default=1.)
    parser.add_argument('--prior-count', type=float, default=2.)
    parser.add_argument('--normalize', action='store_true')
    parser.add_argument('--skip-history', action='store_true')
    args = parser.parse_args()
    out = args.output.resolve()
    allowed = (ROOT/'reports/rtmc-offline').resolve()
    if not out.is_relative_to(allowed) or out==allowed:
        parser.error('Output must be a NEW subdirectory of reports/rtmc-offline/')
    if not 0 < args.gamma <= 1 or args.prior_count < 0:
        parser.error('gamma must be (0,1], prior-count >= 0')
    out.mkdir(parents=True,exist_ok=False)
    reader = Reader()
    for name in ('analysis/rtmc.py','analysis/rtmc_offline.py','analysis/trajectory_wash.py','actor/schema.py','actor/gigpo_scopes.py'):
        reader.track(ROOT/name)
    save(out/'configuration.json',dict(version=VERSION,gamma=args.gamma,prior_count=args.prior_count,
        normalize=args.normalize, modes=MODES, shaping=False, first_visit='one state per episode',
        paper='https://arxiv.org/html/2604.11037v1',training_integration=False))
    rows,edges,coverage = load_decisions(reader)
    save_lines(out/'decisions.jsonl',rows)
    save_lines(out/'prefix-tree.jsonl',edges)
    results, all_values, all_groups = {}, {}, {}
    for mode in MODES:
        values,groups = estimate(rows,mode,gamma=args.gamma,prior_count=args.prior_count,normalize=args.normalize)
        save_lines(out/(mode+'-advantages.jsonl'),values)
        save_lines(out/(mode+'-states.jsonl'),groups)
        all_values[mode],all_groups[mode] = values,groups
        results[mode] = {'all':comparison_summary(rows,values,groups)}
        for arm in 'AB':
            indices = [i for i,r in enumerate(rows) if r['batch'].startswith(arm)]
            results[mode][arm] = comparison_summary([rows[i] for i in indices],[values[i] for i in indices],
                [g for g in groups if g['batch'].startswith(arm)])
    cases = []
    by_id = {r['id']:r for r in rows}
    for mode in MODES:
        candidates = [g for g in all_groups[mode] if g['action_means_differ'] and g['after_step_zero']]
        candidates.sort(key=lambda g:(not g['all_modified_repository'],g['batch'],g['group_id']))
        if not candidates:
            candidates = [g for g in all_groups[mode] if g['action_means_differ']][:1]
        for g in candidates[:2]:
            cases.append(dict(mode=mode,state=g,decisions=[by_id[i] for i in g['members']]))
    singleton = next((g for g in all_groups['abstract_pre'] if g['samples']==1 and g['V']!=g['V_prior']),None)
    if singleton:
        cases.append(dict(mode='prior_only_singleton',state=singleton, decisions=[by_id[i] for i in singleton['members']]))
    save(out/'cases.json',cases)
    if not args.skip_history:
        save(out/'history-diagnostic.json',history_diagnostic(reader))
    save(out/'comparison.json',results)
    save(out/'coverage.json',coverage)
    save(out/'quarantine.json',reader.issues)
    save(out/'source-manifest.json',reader.manifest)
    print(json.dumps(dict(output=str(out),coverage=coverage,issues=len(reader.issues),
        modes={m:{k:results[m]['all'][k] for k in ('groups','matched_groups','branch_and_return_groups',
            'noninitial_branch_and_return_groups','modified_repository_branch_and_return_groups','strict_noninitial_action_comparison_groups')} for m in MODES}),ensure_ascii=False,indent=2))


if __name__=='__main__':
    main()

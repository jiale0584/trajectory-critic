"""Read-only, CPU-only audit of the 82 frozen same-state contrasts.

Run: .venv-prep/bin/python -B training/analysis/audit_strict_pairs.py
Never executes trajectory commands or imports rollout runners/model code.
"""
import csv
import hashlib
import importlib.util
import json
import re
import shlex
import sys
import types
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
OUT = HERE / 'strict-pair-audit'
DATA = ROOT / 'training/artifacts/critic-v1/8702da81749d0851'
ARCH = ROOT / 'training/artifacts/gpu-execution-gpu-instance-e59af4d7/run-archive'
RUN = ARCH / 'training/outputs/critic-first-001'
SOURCE = ROOT / 'data/0b543e15ef46e1a5'


def load(p):
    return json.loads(Path(p).read_text())


def stream(p):
    with Path(p).open() as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def sha(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for chunk in iter(lambda: f.read(1024*1024), b''):
            h.update(chunk)
    return h.hexdigest()


def canonical(v):
    return json.dumps(v, sort_keys=True, ensure_ascii=False, separators=(',', ':'))


def digest(v):
    return hashlib.sha256(canonical(v).encode()).hexdigest()


def write_json(name, obj):
    (OUT / name).write_text(json.dumps(obj, ensure_ascii=False, indent=2) + '\n')


def write_csv(name, rr):
    if not rr:
        return
    with (OUT / name).open('w') as f:
        w = csv.DictWriter(f, fieldnames=list(rr[0]), lineterminator='\n')
        w.writeheader()
        for r in rr:
            # JSON-escape multiline text cells, preserving original whitespace
            # without embedding thousands of physical source lines in a CSV row.
            w.writerow({k: canonical(v) if isinstance(v, (list, dict)) or
                        (isinstance(v,str) and ('\n' in v or '\r' in v)) else v for k,v in r.items()})


def message_view(m):
    return {k: m[k] for k in ('role', 'content', 'tool_calls', 'tool_call_id', 'name', 'reasoning_content')
            if m.get(k) is not None}


def actions(m):
    return [{'name': c['function']['name'], 'arguments': json.loads(c['function']['arguments'])}
            for c in m.get('tool_calls', [])]


def commands(aa):
    return [a['arguments'].get('command', canonical(a['arguments'])) for a in aa]


def shell_tokens(s):
    # Lexical description only. No assertion of shell/program semantic equivalence.
    try:
        return shlex.split(s, comments=True)
    except ValueError:
        return [s]


def operation_flags(aa):
    text = '\n'.join(commands(aa))
    return dict(tool_count=len(aa), chars=len(text),
                write_suspected=bool(re.search(r'write_text|writeFile|apply_patch|\bsed\s+-i|\bperl\s+-[\w]*i|open\([^\n]+[\"\x27][wa][\"\x27]|\bcat\s*>|\becho\b[^\n]*>|\btee\b', text)),
                test_suspected=bool(re.search(r'pytest|go test|npm test|yarn test|cargo test', text)))


def frozen_modules():
    pkg = types.ModuleType('strict_audit_frozen')
    pkg.__path__ = [str(ARCH/'training')]
    sys.modules[pkg.__name__] = pkg
    mm = {}
    for name in ('data','metrics','baselines'):
        spec = importlib.util.spec_from_file_location(pkg.__name__+'.'+name, ARCH/f'training/{name}.py')
        m = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = m
        spec.loader.exec_module(m)
        mm[name] = m
    return mm


def main():
    OUT.mkdir(exist_ok=True)
    frozen = frozen_modules()
    exp, baseline = load(RUN/'experiment.json'), load(RUN/'baselines.json')
    inputs = []
    previous_predictions=HERE/'first-run-diagnostics/sample_errors.csv'
    with previous_predictions.open() as f:
        previous={r['sample_id']:r for r in csv.DictReader(f)}
    inputs.append(dict(path=str(previous_predictions.relative_to(ROOT)),sha256=sha(previous_predictions)))
    for file in [RUN/'experiment.json',RUN/'baselines.json',OUT/'action_annotations.tsv'] + [ARCH/f'training/{name}.py' for name in ('data','metrics','baselines')]:
        inputs.append(dict(path=str(file.relative_to(ROOT)),sha256=sha(file)))
    all_pairs, exported, scores = [], {}, {}
    for split, prefix in [('train','R'),('validation','V'),('test','T')]:
        for name in (f'{split}.pairs.jsonl',f'{split}.first_action.jsonl'):
            h=sha(DATA/name)
            assert h == exp['dataset_manifest']['files'][name]
            inputs.append(dict(path=str((DATA/name).relative_to(ROOT)),sha256=h))
        rr = list(stream(DATA/f'{split}.first_action.jsonl'))
        exported.update({r['sample_id']:r for r in rr})
        pp = list(stream(DATA/f'{split}.pairs.jsonl'))
        assert len(pp)=={'train':52,'validation':21,'test':9}[split]
        all_pairs.extend(dict(p,split=split,pair_id=f'{prefix}{i+1:02}') for i,p in enumerate(pp))
        if split!='train':
            predfile=RUN/f'{split}.predictions.jsonl'
            inputs.append(dict(path=str(predfile.relative_to(ROOT)),sha256=sha(predfile)))
            pred={r['sample_id']:r for r in stream(predfile)}
            ps=frozen['baselines'].predict(baseline['models']['visible_shallow'],rr)
            for r,p in zip(rr,ps):
                assert all(pred[r['sample_id']][k]==r[k] for k in ('label','state_id','task_id'))
                old=previous[r['sample_id']]
                assert float(old['critic_p'])==pred[r['sample_id']]['probability']
                assert abs(float(old['visible_shallow_p'])-float(p))<1e-12
                scores[r['sample_id']]={'critic':float(old['critic_p']),'shallow':float(old['visible_shallow_p'])}
    required={p[k] for p in all_pairs for k in ('chosen','rejected')}
    raw={}
    state_members=defaultdict(list)
    repeated=defaultdict(list)
    for r in stream(SOURCE/'continuations.jsonl'):
        if r['sample_id'] in required:
            raw[r['sample_id']]=r
        aa=actions(r['action'])
        state_members[r['state_id']].append(dict(sample_id=r['sample_id'], action_id=r['action_id'],
            label=r['terminal_reward'], executable_digest=digest(aa)))
        repeated[(r['state_id'],digest(aa))].append(dict(sample_id=r['sample_id'],label=r['terminal_reward']))
    assert set(raw)==required
    repeat_groups=[dict(state_id=k[0],action_digest=k[1],members=v) for k,v in repeated.items() if len(v)>1]
    repeat_ids={x['sample_id'] for g in repeat_groups for x in g['members']}
    missing=repeat_ids-set(raw)
    if missing:
        for r in stream(SOURCE/'continuations.jsonl'):
            if r['sample_id'] in missing:
                raw[r['sample_id']]=r
    for name in ('continuations.jsonl','preferences.jsonl'):
        h=sha(SOURCE/name)
        assert h==exp['dataset_manifest']['source_files'][name]
        inputs.append(dict(path=str((SOURCE/name).relative_to(ROOT)),sha256=h))
    assert len({p['state_id'] for p in all_pairs})==82
    book=[]
    for p in all_pairs:
        a,b=raw[p['chosen']],raw[p['rejected']]
        book.append(f"## {p['pair_id']} | {p['repository']} | {p['task_id']}\nstate={p['state_id']}\n")
        for label,r in [('成功',a),('失败',b)]:
            aa=actions(r['action'])
            book.append(f"### {label}: {r['sample_id']} | step={r['checkpoint_step']} | termination={r['termination']} | usage={canonical(r['usage'])}\n```json\n{json.dumps(aa,ensure_ascii=False,indent=2)}\n```\n")
    (OUT/'ACTIONS.zh-CN.md').write_text('# 全部82组首动作（原样提取；尚不等于语义分类）\n\n'+'\n'.join(book))
    write_json('source-example.json', {k:v for k,v in raw[all_pairs[0]['chosen']].items()
               if k not in ('decision_context','action','suffix_messages','task_prompt','executable_actions')})
    write_json('repeat-inventory.json',dict(
        total_state_action_groups=len(repeated),
        repeated_groups=repeat_groups,
        paired_states=[dict(state_id=p['state_id'],pair_id=p['pair_id'],members=state_members[p['state_id']]) for p in all_pairs]))
    audit(raw,exported,all_pairs,scores,frozen,baseline,inputs,state_members,repeat_groups)


def feedback_content(m):
    try:
        v=json.loads(m.get('content') or '')
        return v if isinstance(v,dict) else {'text':v}
    except (ValueError,TypeError):
        return {'text':m.get('content') or ''}


def turns(suffix):
    out=[]
    for m in suffix:
        if m['role']=='assistant' and m.get('tool_calls'):
            out.append(dict(message=m,actions=actions(m),feedback=[]))
        elif m['role']=='tool' and out:
            out[-1]['feedback'].append(feedback_content(m))
    return out


def excerpt(s,n=350):
    return s[:n] + (' … [excerpt]' if len(s)>n else '')


def corr(x,y):
    return float(np.corrcoef(x,y)[0,1]) if len(x)>1 and np.std(x)>0 and np.std(y)>0 else None


def audit(raw, exported, pairs, scores, frozen, baseline, inputs, state_members, repeat_groups):
    with (OUT/'action_annotations.tsv').open() as f:
        annotations={r['pair_id']:r for r in csv.DictReader(f,delimiter='\t')}
    assert set(annotations)=={p['pair_id'] for p in pairs}
    checked, branch_info, timelines={}, {}, []
    token=Tokenizer.from_file(str(RUN/'final-adapter/tokenizer.json'))
    class TokenAdapter:
        def encode(self,s,add_special_tokens=False):
            return token.encode(s,add_special_tokens=add_special_tokens).ids
    tokenizer=TokenAdapter()
    encoding_config=load(RUN/'experiment.json')['config']

    def encoded_state(r):
        parts=[tokenizer.encode(s) for s in frozen['data'].sections(exported[r['sample_id']]['input'])]
        encoded=frozen['data'].encode(exported[r['sample_id']]['input'],tokenizer,encoding_config)
        for k,v in exported[r['sample_id']]['tokenization'].items():
            assert encoded[k]==v
        # The concatenation is anchor/history/action/end. Reconstruct exact history
        # by subtracting independently clipped anchor/action and unmodified end.
        anchor_n=min(len(parts[0]),encoding_config['anchor_tokens'])
        action_n=min(len(parts[2]),encoding_config['action_tokens'])
        end_n=action_n+len(parts[3])
        history=encoded['input_ids'][anchor_n:-end_n]
        return dict(history_hash=digest(history),history_kept=len(history),history_original=len(parts[1]),
                    action_original=len(parts[2]),anchor_truncated=encoded['anchor_truncated'],
                    action_truncated=encoded['action_truncated'])

    def check_file(path, expected, kind):
        path=Path(path)
        if str(path) not in checked:
            actual=sha(path) if path.is_file() else None
            checked[str(path)]=dict(path=str(path),kind=kind,expected_sha256=expected,
                                   actual_sha256=actual,status='ok' if actual==expected else 'missing' if actual is None else 'MISMATCH')
        assert checked[str(path)]['expected_sha256']==expected
        return checked[str(path)]['status']=='ok'

    for sid,r in sorted(raw.items()):
        fs=r['verification']['files']
        ok=all([check_file(f['path'],f['sha256'],'source_evidence') for f in fs])
        find=lambda ending: next(Path(f['path']) for f in fs if f['path'].endswith(ending))
        tf=find('mini-swe-agent.trajectory.json')
        trace=load(tf)
        cp=Path(r['checkpoint_path'])
        manifest,state=load(cp/'manifest.json'),load(cp/'agent_state.json')
        payload_ok=all([check_file(cp/name,h,'checkpoint_payload') for name,h in manifest['files'].items()])
        identity={k:manifest.get(k) for k in ('checkpoint_version','task_id','run_id','step','repo','agent','files')}
        fingerprint_ok=digest(identity)==r['checkpoint_fingerprint']
        state_id_ok=digest(dict(fingerprint=r['checkpoint_fingerprint'],
                context=[message_view(m) for m in r['decision_context']],model=r['model'],budget=r['budget']))==r['state_id']
        ctx=r['decision_context']
        prefix_ok=[message_view(m) for m in trace['messages'][:len(ctx)]]==[message_view(m) for m in ctx]
        cp_prefix_ok=[message_view(m) for m in state['messages']]==[message_view(m) for m in ctx[:len(state['messages'])]]
        suffix_ok=[message_view(m) for m in trace['messages'][-len(r['suffix_messages']):]]==[message_view(m) for m in r['suffix_messages']]
        aa=actions(r['action'])
        action_ok=digest(aa)==r['action_id'] and aa==r['executable_actions']
        phase=load(find('checkpoint-phase.json'))
        branch=load(r['lineage']['source_record'])
        replays=[load(f['path']) for f in fs if f['path'].endswith('/replay.json')]
        rewards=[float(Path(f['path']).read_text().strip()) for f in fs if f['path'].endswith('/reward.txt')]
        patchfile=find('/model.patch')
        patch=patchfile.read_text()
        reward_ok=bool(rewards) and all(v==r['terminal_reward'] for v in rewards) and branch['result']['regrade_reward']==r['terminal_reward']
        # Match runner._validate_regrade_replay's historical schema: empty patches
        # have no apply/normalize status; old nonempty replays may omit normalize_rc.
        replay_ok=bool(replays) and all(('patch' in v and v['patch'] is None) or
                    (v.get('apply_rc')==0 and v.get('normalize_rc',0)==0) for v in replays)
        config=trace['info']['config']
        restore=branch.get('checkpoint_restore',{})
        restore_record_matches=restore.get('enabled') is True and restore.get('resumed') is True and restore.get('checkpoint_step')==r['checkpoint_step'] and restore.get('pre_checkpoint_calls')==manifest['agent']['api_calls']
        export_ok=exported[sid]['input']==frozen['data'].visible(r,'first_action') and exported[sid]['label']==r['terminal_reward']
        tt=turns(r['suffix_messages'])
        assert tt and tt[0]['actions']==aa
        returncodes=[v.get('returncode') for t in tt for v in t['feedback'] if 'returncode' in v]
        matched_steps=[s for s in branch.get('steps',[]) if
            [{'name':a.get('tool'),'arguments':a.get('arguments')} for a in s.get('actions',[])]==aa]
        first_timestamp=matched_steps[0].get('timestamp') if matched_steps else None
        info=dict(sample_id=sid,split=exp_split(exported[sid]['repository']),
            task_id=r['task_id'],repository=r['repository'],state_id=r['state_id'],parent=r['parent_run_id'],
            checkpoint_step=r['checkpoint_step'],source_kind='counterfactual-002' if '/counterfactual-002/' in str(tf) else 'other_collected' if '/trajectory-critic/runs/' in str(tf) else 'historical',
            source_files_ok=ok,checkpoint_payload_ok=payload_ok,fingerprint_ok=fingerprint_ok,state_id_ok=state_id_ok,
            raw_prefix_ok=prefix_ok,checkpoint_context_ok=cp_prefix_ok,suffix_ok=suffix_ok,action_digest_ok=action_ok,
            exported_input_ok=export_ok,reward_ok=reward_ok,replay_ok=replay_ok,
            restore_record_matches=restore_record_matches,restore_seconds_recorded=phase.get('restore_seconds') is not None,
            replay_normalization_recorded=all('normalize_rc' in v for v in replays),
            replay_empty_patch=all('patch' in v and v['patch'] is None for v in replays),
            behavior_model_match=config['model']==r['model'],agent_version=trace['info'].get('mini_version'),
            model_config_hash=digest(config['model']),agent_config_hash=digest(config['agent']),
            environment_config_hash=digest(config.get('environment')),full_config_hash=digest(config),
            model_seed_present='seed' in config['model'].get('model_kwargs',{}),
            immutable_model_revision_present=any(k in config['model'] for k in ('revision','model_revision','weight_hash')),
            initial_budget=r['budget'],effective_agent_limits={k:config['agent'].get(k) for k in ('step_limit','cost_limit','wall_time_limit_seconds','max_consecutive_format_errors')},
            envelope_wall_matches_agent=r['budget'].get('wall_seconds')==config['agent'].get('wall_time_limit_seconds'),
            effective_remaining_calls=config['agent'].get('step_limit',0)-manifest['agent']['api_calls'],
            effective_incremental_cost=config['agent'].get('cost_limit',0)-manifest['agent']['cost_usd'],
            continuation_calls=phase['api_calls']-manifest['agent']['api_calls'],recorded_usage_calls=r['usage']['calls'],
            agent_seconds=phase.get('agent_seconds'),model_seconds=phase.get('model_seconds'),tool_seconds=phase.get('tool_seconds'),
            termination=r['termination'],reward=r['terminal_reward'],timestamp=first_timestamp,
            request_ledger_present=phase.get('request_budget') is not None,continuation_action_turns=len(tt),
            continuation_tool_calls=sum(len(t['actions']) for t in tt),nonzero_tool_results=sum(v!=0 for v in returncodes),
            first_returncodes=[v.get('returncode') for v in tt[0]['feedback']],
            first_feedback_hash=digest(tt[0]['feedback']),
            first_feedback_chars=sum(len(canonical(v)) for v in tt[0]['feedback']),
            first_output_elided_chars=sum(v.get('elided_chars',0) for v in tt[0]['feedback']),
            first_action_chars=sum(len(c) for c in commands(aa)),first_tool_count=len(aa),
            final_patch_hash=sha(patchfile),final_patch_files=re.findall(r'^diff --git a/.*? b/(.+)$',patch,re.M),
            first_write_candidate_turn=next((i+1 for i,t in enumerate(tt) if operation_flags(t['actions'])['write_suspected']),None),
            trace_path=str(tf),phase_path=str(find('checkpoint-phase.json')),branch_path=r['lineage']['source_record'],
            replay_paths=[f['path'] for f in fs if f['path'].endswith('/replay.json')])
        info['_turns']=tt
        info['_config']=config
        info['_first_message']=r['action']
        info['_encoded_state']=encoded_state(r)
        branch_info[sid]=info
        for j,t in enumerate(tt):
            text='\n'.join(commands(t['actions']))
            timelines.append(dict(sample_id=sid,turn=j+1,action_digest=digest(t['actions']),
                command_excerpt=excerpt(text,500),feedback_hash=digest(t['feedback']),
                returncodes=[v.get('returncode') for v in t['feedback']],
                feedback_excerpt=excerpt('\n'.join(str(v.get('output',v.get('output_head',v.get('text','')))) for v in t['feedback']),500),
                write_candidate=operation_flags(t['actions'])['write_suspected']))
    records=[]
    for p in pairs:
        a,b=raw[p['chosen']],raw[p['rejected']]
        ai,bi=branch_info[p['chosen']],branch_info[p['rejected']]
        annotation=annotations[p['pair_id']]
        checks={key:a[key]==b[key] for key in ('state_id','checkpoint_fingerprint','checkpoint_path','budget','model','parent_run_id','base_commit','checkpoint_step')}
        checks['visible_context']=exported[a['sample_id']]['input']['context']==exported[b['sample_id']]['input']['context']
        checks['raw_context']=canonical([message_view(m) for m in a['decision_context']])==canonical([message_view(m) for m in b['decision_context']])
        for key in ('agent_config_hash','environment_config_hash','full_config_hash','agent_version','effective_remaining_calls','effective_incremental_cost'):
            checks[key]=ai[key]==bi[key]
        aa,ba=actions(a['action']),actions(b['action'])
        delta=np.array(frozen['baselines'].features(exported[a['sample_id']]))-frozen['baselines'].features(exported[b['sample_id']])
        contrib=delta/np.array(baseline['models']['visible_shallow']['std'])*np.array(baseline['models']['visible_shallow']['beta'][1:])
        common_feedback=0
        for ta,tb in zip(ai['_turns'],bi['_turns']):
            if ta['feedback']==tb['feedback']:
                common_feedback+=1
            else:
                break
        subsequent_same=[i+2 for i,(ta,tb) in enumerate(zip(ai['_turns'][1:],bi['_turns'][1:])) if ta['actions']==tb['actions']]
        rec=dict(pair_id=p['pair_id'],split=p['split'],task_id=p['task_id'],repository=p['repository'],state_id=p['state_id'],
            parent=a['parent_run_id'],checkpoint_step=a['checkpoint_step'],chosen=p['chosen'],rejected=p['rejected'],
            category=annotation['category'],borderline=bool(int(annotation['borderline'])),classification_basis=annotation['rationale'],
            checks=checks,all_pair_conditions_equal=all(checks.values()),
            verified_branch_evidence=all(ai[k] and bi[k] for k in ('source_files_ok','checkpoint_payload_ok','fingerprint_ok','state_id_ok','raw_prefix_ok','checkpoint_context_ok','suffix_ok','action_digest_ok','exported_input_ok','reward_ok','replay_ok','behavior_model_match','restore_record_matches','restore_seconds_recorded')),
            executable_equal=aa==ba,lexical_tokens_equal=[shell_tokens(c) for c in commands(aa)]==[shell_tokens(c) for c in commands(ba)],
            chosen_actions=aa,rejected_actions=ba,first_action_kind='scratch_reproducer' if p['pair_id']=='R04' else 'inspection_only',
            chosen_action_chars=ai['first_action_chars'],rejected_action_chars=bi['first_action_chars'],
            action_chars_delta=ai['first_action_chars']-bi['first_action_chars'],
            chosen_tool_count=len(aa),rejected_tool_count=len(ba),tool_count_delta=len(aa)-len(ba),
            first_feedback_equal=ai['first_feedback_hash']==bi['first_feedback_hash'],common_feedback_prefix_turns=common_feedback,
            later_same_action_turns=subsequent_same,chosen_first_returncodes=ai['first_returncodes'],rejected_first_returncodes=bi['first_returncodes'],
            chosen_first_write_candidate=ai['first_write_candidate_turn'],rejected_first_write_candidate=bi['first_write_candidate_turn'],
            chosen_calls=ai['continuation_calls'],rejected_calls=bi['continuation_calls'],
            chosen_termination=ai['termination'],rejected_termination=bi['termination'],
            chosen_timestamp=ai['timestamp'],rejected_timestamp=bi['timestamp'],chosen_source=ai['source_kind'],rejected_source=bi['source_kind'],
            final_patch_equal=ai['final_patch_hash']==bi['final_patch_hash'],chosen_patch_files=ai['final_patch_files'],rejected_patch_files=bi['final_patch_files'],
            state_total_branches=len(state_members[p['state_id']]),
            shallow_feature_delta=delta.tolist(),shallow_logit_contributions=contrib.tolist(),shallow_logit_margin=float(contrib.sum()))
        rec.update(encoded_history_equal=ai['_encoded_state']['history_hash']==bi['_encoded_state']['history_hash'],
            chosen_history_kept=ai['_encoded_state']['history_kept'],rejected_history_kept=bi['_encoded_state']['history_kept'],
            action_token_delta=ai['_encoded_state']['action_original']-bi['_encoded_state']['action_original'],
            any_action_truncated=ai['_encoded_state']['action_truncated'] or bi['_encoded_state']['action_truncated'])
        visible_chars=lambda sid: len(json.dumps(exported[sid]['input']['context']+exported[sid]['input']['observed_continuation']))
        prose_chars=lambda r: len(r['action'].get('content') or '')+len(r['action'].get('reasoning_content') or '')
        rec.update(visible_json_chars_delta=visible_chars(p['chosen'])-visible_chars(p['rejected']),
                   assistant_prose_chars_delta=prose_chars(a)-prose_chars(b))
        if p['split']!='train':
            for model in ('critic','shallow'):
                pa,pb=scores[p['chosen']][model],scores[p['rejected']][model]
                margin=pa-pb
                rec.update({model+'_chosen':pa,model+'_rejected':pb,model+'_margin':margin,
                    model+'_credit':1 if margin>0 else 0 if margin<0 else .5})
            assert np.sign(rec['shallow_margin'])==np.sign(rec['shallow_logit_margin'])
            pa,pb=rec['shallow_chosen'],rec['shallow_rejected']
            assert abs(np.log(pa/(1-pa))-np.log(pb/(1-pb))-rec['shallow_logit_margin'])<1e-12
        else:
            for model in ('critic','shallow'):
                rec.update({model+'_chosen':None,model+'_rejected':None,model+'_margin':None,model+'_credit':None})
        records.append(rec)
    write_csv('pairs.csv',records)
    relation_keys=['pair_id','split','category','borderline','action_chars_delta','assistant_prose_chars_delta',
        'visible_json_chars_delta','tool_count_delta','action_token_delta','encoded_history_equal',
        'shallow_logit_margin','critic_chosen','critic_rejected','critic_margin','critic_credit',
        'shallow_chosen','shallow_rejected','shallow_margin','shallow_credit']
    write_csv('prediction_relations.csv',[{k:r[k] for k in relation_keys} for r in records if r['split']!='train'])
    for split in ('validation','test'):
        rr=[r for r in records if r['split']==split]
        for model,report in [('critic',load(RUN/f'{split}.json')),('shallow',baseline['evaluations'][split]['visible_shallow'])]:
            assert len(rr)==report['pairs']['n']
            assert abs(np.mean([r[model+'_credit'] for r in rr])-report['pairs']['accuracy_ties_half'])<1e-12
    write_csv('branches.csv',[{k:v for k,v in r.items() if not k.startswith('_')} for r in branch_info.values()])
    write_csv('trajectory_events.csv',timelines)
    write_csv('evidence_files.csv',list(checked.values()))
    write_csv('inputs.csv',inputs)
    summaries(records,branch_info,checked,repeat_groups,raw,exported)
    case_evidence(records,branch_info,raw)
    assert len(records)==82 and len({r['chosen'] for r in records}|{r['rejected'] for r in records})==164
    assert all(r['all_pair_conditions_equal'] and r['verified_branch_evidence'] for r in records)
    assert all(r['status']=='ok' for r in checked.values())
    print(f'Audited {len(pairs)} pairs and {len(raw)} branches (including exact-action repeat controls); '
          f'{len(checked)} evidence files, {len(timelines)} continuation action turns.')


def exp_split(repo):
    return next(s for s,repos in load(DATA/'config.json')['split_repositories'].items() if repo in repos)


def summaries(records,branches,checked,repeat_groups,raw,exported):
    aggregate=[]
    for split in ('train','validation','test'):
        rr=[r for r in records if r['split']==split]
        for dimension in ('all','category','task_id','repository','parent','borderline','encoded_history_equal'):
            for group in ['all'] if dimension=='all' else sorted({r[dimension] for r in rr},key=str):
                gg=rr if dimension=='all' else [r for r in rr if r[dimension]==group]
                rec=dict(split=split,dimension=dimension,group=group,n=len(gg),
                    first_feedback_equal=sum(r['first_feedback_equal'] for r in gg),
                    mean_abs_action_chars_delta=float(np.mean([abs(r['action_chars_delta']) for r in gg])),
                    mean_abs_critic_margin=None,critic_correct=None,critic_wrong=None,critic_ties=None,
                    shallow_correct=None,shallow_wrong=None,shallow_ties=None,
                    both_correct=None,both_wrong=None,critic_only_correct=None,shallow_only_correct=None,
                    critic_accuracy=None,shallow_accuracy=None,
                    margin_vs_chars_r=None,margin_vs_toolcount_r=None,critic_vs_shallow_margin_r=None)
                if split!='train':
                    for model in ('critic','shallow'):
                        rec[model+'_correct']=sum(r[model+'_credit']==1 for r in gg)
                        rec[model+'_wrong']=sum(r[model+'_credit']==0 for r in gg)
                        rec[model+'_ties']=sum(r[model+'_credit']==.5 for r in gg)
                        rec[model+'_accuracy']=float(np.mean([r[model+'_credit'] for r in gg]))
                    rec.update(mean_abs_critic_margin=float(np.mean([abs(r['critic_margin']) for r in gg])),
                        both_correct=sum(r['critic_credit']==r['shallow_credit']==1 for r in gg),
                        both_wrong=sum(r['critic_credit']==r['shallow_credit']==0 for r in gg),
                        critic_only_correct=sum(r['critic_credit']==1 and r['shallow_credit']==0 for r in gg),
                        shallow_only_correct=sum(r['shallow_credit']==1 and r['critic_credit']==0 for r in gg),
                        margin_vs_chars_r=corr([r['critic_margin'] for r in gg],[r['action_chars_delta'] for r in gg]),
                        margin_vs_toolcount_r=corr([r['critic_margin'] for r in gg],[r['tool_count_delta'] for r in gg]),
                        critic_vs_shallow_margin_r=corr([r['critic_margin'] for r in gg],[r['shallow_margin'] for r in gg]))
                aggregate.append(rec)
    write_csv('aggregates.csv',aggregate)
    structure=[]
    for split in ('train','validation','test'):
        rr=[r for r in records if r['split']==split]
        for level in ('state_id','parent','task_id','repository'):
            for key in sorted({r[level] for r in rr}):
                gg=[r for r in rr if r[level]==key]
                structure.append(dict(split=split,level=level,group=key,pairs=len(gg),
                    states=len({r['state_id'] for r in gg}),parents=len({r['parent'] for r in gg}),
                    pair_ids=[r['pair_id'] for r in gg]))
    write_csv('structure_counts.csv',structure)
    repeats=[]
    for i,g in enumerate(repeat_groups):
        members=[raw[x['sample_id']] for x in g['members']]
        bb=[branches[r['sample_id']] for r in members]
        repeats.append(dict(repeat_id=f'X{i+1:02}',state_id=g['state_id'],split=exp_split(members[0]['repository']),
            task_id=members[0]['task_id'],repository=members[0]['repository'],n=len(members),
            labels=[r['terminal_reward'] for r in members],conflicting_labels=len({r['terminal_reward'] for r in members})>1,
            sample_ids=[r['sample_id'] for r in members],actions=actions(members[0]['action']),
            full_first_message_equal=len({digest(frozen_clean(r['action'])) for r in members})==1,
            first_feedback_equal=len({b['first_feedback_hash'] for b in bb})==1,
            full_config_equal=len({b['full_config_hash'] for b in bb})==1,
            verified_evidence=all(b['source_files_ok'] and b['state_id_ok'] and b['reward_ok'] for b in bb)))
    write_csv('exact_action_repeats.csv',repeats)
    summary=dict(pairs=len(records),states=len({r['state_id'] for r in records}),
        tasks=len({r['task_id'] for r in records}),repositories=len({r['repository'] for r in records}),
        parents=len({r['parent'] for r in records}),all_pair_conditions_equal=sum(r['all_pair_conditions_equal'] for r in records),
        verified_pair_evidence=sum(r['verified_branch_evidence'] for r in records),
        failed_conditions={key:[r['pair_id'] for r in records if not r['checks'][key]] for key in records[0]['checks'] if any(not r['checks'][key] for r in records)},
        source_evidence_status=dict(Counter(r['status'] for r in checked.values())),
        branch_check_failures={key:[b['sample_id'] for b in branches.values() if not b[key]] for key in
            ('source_files_ok','checkpoint_payload_ok','fingerprint_ok','state_id_ok','raw_prefix_ok','checkpoint_context_ok','suffix_ok','action_digest_ok','exported_input_ok','reward_ok','replay_ok','behavior_model_match') if any(not b[key] for b in branches.values())},
        categories=dict(Counter(r['category'] for r in records)),first_feedback_equal_pairs=[r['pair_id'] for r in records if r['first_feedback_equal']],
        envelope_wall_matches_agent_branches=sum(b['envelope_wall_matches_agent'] for b in branches.values()),
        declared_wall_values=sorted({b['initial_budget'].get('wall_seconds') for b in branches.values()}),
        effective_wall_values=sorted({b['effective_agent_limits'].get('wall_time_limit_seconds') for b in branches.values()}),
        effective_remaining_calls_values=sorted({b['effective_remaining_calls'] for b in branches.values()}),
        request_ledger_recorded_branches=sum(b['request_ledger_present'] for b in branches.values()),
        audited_branches=len(branches),immutable_revision_branches=sum(b['immutable_model_revision_present'] for b in branches.values()),
        seed_recorded_branches=sum(b['model_seed_present'] for b in branches.values()),
        repeated_executable_groups=len(repeats),conflicting_executable_groups=sum(r['conflicting_labels'] for r in repeats),
        feature_varying_indices=sorted({i for r in records for i,v in enumerate(r['shallow_feature_delta']) if v!=0}),
        selected_branch_terminations={side:dict(Counter(r[side+'_termination'] for r in records)) for side in ('chosen','rejected')},
        selected_source_combinations=dict(Counter(r['chosen_source']+' / '+r['rejected_source'] for r in records)),
        source_combinations_by_split={split:dict(Counter(r['chosen_source']+' / '+r['rejected_source'] for r in records if r['split']==split)) for split in ('train','validation','test')},
        encoded_history_different_pairs=[r['pair_id'] for r in records if not r['encoded_history_equal']],
        selected_action_truncated_pairs=[r['pair_id'] for r in records if r['any_action_truncated']],
        replay_normalization_recorded_branches=sum(b['replay_normalization_recorded'] for b in branches.values()),
        empty_patch_replay_branches=sum(b['replay_empty_patch'] for b in branches.values()),
        selected_final_patch_empty={side:sum(branches[r[side]]['final_patch_hash']==hashlib.sha256(b'').hexdigest() for r in records) for side in ('chosen','rejected')},
        selected_branches_with_first_output_elision=sum(branches[r[side]]['first_output_elided_chars']>0 for r in records for side in ('chosen','rejected')),
        selected_call_counts={side:dict(Counter(r[side+'_calls'] for r in records)) for side in ('chosen','rejected')},
        max_pairs_per_parent=max(Counter(r['parent'] for r in records).values()),
        paired_state_branch_count_histogram=dict(Counter(r['state_total_branches'] for r in records)),
        checkpoint_step_histogram=dict(sorted(Counter(r['checkpoint_step'] for r in records).items())),
        clear_substantive_heldout=[dict(split=split,n=len(rr),critic_correct=sum(r['critic_credit']==1 for r in rr),shallow_correct=sum(r['shallow_credit']==1 for r in rr))
            for split in ('validation','test') for rr in [[r for r in records if r['split']==split and r['category']=='substantive' and not r['borderline']]]],
        no_revision_or_seed_note='Recorded configuration equality is not a pinned served-model revision or RNG control.',
        heldout=[r for r in aggregate if r['split']!='train' and r['dimension'] in ('all','category','borderline')],
        split_counts=[dict(split=s,pairs=len(rr),tasks=len({r['task_id'] for r in rr}),repositories=len({r['repository'] for r in rr}),parents=len({r['parent'] for r in rr}))
            for s in ('train','validation','test') for rr in [[r for r in records if r['split']==s]]])
    write_json('summary.json',summary)
    t09=next(r for r in records if r['pair_id']=='T09')
    aa,bb=(branches[t09[s]]['_turns'][0]['feedback'] for s in ('chosen','rejected'))
    def strip_label(v):
        return {**v,'output':'\n'.join(line for line in v.get('output','').splitlines()
            if line not in ('--- coordinate parsing patterns ---','=== split commas ==='))}
    write_json('T09-feedback-comparison.json',dict(
        compared_fields='All structured tool-feedback fields, removing only the two literal echo labels; no sorting or source-line removal.',
        label_removed_equal=[strip_label(v) for v in aa]==[strip_label(v) for v in bb],
        chosen_chars=sum(len(v.get('output','')) for v in aa),rejected_chars=sum(len(v.get('output','')) for v in bb),
        chosen_line_count=sum(len(v.get('output','').splitlines()) for v in aa),
        rejected_line_count=sum(len(v.get('output','').splitlines()) for v in bb)))
    # Small, human-readable all-pair index with explicit classifications and trajectory evidence.
    index='# 82组逐组审计索引\n\n分类仅为单人可复核语义判断，不是动作收益标签。完整字段见 pairs.csv；完整首动作见 ACTIONS.zh-CN.md。\n\n'
    for r in records:
        index+=f"## {r['pair_id']} — {r['category']} {'（边界例）' if r['borderline'] else ''}\n\n- state: `{r['state_id']}`；parent: `{r['parent']}`；checkpoint step {r['checkpoint_step']}。\n- {r['classification_basis']}\n- 控制条件全部一致：{r['all_pair_conditions_equal']}；原始证据核验：{r['verified_branch_evidence']}；首步反馈完全一致：{r['first_feedback_equal']}；后续同序号动作重合轮次：{r['later_same_action_turns']}。\n- 成功/失败：调用 {r['chosen_calls']}/{r['rejected_calls']}；终止 {r['chosen_termination']}/{r['rejected_termination']}。\n- 首个写入候选轮次（词法定位，非已证实编辑）：{r['chosen_first_write_candidate']}/{r['rejected_first_write_candidate']}。\n- 最终修改文件：成功 `{canonical(r['chosen_patch_files'])}`；失败 `{canonical(r['rejected_patch_files'])}`。\n"
        if r['split']!='train':
            index+=f"- Critic margin={r['critic_margin']:.9f}，credit={r['critic_credit']}；Shallow margin={r['shallow_margin']:.9f}，credit={r['shallow_credit']}。\n"
        index+='\n'
    (OUT/'PAIR_INDEX.zh-CN.md').write_text('\n'.join(line.rstrip() for line in index.splitlines()).rstrip()+'\n')


def case_evidence(records,branches,raw):
    selected=('R04','R11','R31','R52','V16','T03','T09')
    text='# 代表性轨迹证据摘录（全部统计之外的解释性案例）\n\n'
    for r in records:
        if r['pair_id'] not in selected:
            continue
        text+=f"## {r['pair_id']}\n\n{r['classification_basis']}\n\n"
        for side,label in [('chosen','成功'),('rejected','失败')]:
            b=branches[r[side]]
            text+=f"### {label} `{r[side]}`\n\n原始轨迹：`{b['trace_path']}`\n\n"
            text+=f"调用 {b['continuation_calls']}；终止 {b['termination']}；agent_seconds={b['agent_seconds']}；非零工具返回 {b['nonzero_tool_results']}。\n\n"
            for i,t in enumerate(b['_turns']):
                text+=f"**轮 {i+1}**\n```sh\n{excerpt(chr(10).join(commands(t['actions'])),1000)}\n```\n"
                if i==0 or operation_flags(t['actions'])['write_suspected']:
                    text+='工具反馈摘录：\n```text\n'+excerpt('\n'.join(canonical(v) for v in t['feedback']),1000)+'\n```\n'
            text+='\n'
    (OUT/'CASE_EVIDENCE.zh-CN.md').write_text('\n'.join(line.rstrip() for line in text.splitlines()).rstrip()+'\n')


def frozen_clean(m):
    # Same clean-message fields as the frozen training boundary, for repeat control only.
    out={'role':m['role'],'content':m.get('content') or ''}
    if m.get('reasoning_content'):
        out['reasoning_content']=m['reasoning_content']
    if m.get('tool_calls'):
        out['tool_calls']=[dict(name=c['function']['name'],arguments=c['function']['arguments']) for c in m['tool_calls']]
    return out


if __name__=='__main__':
    main()

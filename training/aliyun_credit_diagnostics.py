"""Deterministic reward/state diagnostics only; no model or optimizer invocation."""
from collections import Counter,defaultdict
import gzip
import hashlib
import json
from pathlib import Path
import tarfile
import time

from training.aliyun_verified import ROOT,P1,OLD,OLD_RUN,OUT,RUN
from training.verified_calibration import sha,write_new


def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,ensure_ascii=False).encode()).hexdigest()


def reverify_parent():
    proof=json.loads((OLD/'local-evidence-verification.json').read_text())
    archive=Path(proof['archive_path'])
    assert sha(archive)==proof['sha256']
    manifest=json.loads((OLD/'local-evidence-manifest.json').read_text())
    seen=set()
    with tarfile.open(archive) as tar:
        for member in tar:
            assert member.isfile() and member.name not in seen
            seen.add(member.name)
            assert hashlib.sha256(tar.extractfile(member).read()).hexdigest()==manifest[member.name]['sha256']
            assert member.size==manifest[member.name]['bytes']
    assert seen==set(manifest)
    with gzip.open(archive,'rb') as stream:
        for _ in iter(lambda:stream.read(1024*1024),b''):pass
    results=json.loads((OLD/'results.json').read_text())
    checked=[]
    for row in results['rows']:
        if not row['evaluation'].get('valid'):continue
        path=OLD_RUN/'tasks'/row['instance_id']/'terminal.patch'
        assert sha(path)==row['terminal_patch_sha256']
        checked.append({'task_id':row['instance_id'],'reward':row['evaluation']['reward'],
            'patch_sha256':sha(path),'verifier_report_sha256':sha(path.parent/'verifier/report.json')})
    write_new(OUT/'parent-evidence-reverification.json',{'epoch':time.time(),'archive_sha256':sha(archive),
        'verified_payload_members':len(seen),'gzip_crc_verified':True,'valid_original_results':checked,
        'old_unscored_not_counted_as_failures':True})
    print(json.dumps({'parent_payload_members_verified':len(seen),'original_scored':len(checked)}))


def repository_projection(checkpoint,base):
    """Exact declared repository projection; never label this a full OS snapshot."""
    untracked=[]
    with tarfile.open(checkpoint/'untracked.tar.gz') as archive:
        for member in archive:
            stream=archive.extractfile(member) if member.isfile() else None
            untracked.append({'name':member.name,'mode':member.mode,'type':member.type.decode('ascii'),
                'link':member.linkname,'sha256':hashlib.sha256(stream.read()).hexdigest() if stream else None})
    return digest({'base_commit':base,'staged':sha(checkpoint/'staged.patch'),
        'unstaged':sha(checkpoint/'unstaged.patch'),'untracked':sorted(untracked,key=lambda x:x['name'])})


def analyze():
    import sys
    sys.path.insert(0,str(P1/'src'))
    from adaptive_rollout.checkpoint import load_checkpoint
    frozen=json.loads((RUN/'frozen-rollouts.json').read_text())
    original=json.loads((OLD/'results.json').read_text())
    old_valid=[r for r in original['rows'] if r['evaluation'].get('valid')]
    rows=[];decisions=[]
    for entry in frozen:
        directory=RUN/'rollouts'/entry['run_id']
        p=directory/'result.json'
        result=json.loads(p.read_text()) if p.exists() else {'status':'not_started','reward':None}
        row={'run_id':entry['run_id'],'task_id':entry['instance_id'],'seed':entry['root_seed'],
            'cohort':entry['cohort'],'reward':result.get('reward'),'status':result['status']}
        rows.append(row)
        if row['reward'] is None:continue
        generations=directory/'generations.jsonl'
        if not generations.exists():continue
        records=[json.loads(line) for line in generations.read_text().splitlines()]
        trajectory=json.loads((directory/'trajectory.json').read_text())
        actions={m.get('extra',{}).get('response',{}).get('id'):m.get('extra',{}).get('actions',[]) for m in trajectory['messages'] if m.get('role')=='assistant'}
        for index,generation in enumerate(records):
            checkpoint=directory/'sandbox/checkpoints'/f'state-{index:03d}'
            if not (checkpoint/'manifest.json').exists():continue
            load_checkpoint(checkpoint)
            state=json.loads((checkpoint/'agent_state.json').read_text())
            manifest=json.loads((checkpoint/'manifest.json').read_text())
            provenance=json.loads((checkpoint/'sandbox-provenance.json').read_text())
            assert manifest['task_id']==entry['instance_id'] and manifest['repo']['base_commit']==entry['base_commit']
            response=generation['response'];request=generation['request']
            projection=repository_projection(checkpoint,entry['base_commit'])
            source=json.loads((directory/'sandbox/sandbox-source.json').read_text())
            environment=digest({'task':entry['instance_id'],'base':entry['base_commit'],'repository_projection':projection,
                'template_id':provenance['template_id'],'build_id':provenance['build_id'],
                'source_amd64_digest':source['source_image']['amd64_manifest_digest']})
            budget=state['info']['tc_budget']
            context=digest({'environment':environment,'messages':request['messages'],'budget':budget,
                'policy':{k:v for k,v in request.items() if k not in ('messages','seed')},
                'revision':json.loads((OUT/'freeze.json').read_text())['protocol']['revision']})
            action=actions.get(response.get('id'),[])
            decisions.append({'task_id':entry['instance_id'],'run_id':entry['run_id'],'step':index,
                'repository_projection':environment,'decision_context':context,
                'complete_decision_with_rng':digest({'context':context,'seed':request['seed']}),
                'checkpoint':str(checkpoint),'manifest_sha256':sha(checkpoint/'manifest.json'),
                'sandbox_id':provenance['sandbox_id'],'visible_messages_sha256':digest(request['messages']),
                'action_sha256':digest(action),'action':action,'reward':row['reward'],
                'generated_response_id':response.get('id'),
                'generated_text_sha256':digest(response['choices'][0]['message'].get('content')),
                'action_kind':'native_bash' if action else 'no_native_bash_action',
                'full_environment_equivalence_certified':False})
    groups={}
    for iid in ('sympy__sympy-12481','sympy__sympy-23950'):
        new=[r for r in rows if r['task_id']==iid and r['cohort']=='targeted_sympy_multiseed']
        scored=[r for r in new if r['reward'] is not None]
        rewards=[r['reward'] for r in scored]
        mean=sum(rewards)/len(rewards) if rewards else None
        # Exact existing actor/train_step.py centered terminal return, once per
        # episode. Historical selected successes are a separate descriptive set.
        advantages=[{'run_id':r['run_id'],'advantage':r['reward']-mean} for r in scored]
        historic=next(r['evaluation']['reward'] for r in old_valid if r['instance_id']==iid)
        groups[iid]={'new_seeds_frozen':8,'new_valid':len(scored),'new_successes':rewards.count(1),
            'new_failures':rewards.count(0),'new_unscored':8-len(scored),'new_rewards':rewards,
            'new_only_mixed_rewards':len(set(rewards))==2,'historical_reward':historic,
            'with_historical_mixed_rewards':len(set(rewards+[historic]))==2,
            'new_only_A_E':advantages,'new_only_nonzero_A_E':sum(x['advantage']!=0 for x in advantages)}
    def summarize(key):
        buckets=defaultdict(list)
        for d in decisions:buckets[d[key]].append(d)
        repeated=[v for v in buckets.values() if len(v)>1]
        cross=[v for v in repeated if len({x['run_id'] for x in v})>1]
        branches=[v for v in cross if len({x['action_sha256'] for x in v})>1]
        different_returns=[v for v in branches if len({x['reward'] for x in v})>1]
        return {'groups':len(buckets),'repeat_groups':len(repeated),'repeat_decisions':sum(len(v) for v in repeated),
            'repeat_decision_fraction':sum(len(v) for v in repeated)/len(decisions) if decisions else None,
            'cross_rollout_groups':len(cross),'different_action_groups':len(branches),
            'different_action_and_return_groups':len(different_returns)},different_returns
    env_summary,_=summarize('repository_projection')
    context_summary,candidates=summarize('decision_context')
    complete_summary,_=summarize('complete_decision_with_rng')
    projected=defaultdict(list)
    for d in decisions:projected[d['repository_projection']].append(d)
    merge_risks=sum(len({d['decision_context'] for d in v})>1 for v in projected.values() if len(v)>1)
    def projected_advantages(key,noninitial=False):
        groups=defaultdict(list)
        for d in decisions:
            if not noninitial or d['step']>0:groups[d[key]].append(d)
        values=[d['reward']-sum(x['reward'] for x in group)/len(group) for group in groups.values() for d in group]
        return {'decisions':len(values),'nonzero':sum(x!=0 for x in values),
            'nonzero_fraction':sum(x!=0 for x in values)/len(values) if values else None,
            'scope':'observational projection diagnostic only; not certified full-state local action value or controlled supervision'}
    selected=[]
    for group in sorted(candidates,key=lambda g:min(d['step'] for d in g)):
        if not all(d['step']>0 and d['action'] for d in group):continue
        selected.append({'decision_context':group[0]['decision_context'],'sources':group,
            'status':'candidate_requires_independent_restore_and_state_verifier; observational terminal rewards are not causal action labels'})
        if len(selected)==2:break
    valid_new=[r for r in rows if r['cohort']=='verified_remaining_eight' and r['reward'] is not None]
    successes=sum(r['evaluation']['reward']==1 for r in old_valid)+sum(r['reward']==1 for r in valid_new)
    valid_count=len(old_valid)+len(valid_new)
    result={'epoch':time.time(),'training_steps':0,'verified_frozen_tasks':12,'verified_valid_scored':valid_count,
        'verified_successes':successes,'verified_success_rate':successes/12 if valid_count==12 else None,
        'targeted_sympy':groups,'same_task_mixed_groups_new_only':sum(v['new_only_mixed_rewards'] for v in groups.values()),
        'same_task_mixed_groups_with_selected_history':sum(v['with_historical_mixed_rewards'] for v in groups.values()),
        'decisions_audited':len(decisions),'repository_projection_repeats':env_summary,
        'visible_decision_context_repeats':context_summary,'complete_state_including_rng_repeats':complete_summary,
        'repository_projection_groups_with_different_decision_contexts':merge_risks,
        'GiGPO_repository_projection_A_S':projected_advantages('repository_projection'),
        'GiGPO_noninitial_repository_projection_A_S':projected_advantages('repository_projection',True),
        'GiGPO_decision_context_A_S':projected_advantages('decision_context'),
        'strict_full_environment_equivalence_groups_certified':0,
        'GiGPO_strict_local_nonzero_ratio':None,'GiGPO_reason':'Repository projections do not certify complete OS/process/environment equality; no controlled local-return labels collected.',
        'RTMC_controlled_state_action_branches':0,'RTMC_observational_candidate_groups':context_summary['different_action_groups'],
        'continuation_candidates':selected,'rows':rows,'advantage_formula':'R - within-task mean(R), new cohort only',
        'advantage_reference_sha256':sha(ROOT/'actor/train_step.py'),
        'next_step':'优先最小受控 Checkpoint Continuation，核实非初态动作回报差异；不直接训练局部 Critic' if selected else
            ('优先最小 LoRA/CISPO 概率重算、单步更新与恢复验收；新轨迹级优势非零，但 GiGPO/RTMC 局部对照仍需后续受控 Continuation'
             if sum(g['new_only_nonzero_A_E'] for g in groups.values()) else
             '先完成有效多 Seed 数据／建立可恢复共同中间状态，再安排最小受控 Continuation；当前不以零优势或缺失数据启动训练'),
        'automatic_continuation_or_training_started':False}
    (OUT/'credit-diagnostics.json').write_text(json.dumps(result,indent=2))
    (RUN/'state-action-evidence.json').write_text(json.dumps(decisions,indent=2))
    (OUT/'continuation-candidates.json').write_text(json.dumps({'candidates':selected,'not_executed':True,
        'proposed_max_rollouts':8 if selected else 0,'protocol':'At most 2 states x 2 exact observed actions x 2 paired suffix seeds; verify source state first, match remaining budget and original policy, isolate test patches; separate future authorization required.'},indent=2))
    print(json.dumps({'verified_valid':valid_count,'verified_successes':successes,'new_mixed_groups':result['same_task_mixed_groups_new_only'],
        'decisions':len(decisions),'controlled_local_branches':0}))
    return result


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=['reverify-parent','analyze'])
    args=parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    if args.command=='reverify-parent':reverify_parent()
    else:analyze()

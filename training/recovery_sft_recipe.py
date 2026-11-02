"""Read only the nine existing recoveries; measure actual edits and old loss exposure."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import re
import tarfile

from training.recovery_sft import ROOT, OUT, RECOVERY, TOOLS, read, write, clean, compact_history, rows, sha


def tracked_state(directory):
    state = {}
    for name in ('staged.patch','unstaged.patch'):
        p = directory/name
        if not p.exists():
            continue
        for part in re.split(r'(?=^diff --git )',p.read_text(),flags=re.M):
            if not part.startswith('diff --git '):
                continue
            match = re.match(r'diff --git a/(.*?) b/(.*?)\n',part)
            if match:
                state[match[2]] = hashlib.sha256(part.encode()).hexdigest()
    manifest = read(directory/'manifest.json')
    untracked = manifest['repo']['untracked_files']
    # These archives are from the nine successful exports, not the old failed
    # Element/core export. Do not read large/unrelated binary payloads.
    if untracked:
        with tarfile.open(directory/'untracked.tar.gz','r:gz') as t:
            for m in t:
                if m.isfile() and m.size<=1_000_000 and m.name.endswith(('.go','.py','.tsx','.ts','.js')):
                    state[m.name.removeprefix('./')] = hashlib.sha256(t.extractfile(m).read()).hexdigest()
    return state


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--tokenizer',required=True)
    a=p.parse_args()
    from transformers import AutoTokenizer
    t=AutoTokenizer.from_pretrained(a.tokenizer,local_files_only=True)
    report=ROOT/'reports/failure-aware-sft-v2-002'
    candidates={r['id']:r for r in (json.loads(l) for l in (OUT/'candidates.jsonl').open())}
    selected={r['id']:r for r in (json.loads(l) for l in (OUT/'B.tokenized.jsonl').open())
              if r['source']!='natural_submitted'}
    actions=[]
    for recovery in read(RECOVERY):
        context=[clean(m) for m in recovery['context'] if m['role']!='exit']
        suffix=[clean(m) for m in recovery['suffix'] if m['role']!='exit']
        directory=Path(recovery['raw_trajectory']).parent/'checkpoints'
        checkpoints={read(q)['agent']['api_calls']:q.parent for q in directory.glob('*/manifest.json')}
        initial=Path(recovery['checkpoint']['path'])
        before=tracked_state(initial)
        start_calls=read(initial/'manifest.json')['agent']['api_calls']
        ordinal=0
        repaired=False
        for i,m in enumerate(suffix):
            if m['role']!='assistant':
                continue
            ordinal+=1
            after=tracked_state(checkpoints[start_calls+ordinal])
            changed=sorted(k for k in set(before)|set(after) if before.get(k)!=after.get(k))
            commands=[c['function']['arguments']['command'] for c in m['tool_calls']]
            command='\n'.join(commands)
            until=next((j for j in range(i+1,len(suffix)) if suffix[j]['role']=='assistant'),len(suffix))
            returncodes=[json.loads(x['content']).get('returncode') for x in suffix[i+1:until] if x['role']=='tool']
            is_script=bool(re.search(r'(?:cat\s*>|write_text|sed -i|open\().*(?:/tmp/|repro_|verify|debug_proxy|teleport_proxy_test)',command,re.S))
            # Match script destinations, not read-only mentions of fixture paths.
            if 'write_text' in command and "Path('lib/ansible/module_utils/urls.py')" in command:
                is_script=False
            production=[f for f in changed if not re.search(r'(?:test|repro|verify|debug)',f,re.I)]
            tests=[f for f in changed if f not in production]
            test_command=bool(re.search(r'\b(?:pytest|go test|go build|go run|compileall|gofmt|yarn (?:test|lint)|git diff --check)\b|python\d? /tmp/|assert ',command))
            if production:
                category='repo_edit'
            elif is_script:
                category='verification_script'
            elif tests:
                category='repo_test_edit'
            elif re.search(r'write_text|sed -i|cat\s*>',command) and any(c not in (0,None) for c in returncodes):
                category='failed_edit_attempt'
            elif re.search(r'write_text|sed -i|cat\s*>',command):
                category='no_op_edit_attempt'
            elif command.strip()=='echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT':
                category='submit'
            elif test_command or (repaired and re.search(r'/tmp/.*(?:\.log|\.exit|\.out)|git diff|git status',command)):
                category='post_edit_validation' if repaired else 'pre_edit_validation'
            else:
                category='investigation'
            messages=context+suffix[:i]
            key=hashlib.sha256(json.dumps([messages,m],sort_keys=True).encode()).hexdigest()
            prompt=t.apply_chat_template(compact_history(messages,t),tools=TOOLS,tokenize=False,add_generation_prompt=True)
            full=t.apply_chat_template(compact_history(messages,t)+[m],tools=TOOLS,tokenize=False)
            plen=len(t.encode(prompt,add_special_tokens=False));ids=t.encode(full,add_special_tokens=False)
            n=len(ids)-plen
            if key in selected:
                reason='selected'
            elif any(c not in (0,None) for c in returncodes):
                reason='filtered_nonzero_tool_return'
            elif key not in candidates:
                reason='absent_from_old_candidates'
            elif len(ids)>8192:
                reason='overlength_history_even_after_compaction'
            else:
                reason='eligible_not_selected_by_budget'
            loss=selected.get(key,{}).get('loss_tokens',0)
            if key in selected:
                assert selected[key]['input_ids']==ids and selected[key]['prompt_length']==plen, 'Legacy token reconstruction differs'
            row={'recovery_id':recovery['id'],'task_id':recovery['task_id'],
                'repository':recovery['repository'],'suffix_message':i,'ordinal':ordinal,
                'category':category,'changed_repository_files':changed,
                'production_files':production,'test_files':tests,'commands':commands,
                'tool_returncodes':returncodes,'after_prior_repo_edit':repaired,
                'validation_in_same_turn':test_command and bool(production),
                'validation_kind':('test_build_or_inline_assert_execution' if test_command else
                    ('result_poll_or_diff_inspection' if category=='post_edit_validation' else None)),
                'target_tokens':n,'prompt_tokens':plen,'old_exposure':reason,
                'old_loss_tokens':loss,'partially_supervised':0<loss<n,
                'candidate_id':key,'checkpoint':str(checkpoints[start_calls+ordinal]),
                'checkpoint_manifest_sha256':sha(checkpoints[start_calls+ordinal]/'manifest.json'),
                'before_state_sha256':hashlib.sha256(json.dumps(before,sort_keys=True).encode()).hexdigest(),
                'after_state_sha256':hashlib.sha256(json.dumps(after,sort_keys=True).encode()).hexdigest()}
            actions.append(row)
            repaired=repaired or bool(production)
            before=after
    categories={}
    for cat in sorted({r['category'] for r in actions}):
        rs=[r for r in actions if r['category']==cat]
        n=sum(r['old_loss_tokens'] for r in rs)
        categories[cat]={'all_turns':len(rs),'all_target_tokens':sum(r['target_tokens'] for r in rs),
            'selected_turns':sum(r['old_exposure']=='selected' for r in rs),'actual_old_loss_tokens':n,
            'share_of_recovery_8192':n/8192,'share_of_B_16384':n/16384,
            'loss_reasons':dict(Counter(r['old_exposure'] for r in rs))}
    assert sum(r['old_loss_tokens'] for r in actions)==8192
    assert sum(r['old_exposure']=='selected' for r in actions)==56
    ordinary=[json.loads(l) for l in (OUT/'A.tokenized.jsonl').open()]
    submit_counts={}
    for arm in ('A','B'):
        es=[json.loads(l) for l in (OUT/f'{arm}.tokenized.jsonl').open()]
        submit_counts[arm]=sum(any(c['function']['arguments']['command'].strip()=='echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT'
            for c in candidates[e['id']]['target']['tool_calls']) for e in es)
    recovered={r['task_id'] for r in actions}
    natural={r['task_id'] for r in ordinary}
    historical=rows()
    pilot=read(ROOT/'reports/failure-recovery-v2-001/summary.json')['records']
    source_coverage=[]
    for task in sorted(recovered):
        history=[r for r in historical if r['task_id']==task and r['terminal_reward']==1]
        restarts=[r for r in pilot if r['task_id']==task and r['arm']=='A' and r.get('reward')==1]
        source_coverage.append({'task_id':task,
            'repository':next(r['repository'] for r in actions if r['task_id']==task),
            'historical_natural_submitted':sum(r['termination']=='Submitted' for r in history),
            'historical_budget_success':sum(r['termination']!='Submitted' for r in history),
            'existing_successful_restart_ids':[r['id'] for r in restarts],
            'existing_restart_termination':[r['termination'] for r in restarts]})
    observations={}
    failure_pattern=r'Traceback|AssertionError|FAILED|SyntaxError|Error:|error:'
    for key in selected:
        candidate=candidates[key]
        for m in candidate['messages']:
            if m['role']!='tool':
                continue
            obs_key=(candidate['trajectory_id'],m['tool_call_id'])
            compact=compact_history([m],t)[0]['content']
            n=len(t.encode(m['content'],add_special_tokens=False))
            observations[obs_key]={'trajectory_id':obs_key[0],'tool_call_id':obs_key[1],
                'raw_tokens':n,'raw_body_tokens_elided':max(0,n-128),
                'failure_detail_marker_lost':bool(re.search(failure_pattern,m['content'])) and not bool(re.search(failure_pattern,compact))}
    write(report/'recipe-actions.json',actions)
    write(report/'recipe-summary.json',{'scope':'existing nine successful recovery suffixes only',
        'categories_are_exclusive_actor_turns':True,
        'mixed_turn_policy':'actual production change wins category; validation_in_same_turn separately flagged, never double counted',
        'actual_edit_evidence':'before/after recorded checkpoint tracked diffs and small untracked source files; temporary verification intent distinguished',
        'semantic_caveat':'terminal trajectory graded successful; no causal correctness claim for each intermediate edit',
        'categories':categories,'all_actor_turns':len(actions),'actual_recovery_loss_tokens':8192,
        'verification_code_locations':{'repository_validation_test_writes':sum(r['category']=='verification_script' and bool(r['changed_repository_files']) for r in actions),
            'outside_repository_tmp_script_actions':sum(r['category']=='verification_script' and not r['changed_repository_files'] for r in actions)},
        'selected_submit_targets_by_arm':submit_counts,
        'post_edit_validation_breakdown':{k:{'all_turns':len(rs),
            'selected_turns':sum(r['old_exposure']=='selected' for r in rs),
            'actual_old_loss_tokens':sum(r['old_loss_tokens'] for r in rs)}
            for k,rs in ((k,[r for r in actions if r['category']=='post_edit_validation' and r['validation_kind']==k])
                         for k in ('test_build_or_inline_assert_execution','result_poll_or_diff_inspection'))},
        'A_tasks':sorted(natural),'B_recovery_tasks':sorted(recovered),
        'same_task_pairs_available':len(natural & recovered),
        'missing_same_task_natural_successes':sorted(recovered-natural),
        'additional_existing_control_sources':source_coverage,
        'source_interpretation':'Historical 76 alone match zero recovery tasks. Existing pilot restarts add two natural Submitted tasks and two budget-success tasks. Budget-success is a separate stratum, not silently natural success.',
        'context_compaction':{'unique_observations_in_selected_recovery_inputs':len(observations),
            'compacted_observations':sum(r['raw_tokens']>128 for r in observations.values()),
            'raw_body_tokens_elided_unique':sum(r['raw_body_tokens_elided'] for r in observations.values()),
            'observations_losing_failure_detail_marker':[r for r in observations.values() if r['failure_detail_marker_lost']],
            'returncodes_preserved':True,'note':'unique per recovery/tool_call_id; marker loss is detail loss, not proof every omitted token was necessary'},
        'partial_recovery_targets':sum(r['partially_supervised'] for r in actions),
        'submit_filter_issue':'Existing submit control response returncode=-1/action was not executed plus exit_status=Submitted; blanket nonzero filter drops a valid submit target.',
        'repo_edit_examples_lost':[r for r in actions if r['category']=='repo_edit' and r['old_exposure']!='selected']})
    print(json.dumps(categories,indent=2))


if __name__=='__main__':
    main()

"""Summarize new evaluation only; never reinterpret probes or old zero-tool scores."""
import json
import argparse
from collections import Counter
from pathlib import Path

from training.recovery_sft import ROOT, read, write
from training.recovery_sft_eval_v2 import OUT
from training.recovery_sft_protocol_diagnostic import parse_required_call


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-id',choices=['002','003'],default='002')
    a=p.parse_args()
    OUT=ROOT/f'runs/failure-aware-sft-v2-{a.run_id}'
    frozen=read(OUT/'freeze.json')
    records=[]
    for i,task in enumerate(frozen['tasks']):
        for arm in ('base','A','B'):
            p=OUT/'results'/f't{i:02d}-{arm.lower()}.json'
            row=read(p) if p.exists() else {'status':'not_executed','reward':None}
            if row['status']=='completed':
                messages=read(row['raw_trajectory'])['messages']
                feedback=[json.loads(m['content']) for m in messages if m['role']=='tool']
                executed=[f for f in feedback if f.get('exception_info')!='action was not executed']
                row={**row,'executed_bash_calls':len(executed),
                    'tool_execution_nonzero':sum(f.get('returncode')!=0 for f in executed),
                    'unexecuted_control_responses':len(feedback)-len(executed),
                    'format_errors':sum((m.get('extra') or {}).get('interrupt_type')=='FormatError' for m in messages),
                    'patch_bytes':(Path(row['raw_trajectory']).parent/'model.patch').stat().st_size}
                failures=[]
                for m in messages:
                    if (m.get('extra') or {}).get('interrupt_type')!='FormatError':
                        continue
                    response=m['extra'].get('response') or {}
                    content=response.get('choices',[{'message':{}}])[0]['message'].get('content') or ''
                    try:
                        parse_required_call(content)
                        kind='complete_call_rejected_by_bridge'
                    except json.JSONDecodeError:
                        kind='malformed_or_truncated_json'
                    except (ValueError,TypeError):
                        kind='context_budget_exhausted' if 'Context budget exhausted.' in content else 'schema_or_presentation_mismatch'
                    failures.append({'kind':kind,'response_id':response.get('id'),'content_prefix':content[:160]})
                row['format_error_details']=failures
            records.append({**task,'arm':arm,**row})
    arms={}
    for arm in ('base','A','B'):
        rs=[r for r in records if r['arm']==arm]
        valid=[r for r in rs if r['status']=='completed' and r['reward'] in (0,1)]
        arms[arm]={'frozen_tasks':len(rs),'valid_independent_scores':len(valid),
            'successes':sum(r['reward']==1 for r in valid),'unknown':len(rs)-len(valid),
            'model_calls':sum(r.get('model_calls',0) for r in rs),
            'tool_calls':sum(r.get('tool_calls',0) for r in rs),
            'paired_tool_responses':sum(r.get('paired_tool_responses',0) for r in rs),
            'executed_bash_calls':sum(r.get('executed_bash_calls',0) for r in rs),
            'tool_execution_nonzero':sum(r.get('tool_execution_nonzero',0) for r in rs),
            'format_errors':sum(r.get('format_errors',0) for r in rs),
            'tasks_with_nonempty_patch':sum(r.get('patch_bytes',0)>0 for r in rs),
            'termination_counts':dict(Counter(r.get('summary',{}).get('termination_reason',r['status']) for r in rs))}
    # The protocol probes precede performance runs. Use the actual saved API
    # creation timestamps, not mutable filesystem mtimes, to separate GPU costs.
    cutoff=0
    for row in read(OUT/'mapped-summary.json')['arms']:
        raw=read(row['raw_trajectory'])
        for m in raw['messages']:
            response=(m.get('extra') or {}).get('response') or {}
            cutoff=max(cutoff,response.get('created',0)+1)
    ledger=OUT/'inference-ledger.jsonl'
    if ledger.exists():
        rows=[json.loads(l) for l in ledger.open()]
        for arm in arms:
            rs=[r for r in rows if r['arm']==arm and r['started_epoch']>=cutoff]
            generated=[r for r in rs if r['usage']['completion_tokens']>0]
            arms[arm]['uncached_bridge_completions']=len(rs)
            arms[arm]['completed_gpu_generations']=len(generated)
            arms[arm]['context_budget_rejections']=len(rs)-len(generated)
            arms[arm]['input_tokens']=sum(r['usage']['prompt_tokens'] for r in generated)
            arms[arm]['output_tokens']=sum(r['usage']['completion_tokens'] for r in generated)
            arms[arm]['generation_seconds']=sum(r['seconds'] for r in rs)
            arms[arm]['wrapper_mapped_generations']=sum(r.get('required_json_wrapper_mapped',False) for r in rs)
    cache=OUT/'cache-accounting.json'
    if cache.exists():
        for r in read(cache)['cross_probe_exact_response_id_matches']:
            name='base' if r['arm']=='base' else r['arm'].upper()
            arms[name]['probe_responses_reused_in_performance']=r['reused_in_formal_trial']
    complete=all(a['valid_independent_scores']==4 for a in arms.values())
    protocol_valid=a.run_id=='003' and complete and not any(
        f['kind']=='complete_call_rejected_by_bridge' for r in records for f in r.get('format_error_details',[]))
    result={'parent_commit':'41c435b','experiment':f'failure-aware-sft-v2-{a.run_id}',
        'protocol':'shared mandatory sole-bash native-schema prefill and complete-JSON wrapper mapping',
        'evaluation_interpretation':'coding policy under format-constrained execution, not spontaneous native-tool fluency',
        'training_steps_this_run':0,'new_trajectories_collected_for_training':0,
        'probe_success':read(OUT/'mapped-summary.json')['passed'],
        'probe_end_cutoff_epoch':cutoff,'arms':arms,'per_task':records,'complete':complete,
        'protocol_execution_comparison_valid':protocol_valid,
        '002_caveat':'diagnostic attempt retained; valid function JSON was blocked by closing-wrapper mismatch during multi-turn execution' if a.run_id=='002' else None,
        'SFT_causal_attribution_caveat':'A/B task/source distributions differ; four held-out tasks do not isolate recovery-origin benefit',
        'B_minus_A_successes':arms['B']['successes']-arms['A']['successes'] if protocol_valid else None}
    write(OUT/'summary.json',result)
    print(json.dumps({'complete':complete,'arms':arms},indent=2))


if __name__=='__main__':
    main()

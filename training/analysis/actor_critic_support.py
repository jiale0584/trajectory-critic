"""Check scoring support on saved actual 7B decisions, WITHOUT claiming Q validity."""
import argparse
import ast
from collections import Counter
import json
from pathlib import Path
import tarfile

import numpy as np

from actor.schema import digest, file_sha, write_new
from .action_conditional_probe import predict
from .unrepaired_critic import example, operator_features


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--archive', type=Path, required=True)
    p.add_argument('--inputs', type=Path, required=True)
    p.add_argument('--selection', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    chosen = json.loads(a.selection.read_text())
    assert chosen['endpoint'] == 'immediate_repair_only' and chosen['not_eligible_for_BC']
    controls = json.loads((a.inputs / 'controls.json').read_text())
    split_by_task = {s['task_id']:s['research_split'] for s in controls['states']}
    counts, details = Counter(), []
    with tarfile.open(a.archive, mode='r|gz') as tar:
        for member in tar:
            if not member.name.endswith('/continuation.jsonl'):
                continue
            for line in tar.extractfile(member):
                s = json.loads(line)
                if s['origin'] != 'actor_sampled':
                    continue
                counts['actual_7B_decisions'] += 1
                if split_by_task[s['task_id']] == 'test':
                    counts['reserved_task_not_scored'] += 1
                    continue
                counts['train_dev_actual_decisions'] += 1
                action = s['actual_tool_arguments']
                if not action or action['name'] != 'edit_function':
                    counts['non_edit_or_parse_error'] += 1
                    continue
                try:
                    tree = ast.parse(action['arguments']['content'])
                    assert len(tree.body) == 1 and isinstance(tree.body[0], ast.FunctionDef)
                except (SyntaxError, AssertionError):
                    counts['unsupported_edit_syntax'] += 1
                    continue
                state = {'id':s['state_id'],'task_id':s['task_id'], 'anchor':{
                    'budget':s['budget_before'],'visible':{'messages':s['context_messages']}}}
                candidate = {'action_sha256':digest(action),'action':action}
                row = example(state,candidate,None,'support-only')
                q = float(predict(chosen['models'][chosen['selected']],[row],feature_fn=operator_features)[0])
                v = float(predict(chosen['models']['state_only'],[row],feature_fn=operator_features)[0])
                delta = q-v
                counts['structurally_supported_edit_decisions'] += 1
                counts['supported_edit_tokens'] += len(s['generated_token_ids'])
                counts['nonzero_proxy_score_decisions'] += int(abs(delta)>1e-8)
                details.append({'member':member.name,'episode_id':s['episode_id'],'step_id':s['step_id'],
                    'task_id':s['task_id'],'action_sha256':digest(action),'tokens':len(s['generated_token_ids']),
                    'repair_probability_proxy':q,'state_only_probability_proxy':v,'proxy_difference':delta,
                    'actual_tool_status':s['tool_output_evidence'][0]['status']})
    write_new(a.output, {'endpoint':'structural_scoring_support_only', 'archive_sha256':file_sha(a.archive),
        'selection_sha256':file_sha(a.selection),'counts':dict(counts),'rows':details,
        'not_eligible_for_BC':True,'new_model_generation_or_optimizer_steps':0,
        'limitations':'actual 7B suffix decisions after controlled prefixes, not fresh whole-task on-policy data; immediate-repair proxy is not verified terminal Q; nonzero scores are not evidence of correct credit or gains'})
    print(json.dumps(dict(counts),indent=2))


if __name__ == '__main__':
    main()

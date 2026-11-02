"""Frozen terminal-value credit bridge; cannot load an immediate-repair proxy.

No Actor generation, reward evaluation, model training, or autograd graph here.
Existing CISPO/masks/zero-advantage lifecycle remain in the training implementation.
"""
import ast
import json
from pathlib import Path
import textwrap

import numpy as np

from .schema import digest, file_sha
from training.analysis.action_conditional_probe import predict
from training.analysis.unrepaired_critic import example, operator_features


class FrozenActionValueCredit:
    def __init__(self, selection, tasks, validation):
        self.selection_path = Path(selection)
        self.selection = json.loads(self.selection_path.read_text())
        self.validation = json.loads(Path(validation).read_text())
        if self.selection.get('endpoint') != 'terminal_7b_continuation_Q':
            raise ValueError('only actual 7B terminal-value supervision can be used for C; immediate repair proxy rejected')
        if (self.validation.get('selection_sha256') != file_sha(self.selection_path)
                or self.validation.get('admitted_for_exploratory_BC') is not True):
            raise ValueError('independent value/Actor-support evidence is required before C')
        if self.selection['critic_weight_lambda'] != 1.:
            raise ValueError('002 fixes lambda=1 before test; do not tune against final test')
        self.tasks = {t['task_id']:t for t in tasks}
        self.models = self.selection['models']
        self.identity = file_sha(self.selection_path)

    def __call__(self, steps):
        values, records = [], []
        for s in steps:
            action = s['actual_tool_arguments']
            task = self.tasks[s['task_id']]
            supported = bool(action and action['name'] == 'edit_function'
                and action['arguments'].get('path') in task['editable_paths']
                and action['arguments'].get('symbol') == task['target_symbol'])
            if supported:
                try:
                    tree = ast.parse(textwrap.dedent(action['arguments']['content']))
                    supported = (len(tree.body) == 1 and isinstance(tree.body[0], ast.FunctionDef)
                        and tree.body[0].name == task['target_symbol'].split('.')[-1])
                except (SyntaxError, ValueError):
                    supported = False
            value, q, baseline = 0., None, None
            if supported:
                state = {'id':s['environment_state_id'], 'task_id':s['task_id'],
                    'anchor':{'budget':s['budget_before'], 'visible':{'messages':s['context_messages']}}}
                row = example(state,{'action':action,'action_sha256':digest(action)},None,'on-policy-score')
                q = float(predict(self.models[self.selection['selected']],[row],feature_fn=operator_features)[0])
                baseline = float(predict(self.models['state_only'],[row],feature_fn=operator_features)[0])
                value = q-baseline
                if not np.isfinite(value):
                    raise ValueError('nonfinite Critic score; do not fabricate zero/reward')
            values.append(value)
            records.append({'episode_id':s['episode_id'],'step_id':s['step_id'], 'supported':supported,
                'q':q, 'state_baseline':baseline, 'A_C':value, 'action_tokens':len(s['generated_token_ids'])})
        return values, {'model_selection_sha256':self.identity, 'lambda':1.,
            'definition':'A_C=stop_gradient(Q(s,a,b)-V_state(s,b)); zero outside frozen EDIT support; no candidate selection',
            'supported_decisions':sum(r['supported'] for r in records),
            'nonzero_decisions':sum(abs(v)>1e-8 for v in values), 'records':records}

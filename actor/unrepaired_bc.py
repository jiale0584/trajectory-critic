"""Conditional one-seed/two-round B/C using existing collect/update/checkpoint paths.

Requires a frozen TERMINAL Critic and independent evidence admission. This module
does not perform calibration, create models/infrastructure, or choose checkpoints.
"""
import argparse
import copy
import gc
import json
from pathlib import Path
import signal
import time
import traceback

import torch

from .ab_prepare import code_hashes
from .ab_train import evaluate, train_round
from .action_value_credit import FrozenActionValueCredit
from .checkpoint import restore, rng_state, save, state_sha, verify
from .pilot_7b import timeout
from .schema import file_sha, write_new


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source-freeze', type=Path, required=True)
    p.add_argument('--common', type=Path, required=True)
    p.add_argument('--model-path', type=Path, required=True)
    p.add_argument('--selection', type=Path, required=True)
    p.add_argument('--validation', type=Path, required=True)
    p.add_argument('--credit-protocol', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--hourly-cost', type=float, required=True)
    a = p.parse_args()
    original = json.loads(a.source_freeze.read_text())
    # Reject proxy/unvalidated C before loading GPU, sampling or creating a run.
    credit = FrozenActionValueCredit(a.selection, original['tasks'], a.validation)
    assert a.hourly_cost >= 0 and a.hourly_cost < float('inf')
    common = verify(a.common)
    assert common['update_index'] == 0 and common['config'] == original['config']
    assert common['config']['model_id'] == 'Qwen/Qwen2.5-Coder-7B-Instruct'
    # New effective definition, not an edited historical freeze with stale hashes.
    frozen = {key:copy.deepcopy(original[key]) for key in
              ('protocol','tasks','frozen_tasks','config','gigpo')}
    frozen['protocol'].update(schema='tc-unrepaired-bc-002', seeds=[20313001], rounds=2,
        dev_evaluation_rounds=[0,2], dev_samples_per_task=4, test_samples_per_task=4,
        session_timeout_seconds=4*3600, episode_deadline_at_decision_boundary=True)
    assert frozen['config']['max_context_tokens'] == 7168
    assert frozen['protocol']['budget']['samples_per_task'] == 6
    assert frozen['protocol']['numeric_admission']['mode'] == 'isolate_v2.1'
    a.output.mkdir(parents=True, exist_ok=False)
    freeze_record = {'source_freeze_sha256':file_sha(a.source_freeze), 'effective':frozen,
        'critic_selection_sha256':file_sha(a.selection),'critic_validation_sha256':file_sha(a.validation),
        'credit_protocol_sha256':file_sha(a.credit_protocol),'common_manifest_sha256':file_sha(a.common/'manifest.json'),
        'actor_code_sha256':code_hashes(), 'feature_code_sha256':{
            name:file_sha(Path(__file__).resolve().parents[1]/'training/analysis'/name)
            for name in ('action_conditional_probe.py','unrepaired_critic.py')},
        'scope':'exploratory one-seed 96 train/48 dev/16 final independent-test; no positive-result promise'}
    write_new(a.output/'execution-freeze.json',freeze_record)
    signal.signal(signal.SIGALRM, timeout)
    signal.alarm(4*3600)
    started = time.monotonic()
    rounds = {'B':[],'C':[]}
    try:
        origins = []
        for arm in ('B','C'):
            output = a.output/arm;output.mkdir()
            actor, optimizer, _ = restore(a.common,model_path=a.model_path)
            assert actor.update_index == 0 and not optimizer.state_dict()['state']
            origin = {'actor':actor.version(),'optimizer_sha256':state_sha(optimizer.state_dict()),
                'rng_sha256':state_sha(rng_state()),'common_manifest_sha256':file_sha(a.common/'manifest.json')}
            origins.append(origin)
            assert origin == origins[0], 'B/C common origin or RNG differs'
            write_new(output/'initial-state.json',origin)
            evaluate(actor,optimizer,frozen,'dev',output/'dev-000',20313001,0)
            for r in range(2):
                begin = time.monotonic()
                torch.cuda.reset_peak_memory_stats()
                folder = output/f'round-{r:03d}'
                result = train_round(actor,optimizer,frozen,folder,20313001,r,arm,
                    action_value_credit=credit if arm=='C' else None)
                save(actor,optimizer,folder/'checkpoint',cursor={'arm':arm,'seed':20313001,
                    'next_round':r+1,'batch_consumed':True,'batch_hash':result['batch_hash'],
                    'optimizer_step_executed':result['optimizer_step'],
                    'execution_freeze_sha256':file_sha(a.output/'execution-freeze.json')})
                write_new(folder/'resources.json',{'elapsed_seconds':time.monotonic()-begin,
                    'peak_allocated_bytes':max(result['rollout_peak_allocated_bytes'],torch.cuda.max_memory_allocated()),
                    'peak_reserved_bytes':max(result['rollout_peak_reserved_bytes'],torch.cuda.max_memory_reserved())})
                rounds[arm].append(result)
            evaluate(actor,optimizer,frozen,'dev',output/'dev-002',20313001,2)
            evaluate(actor,optimizer,frozen,'test',output/'test-final',20313001,2)
            del actor,optimizer
            gc.collect();torch.cuda.empty_cache()
        write_new(a.output/'results.json',{'completed':True,'seed':20313001,'rounds':rounds,
            'training_episodes':96,'dev_episodes':48,'independent_test_episodes':16,
            'optimizer_steps_per_arm':{arm:sum(bool(r['optimizer_step']) for r in rs) for arm,rs in rounds.items()},
            'elapsed_seconds':time.monotonic()-started,'estimated_cost':(time.monotonic()-started)/3600*a.hourly_cost})
    except BaseException:
        write_new(a.output/'failure.json',{'completed':False,'traceback':traceback.format_exc(),
            'no_automatic_replay':True,'completed_rounds':{arm:len(rs) for arm,rs in rounds.items()}})
        raise
    finally:
        signal.alarm(0)


if __name__ == '__main__':
    main()

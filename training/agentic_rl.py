"""Frozen Verified RL protocol and idempotent CPU-only environment preparation.

The actor input file is a strict public-field projection. Evaluation patches stay
in the controller/verifier file; neither is sent to the GPU training service.
Existing 003 template/image/control receipts are reused in place.
"""
import argparse
import concurrent.futures
import fcntl
import hashlib
import json
import os
from pathlib import Path
import time
import traceback
import urllib.parse

from training.verified_calibration import ROOT, MODEL, REVISION, fetch_json, sha, write_new

RUN = ROOT / 'runs/mini-coder-agentic-rl-004'
OUT = ROOT / 'reports/mini-coder-agentic-rl-004'
CACHE = ROOT / 'runs/mini-coder-verified-aliyun-003'


def load(path):
    return json.loads(path.read_text())


def event(kind, **fields):
    row = {'epoch': time.time(), 'event': kind, **fields}
    with (RUN / 'events.jsonl').open('a') as stream:
        stream.write(json.dumps(row, ensure_ascii=False) + '\n')
    print(json.dumps(row, ensure_ascii=False), flush=True)
    return row


def freeze():
    RUN.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    if (OUT / 'protocol.json').exists():
        return load(OUT / 'protocol.json')
    dataset = 'princeton-nlp/SWE-bench_Verified'
    revision = fetch_json('https://huggingface.co/api/datasets/' + dataset)['sha']
    rows = []
    for offset in range(0, 500, 100):
        params = urllib.parse.urlencode(dict(dataset=dataset, config='default', split='test', offset=offset, length=100))
        response = fetch_json('https://datasets-server.huggingface.co/rows?' + params)
        assert response['num_rows_total'] == 500
        rows.extend(x['row'] for x in response['rows'])
    assert len({x['instance_id'] for x in rows}) == 500
    assert fetch_json('https://huggingface.co/api/datasets/' + dataset)['sha'] == revision
    historical = load(ROOT / 'runs/mini-coder-verified-002/frozen-agent-data.json')
    old_ids = {t['instance_id'] for t in historical}
    train_repos = ['sympy/sympy', 'django/django', 'scikit-learn/scikit-learn',
                   'matplotlib/matplotlib', 'pytest-dev/pytest', 'psf/requests']
    test_repos = ['astropy/astropy', 'sphinx-doc/sphinx', 'pylint-dev/pylint', 'pydata/xarray']
    train = [t['instance_id'] for t in historical
             if (CACHE / 'admission' / t['instance_id'] / 'result.json').exists()
             and load(CACHE / 'admission' / t['instance_id'] / 'result.json')['passed']]
    for repo in train_repos:
        candidates = sorted((t for t in rows if t['repo'] == repo and t['instance_id'] not in old_ids),
                            key=lambda t: hashlib.sha256(('tc-rl004-train:' + t['instance_id']).encode()).hexdigest())
        target = 6 if repo in train_repos[:2] else 5
        existing = sum(next(x for x in rows if x['instance_id'] == iid)['repo'] == repo for iid in train)
        train.extend(t['instance_id'] for t in candidates[:target-existing])
    assert len(train) == 32
    evaluation = []
    for repo in test_repos:
        candidates = sorted((t for t in rows if t['repo'] == repo),
                            key=lambda t: hashlib.sha256(('tc-rl004-test:' + t['instance_id']).encode()).hexdigest())
        assert len(candidates) >= 3
        evaluation.extend(t['instance_id'] for t in candidates[:3])
    assert not set(train) & set(evaluation)
    selected = [next(t for t in rows if t['instance_id'] == iid) for iid in train + evaluation]
    public = [{k: t[k] for k in ('instance_id', 'repo', 'base_commit', 'problem_statement', 'version')} for t in selected]
    write_new(RUN / 'frozen-agent-data.json', public)
    write_new(RUN / 'frozen-evaluation-data.json', selected)
    # Four batches, each covering eight tasks; each arm gets four fresh episodes/task.
    # Interleave repositories deterministically, without inspecting reward.
    train.sort(key=lambda iid: hashlib.sha256(('tc-rl004-schedule:' + iid).encode()).hexdigest())
    protocol = dict(schema='tc-agentic-rl-004', created_epoch=time.time(), model_id=MODEL,
        revision=REVISION, dataset=dataset, dataset_revision=revision, train_tasks=train,
        evaluation_tasks=evaluation, train_repositories=train_repos, test_repositories=test_repos,
        historical_calibration_ids=sorted(old_ids), historical_tasks_used_for_training=sorted(old_ids & set(train)),
        eval_selection='3/repo smallest sha256(tc-rl004-test:instance_id), repository-disjoint from train/calibration',
        batches=[train[i:i+8] for i in range(0, 32, 8)], arms=['A', 'B'],
        rollouts_per_task=4, formal_rollouts=256, workers=4, max_tool_calls=60,
        max_model_len=65536, max_new_tokens=4096, dtype='bfloat16',
        sampling=dict(temperature=.7, top_p=.8, top_k=20),
        optimizer=dict(learning_rate=1e-5, betas=[.9, .95], adam_eps=1e-8, weight_decay=0., max_grad_norm=1.),
        lora=dict(r=16, alpha=32, dropout=0., target_modules=['q_proj','k_proj','v_proj','o_proj','gate_proj','up_proj','down_proj']),
        cispo=dict(epsilon_low=1., epsilon_high=.2, normalization='all_valid_action_tokens'),
        gigpo=dict(gamma=1., omega=1., normalization='F_norm=1', grouping='exact_repository_projection_all_occurrences',
            complete_state_certification=False),
        evaluation_stages=[0, 1, 2, 3, 4], evaluation_sampling='one fixed-seed fresh rollout/task/policy/stage; Base stage0 reused',
        acceptance=dict(minimum_effective_steps=2, maximum_effective_steps=5,
            finite_gradients=True, positive_lora_delta=True, reload_parity_atol=1e-5,
            numerical_parity_atol=.1, maximum_numeric_exclusion_fraction=.2,
            reloaded_actor_official_score_required=True),
        training_context='full exact decision prefix; action chunks retain/recompute full prefix; never truncate history',
        budget=dict(existing_limit_cny=200, gpu_hour_quote_cny=3.8, historical_risk_reserve_gate=False,
                    buy_instances=False, target='gpu-instance-38e4d58d'),
        actor_data_sha256=sha(RUN / 'frozen-agent-data.json'), verifier_data_sha256=sha(RUN / 'frozen-evaluation-data.json'))
    write_new(OUT / 'protocol.json', protocol)
    event('protocol_frozen', train_tasks=32, evaluation_tasks=12, formal_rollouts=256,
          historical_calibration_tasks=len(old_ids), protocol_sha256=sha(OUT / 'protocol.json'))
    return protocol


def configure_shared():
    from training import aliyun_verified as shared
    shared.EXPERIMENT = 'tc-mini-coder-agentic-rl-004'
    shared.configure()
    shared.OLD_RUN = RUN
    from training import aliyun_resume_preparation as prep
    prep.OLD_RUN = RUN
    from training import aliyun_canary as canary
    canary.OUT = OUT
    from training import aliyun_verified_backend as backend
    backend.NORMALIZE_IMAGE_UNTRACKED = True
    return prep


def prepare_task(iid):
    prep = configure_shared()
    target = CACHE / 'admission' / iid / 'result.json'
    if target.exists():
        return dict(task=iid, passed=load(target)['passed'], reused=True, receipt_sha256=sha(target))
    event('environment_preparation_started', task=iid, gpu_started=False)
    try:
        prep.prepare(iid)
        result = dict(task=iid, passed=load(target)['passed'], reused=False, receipt_sha256=sha(target))
        event('environment_prepared', **result)
        return result
    except Exception as exc:
        directory = RUN / 'preparation-errors'
        directory.mkdir(exist_ok=True)
        (directory / (iid + '-' + str(time.time_ns()) + '.txt')).write_text(traceback.format_exc())
        event('environment_preparation_failed', task=iid, error_type=type(exc).__name__)
        return dict(task=iid, passed=False, error_type=type(exc).__name__)


def prepare():
    protocol = freeze()
    with (RUN / 'preparation.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        history=RUN/'preparation-history'/str(time.time_ns())
        history.mkdir(parents=True)
        current=OUT/'preparation-status.json'
        if current.exists():(history/'previous-preparation-status.json').write_bytes(current.read_bytes())
        backend=ROOT/'training/aliyun_verified_backend.py'
        (history/'aliyun_verified_backend.py').write_bytes(backend.read_bytes())
        write_new(history/'source-receipt.json',dict(epoch=time.time(),source_sha256=sha(backend),
            recovery='Reuse admitted environments; normalize official-image build commit to exact frozen base and reuse pinned loopback for the two timed-out Requests tasks',
            protocol_sha256=sha(OUT/'protocol.json'),completed_admissions_repeated=False))
        # All infrastructure work completes before any instance Start.
        ids = protocol['train_tasks'] + protocol['evaluation_tasks']
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            rows = list(pool.map(prepare_task, ids))
        result = dict(epoch=time.time(), tasks=rows, passed=all(r['passed'] for r in rows), gpu_started=False)
        path = OUT / 'preparation-status.json'
        temporary = path.with_suffix('.tmp')
        temporary.write_text(json.dumps(result, indent=2))
        temporary.replace(path)
        event('preparation_finished', passed=result['passed'], prepared=sum(r['passed'] for r in rows), total=len(rows))
        return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['freeze', 'prepare'])
    args = parser.parse_args()
    if args.command == 'freeze':
        freeze()
    else:
        if not prepare()['passed']:
            raise SystemExit(1)

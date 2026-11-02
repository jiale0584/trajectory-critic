"""Explicit v3.1 OOM recovery: preserve attempt 1 and reuse its unconsumed A0.

Only train_step.py graph lifetime changes. No budget/protocol/algorithm changes.
The raw common is re-saved with the new freeze provenance, never trained here.
"""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback

from actor.ab_prepare import code_hashes
from actor.repo_environment import ROOT
from actor.schema import digest, file_sha, write_new


def read(p):
    return json.loads(p.read_text())


def replay_arm(original, remaining):
    from actor import ab_train as train
    collect, evaluate = train.collect, train.evaluate

    def replay(actor, frozen, split, output, seed, round_id, count):
        if split != 'train' or round_id != 0:
            return collect(actor, frozen, split, output, seed, round_id, count)
        source = original/'A/round-000'
        steps = [json.loads(line) for line in (source/'steps.jsonl').read_text().splitlines()]
        episodes = read(source/'episodes.json')
        assert len(episodes) == 24 and count == 6
        assert actor.version() == read(original/'A/initial-state.json')['actor']
        assert all(s['behavior_version'] == actor.behavior_version for s in steps)
        output.mkdir(exist_ok=False)
        # Keep original source paths in records and preserve original directory.
        for p in source.iterdir():
            if p.name in ('steps.jsonl', 'decisions.pending.jsonl', 'episodes.json', 'blobs') or p.name.startswith(('anchor-', 'episode-')):
                if p.is_dir():
                    shutil.copytree(p, output/p.name)
                else:
                    shutil.copy2(p, output/p.name)
        write_new(output/'reused-unconsumed-batch.json', {
            'source':str(source), 'source_steps_sha256':file_sha(source/'steps.jsonl'),
            'batch_hash':digest(steps), 'new_sampling_episodes':0,
            'prior_optimizer_steps':0, 'raw_common_restored':True,
            'rng_note':'common RNG restored; no stochastic dropout; every future rollout decision explicitly reseeded'})
        return steps, episodes

    def reuse_dev(actor, optimizer, frozen, split, output, seed, round_id):
        if split != 'dev' or round_id != 0:
            return evaluate(actor, optimizer, frozen, split, output, seed, round_id)
        source = original/'A/dev-000'
        assert actor.version() == read(source/'metrics.json')['actor_version']
        assert train.state_sha(optimizer.state_dict()) == read(source/'metrics.json')['optimizer_sha256']
        shutil.copytree(source, output)

    train.collect, train.evaluate = replay, reuse_dev
    sys.argv = [sys.argv[0], *remaining]
    train.main()


def rebind_common(original, output):
    from actor.checkpoint import restore, save
    actor, optimizer, _ = restore(original/'common/checkpoint', model_path=MODEL, device='cuda', dtype='bfloat16')
    assert actor.update_index == 0 and not optimizer.state_dict()['state']
    assert actor.config['lora_dropout'] == 0
    assert actor.version() == read(original/'A/initial-state.json')['actor']
    (output/'common').mkdir(exist_ok=False)
    save(actor, optimizer, output/'common/checkpoint', cursor={
        'role':'raw_ab_common','seed':20310101,'freeze_sha256':file_sha(output/'freeze.json'),
        'batch_consumed':True,'next_round':0})


def run(original, output):
    from actor.local_v31 import summarize
    from actor.local_v3 import manifest
    old = read(original/'freeze.json')
    changed = [k for k, v in code_hashes().items() if old['code_sha256'].get(k) != v]
    assert changed == ['train_step.py'], changed
    assert read(original/'A/failure.json')['type'] == 'OutOfMemoryError'
    assert not list((original/'A').glob('round-*/checkpoint'))
    assert not list((original/'A').glob('round-*/result.json'))
    assert not (original/'B').exists()
    output.mkdir(exist_ok=False)
    start = time.time()
    write_new(output/'recovery.json', {
        'version':output.name,
        'original':str(original), 'original_freeze_sha256':file_sha(original/'freeze.json'),
        'changed_actor_files':changed, 'source_commit':subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
        'repair':'release each differentiable decision graph before next forward, including zero advantage',
        'protocol_config_tasks_rewards_algorithms_unchanged':True,
        'A0_unconsumed_episodes_reused':24, 'A_dev0_episodes_reused':12,
        'prior_optimizer_steps':0, 'started_epoch':start})
    old['code_sha256'] = code_hashes()
    old['recovery_original_freeze_sha256'] = file_sha(original/'freeze.json')
    write_new(output/'freeze.json', old)
    shutil.copy2(original/'budget-freeze.json', output/'original-budget-freeze.json')
    try:
        # Rebind metadata only; verify the raw Actor identity before/after save.
        subprocess.run([sys.executable,'-B','-c',
            'from pathlib import Path; from training.analysis.local_v31_recover import rebind_common; '
            f'rebind_common(Path({str(original)!r}),Path({str(output)!r}))'],check=True)
        for arm in ('A','B'):
            command = [sys.executable,'-u','-B']
            command += ['-m','training.analysis.local_v31_recover','replay-arm','--original',str(original),'--'] if arm == 'A' else ['-m','actor.ab_train']
            command += ['train','--freeze',str(output/'freeze.json'),'--model-path',str(MODEL),
                '--seed','20310101','--hourly-cost','2.15','--arm',arm,
                '--common',str(output/'common/checkpoint'),'--until-round','2','--output',str(output/arm)]
            with (output/(arm+'.log')).open('x') as log:
                subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,check=True)
        result = summarize(output)
        result.update(elapsed_seconds=time.time()-start, recovery=True,
            original_attempt_elapsed_seconds=read(original/'session-exit.json')['elapsed_seconds'],
            reused_train_episodes=24,reused_dev_episodes=12)
        write_new(output/'results.json',result)
    except Exception as exc:
        write_new(output/'failure.json',{'error':str(exc),'traceback':traceback.format_exc(),'no_automatic_replay':True})
        raise
    finally:
        write_new(output/'session-exit.json',{'completed':(output/'results.json').exists(),
            'finished_epoch':time.time(),'elapsed_seconds':time.time()-start})
        manifest(output)


MODEL=Path('/workspace/models/Qwen2.5-Coder-7B-Instruct')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=['launch','run','replay-arm'])
    parser.add_argument('--original',type=Path,required=True)
    parser.add_argument('--output',type=Path)
    args, rest=parser.parse_known_args()
    if args.command == 'replay-arm':
        replay_arm(args.original,rest[1:] if rest and rest[0]=='--' else rest)
    elif args.command == 'run':
        run(args.original,args.output)
    else:
        assert not args.output.exists()
        command=[sys.executable,'-u','-B','-m','training.analysis.local_v31_recover','run',
            '--original',str(args.original),'--output',str(args.output)]
        with args.output.with_suffix('.driver.log').open('x') as log:
            p=subprocess.Popen(command,cwd=ROOT,stdin=subprocess.DEVNULL,stdout=log,
                stderr=subprocess.STDOUT,start_new_session=True)
        receipt={'pid':p.pid,'command':command,'detached_session':True}
        write_new(args.output.with_suffix('.launch.json'),receipt)
        print(json.dumps(receipt))


if __name__ == '__main__':
    main()

"""Unattended finite calibration, verified evidence export and stop-only closeout.

Run with the existing gpu-autostart SDK environment from the project root.
Long work happens in this process, never through coding-agent polling.
"""
import gzip
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import tarfile
import threading
import time
import traceback
import urllib.request

from training.verified_calibration import sha, write_new
from training.verified_platform import ROOT, OUT, RUN, OLD, TARGET, api, records, sanitized, remote, ssh_args

PY=str(ROOT/'.venv-verified/bin/python')
START=1793209166.4029481


def state(phase, **fields):
    value={'epoch':time.time(),'phase':phase,
        'gpu_window_estimated_cny':max(0,time.time()-START)/3600*3.8,**fields}
    path=OUT/'progress-summary.json'
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value,indent=2))
    tmp.replace(path)
    with (RUN/'session-events.jsonl').open('a') as stream:
        stream.write(json.dumps(value)+'\n')


def wait_admission():
    deadline=time.monotonic()+2400
    while time.monotonic()<deadline:
        # Probe the already established private inference tunnel, avoiding
        # fresh platform/SSH sessions while the instance finishes booting.
        try:
            with urllib.request.urlopen('http://127.0.0.1:18002/v1/models',timeout=5) as response:
                models=json.load(response)
            assert models['data'][0]['max_model_len']==65536
        except Exception:
            threading.Event().wait(10)
            continue
        summary=json.loads(remote(TARGET,'''import json
from pathlib import Path
o=Path('/workspace/mini-coder-verified-002/evidence')
print(json.dumps({name:json.loads((o/name).read_text()) if (o/name).exists() else None for name in ['server-ready.json','gpu-admission-failure.json']}))
''',timeout=45,read_only=True))
        if summary['gpu-admission-failure.json']:
            write_new(OUT/'gpu-admission-failure.json',summary['gpu-admission-failure.json'])
            raise RuntimeError('Finite 64K GPU admission failed')
        if summary['server-ready.json']:
            if not (OUT/'server-ready.json').exists():
                write_new(OUT/'server-ready.json',summary['server-ready.json'])
            break
        if (OUT/'migration-failure.json').exists():
            raise RuntimeError('Model migration failed')
        threading.Event().wait(30)
    else:
        raise TimeoutError('Finite migration/service admission deadline')
    # The prefetch subprocess writes exactly these four identities; no repeated
    # model calls or task replacement is permitted while waiting on Docker.
    deadline=time.monotonic()+900
    tasks=json.loads((RUN/'frozen-agent-data.json').read_text())[:4]
    while time.monotonic()<deadline:
        if all((RUN/'images'/t['instance_id']/'identity.json').exists() for t in tasks):
            return
        threading.Event().wait(15)
    raise TimeoutError('Four Verified Docker images not available within admission deadline')


def run_stage(command, timeout):
    state(command)
    with (RUN/(command+'.log')).open('x') as log:
        proc=subprocess.Popen([PY,'-u','-B','-m','training.verified_swebench',command],cwd=ROOT,
            stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        try:
            code=proc.wait(timeout=timeout)
            if code:
                raise RuntimeError(command+' exited '+str(code)+'; full diagnostic retained outside context')
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid,signal.SIGTERM)
            try:proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid,signal.SIGKILL)
                proc.wait()
            raise


def export_gpu():
    receipt=json.loads(remote(TARGET,'''import hashlib,json,os,signal,subprocess,tarfile,threading,time
from pathlib import Path
r=Path('/workspace/mini-coder-verified-002');o=r/'evidence'
ready=o/'server-ready.json'
if ready.exists():
 pid=json.loads(ready.read_text())['pid'];cmd=Path(f'/proc/{pid}/cmdline')
 if cmd.exists() and b'vllm.entrypoints.openai.api_server' in cmd.read_bytes():
  os.killpg(pid,signal.SIGTERM)
  threading.Event().wait(8)
subprocess.run(['/workspace/verified-vllm-venv/bin/python','-m','pip','freeze'],check=True,stdout=(o/'final-pip-freeze.txt').open('w'))
(o/'final-gpu.txt').write_text(subprocess.run(['nvidia-smi'],capture_output=True,text=True).stdout)
files={}
for p in sorted(r.rglob('*')):
 if not p.is_file() or p.is_symlink() or '__pycache__' in p.parts or p.name=='payload-manifest.json':continue
 with p.open('rb') as f:digest=hashlib.file_digest(f,'sha256').hexdigest()
 files[str(p.relative_to(r))]={'sha256':digest,'bytes':p.stat().st_size}
m=r/'payload-manifest.json';m.write_text(json.dumps(files,indent=2))
a=Path('/workspace/mini-coder-verified-002-evidence.tar.gz')
with tarfile.open(a,'x:gz') as t:
 for name in files:t.add(r/name,arcname=name)
 t.add(m,arcname='payload-manifest.json')
with a.open('rb') as f:digest=hashlib.file_digest(f,'sha256').hexdigest()
print(json.dumps({'archive_sha256':digest,'archive_bytes':a.stat().st_size,'files':files,'manifest_sha256':hashlib.sha256(m.read_bytes()).hexdigest()}))
''',timeout=180))
    write_new(OUT/'gpu-export-receipt.json',receipt)
    path=RUN/'gpu-evidence.tar.gz'
    with path.open('xb') as target:
        result=subprocess.run(ssh_args(TARGET)+['cat /workspace/mini-coder-verified-002-evidence.tar.gz'],
            stdout=target,stderr=subprocess.PIPE,timeout=300)
        assert result.returncode==0
    assert sha(path)==receipt['archive_sha256']
    seen=set()
    with tarfile.open(path) as archive:
        for member in archive:
            assert member.isfile() and member.name not in seen and not member.name.startswith('/') and '..' not in Path(member.name).parts
            seen.add(member.name)
            digest=hashlib.file_digest(archive.extractfile(member),'sha256').hexdigest()
            if member.name=='payload-manifest.json':assert digest==receipt['manifest_sha256']
            else:
                assert digest==receipt['files'][member.name]['sha256']
                assert member.size==receipt['files'][member.name]['bytes']
        assert seen==set(receipt['files'])|{'payload-manifest.json'}
        archive.extractall(RUN/'gpu',filter='data')
    with gzip.open(path,'rb') as stream:
        for _ in iter(lambda:stream.read(1024*1024),b''):pass
    write_new(OUT/'gpu-export-verification.json',{'epoch':time.time(),'sha256_equal':True,
        'members_verified':len(seen),'gzip_crc_verified':True,'archive_sha256':receipt['archive_sha256']})


def stop_instances():
    a=api()
    before=records()
    for iid in (TARGET,OLD):
        record=next(x for x in before if x['UHostId']==iid)
        if record['State']!='Stopped':
            r=a.client.ucompshare().invoke('StopCompShareInstance',
                {k:record[k] for k in ('Region','Zone','UHostId')})
            assert r.get('RetCode')==0
    deadline=time.monotonic()+180
    while time.monotonic()<deadline:
        after=records()
        if all(x['State']=='Stopped' for x in after if x['UHostId'] in (OLD,TARGET)):
            break
        threading.Event().wait(5)
    else:raise RuntimeError('Platform Stopped state not confirmed')
    helper=Path.home()/'gpu-autostart/gpu_watch.py'
    status=subprocess.check_output([sys.executable,str(helper),'status'],text=True)
    assert 'launchd：未加载' in status and '后台进程：未运行' in status
    write_new(OUT/'shutdown-confirmation.json',{'epoch':time.time(),'instances':[sanitized(x) for x in after],
        'autostart_loaded':False,'autostart_running':False,'guard_operation':'stop_only'})
    tunnel=json.loads((OUT/'tunnel-launch.json').read_text())
    try:os.kill(tunnel['pid'],signal.SIGTERM)
    except ProcessLookupError:pass
    # Stop-only guard may remain asleep safely, but cancel its known PID when
    # normal closeout succeeds. It has no Start operation under any condition.
    return after


def summarize(error):
    freeze=json.loads((OUT/'freeze.json').read_text())
    tasks=json.loads((RUN/'frozen-agent-data.json').read_text())
    families=json.loads((OUT/'task-families.json').read_text())['tasks']
    rows=[];generations=[]
    for task in tasks:
        directory=RUN/'tasks'/task['instance_id']
        p=directory/'result.json'
        row=json.loads(p.read_text()) if p.exists() else {'instance_id':task['instance_id'],'repo':task['repo'],
            'evaluation':{'reward':None,'valid':False,'reason':'not_completed'}}
        row['family']=families[task['instance_id']]
        rows.append(row)
        p=directory/'generations.jsonl'
        if p.exists():generations.extend(json.loads(line) for line in p.read_text().splitlines())
    valid=[r for r in rows if r['evaluation'].get('valid') and r['evaluation'].get('reward') is not None]
    successes=[r for r in valid if r['evaluation']['reward']==1]
    by_family={}
    for family in sorted(set(families.values())):
        group=[r for r in rows if r['family']==family]
        by_family[family]={'successes':sum(r['evaluation']['reward']==1 for r in group),
            'failures':sum(r['evaluation']['reward']==0 for r in group),
            'unscored':sum(r['evaluation']['reward'] is None for r in group)}
    used=[]
    memory=RUN/'gpu/evidence/gpu-memory.jsonl'
    if memory.exists():
        for line in memory.read_text().splitlines():
            try:used.append(float(json.loads(line)['values'].split(',')[0]))
            except (ValueError,IndexError):pass
    kv=[]
    for log in (RUN/'gpu/evidence').glob('vllm-*.log'):
        kv.extend(int(x.replace(',','')) for x in re.findall(r'GPU KV cache size:\s*([\d,]+) tokens',log.read_text(errors='replace')))
    completion_tokens=sum(r.get('response',{}).get('usage',{}).get('completion_tokens',0) for r in generations)
    prompt_tokens=sum(r.get('response',{}).get('usage',{}).get('prompt_tokens',0) for r in generations)
    wall=max((r['ended_epoch'] for r in generations),default=0)-min((r['started_epoch'] for r in generations),default=0)
    admission=json.loads((OUT/'platform-admission.json').read_text())
    shutdown=json.loads((OUT/'shutdown-confirmation.json').read_text()) if (OUT/'shutdown-confirmation.json').exists() else None
    stopped_at=shutdown['epoch'] if shutdown else time.time()
    old_stop=json.loads((OUT/'old-cpu-stop-request.json').read_text())['epoch'] if (OUT/'old-cpu-stop-request.json').exists() else stopped_at
    old_previous=json.loads((ROOT/'reports/mini-coder-calibration-001/shutdown-confirmation.json').read_text())
    previous_gpu=(old_previous['StopTime']-old_previous['StartTime'])/3600*2.15
    windows=[]
    proofs=[json.loads(p.read_text()) for p in (OUT/'history').glob('*/shutdown-confirmation.json')]+([shutdown] if shutdown else [])
    for proof in proofs:
        record=next(x for x in proof['instances'] if x['UHostId']==TARGET)
        if record.get('StopTime',0)>record.get('StartTime',0):
            windows.append({'start_epoch':record['StartTime'],'stop_epoch':record['StopTime']})
    windows=list({(w['start_epoch'],w['stop_epoch']):w for w in windows}.values())
    gpu_seconds=sum(w['stop_epoch']-w['start_epoch'] for w in windows) if windows else stopped_at-START
    costs={'new_gpu_estimated_cny':gpu_seconds/3600*3.8,'gpu_windows':windows,
        'migration_cpu_estimated_cny':(old_stop-admission['old_cpu_start_epoch'])/3600*.15,
        'new_sandbox_cloud_cny':0,'new_disk_cny':0,'new_model_api_cny':0,
        'previous_mini_coder_gpu_estimated_cny':previous_gpu,
        'previous_sandbox_upper_bound_cny':12*.36,'user_reported_previous_relay_approx_cny':20,
        'current_relay_invoice_cny':None,'relay_and_unobserved_reserve_cny':100,
        'limit_cny':200,'kind':'wall-time times official quotes; not settled provider invoice'}
    costs['accounted_plus_reserves_cny']=sum(costs[k] for k in ('new_gpu_estimated_cny','migration_cpu_estimated_cny',
        'previous_mini_coder_gpu_estimated_cny','previous_sandbox_upper_bound_cny','relay_and_unobserved_reserve_cny'))
    result={'epoch':time.time(),'status':'completed' if len(valid)==12 and not error else 'stopped_with_exception',
        'exception':error,'frozen_tasks':12,'valid_scored':len(valid),'successes':len(successes),
        'verified_success_rate':len(successes)/12 if len(valid)==12 else None,
        'success_fraction_among_scored':len(successes)/len(valid) if valid else None,
        'family_results':by_family,'successful_families':len({r['family'] for r in successes}),
        'mixed_reward_families':sum(v['successes']>0 and v['failures']>0 for v in by_family.values()),
        'same_task_mixed_reward_groups':0,'context_exhaustions':sum(r.get('context_exhausted',False) for r in rows),
        'prompt_tokens':prompt_tokens,'completion_tokens':completion_tokens,'generation_requests':len(generations),
        'generation_window_seconds':wall,'aggregate_output_tokens_per_wall_second':completion_tokens/wall if wall>0 else None,
        'gpu_peak_used_mib':max(used) if used else None,'kv_cache_tokens_observed':kv,
        'costs':costs,'training_steps':0,'positive_reward_signal':bool(successes),
        'future_rl_note':'Positive terminal rewards are research evidence only; one rollout/task gives no same-state mixed group and is not completed CISPO/GiGPO training.',
        'rows':rows,'shutdown_confirmed':shutdown is not None}
    write_new(OUT/'results.json',result)
    lines=['# mini-coder-4B / SWE-bench Verified 64K 校准 002','',
        f"- 状态：`{result['status']}`；冻结 12 任务 / 6 仓库，每任务一次 Rollout，训练步数 0。",
        '- 模型：`ricdomolm/mini-coder-4b`，Revision `c87892d046a62415a349a6b3aa244bb630fb7417`，BF16，65,536 上下文 / 4,096 最大生成。',
        '- 48GB 已有实例 `gpu-instance-38e4d58d`；四个本地 amd64 Docker Sandbox，经 SSH 私有转发共享 vLLM。',
        f"- 成功 {len(successes)}；有效评分 {len(valid)}/12；正式成功率：{result['verified_success_rate'] if result['verified_success_rate'] is not None else '未完成，不能报告正式成功率'}。未评分任务不是模型失败。",
        f"- 成功修复族 {result['successful_families']}；族内成功/失败混合 {result['mixed_reward_families']}；上下文耗尽 {result['context_exhaustions']}。",
        f"- 生成 Token {completion_tokens:,}；生成窗口聚合吞吐 {result['aggregate_output_tokens_per_wall_second']} Token/s（包含排队与工具间隔）。",
        f"- 显存采样峰值 {result['gpu_peak_used_mib']} MiB；KV Cache Token 容量观测 {kv}。",
        f"- 新 GPU 估算 ¥{costs['new_gpu_estimated_cny']:.4f}，迁移无卡 CPU ¥{costs['migration_cpu_estimated_cny']:.4f}；云 Sandbox / 新盘 / 模型 API 新费用均 0。",
        f"- 旧 GPU 窗口估算 ¥{previous_gpu:.4f}，旧 Sandbox 预留上界 ¥4.32，用户此前报告 Sol 约 ¥20/日。含 ¥100 中转/未观测费用准备金的累计记账 ¥{costs['accounted_plus_reserves_cny']:.2f}/¥200；当前中转账单不可从本地程序取得，未冒充实付金额。",
        f"- 正奖励信号：{result['positive_reward_signal']}。每任务仅一条轨迹，同任务混合回报组为 0；不据此声称 GiGPO 局部优势覆盖或已具备正式训练准入。",
        f"- 平台关机确认：{result['shutdown_confirmed']}；旧四任务完全独立，未计入分母。",
        '', '## 按修复族', '', '| 修复族 | 成功 | 失败 | 未评分 |','|---|---:|---:|---:|']
    lines.extend(f"| {k} | {v['successes']} | {v['failures']} | {v['unscored']} |" for k,v in by_family.items())
    lines+=['','## 可复现证据','',
        '- `freeze.json`、`task-families.json`：采样前冻结的任务/参数；完整私测输入仅存在 Git 外 `runs/mini-coder-verified-002/`。',
        '- `migration-verification.json`：原权重、Tokenizer、Chat Template 的逐文件 SHA256；未从 Hugging Face 重下权重。',
        '- `gpu-acceptance.json`：真实 61,440 输入 + 4,096 输出，以及四个独立 Sandbox/模型请求重叠；若此文件缺失则验收未通过。',
        '- `gpu-export-verification.json`、`shutdown-confirmation.json`、`local-evidence-verification.json`：回传、关机和全量载荷校验。',
        '- 原始请求/响应、Token/logprob、Bash/反馈、逐工具 Checkpoint、终局 Patch、独立官方 Verifier 和 Reward 均在本地证据包中。',
        '- `results.json` 为完整机器结果，含未完成项和异常；没有自动补 Seed、换任务或启动后续训练。']
    if error:lines+=['','## 停止原因','',error]
    (OUT/'REPORT.zh-CN.md').write_text('\n'.join(lines)+'\n')
    return result


def package(archive_name='local-evidence.tar.gz'):
    from dotenv import dotenv_values
    values=dotenv_values(Path.home()/'secrets.env',interpolate=False)
    secrets=[v.encode() for k,v in values.items() if v and len(v)>=12 and any(t in k.upper() for t in ('TOKEN','KEY','SECRET','PASSWORD'))]
    files={}
    for base,label in ((RUN,'run'),(OUT,'reports')):
        for p in sorted(base.rglob('*')):
            if p.is_file() and not p.is_symlink() and '__pycache__' not in p.parts and p.name not in (
                'local-evidence.tar.gz','local-evidence-manifest.json','local-evidence-verification.json','session.log','progress-summary.json'):
                files[label+'/'+str(p.relative_to(base))]=p
    for p in ROOT.glob('training/verified_*.py'):files['source/'+str(p.relative_to(ROOT))]=p
    for p in files.values():
        tail=max(map(len,secrets),default=1)-1
        carry=b''
        with p.open('rb') as stream:
            for block in iter(lambda:stream.read(1024*1024),b''):
                content=carry+block
                assert not any(s in content for s in secrets), 'Secret found; private original retained outside Git'
                carry=content[-tail:] if tail else b''
    manifest={n:{'sha256':sha(p),'bytes':p.stat().st_size} for n,p in files.items()}
    write_new(OUT/'local-evidence-manifest.json',manifest)
    archive=RUN/archive_name
    with tarfile.open(archive,'x:gz') as target:
        for name,p in files.items():target.add(p,arcname=name)
    seen=set()
    with tarfile.open(archive) as target:
        for member in target:
            seen.add(member.name)
            assert hashlib.file_digest(target.extractfile(member),'sha256').hexdigest()==manifest[member.name]['sha256']
    assert seen==set(manifest)
    with gzip.open(archive,'rb') as stream:
        for _ in iter(lambda:stream.read(1024*1024),b''):pass
    write_new(OUT/'local-evidence-verification.json',{'epoch':time.time(),'archive_path':str(archive),
        'sha256':sha(archive),'bytes':archive.stat().st_size,'payload_files':len(seen),'all_sha256_verified':True,
        'gzip_crc_verified':True,'secret_scan_matches':[]})


def main():
    os.chdir(ROOT)
    error=None
    try:
        state('waiting_for_finite_admission')
        wait_admission()
        parser=argparse.ArgumentParser(description=__doc__)
        parser.add_argument('--accepted-smoke',action='store_true')
        args=parser.parse_args()
        if args.accepted_smoke:
            assert (OUT/'gpu-acceptance.json').exists()
        else:
            run_stage('smoke',900)
        run_stage('run',18000)
    except Exception as exc:
        error=type(exc).__name__+': '+str(exc)
        (RUN/'session-exception.txt').write_text(traceback.format_exc())
        state('exception',error=error)
    try:
        state('exporting_gpu_evidence')
        export_gpu()
    except Exception as exc:
        error=(error+'; ' if error else '')+'GPU export failed: '+type(exc).__name__
        (RUN/'export-exception.txt').write_text(traceback.format_exc())
    finally:
        # On an export/network fault, keep the original persistent disk and stop
        # compute rather than leave a billable orphan. No deletion is performed.
        state('stopping_instances')
        stop_instances()
    result=summarize(error)
    package()
    state('completed' if not error else 'stopped_with_exception',
        successes=result['successes'],valid_scored=result['valid_scored'],frozen_tasks=12,
        shutdown_confirmed=result['shutdown_confirmed'],report=str(OUT/'REPORT.zh-CN.md'))
    text='Trajectory Critic calibration complete' if not error else 'Trajectory Critic stopped with an exception'
    subprocess.run(['osascript','-e','on run argv\ndisplay notification (item 1 of argv) with title "Trajectory Critic"\nend run',text],capture_output=True)


if __name__=='__main__':
    main()

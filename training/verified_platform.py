"""Thin adapter to the already installed CompShare SDK helper and SSH key.

Secrets are loaded by OfficialAPI from an external local secrets.env. Raw
platform records (which include credentials) are never serialized or logged.
"""
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import threading
import time

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'reports/mini-coder-verified-002'
RUN=ROOT/'runs/mini-coder-verified-002'
OLD='gpu-instance-f7cfb46e'
TARGET='gpu-instance-38e4d58d'
_SSH_CACHE={}
_SSH_VERIFIED={}
_SSH_CACHE_FILE=ROOT/'runs/mini-coder-agentic-rl-004/ssh-verified-cache.json'
RESOURCE_CONTROL=ROOT/'reports/mini-coder-agentic-rl-004/resource-control.json'
MANUAL_SSH=ROOT/'runs/mini-coder-agentic-rl-004/manual-ssh.json'


class SSHTransportError(RuntimeError):
    pass


class InstanceNotRunning(RuntimeError):
    pass


def manual_control():
    if not RESOURCE_CONTROL.exists():return False
    value=json.loads(RESOURCE_CONTROL.read_text())
    assert value['instance_id']==TARGET and value['mode'] in ('automatic','manual')
    return value['mode']=='manual'


def install_manual_ssh(command):
    """Console-supplied endpoint only; verification occurs on first real SSH."""
    import re
    assert manual_control(),'Enable manual resource ownership first'
    args=shlex.split(command)
    assert len(args)==4 and args[:2]==['ssh','-p'] and args[2].isdigit(), 'Expected: ssh -p PORT root@HOST'
    assert 0<int(args[2])<65536 and re.fullmatch(r'root@[A-Za-z0-9.-]+',args[3]),'Invalid console SSH endpoint'
    value=dict(instance_id=TARGET,console_args=args,epoch=time.time(),verified=False)
    temporary=MANUAL_SSH.with_suffix('.tmp');temporary.write_text(json.dumps(value));temporary.chmod(0o600);temporary.replace(MANUAL_SSH)


def connection_args(args):
    control=[]
    if os.environ.get('TC_SSH_CONTROL_PATH'):
        control=['-o','ControlMaster=auto','-o','ControlPersist=120','-o','ControlPath='+os.environ['TC_SSH_CONTROL_PATH']]
    return args[:1]+control+['-o','BatchMode=yes','-o','ConnectTimeout=15','-o','StrictHostKeyChecking=accept-new',
        '-o','ServerAliveInterval=20','-o','ServerAliveCountMax=3',
        '-i',str(Path.home()/'.ssh/id_ed25519')]+args[1:]


def api():
    # Scope the bypass to this Python process and this API hostname only.
    # Keep VPN/system settings and all other applications' proxy routes intact.
    for name in ('NO_PROXY','no_proxy'):
        hosts=[h.strip() for h in os.environ.get(name,'').split(',') if h.strip()]
        if 'api.compshare.cn' not in hosts:hosts.append('api.compshare.cn')
        os.environ[name]=','.join(hosts)
    helper=Path(os.environ.get('TC_GPU_HELPER_ROOT',str(Path.home()/'gpu-autostart')))
    sys.path.insert(0,str(helper))
    from gpu_watch import OfficialAPI
    return OfficialAPI({'secrets_file':os.environ.get('TC_SECRETS_FILE',str(Path.home()/'secrets.env'))})


def records():
    # Describe is safe to repeat; never apply this retry to Start/Stop.
    for attempt in range(3):
        try:return api().invoke('DescribeCompShareInstance',{'Limit':100,'WithoutGpu':True})['UHostSet']
        except Exception as error:
            if getattr(error,'code',None)!='NETWORK' or attempt==2:raise
            threading.Event().wait(2**(attempt+1))


def ssh_args(iid):
    if manual_control():
        assert iid==TARGET,'Manual mode owns only the primary GPU'
        if not MANUAL_SSH.exists():raise SSHTransportError('Waiting for console-supplied manual SSH endpoint')
        value=json.loads(MANUAL_SSH.read_text())
        assert value['instance_id']==iid
        return connection_args(value['console_args'])
    if iid not in _SSH_CACHE and _SSH_CACHE_FILE.exists():
        saved=json.loads(_SSH_CACHE_FILE.read_text()).get(iid,{})
        age=time.time()-saved.get('verified_epoch',0)
        if 0<=age<600:
            _SSH_CACHE[iid]=(time.monotonic()-age,tuple(saved['args']))
            _SSH_VERIFIED[iid]=time.monotonic()-age
    # Successful SSH is stronger liveness evidence than the management API.
    # Refresh cloud state at least once a minute, without gating every poll.
    if iid in _SSH_VERIFIED and time.monotonic()-_SSH_VERIFIED[iid]<60:
        return list(_SSH_CACHE[iid][1])
    try:record=next(x for x in records() if x['UHostId']==iid)
    except Exception as error:
        cached=_SSH_CACHE.get(iid)
        if getattr(error,'code',None)=='NETWORK' and cached and time.monotonic()-cached[0]<600:
            return list(cached[1])
        raise
    approved={OLD,TARGET}
    secondary=ROOT/'reports/mini-coder-agentic-rl-004/second-gpu.json'
    if secondary.exists():
        owned=json.loads(secondary.read_text())
        if owned.get('role')=='B' and owned.get('primary_instance')==TARGET:
            approved.add(owned['instance_id'])
    assert iid in approved
    if record['State']!='Running':
        _SSH_CACHE.pop(iid,None);_SSH_VERIFIED.pop(iid,None)
        raise InstanceNotRunning(iid+': '+record['State'])
    args=shlex.split(record['SshLoginCommand'])
    assert args[0]=='ssh'
    result=connection_args(args)
    _SSH_CACHE[iid]=(time.monotonic(),tuple(result))
    _SSH_VERIFIED.pop(iid,None)
    return result


def remote(iid,code,timeout=120,read_only=False):
    # Read-only admission/export commands may encounter a platform SSH close
    # immediately after boot. Never retry remote code: only rc=255 transport
    # failures before a Python result, at most three finite attempts.
    for attempt in range(3):
        args=ssh_args(iid)
        proc=subprocess.run(args+['/usr/local/miniconda3/envs/py312/bin/python -B -c '+shlex.quote(code)],
            capture_output=True,text=True,timeout=timeout)
        if not proc.returncode:
            now=time.monotonic()
            _SSH_VERIFIED.setdefault(iid,now)
            _SSH_CACHE[iid]=(now,tuple(args))
            if _SSH_CACHE_FILE.parent.exists():
                saved=json.loads(_SSH_CACHE_FILE.read_text()) if _SSH_CACHE_FILE.exists() else {}
                saved[iid]=dict(verified_epoch=time.time(),args=args)
                temp=_SSH_CACHE_FILE.with_name('ssh-cache-'+str(threading.get_ident())+'.tmp')
                temp.write_text(json.dumps(saved));temp.chmod(0o600);temp.replace(_SSH_CACHE_FILE)
            return proc.stdout
        if not read_only or proc.returncode!=255 or attempt==2:
            error=SSHTransportError if proc.returncode==255 else RuntimeError
            raise error(proc.stderr[-3000:])
        threading.Event().wait(2**attempt)


def sanitized(record):
    return {key:record.get(key) for key in ('UHostId','State','Region','Zone','CPU','Memory','GPU',
        'GpuType','GPUTypeDesc','GraphicsMemory','DiskSet','StartTime','StopTime','UsageSeconds','WithoutGpuSpec')}

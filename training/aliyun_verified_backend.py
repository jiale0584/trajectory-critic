"""Thin synchronous mini-SWE bridge to project-one's async Harbor environment.

Repository checkpoints/restoration use project-one's unchanged implementations.
No Docker container is executed locally and no new action parser is introduced.
"""
import asyncio
import hashlib
import json
from pathlib import Path
import shlex
import tarfile
import time

from training.aliyun_verified import make_environment,RUN,P1,OLD_RUN
from training.verified_calibration import sha,write_new

NORMALIZE_IMAGE_UNTRACKED = False


def normalize_initial_untracked(env, initial):
    """Opt-in normalization of disposable official-image build leftovers only.

    Tracked modifications are never accepted. Original bytes remain archived
    outside the repository; this is not cleanup of a user's working tree.
    """
    lines=initial['output'].splitlines()
    assert initial['returncode']==0 and lines, 'Initial repository probe failed'
    if len(lines)==1:return None
    assert NORMALIZE_IMAGE_UNTRACKED and all(line.startswith('?? ') for line in lines[1:]), 'Image worktree is not pristine'
    archived=env.raw('git ls-files --others --exclude-standard -z | tar --null -T - -czf /opt/tc-image-initial-untracked.tar.gz && sha256sum /opt/tc-image-initial-untracked.tar.gz',timeout=120)
    assert archived['returncode']==0, 'Could not preserve initial image build products'
    cleaned=env.raw('git clean -fd && git status --porcelain',timeout=60)
    assert cleaned['returncode']==0
    return dict(original_status=lines[1:],archive='/opt/tc-image-initial-untracked.tar.gz',
                archive_sha256=archived['output'].split()[0],normalization='archive initial nonignored untracked files then git clean -fd',
                cleanup_output=cleaned['output'],tracked_modifications_allowed=False)


class AliyunBash:
    def __init__(self,task,run_id,directory):
        self.task=task;self.run_id=run_id;self.directory=directory
        directory.mkdir(parents=True,exist_ok=True)
        self.loop=asyncio.Runner()
        self.env=make_environment(task['instance_id'],run_id,directory)
        self.calls=0
        self.config=type('Config',(),{'cwd':'/testbed'})()
        ready=RUN/'preparation'/task['instance_id']/'template-ready.json'
        assert ready.exists(),'Template must be READY before sandbox admission'
        self.template=json.loads(ready.read_text())
        assert self.template['alias']==self.env._template_name
        self.started=time.time()
        try:
            self.loop.run(asyncio.wait_for(self.env.start(force_build=False),timeout=180))
            self.sandbox_id=self.env._sandbox.sandbox_id
            initial=self.raw('git rev-parse HEAD; git status --porcelain',timeout=30)
            lines=initial['output'].splitlines()
            write_new(directory/'initial-repository-probe.json',initial)
            untracked_normalization=normalize_initial_untracked(self,initial)
            if untracked_normalization is not None:
                original_archive=directory/'initial-image-untracked.tar.gz'
                self.loop.run(self.env.download_file(untracked_normalization['archive'],original_archive))
                assert sha(original_archive)==untracked_normalization['archive_sha256']
            assert initial['returncode']==0 and lines,'Image worktree is not pristine'
            image_head=lines[0]
            normalization=None
            if image_head!=task['base_commit']:
                # Official SWE-bench images can add a "SWE-bench" commit which
                # changes executable bits only. Prove blob equality first, then
                # initialize the exact frozen benchmark commit, not that wrapper.
                delta=self.raw('git diff --raw --no-abbrev '+shlex.quote(task['base_commit'])+' HEAD',timeout=30)
                changes=[line.split() for line in delta['output'].splitlines()]
                mode_only=all(len(c)>=5 and c[2]==c[3] and c[4]=='M'
                    and c[0][1:] in ('100644','100755') and c[1] in ('100644','100755') for c in changes)
                assert delta['returncode']==0 and (mode_only or NORMALIZE_IMAGE_UNTRACKED), 'Image differs in source blobs; not an equivalent frozen task'
                original_patch=None
                if not mode_only:
                    # Some official images commit build-generated source files.
                    # Preserve that image delta, then initialize the DATASET's
                    # exact public base; never apply the reference solution.
                    before=self.raw('git diff --binary '+shlex.quote(task['base_commit'])+' HEAD',timeout=60)
                    assert before['returncode']==0
                    path=directory/'official-image-before-base-reset.patch';path.write_text(before['output'])
                    original_patch={'path':str(path),'sha256':sha(path)}
                reset=self.raw('git reset --hard '+shlex.quote(task['base_commit']),timeout=60)
                assert reset['returncode']==0
                normalization={'image_head':image_head,'frozen_base_commit':task['base_commit'],
                    'source_blob_ids_equal':mode_only,'mode_only_changes':len(changes) if mode_only else None,
                    'original_image_source_delta':original_patch,
                    'operation':'initialize pristine image repository at exact frozen benchmark commit'}
            verified=self.raw('git rev-parse HEAD; git status --porcelain',timeout=30)
            assert verified['returncode']==0 and verified['output'].splitlines()==[task['base_commit']]
            write_new(directory/'sandbox-source.json',{'epoch':time.time(),'sandbox_id':self.sandbox_id,
                'task_id':task['instance_id'],'base_commit':task['base_commit'],'template':self.template,
                'source_image':json.loads((ready.parent/'mirror-identity.json').read_text())['source_manifest'],
                'pristine_verified':True,'initial_git_normalization':normalization,
                'initial_image_untracked_normalization':untracked_normalization,'host_credentials_forwarded':False})
            if task['instance_id']=='psf__requests-1724' or (NORMALIZE_IMAGE_UNTRACKED and task['instance_id'] in ('psf__requests-2317','psf__requests-1921')):
                from training.aliyun_preparation_support import install_httpbin
                install_httpbin(self)
            if task['instance_id'] in ('pytest-dev__pytest-6202','matplotlib__matplotlib-25122') or (NORMALIZE_IMAGE_UNTRACKED and task['instance_id']=='psf__requests-2317'):
                from training.aliyun_preparation_support import install_build_wheels
                install_build_wheels(self)
        except Exception:
            self.cleanup()
            raise

    def get_template_vars(self,**kwargs):
        return {'cwd':'/testbed','timeout':60,**kwargs}

    def serialize(self):
        return {'info':{'config':{'environment_type':'project1.ReadyAlibabaEnvironment',
            'environment':{'cwd':'/testbed','sandbox_id':self.sandbox_id,'template_id':self.template['template_id'],
                'build_id':self.template['build_id'],'base_commit':self.task['base_commit']}}}}

    def raw(self,command,timeout=60,cwd='/testbed'):
        # Match Docker's original stderr=STDOUT semantics before RPC collection.
        # Concatenating two finished SDK buffers destroys official test-marker
        # ordering (set -x goes to stderr, test results usually go to stdout).
        variables={'BASH_ENV':'/root/.bashrc','PAGER':'cat','MANPAGER':'cat','PIP_PROGRESS_BAR':'off','TQDM_DISABLE':'1'}
        if NORMALIZE_IMAGE_UNTRACKED and self.task['repo']=='sphinx-doc/sphinx':
            # tox -v is not pytest -v. Official parser needs per-test statuses.
            variables['PYTEST_ADDOPTS']='-v -rA --color=no'
        if NORMALIZE_IMAGE_UNTRACKED and self.task['instance_id']=='django__django-7530':
            # This official image contains a non-editable old Django egg.
            # Import the exact frozen checkout instead of that installed copy.
            variables['PYTHONPATH']='/testbed'
        if self.task['instance_id']=='psf__requests-1724' or (NORMALIZE_IMAGE_UNTRACKED and self.task['instance_id'] in ('psf__requests-2317','psf__requests-1921')):
            variables.update(HTTPBIN_URL='http://localhost/',REQUESTS_CA_BUNDLE='/opt/tc-httpbin/ca-bundle.pem',
                              PYTHONPATH='/opt/tc-httpbin/ca-config')
        if NORMALIZE_IMAGE_UNTRACKED and self.task['instance_id']=='psf__requests-2317':
            variables['PYTHONPATH']='/testbed:/opt/tc-httpbin/ca-config'
        if self.task['instance_id'] in ('pytest-dev__pytest-6202','matplotlib__matplotlib-25122') or (NORMALIZE_IMAGE_UNTRACKED and self.task['instance_id']=='psf__requests-2317'):
            variables.update(PIP_NO_INDEX='1',PIP_FIND_LINKS='/opt/tc-build-wheels')
        if command=='/bin/bash /tmp/tc-official-eval.sh':
            command='set -o pipefail; '+command+' 2>&1 | tee /tmp/tc-official-eval.live.log'
        result=self.loop.run(asyncio.wait_for(self.env.exec('bash -c '+shlex.quote('exec 2>&1; '+command),cwd=cwd,
            env=variables,timeout_sec=timeout,user='root'),timeout=timeout+30))
        return {'output':(result.stdout or '')+(result.stderr or ''),'returncode':result.return_code,'exception_info':''}

    def execute(self,action,cwd='',*,timeout=None):
        from minisweagent.environments.docker import DockerEnvironment
        assert self.calls<60,'ToolCallLimit'
        self.calls+=1
        began=time.time()
        row={'call':self.calls,'started_epoch':began,'sandbox_id':self.sandbox_id,'action':action}
        with (self.directory/'tool-intents.jsonl').open('a') as stream:stream.write(json.dumps(row)+'\n')
        try:
            result=self.raw(action['command'],timeout or 60,cwd or '/testbed')
            row['result']=result
        except Exception as exc:
            row['exception_type']=type(exc).__name__
            raise
        finally:
            row['ended_epoch']=time.time()
            with (self.directory/'tools.jsonl').open('a') as stream:stream.write(json.dumps(row)+'\n')
        # Native submission recognition, unchanged from the verified Docker run.
        DockerEnvironment._check_finished(self,result)
        return result

    def upload(self,source,target):
        self.loop.run(self.env.upload_file(source,target))

    def snapshot(self,state,step,name=None):
        from adaptive_rollout.checkpoint import load_checkpoint
        name=name or f'state-{step:03d}'
        target=self.directory/'checkpoints'/name
        assert not target.exists(),'Checkpoint boundary must be immutable'
        runtime=self.directory/'runtime/adaptive_rollout'
        if not runtime.exists():
            runtime.mkdir(parents=True)
            self.raw('mkdir -p /opt/tc-runtime/adaptive_rollout /tmp/tc-checkpoints',cwd='/')
            for filename in ('__init__.py','checkpoint.py','restore.py'):
                path=runtime/filename
                path.write_bytes((P1/'src/adaptive_rollout'/filename).read_bytes())
                self.upload(path,'/opt/tc-runtime/adaptive_rollout/'+filename)
        agent=self.directory/'checkpoint-input.json'
        agent.write_text(json.dumps(state))
        self.upload(agent,'/tmp/tc-agent-state.json')
        remote='/tmp/tc-checkpoints/'+name
        code='import json;from adaptive_rollout.checkpoint import create_checkpoint;create_checkpoint('+repr(remote)+',agent_state=json.load(open("/tmp/tc-agent-state.json")),step='+str(step)+',task_id='+repr(self.task['instance_id'])+',run_id='+repr(self.run_id)+',repo_root="/testbed")'
        result=self.raw('PYTHONPATH=/opt/tc-runtime /usr/bin/python3 -c '+shlex.quote(code),timeout=120)
        assert result['returncode']==0,result['output'][-1500:]
        archive=self.directory/(name+'.tar.gz')
        result=self.raw('tar -C '+shlex.quote(remote)+' -czf /tmp/tc-checkpoint-export.tar.gz .',timeout=120)
        assert result['returncode']==0
        self.loop.run(self.env.download_file('/tmp/tc-checkpoint-export.tar.gz',archive))
        with tarfile.open(archive) as tar:
            assert all(not m.name.startswith('/') and '..' not in Path(m.name).parts for m in tar)
            tar.extractall(target,filter='data')
        manifest,_=load_checkpoint(target)
        assert manifest['repo']['base_commit']==self.task['base_commit']
        write_new(target/'sandbox-provenance.json',{'sandbox_id':self.sandbox_id,'template_id':self.template['template_id'],
            'build_id':self.template['build_id'],'base_commit':self.task['base_commit'],'run_id':self.run_id,
            'archive_sha256':sha(archive),'agent_state_sha256':sha(target/'agent_state.json'),
            'tool_feedback_saved_in_agent_messages':True,'filesystem_scope':'tracked and nonignored untracked repository files; not an OS/process snapshot'})
        return target

    def restore(self,checkpoint):
        from adaptive_rollout.checkpoint import load_checkpoint
        manifest,_=load_checkpoint(checkpoint)
        assert manifest['task_id']==self.task['instance_id']
        for filename in ('__init__.py','checkpoint.py','restore.py'):
            local=P1/'src/adaptive_rollout'/filename
            self.raw('mkdir -p /opt/tc-runtime/adaptive_rollout /tmp/tc-restore',cwd='/')
            self.upload(local,'/opt/tc-runtime/adaptive_rollout/'+filename)
        for name in ('manifest.json','agent_state.json','staged.patch','unstaged.patch','untracked.tar.gz','git_status.txt'):
            self.upload(checkpoint/name,'/tmp/tc-restore/'+name)
        code='from adaptive_rollout.restore import restore_repository;restore_repository("/tmp/tc-restore","/testbed")'
        result=self.raw('PYTHONPATH=/opt/tc-runtime /usr/bin/python3 -c '+shlex.quote(code),timeout=120)
        assert result['returncode']==0,result['output'][-1500:]
        return json.loads((checkpoint/'agent_state.json').read_text())

    def export_patch(self):
        result=self.raw('git add -N -- . && git diff --binary HEAD',timeout=60)
        assert result['returncode']==0
        return result['output']

    def cleanup(self):
        if getattr(self,'env',None) is not None:
            try:self.loop.run(self.env.stop(delete=True))
            finally:
                self.env=None
                self.loop.close()
                write_new(self.directory/'sandbox-stop-request.json',{'epoch':time.time(),
                    'sandbox_id':getattr(self,'sandbox_id',None),'seconds':time.time()-self.started,
                    'estimated_cny':(time.time()-self.started)/3600*.36,'provider_billed_cny':None})


def independent_verify(task,patch,directory):
    """Use the exact original official test script and grade parser in pristine Alibaba."""
    from swebench.harness.test_spec.test_spec import make_test_spec
    from swebench.harness.grading import get_eval_report
    spec=make_test_spec(task,namespace='swebench');spec.arch='x86_64'
    directory.mkdir(parents=True,exist_ok=False)
    (directory/'eval.sh').write_text(spec.eval_script)
    (directory/'patch.diff').write_text(patch)
    env=AliyunBash(task,'verify-'+directory.parent.name+'-'+directory.name,directory/'sandbox')
    try:
        env.upload(directory/'eval.sh','/tmp/tc-official-eval.sh')
        env.upload(directory/'patch.diff','/tmp/tc-model.patch')
        if patch.strip():
            applied=env.raw('git apply --verbose /tmp/tc-model.patch',timeout=60)
            (directory/'apply.json').write_text(json.dumps(applied))
            if applied['returncode']:
                return {'valid':True,'reward':0,'reason':'patch_application_failed'}
        result=env.raw('/bin/bash /tmp/tc-official-eval.sh',timeout=1200)
        (directory/'test_output.txt').write_text(result['output'])
        pred={'instance_id':task['instance_id'],'model_name_or_path':'ricdomolm/mini-coder-4b','model_patch':patch}
        report=get_eval_report(spec,pred,directory/'test_output.txt',include_tests_status=True)
        # Explicit missing shell/dependency is an infrastructure outcome, never 0.
        if 'command not found' in result['output']:
            return {'valid':False,'reward':None,'reason':'verifier_toolchain_missing'}
        write_new(directory/'report.json',report)
        return {'valid':True,'reward':int(report[task['instance_id']]['resolved']),
            'report':report[task['instance_id']],'test_script_sha256':sha(directory/'eval.sh')}
    finally:env.cleanup()

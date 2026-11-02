import unittest
import json
from pathlib import Path
import tempfile
from unittest.mock import patch

import torch

from actor.cispo import cispo_loss
from actor.sampling_policy import from_vllm_content, selected_logprobs


class SamplingTests(unittest.TestCase):
    def test_recorded_raw_probabilities_match_direct_sampler_and_gradient(self):
        logits = torch.tensor([[4., 3., 2., 1., 0.]], requires_grad=True)
        sampling = dict(temperature=.7, top_k=3, top_p=.7)
        # Independent direct construction: top3 then smallest descending prefix
        # whose mass is >= p. For this example only token0 survives nucleus.
        raw = logits.detach().log_softmax(-1)[0].tolist()
        candidates = [dict(token=f'token_id:{i}', logprob=p) for i, p in enumerate(raw)]
        content = [dict(token='token_id:0', logprob=raw[0], top_logprobs=candidates)]
        ids, old, _ = from_vllm_content(content, sampling)
        current = selected_logprobs(logits, torch.tensor([0]), **sampling)
        self.assertEqual(ids, [0])
        self.assertAlmostEqual(old[0], current.item(), places=6)
        self.assertEqual(current.item(), 0.)
        # Wider nucleus yields a real finite, nonzero clipped policy gradient.
        sampling['top_p'] = .99
        current = selected_logprobs(logits, torch.tensor([1]), **sampling)
        content[0].update(token='token_id:1', logprob=raw[1])
        _, old, _ = from_vllm_content(content, sampling)
        loss, info = cispo_loss(current, torch.tensor(old)-1., torch.ones(1), torch.ones(1, dtype=torch.bool))
        loss.backward()
        self.assertAlmostEqual(info['weight_max'], 1.2, places=6)
        self.assertGreater(float(logits.grad.abs().sum()), 0.)
        self.assertTrue(torch.equal(logits.grad[0, 3:], torch.zeros(2)))

    def test_unrecorded_boundary_tie_is_rejected(self):
        content = [dict(token='token_id:0', logprob=-1., top_logprobs=[
            dict(token=f'token_id:{i}', logprob=p) for i, p in enumerate([-1., -2., -2.])])]
        with self.assertRaisesRegex(ValueError, 'boundary tie'):
            from_vllm_content(content, dict(temperature=.7, top_k=2, top_p=.8))

    def test_support_change_is_explicit_not_a_finite_fabrication(self):
        result = selected_logprobs(torch.tensor([[5., 1., 0.]]), torch.tensor([1]),
                                  temperature=.7, top_k=2, top_p=.8)
        self.assertTrue(torch.isneginf(result).all())


class OrchestrationTests(unittest.TestCase):
    def setUp(self):
        # Real manual-mode settings must not leak into automatic-path fixtures.
        from training import verified_platform as platform
        temporary=tempfile.TemporaryDirectory(dir='/var/folders/46/rsj4fdps52l75hmd60hqdmbc0000gn/T/opencode')
        self.addCleanup(temporary.cleanup)
        setting=patch.object(platform,'RESOURCE_CONTROL',Path(temporary.name)/'unused-resource.json')
        setting.start();self.addCleanup(setting.stop)
        for name,value in [('_SSH_CACHE_FILE',Path(temporary.name)/'unused-cache.json'),('_SSH_VERIFIED',{}),('_SSH_CACHE',{})]:
            setting=patch.object(platform,name,value);setting.start();self.addCleanup(setting.stop)

    def test_model_range_resume_reuses_prefix_and_requires_full_pinned_hash(self):
        import hashlib
        import io
        from training import agentic_rl_staging as staging
        payload=bytes(range(256))*1024
        class Response(io.BytesIO):
            status=206
            def __init__(self,start):
                super().__init__(payload[start:]);self.headers={'Content-Range':f'bytes {start}-{len(payload)-1}/{len(payload)}'}
        with tempfile.TemporaryDirectory(dir='/var/folders/46/rsj4fdps52l75hmd60hqdmbc0000gn/T/opencode') as tmp:
            root=Path(tmp);(root/'model.partial').write_bytes(payload[:1234]);ranges=[]
            def request(req,timeout):
                value=req.headers['Range'];ranges.append(value)
                return Response(int(value.split('=')[1].split('-')[0]))
            with patch.object(staging.urllib.request,'urlopen',side_effect=request):
                staging.download_ranges(root,'model',dict(bytes=len(payload),sha256=hashlib.sha256(payload).hexdigest()),dict(model_id='frozen/model',revision='pinned'))
            self.assertEqual(ranges,[f'bytes=1234-{len(payload)-1}'])
            self.assertEqual((root/'model').read_bytes(),payload)
            with patch.object(staging.urllib.request,'urlopen',side_effect=request):
                with self.assertRaisesRegex(AssertionError,'SHA256 mismatch'):
                    staging.download_ranges(root,'bad-model',dict(bytes=len(payload),sha256='0'*64),dict(model_id='frozen/model',revision='pinned'))
            self.assertFalse((root/'bad-model').exists())

    def test_parallel_handoff_never_signals_live_Base_and_preserves_its_receipt(self):
        import signal
        from types import SimpleNamespace
        from training import agentic_rl_manual_parallel as parallel
        with tempfile.TemporaryDirectory(dir='/var/folders/46/rsj4fdps52l75hmd60hqdmbc0000gn/T/opencode') as tmp:
            root=Path(tmp);out=root/'out';out.mkdir();run=root/'run';run.mkdir();(run/'rollouts').mkdir()
            (out/'launch.json').write_text(json.dumps(dict(pid=42)))
            (out/'evaluation-Base.json').write_text('{"rows": [')
            signals=[]
            def finish_base(delay):
                self.assertEqual(signals,[])
                (out/'evaluation-Base.json').write_text(json.dumps(dict(rows=[{'reward':1}])))
            with patch.object(parallel,'OUT',out),patch.object(parallel,'RUN',run),patch.object(parallel,'event'),\
                 patch.object(parallel.os,'kill',side_effect=lambda pid,sig:signals.append(sig)),\
                 patch.object(parallel.subprocess,'run',side_effect=[SimpleNamespace(stdout='training.agentic_rl_session',returncode=0),SimpleNamespace(returncode=1)]),\
                 patch.object(parallel.threading.Event,'wait',side_effect=finish_base),patch.object(parallel,'run_primary') as adopt:
                parallel.handoff_after_base()
            self.assertEqual(signals,[signal.SIGSTOP,signal.SIGTERM,signal.SIGCONT])
            adopt.assert_called_once()
            evidence=json.loads((out/'parallel-base-handoff.json').read_text())
            self.assertEqual(evidence['base_rows'],1);self.assertFalse(evidence['Base_recollected'])

    def test_primary_parallel_runs_only_A_without_any_secondary_ready_marker(self):
        from training import agentic_rl_manual_parallel as parallel
        from training import agentic_rl_session as session
        with tempfile.TemporaryDirectory(dir='/var/folders/46/rsj4fdps52l75hmd60hqdmbc0000gn/T/opencode') as tmp:
            root=Path(tmp);(root/'mechanism-acceptance.json').write_text(json.dumps(dict(passed=True)))
            (root/'evaluation-Base.json').write_text(json.dumps(dict(rows=[{'reward':1}])))
            with patch.object(parallel,'OUT',root),patch.object(parallel,'RUN',root),patch.object(parallel,'adopt_primary_owner'),\
                 patch.object(parallel,'join_results'),patch.object(parallel.threading.Thread,'start'),\
                 patch.object(session,'manual_control',return_value=True),patch.object(session,'wait_preparation'),\
                 patch.object(session,'open_gpu',return_value=(None,None,{'actor_version':'original-common'})),\
                 patch.object(session,'stop_inference'),patch.object(session,'export_gpu'),patch.object(session,'stop_gpu'),\
                 patch.object(session,'experiment') as experiment:
                parallel.run_primary()
            self.assertEqual(experiment.call_args.kwargs['arms'],('A',))
            self.assertEqual(experiment.call_args.kwargs['phase'],'formal')
            self.assertFalse((root/'second-gpu-runtime-ready.json').exists())

    def test_api_bypasses_only_management_host_and_retains_other_proxies(self):
        import os
        import sys
        from types import SimpleNamespace
        from training import verified_platform as platform
        with patch.dict(os.environ,{'NO_PROXY':'localhost','no_proxy':'127.0.0.1','HTTPS_PROXY':'http://127.0.0.1:19429'}),\
             patch.dict(sys.modules,{'gpu_watch':SimpleNamespace(OfficialAPI=lambda config:None)}):
            platform.api();platform.api()
            self.assertEqual(os.environ['NO_PROXY'],'localhost,api.compshare.cn')
            self.assertEqual(os.environ['no_proxy'],'127.0.0.1,api.compshare.cn')
            self.assertEqual(os.environ['HTTPS_PROXY'],'http://127.0.0.1:19429')

    def test_manual_ssh_and_shutdown_never_invoke_cloud_management(self):
        from training import verified_platform as platform
        from training import agentic_rl_session as session
        with tempfile.TemporaryDirectory(dir='/var/folders/46/rsj4fdps52l75hmd60hqdmbc0000gn/T/opencode') as tmp:
            root=Path(tmp);mode=root/'resource.json';descriptor=root/'manual-ssh.json'
            mode.write_text(json.dumps(dict(mode='manual',instance_id=platform.TARGET)))
            with patch.object(platform,'RESOURCE_CONTROL',mode),patch.object(platform,'MANUAL_SSH',descriptor),\
                 patch.object(platform,'records',side_effect=AssertionError('manual mode must not Describe')),\
                 patch.object(session,'api',side_effect=AssertionError('manual mode must not Start/Stop')),\
                 patch.object(session,'OUT',root),patch.object(session,'status'),patch.object(session.subprocess,'run'):
                platform.install_manual_ssh('ssh -p 12345 root@gpu.example.invalid')
                args=platform.ssh_args(platform.TARGET)
                self.assertEqual(args[-3:],['-p','12345','root@gpu.example.invalid'])
                self.assertEqual(descriptor.stat().st_mode&0o777,0o600)
                with self.assertRaises(AssertionError):platform.ssh_args('secondary-instance')
                with self.assertRaises(AssertionError):platform.install_manual_ssh('ssh -o ProxyCommand=anything root@host')
                session.stop_gpu()
                notice=json.loads((root/'manual-shutdown-required.json').read_text())
                self.assertFalse(notice['automatic_stop_submitted'])

    def test_manual_handoff_waits_without_describe_or_start(self):
        from training import agentic_rl_session as session
        with patch.object(session,'manual_control',return_value=True),patch.object(session,'MANUAL_SSH') as endpoint,\
             patch.object(session,'api',side_effect=AssertionError('no cloud API')),patch.object(session,'status'),\
             patch.object(session.threading.Event,'wait') as wait:
            endpoint.exists.side_effect=[False,True]
            session.acquire()
            wait.assert_called_once_with(5)

    def test_legacy_httpbin_alias_keeps_real_service_and_verified_tls(self):
        import ast
        import shlex
        from training import aliyun_preparation_support as support
        class Environment:
            task={'instance_id':'psf__requests-2317'}
            directory=Path('/unused')
            def upload(self,*args):pass
            def raw(self,command,**kwargs):
                code=shlex.split(command)[2];ast.parse(code)
                self_code.append(code)
                return dict(returncode=0,output='{}')
        self_code=[]
        with patch.object(Path,'read_text',return_value='{"archive_sha256":"fixture","wheels":{}}'),\
             patch.object(support,'sha',return_value='fixture'),patch.object(support,'write_new'):
            support.install_httpbin(Environment())
        self.assertIn('DNS:localhost,DNS:httpbin.org',self_code[0])
        self.assertIn("for port in (80,443)",self_code[0])
        self.assertNotIn('CERT_NONE',self_code[0])

    def test_detached_phase_survives_lost_poll_without_resubmission(self):
        import ast
        from training import agentic_rl_session as session
        with tempfile.TemporaryDirectory(dir='/var/folders/46/rsj4fdps52l75hmd60hqdmbc0000gn/T/opencode') as tmp:
            calls=[]
            def request(iid,code,**kwargs):
                ast.parse(code);calls.append(kwargs)
                return '{} ' if kwargs.get('idempotent') else json.dumps(dict(done={'returncode':0},alive=False,log='saved update'))
            with patch.object(session,'RUN',Path(tmp)),patch.object(session,'remote',side_effect=request):
                session.execute('trainer --same-job','M-2-checkpoint-train')
            self.assertEqual(sum(bool(c.get('idempotent')) for c in calls),1)
            self.assertEqual(sum(bool(c.get('read_only')) for c in calls),1)

    def test_dead_remote_phase_is_not_treated_as_network_or_polled_for_hours(self):
        from training import agentic_rl_session as session
        with tempfile.TemporaryDirectory(dir='/var/folders/46/rsj4fdps52l75hmd60hqdmbc0000gn/T/opencode') as tmp:
            with patch.object(session,'RUN',Path(tmp)),patch.object(session,'remote',side_effect=['{}',json.dumps(dict(done=None,alive=False,log='trainer died'))]) as request:
                with self.assertRaisesRegex(RuntimeError,'exited without completion receipt'):
                    session.execute('trainer','same-batch')
                self.assertEqual(request.call_count,2)

    def test_describe_recovers_with_finite_backoff_and_never_retries_start(self):
        from training import verified_platform as platform
        class Network(Exception):code='NETWORK'
        with patch.object(platform,'api') as api,patch.object(platform.threading.Event,'wait') as wait:
            api.return_value.invoke.side_effect=[Network(),Network(),{'UHostSet':[]}]
            self.assertEqual(platform.records(),[])
            self.assertEqual(api.return_value.invoke.call_count,3)
            self.assertEqual([c.args[0] for c in wait.call_args_list],[2,4])
            self.assertTrue(all(c.args[0]=='DescribeCompShareInstance' for c in api.return_value.invoke.call_args_list))
            api.return_value.invoke.side_effect=Network()
            with self.assertRaises(Network):platform.records()
            self.assertEqual(api.return_value.invoke.call_count,6)

    def test_confirmed_stopped_invalidates_cached_ssh_without_transport_retry(self):
        from training import verified_platform as platform
        record=dict(UHostId=platform.TARGET,State='Stopped')
        with patch.object(platform,'_SSH_CACHE',{platform.TARGET:(0,('ssh','old'))}),\
             patch.object(platform,'_SSH_VERIFIED',{}),patch.object(platform,'records',return_value=[record]):
            with self.assertRaises(platform.InstanceNotRunning):platform.ssh_args(platform.TARGET)
            self.assertNotIn(platform.TARGET,platform._SSH_CACHE)

    def test_temporary_admin_api_network_loss_reuses_only_recent_ssh_descriptor(self):
        from training import verified_platform as platform
        class Network(Exception):code='NETWORK'
        record=dict(UHostId=platform.TARGET,State='Running',SshLoginCommand='ssh -p 22 root@example.invalid')
        with patch.object(platform,'_SSH_CACHE',{}),patch.object(platform,'records',side_effect=[[record],Network()]),\
             patch.object(platform.time,'monotonic',side_effect=[100.,110.]):
            original=platform.ssh_args(platform.TARGET)
            self.assertEqual(platform.ssh_args(platform.TARGET),original)
        with patch.object(platform,'_SSH_CACHE',{platform.TARGET:(0.,('ssh','stale'))}),\
             patch.object(platform,'records',side_effect=Network()),patch.object(platform.time,'monotonic',return_value=601.):
            with self.assertRaises(Network):platform.ssh_args(platform.TARGET)

    def test_single_B_arm_keeps_common_initialization_and_joint_extension_budget(self):
        from training import agentic_rl_session as session
        from training import agentic_rl_rollout as rollout
        with tempfile.TemporaryDirectory(dir='/var/folders/46/rsj4fdps52l75hmd60hqdmbc0000gn/T/opencode') as tmp:
            root=Path(tmp);out=root/'reports';out.mkdir();run=root/'runs';run.mkdir()
            tasks=[f'task-{i}' for i in range(32)]
            (out/'protocol.json').write_text(json.dumps(dict(batches=[tasks[i:i+8] for i in range(0,32,8)],evaluation_tasks=['unseen'])))
            (out/'mechanism-acceptance.json').write_text(json.dumps(dict(passed=True,effective_steps=2)))
            collected=[];boundaries=[]
            def collect(entries,endpoint,identity):
                collected.append((entries[0]['batch_id'],identity['actor_version'],len(entries)))
            def train(entries,identity,previous,destination,arm,cursor):
                self.assertEqual(arm,'B')
                return dict(actor_version=destination,served_name='tc-'+destination),dict(optimizer_step=True)
            with patch.object(session,'OUT',out),patch.object(session,'RUN',run),\
                 patch.object(session,'start_inference'),patch.object(session,'stop_inference'),\
                 patch.object(session,'status'),patch.object(session,'evaluate') as evaluate,\
                 patch.object(session,'train',side_effect=train),patch.object(rollout,'collect',side_effect=collect):
                session.experiment(dict(actor_version='raw-common',served_name='tc-common'),phase='formal',arms=('B',),
                    stage_observer=lambda stage,counts,policies:boundaries.append(stage),
                    extension_gate=lambda previous_stage,counts:previous_stage==4)
            self.assertEqual(collected[0],('B-1','raw-common',32))
            self.assertEqual(len(collected),5)
            self.assertEqual(collected[-1],('B-5','B-4-checkpoint',32))
            self.assertEqual(boundaries,[1,2,3,4,5])
            self.assertEqual(evaluate.call_count,5)
            completion=json.loads((out/'formal-B-completion.json').read_text())
            self.assertEqual(completion['effective_updates'],dict(B=5))

    def test_export_program_is_valid_for_separate_B_archive(self):
        import ast
        from training import agentic_rl_session as session
        class Inspected(Exception):pass
        def inspect(iid,code,**kwargs):
            ast.parse(code)
            self.assertIn('mini-coder-agentic-rl-004-B-evidence.tar.gz',code)
            self.assertIn("'controller-lease.json'",code)
            raise Inspected()
        with patch.object(session,'status'),patch.object(session,'remote',side_effect=inspect):
            with self.assertRaises(Inspected):session.export_gpu(tag='B')

    def test_parallel_extension_is_joint_and_does_not_use_test_rewards(self):
        from training import agentic_rl_parallel as parallel
        with tempfile.TemporaryDirectory(dir='/var/folders/46/rsj4fdps52l75hmd60hqdmbc0000gn/T/opencode') as tmp:
            root=Path(tmp)
            for arm,count in [('A',1),('B',4)]:
                (root/f'parallel-{arm}-stage-4.json').write_text(json.dumps(dict(effective_updates=count)))
            for arm,count in [('A',2),('B',5)]:
                (root/f'parallel-{arm}-stage-5.json').write_text(json.dumps(dict(effective_updates=count)))
            with patch.object(parallel,'OUT',root),patch.object(parallel,'RUN',root):
                self.assertTrue(parallel.extension_gate(4,dict(A=1)))
                self.assertTrue(parallel.extension_gate(4,dict(B=4)))
                self.assertFalse(parallel.extension_gate(5,dict(A=2)))
                self.assertFalse(parallel.extension_gate(5,dict(B=5)))

    def test_read_reconnects_without_replaying_a_nonidempotent_action(self):
        from training import agentic_rl_session as session
        with patch.object(session,'_platform_remote',side_effect=[RuntimeError('Connection closed by host'),'ok']) as request,\
             patch.object(session.threading.Event,'wait'):
            self.assertEqual(session.remote('target','read',read_only=True),'ok')
            self.assertEqual(request.call_count,2)
        with patch.object(session,'_platform_remote',side_effect=RuntimeError('Connection closed by host')) as request:
            with self.assertRaises(RuntimeError):session.remote('target','non-idempotent action')
            self.assertEqual(request.call_count,1)

    def test_resume_compares_canonical_json_without_rewriting_saved_evidence(self):
        from training.agentic_rl_session import durable
        with tempfile.TemporaryDirectory(dir='/var/folders/46/rsj4fdps52l75hmd60hqdmbc0000gn/T/opencode') as tmp:
            path=Path(tmp)/'checkpoint-projection.json'
            value=dict(untracked=[('file.py',420,'sha256-example')],histogram={1:3,10:2,2:4})
            durable(path,value);before=path.read_bytes()
            durable(path,value)
            self.assertEqual(path.read_bytes(),before)
            with self.assertRaisesRegex(AssertionError,'differs'):
                durable(path,dict(untracked=[('file.py',420,'changed-content')]))

    def test_both_arms_start_common_and_every_next_batch_uses_its_own_policy(self):
        from training import agentic_rl_session as session
        from training import agentic_rl_rollout as rollout
        with tempfile.TemporaryDirectory(dir='/var/folders/46/rsj4fdps52l75hmd60hqdmbc0000gn/T/opencode') as tmp:
            root=Path(tmp);out=root/'reports';out.mkdir();run=root/'runs';run.mkdir()
            tasks=[f'task-{i}' for i in range(32)]
            (out/'protocol.json').write_text(json.dumps(dict(batches=[tasks[i:i+8] for i in range(0,32,8)],evaluation_tasks=['unseen'])))
            common=dict(actor_version='raw-common',served_name='tc-common')
            calls=[]
            def collect(entries, endpoint, identity):
                for entry in entries:
                    directory=run/'rollouts'/entry['run_id'];directory.mkdir(parents=True)
                    (directory/'result.json').write_text(json.dumps(dict(reward=1)))
                calls.append((entries[0]['batch_id'],identity['actor_version']))
            def train(entries, identity, previous, destination, arm, cursor):
                # A fresh policy identity is returned independently per arm.
                return dict(actor_version=destination,served_name='tc-'+destination),dict(optimizer_step=True)
            with patch.object(session,'OUT',out),patch.object(session,'RUN',run),\
                 patch.object(session,'start_inference'),patch.object(session,'stop_inference'),\
                 patch.object(session,'evaluate'),patch.object(session,'status'),\
                 patch.object(session,'train',side_effect=train),patch.object(rollout,'collect',side_effect=collect):
                session.experiment(common)
            identity_by_batch=dict(calls)
            self.assertEqual(identity_by_batch['A-1'],'raw-common')
            self.assertEqual(identity_by_batch['B-1'],'raw-common')
            for arm in ('A','B'):
                for stage in range(2,5):
                    self.assertEqual(identity_by_batch[f'{arm}-{stage}'],f'{arm}-{stage-1}-checkpoint')
            self.assertEqual(identity_by_batch['M-3'],'M-2-checkpoint')
            completion=json.loads((out/'formal-completion.json').read_text())
            self.assertEqual(completion['effective_updates'],dict(A=4,B=4))


class ImageNormalizationTests(unittest.TestCase):
    def test_tracked_image_modification_never_cleaned_or_accepted(self):
        from training import aliyun_verified_backend as backend
        class Environment:
            def raw(self,*args,**kwargs):
                raise AssertionError('must not change this repository')
        with patch.object(backend,'NORMALIZE_IMAGE_UNTRACKED',True):
            with self.assertRaisesRegex(AssertionError,'not pristine'):
                backend.normalize_initial_untracked(Environment(),dict(returncode=0,output='a'*40+'\n M requests/api.py\n'))

    def test_image_build_products_are_archived_before_explicit_cleanup(self):
        from training import aliyun_verified_backend as backend
        commands=[]
        class Environment:
            def raw(self,command,**kwargs):
                commands.append(command)
                return dict(returncode=0,output='b'*64+'  /opt/tc-image-initial-untracked.tar.gz\n' if len(commands)==1 else 'Removing build/\n')
        with patch.object(backend,'NORMALIZE_IMAGE_UNTRACKED',True):
            receipt=backend.normalize_initial_untracked(Environment(),dict(returncode=0,output='a'*40+'\n?? build/\n'))
        self.assertIn('tar --null',commands[0]);self.assertIn('git clean -fd',commands[1])
        self.assertEqual(receipt['archive_sha256'],'b'*64)


class LeaseTests(unittest.TestCase):
    def test_manual_resource_owner_disables_even_an_expired_remote_guard(self):
        from training import agentic_rl_lease as lease
        with tempfile.TemporaryDirectory(dir='/var/folders/46/rsj4fdps52l75hmd60hqdmbc0000gn/T/opencode') as tmp:
            root=Path(tmp)
            (root/'.stop-capability.json').write_text(json.dumps(dict(Action='StopCompShareInstance',UHostId='gpu-instance-38e4d58d')))
            (root/'controller-lease.json').write_text(json.dumps(dict(deadline=0,disabled=False)))
            (root/'resource-control.json').write_text(json.dumps(dict(mode='manual')))
            with patch.object(lease,'ROOT',root),patch.object(lease.urllib.request,'urlopen') as call:
                lease.main()
            call.assert_not_called()

    def test_expired_remote_lease_can_only_submit_fixed_instance_stop(self):
        import io
        import urllib.parse
        from training import agentic_rl_lease as lease
        with tempfile.TemporaryDirectory(dir='/var/folders/46/rsj4fdps52l75hmd60hqdmbc0000gn/T/opencode') as tmp:
            root=Path(tmp)
            (root/'.stop-capability.json').write_text(json.dumps(dict(Action='StopCompShareInstance',UHostId='gpu-instance-38e4d58d',Signature='test-only')))
            (root/'controller-lease.json').write_text(json.dumps(dict(deadline=0,disabled=False)))
            def send(request,timeout):
                payload=urllib.parse.parse_qs(request.data.decode())
                self.assertEqual(payload['Action'],['StopCompShareInstance'])
                self.assertEqual(payload['UHostId'],['gpu-instance-38e4d58d'])
                return io.BytesIO(b'{"RetCode":0}')
            with patch.object(lease,'ROOT',root),patch.object(lease.urllib.request,'urlopen',side_effect=send) as call:
                lease.main()
            self.assertEqual(call.call_count,1)
            self.assertEqual(json.loads((root/'lease-stop-receipt.json').read_text())['RetCode'],0)

    def test_disabled_guard_performs_no_api_operation(self):
        from training import agentic_rl_lease as lease
        with tempfile.TemporaryDirectory(dir='/var/folders/46/rsj4fdps52l75hmd60hqdmbc0000gn/T/opencode') as tmp:
            root=Path(tmp)
            (root/'.stop-capability.json').write_text(json.dumps(dict(Action='StopCompShareInstance',UHostId='gpu-instance-38e4d58d')))
            (root/'controller-lease.json').write_text(json.dumps(dict(disabled=True)))
            with patch.object(lease,'ROOT',root),patch.object(lease.urllib.request,'urlopen') as call:
                lease.main()
            call.assert_not_called()


class AdapterRestoreTests(unittest.TestCase):
    def test_fp32_updated_adapters_restore_exactly_on_bf16_backbone(self):
        import copy
        from peft import LoraConfig,get_peft_model
        from actor.tests import tiny_components,tiny_actor
        from actor.transport import Actor
        from actor.train_step import make_optimizer
        from actor import checkpoint
        config=copy.deepcopy(tiny_actor().config)
        def base_factory():
            base,tokenizer=tiny_components()
            return base.to(dtype=torch.bfloat16),tokenizer
        base,tokenizer=base_factory()
        model=get_peft_model(base,LoraConfig(task_type='CAUSAL_LM',r=2,lora_alpha=4,
            target_modules=['q_proj','v_proj'],lora_dropout=0))
        actor=Actor(model,tokenizer,config,base_identity=dict(weight_sha256='fixture',model_id=config['model_id'],
            revision=config['revision'],dtype='bfloat16'))
        with torch.no_grad():
            for parameter in actor.model.parameters():
                if parameter.requires_grad:parameter.add_(.0001234567)
        actor.update_index=1;actor.snapshot_behavior()
        before=actor.version()
        with tempfile.TemporaryDirectory(dir='/var/folders/46/rsj4fdps52l75hmd60hqdmbc0000gn/T/opencode') as tmp:
            path=Path(tmp)/'checkpoint'
            checkpoint.save(actor,make_optimizer(actor),path,cursor={'step':1})
            restored,_,_=checkpoint.restore(path,base_factory=base_factory)
            self.assertEqual(restored.version(),before)
            self.assertEqual(restored.version('behavior'),actor.version('behavior'))


if __name__ == '__main__':
    unittest.main()

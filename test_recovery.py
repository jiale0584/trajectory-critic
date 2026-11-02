"""Critical paid-call and template state-transition regression checks."""
import asyncio
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch, AsyncMock, Mock

import recovery
from critic_data import write, read
from template_ready import wait_ready, ReadyAlibabaEnvironment
import template_ready


class ReadinessTests(unittest.IsolatedAsyncioTestCase):
    async def test_only_ready_admits(self):
        states = iter(['pending_build', 'creating', 'building', 'ready'])
        events = []
        async def probe():
            return {'status': next(states)}
        async def sleep(_):
            pass
        info = await wait_ready(probe, events.append, sleep)
        self.assertEqual(info['status'], 'ready')
        self.assertEqual([e['status'] for e in events],
                         ['pending_build', 'creating', 'building', 'ready'])

    async def test_terminal_failure_stops(self):
        async def probe():
            return {'status': 'error', 'build_id': 'evidence'}
        with self.assertRaisesRegex(RuntimeError, 'Unrecoverable.*evidence'):
            await wait_ready(probe, lambda _: None)

    async def test_start_preserves_harbor_post_create_provisioning(self):
        env = object.__new__(ReadyAlibabaEnvironment)
        env._template_name = 'test-alias'
        env._sandbox = None
        env._event = Mock()
        env._create_template = AsyncMock()
        calls = []
        async def create():
            calls.append('create')
            env._sandbox = object()
        async def dirs(_):
            calls.append('dirs')
        async def upload():
            calls.append('upload')
        env._create_sandbox = AsyncMock(side_effect=create)
        env.ensure_dirs = AsyncMock(side_effect=dirs)
        env._mount_targets = Mock(return_value=['/logs/agent', '/logs/verifier'])
        env._upload_environment_dir_after_start = AsyncMock(side_effect=upload)
        with tempfile.TemporaryDirectory(dir='/var/folders/46/rsj4fdps52l75hmd60hqdmbc0000gn/T/opencode') as tmp:
            with patch.object(template_ready, 'RUN', Path(tmp)), \
                 patch.dict('os.environ', {'E2B_API_URL': 'https://example.test', 'E2B_API_KEY': 'test'}), \
                 patch.object(template_ready, 'template_info', AsyncMock(return_value={'status': 'ready'})):
                await env.start()
        self.assertEqual(calls, ['create', 'dirs', 'upload'])
        env._create_template.assert_not_called()


class RetryTests(unittest.TestCase):
    def test_transport_error_only_retries_before_checkpoint_agent_run(self):
        self.trial.update(config={'agent': {'name': 'adaptive_rollout.harbor_agent:CheckpointHarborAgent'}})
        self.trial['exception_info']['exception_type'] = 'ConnectError'
        write(self.path, self.trial)
        self.assertEqual(recovery.safe_setup_failure(self.job)['model_calls'], 0)
        self.trial['agent_execution'] = {'started_at': 'possible_paid_call'}
        write(self.path, self.trial)
        self.assertIsNone(recovery.safe_setup_failure(self.job))

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir='/var/folders/46/rsj4fdps52l75hmd60hqdmbc0000gn/T/opencode')
        self.run = Path(self.temp.name)
        self.job = self.run / 'harbor/jobs/trajectory-critic-night-001-cf-014'
        self.path = self.job / 'trial/result.json'
        self.trial = {'exception_info': {'exception_message': '409: template is CREATING',
                                       'occurred_at': '2026-10-21T03:52:59Z'},
                      'environment_setup': {'started_at': 'a', 'finished_at': 'b'},
                      'finished_at': 'b', 'agent_execution': None, 'agent_setup': None,
                      'agent_result': None, 'verifier': None}
        write(self.path, self.trial)

    def tearDown(self):
        self.temp.cleanup()

    def test_no_retry_after_agent_execution(self):
        self.trial['agent_execution'] = {'started_at': 'paid_call_possible'}
        write(self.path, self.trial)
        self.assertIsNone(recovery.safe_template_failure(self.job))

    def test_no_retry_when_agent_evidence_exists(self):
        write(self.path.parent / 'agent/checkpoint-phase.json', {'api_calls': 1})
        self.assertIsNone(recovery.safe_template_failure(self.job))

    def test_recovery_intent_survives_restart_and_does_not_repeat(self):
        attempt = {'id': 'cf-014', 'status': 'failed'}
        ledger = {'attempts': [attempt]}
        archive = self.run / 'history/cf-014-template-001'
        proof = recovery.safe_template_failure(self.job)
        attempt['recovery_intent'] = {'archive': str(archive), 'proof': proof}
        # Simulate crash after evidence move but before marking retry_pending.
        archive.mkdir(parents=True)
        self.job.rename(archive / 'job')
        with patch.object(recovery, 'RUN', self.run):
            self.assertTrue(recovery.prepare_template_retry(attempt, ledger))
            self.assertFalse(recovery.prepare_template_retry(attempt, ledger))
        self.assertEqual(attempt['status'], 'retry_pending')
        self.assertEqual(len(attempt['infrastructure_history']), 1)
        self.assertEqual(read(archive / 'job/trial/result.json'), self.trial)

    def test_regrade_only_recovery_preserves_paid_rollout(self):
        job = self.job.with_name(self.job.name + '-regrade')
        trial = {'finished_at': 'done',
                 'exception_info': {'exception_type': 'RewardFileNotFoundError'},
                 'config': {'environment': {'import_path': 'template_ready:ReadyAlibabaEnvironment'}}}
        write(job / 'trial/result.json', trial)
        (job / 'job.log').write_text('TEMPLATE ready\n')
        state_path = self.run / 'states/cf-014.json'
        write(state_path, {'patch_sha256': 'paid-patch'})
        original_trial = read(self.path)
        attempt = {'id': 'cf-014', 'status': 'failed', 'candidate': {
            'task_id': 'task', 'checkpoint_fingerprint': 'fingerprint'}}
        ledger = {'attempts': [attempt]}
        state = {'job_dir': str(self.job), 'patch_sha256': 'paid-patch'}
        with patch.object(recovery, 'RUN', self.run), \
             patch.object(recovery, '_load_rollout_state', return_value=state), \
             patch.object(recovery, '_validate_rollout_artifacts', return_value={'patch_sha256': 'paid-patch'}):
            self.assertTrue(recovery.prepare_regrade_retry(attempt, ledger))
            self.assertFalse(recovery.prepare_regrade_retry(attempt, ledger))
        self.assertEqual(read(self.path), original_trial)
        self.assertEqual(attempt['retry_kind'], 'regrade_only_provisioning')
        self.assertEqual(attempt['infrastructure_history'][0]['proof']['model_retry_calls'], 0)


if __name__ == '__main__':
    unittest.main()

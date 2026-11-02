"""Recovery must preserve successful work and archive interrupted controls."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from training import aliyun_resume_preparation as recovery


class RecoveryTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir='/var/folders/46/rsj4fdps52l75hmd60hqdmbc0000gn/T/opencode')
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.task = {'instance_id': 'test-task'}

    def test_successful_admission_never_repeats_transport(self):
        directory = self.root / 'admission/test-task'
        directory.mkdir(parents=True)
        (directory / 'result.json').write_text(json.dumps({'passed': True}))
        with patch.object(recovery, 'RUN', self.root), patch('training.aliyun_canary.local_mirror') as mirror:
            recovery.prepare('test-task')
            mirror.assert_not_called()

    def test_completed_failed_admission_is_preserved(self):
        directory = self.root / 'admission/test-task'
        directory.mkdir(parents=True)
        result = directory / 'result.json'
        result.write_text(json.dumps({'passed': False}))
        before = result.read_bytes()
        with patch.object(recovery, 'RUN', self.root), patch('training.aliyun_canary.local_mirror') as mirror:
            with self.assertRaises(AssertionError):
                recovery.prepare('test-task')
            mirror.assert_not_called()
        self.assertEqual(result.read_bytes(), before)

    def test_durable_official_report_reused_without_scoring(self):
        directory = self.root / 'admission/test-task'
        baseline = directory / 'baseline'
        baseline.mkdir(parents=True)
        (baseline / 'eval.sh').write_text('official-script')
        (baseline / 'report.json').write_text(json.dumps({'test-task': {'resolved': False}}))
        with patch('training.aliyun_verified_backend.independent_verify') as verify:
            result = recovery.control(self.task, 'baseline', '', directory)
            verify.assert_not_called()
        self.assertTrue(result['valid'])
        self.assertEqual(result['reward'], 0)
        self.assertTrue((directory / 'baseline-receipt.json').exists())

    def test_interrupted_control_archived_byte_for_byte(self):
        directory = self.root / 'admission/test-task'
        baseline = directory / 'baseline'
        baseline.mkdir(parents=True)
        (baseline / 'partial.txt').write_bytes(b'original interrupted evidence\x00')
        receipt = {'valid': True, 'reward': 0}
        with patch.object(recovery, 'RUN', self.root), patch(
                'training.aliyun_verified_backend.independent_verify', return_value=receipt) as verify:
            self.assertEqual(recovery.control(self.task, 'baseline', '', directory), receipt)
            verify.assert_called_once_with(self.task, '', baseline)
        preserved = list((self.root / 'history/recovery-interrupted-controls').glob('*/partial.txt'))
        self.assertEqual(len(preserved), 1)
        self.assertEqual(preserved[0].read_bytes(), b'original interrupted evidence\x00')


if __name__ == '__main__':
    unittest.main()

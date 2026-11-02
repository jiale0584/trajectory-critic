import asyncio
from types import SimpleNamespace
import unittest

from training.aliyun_verified_backend import AliyunBash


class EnvironmentDependencyTests(unittest.TestCase):
    def run_raw(self, task, command='python -m pytest'):
        env = AliyunBash.__new__(AliyunBash)
        env.task = {'instance_id': task}
        env.loop = asyncio.Runner()
        calls = []

        async def execute(command, **kwargs):
            calls.append((command, kwargs))
            return SimpleNamespace(stdout='official feedback', stderr='', return_code=0)

        env.env = SimpleNamespace(exec=execute)
        try:
            self.assertEqual(env.raw(command)['output'], 'official feedback')
        finally:
            env.loop.close()
            env.env = None
        return calls[0]

    def test_legacy_requests_has_real_http_and_verified_https_dependency(self):
        _, options = self.run_raw('psf__requests-1724')
        self.assertEqual(options['env']['HTTPBIN_URL'], 'http://localhost/')
        self.assertEqual(options['env']['REQUESTS_CA_BUNDLE'], '/opt/tc-httpbin/ca-bundle.pem')
        self.assertEqual(options['env']['PYTHONPATH'], '/opt/tc-httpbin/ca-config')

    def test_pytest_build_uses_frozen_offline_wheels(self):
        _, options = self.run_raw('pytest-dev__pytest-6202')
        self.assertEqual(options['env']['PIP_NO_INDEX'], '1')
        self.assertEqual(options['env']['PIP_FIND_LINKS'], '/opt/tc-build-wheels')

    def test_matplotlib_build_uses_its_frozen_offline_wheels(self):
        _, options = self.run_raw('matplotlib__matplotlib-25122')
        self.assertEqual(options['env']['PIP_NO_INDEX'], '1')
        self.assertEqual(options['env']['PIP_FIND_LINKS'], '/opt/tc-build-wheels')

    def test_other_tasks_do_not_receive_dependency_overrides(self):
        _, options = self.run_raw('sympy__sympy-23950')
        self.assertNotIn('HTTPBIN_URL', options['env'])
        self.assertNotIn('PIP_NO_INDEX', options['env'])

    def test_official_stream_order_and_pipe_exit_are_preserved(self):
        command, _ = self.run_raw('psf__requests-1724', '/bin/bash /tmp/tc-official-eval.sh')
        self.assertIn('set -o pipefail;', command)
        self.assertIn('/bin/bash /tmp/tc-official-eval.sh 2>&1 | tee', command)


if __name__ == '__main__':
    unittest.main()

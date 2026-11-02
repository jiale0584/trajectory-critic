"""Opt-in change-triggered tests using the EXISTING environment executor.

No Actor, action parser, retry scheduler, verifier or cloud client is implemented.
The original tool result/returncode is retained; bounded automatic-test feedback
is appended to its output and extra, hence saved by mini-SWE's native formatter.
"""
from dataclasses import asdict, dataclass, field
import fnmatch
import hashlib
import json
from pathlib import Path
import shlex
import time

VERSION = 'tc-test-in-loop-v1'
__test__ = False  # This is an execution module, not a pytest test file.
OPEN, CLOSE = '<test_in_loop>', '</test_in_loop>'


@dataclass
class TestInLoopConfig:
    enabled: bool = False
    source_globs: list[str] = field(default_factory=lambda: ['*.py', '**/*.py'])
    tests: list[dict] = field(default_factory=list)
    max_tests: int = 3
    max_total_seconds: float = 30
    timeout_seconds: float = 10
    probe_timeout_seconds: float = 3
    output_chars: int = 1200
    tool_limit: int = 60

    def __post_init__(self):
        if self.enabled and (self.max_tests < 0 or min(self.max_total_seconds, self.timeout_seconds,
                                                    self.probe_timeout_seconds) <= 0 or not 200 <= self.output_chars <= 1600):
            raise ValueError('Nonnegative test count, positive time budgets and output_chars 200..1600 required')
        for test in self.tests:
            if not isinstance(test.get('command'), str) or not test['command'].strip():
                raise ValueError('Each configured test needs a nonempty command')


def clipped(text, limit):
    text = str(text)
    return text if len(text) <= limit else text[:limit//2] + '\n[...truncated...]\n' + text[-limit//2:]


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def test_in_loop_feedback(text):
    """Read only the block actually shown in a tool observation, not hidden extra."""
    if OPEN not in text or CLOSE not in text:
        return None
    try:
        payload = json.loads(text.rsplit(OPEN, 1)[1].split(CLOSE, 1)[0])
        if (not isinstance(payload, dict) or payload.get('version') != VERSION
                or not isinstance(payload.get('tests'), list)
                or not all(isinstance(t, dict) and isinstance(t.get('command'), str) for t in payload['tests'])):
            return None
        return payload
    except (ValueError, IndexError):
        return None


test_in_loop_feedback.__test__ = False


# A read-only content probe, executed in the SAME environment as the Actor.
# Ignore mtimes/cache files; detect tracked deletions and nonignored new source.
PROBE = '''import fnmatch,hashlib,json,os,stat,subprocess,sys
patterns=json.loads(sys.argv[1])
r=subprocess.run(['git','ls-files','-co','--exclude-standard','-z'],capture_output=True,check=True)
files={}
for name in sorted(set(os.fsdecode(r.stdout).split('\\0'))-{''}):
 if not any(fnmatch.fnmatch(name,p) for p in patterns): continue
 try:
  mode=os.lstat(name).st_mode
  if stat.S_ISLNK(mode): payload=os.readlink(name).encode()
  elif stat.S_ISREG(mode): payload=open(name,'rb').read()
  else: continue
  files[name]=[hashlib.sha256(payload).hexdigest(),stat.S_IMODE(mode)]
 except FileNotFoundError: files[name]=None
raw=json.dumps(files,sort_keys=True).encode()
print(json.dumps({'fingerprint':hashlib.sha256(raw).hexdigest(),'files':files}))
'''


class TestInLoopEnvironment:
    """Transparent environment proxy; disabled mode returns the original object."""
    def __init__(self, environment, config, journal=None):
        self.base = environment
        self.til_config = config
        self.journal = Path(journal) if journal else None
        self.state = dict(version=VERSION, config_sha256=digest(asdict(config)), tests_used=0,
                          test_seconds=0., probe_calls=0, probe_seconds=0., actor_actions=0,
                          tested=[], last_test=None)

    def __getattr__(self, name):
        return getattr(self.base, name)

    def _record(self, row):
        if self.journal:
            self.journal.parent.mkdir(parents=True, exist_ok=True)
            with self.journal.open('a') as f:
                f.write(json.dumps(dict(version=VERSION, **row), ensure_ascii=False) + '\n')

    def _probe(self, cwd):
        command = 'python3 -c ' + shlex.quote(PROBE) + ' ' + shlex.quote(json.dumps(self.til_config.source_globs))
        started = time.monotonic()
        self.state['probe_calls'] += 1
        try:
            if callable(getattr(self.base, 'raw', None)):
                result = self.base.raw(command, timeout=self.til_config.probe_timeout_seconds, cwd=cwd)
            else:
                result = self.base.execute({'command': command}, cwd, timeout=self.til_config.probe_timeout_seconds)
            if result.get('returncode') != 0:
                raise ValueError(clipped(result.get('exception_info') or result.get('output'), 300))
            return json.loads(result['output'])
        except Exception as exc:
            self._record(dict(kind='probe_unavailable', error=clipped(str(exc), 400)))
            return None
        finally:
            self.state['probe_seconds'] += time.monotonic() - started

    def _remaining(self):
        # AliyunBash.calls already counts automatic tests through base.execute.
        used = getattr(self.base, 'calls', self.state['actor_actions'] + self.state['tests_used'])
        return dict(tests=max(0, self.til_config.max_tests-self.state['tests_used']),
                    test_seconds=max(0., self.til_config.max_total_seconds-self.state['test_seconds']),
                    tool_calls=max(0, self.til_config.tool_limit-used))

    def execute(self, action, cwd='', *, timeout=None):
        cwd = cwd or getattr(getattr(self.base, 'config', None), 'cwd', '')
        before = self._probe(cwd)
        self.state['actor_actions'] += 1
        # Native Submitted/actor errors retain their existing semantics. A final
        # combined edit+submission has no next decision; normal edit turns test.
        result = self.base.execute(action, cwd, timeout=timeout)
        after = self._probe(cwd)
        tests, reason = [], 'unchanged'
        changed = []
        if before is None or after is None:
            reason = 'probe_unavailable'
        elif before['fingerprint'] != after['fingerprint']:
            changed = sorted(k for k in before['files'].keys() | after['files'].keys()
                             if before['files'].get(k) != after['files'].get(k))
            relevant = [t for t in self.til_config.tests if any(
                fnmatch.fnmatch(path, pattern) for path in changed for pattern in t.get('paths', self.til_config.source_globs))]
            reason = 'source_content_changed' if relevant else 'no_configured_relevant_test'
            for test in relevant:
                key = digest([after['fingerprint'], test['command']])
                if key in self.state['tested']:
                    reason = 'already_tested_source_state'
                    continue
                remaining = self._remaining()
                if remaining['tests'] <= 0 or remaining['test_seconds'] <= 0 or remaining['tool_calls'] <= 0:
                    reason = 'test_or_tool_budget_exhausted'
                    break
                seconds = min(self.til_config.timeout_seconds, remaining['test_seconds'])
                started = time.monotonic()
                self.state['tests_used'] += 1
                self.state['tested'].append(key)  # Includes failures/timeouts: no implicit retry.
                try:
                    observed = self.base.execute({'command': test['command']}, cwd, timeout=seconds)
                except Exception as exc:
                    observed = dict(returncode=None, output='', exception_info=type(exc).__name__ + ': ' + str(exc))
                elapsed = time.monotonic() - started
                self.state['test_seconds'] += elapsed
                rc = observed.get('returncode')
                output = str(observed.get('output') or '')
                exception = str(observed.get('exception_info') or '')
                if 'timed out' in exception.lower() or 'timeout' in exception.lower():
                    status = 'timeout'
                elif rc in (126, 127) or rc is None or 'No module named' in output:
                    status = 'unavailable'
                else:
                    status = 'passed' if rc == 0 else 'failed'
                entry = dict(origin='test_in_loop', command=test['command'], returncode=rc, status=status,
                    seconds=elapsed, timeout_seconds=seconds, trigger='source_content_changed',
                    source_fingerprint=after['fingerprint'], changed_paths=changed[:20],
                    previous_test=self.state['last_test'], output=clipped(output, self.til_config.output_chars),
                    output_sha256=hashlib.sha256(output.encode()).hexdigest(), output_chars=len(output),
                    exception_info=clipped(exception, 300), remaining=self._remaining())
                self._record(dict(kind='automatic_test', **entry))
                # Keep the observation bounded even if several rules match: one
                # configured test per edit turn. Later edits choose their rule anew.
                self.state['last_test'] = dict(source_fingerprint=after['fingerprint'], status=status,
                                               returncode=rc, command=test['command'])
                visible = dict(entry, command=clipped(entry['command'], 400),
                    command_sha256=hashlib.sha256(entry['command'].encode()).hexdigest(),
                    command_truncated=len(entry['command']) > 400,
                    changed_paths=[clipped(p, 100) for p in changed[:4]])
                if visible['previous_test']:
                    visible['previous_test'] = dict(visible['previous_test'],
                        command=clipped(visible['previous_test']['command'], 400))
                tests.append(visible)
                break
        self._record(dict(kind='action_boundary', reason=reason, changed_paths=changed[:20],
                          tests=len(tests), actor_action=self.state['actor_actions'], remaining=self._remaining()))
        if tests:
            payload = dict(version=VERSION, reason='source_content_changed', tests=tests,
                recovery='Use this feedback for the next action; inspect/edit before another automatic test. This is not independent grading.',
                remaining=self._remaining())
            # Native text and tool-call formatters keep result.extra and render
            # output. Escape angle brackets so captured output cannot close tags.
            text = json.dumps(payload, ensure_ascii=False).replace('<', '\\u003c')
            if len(text) > 4500:
                tests[0].update(output=clipped(tests[0]['output'], 300), exception_info=clipped(tests[0]['exception_info'], 100), changed_paths=[])
                text = json.dumps(payload, ensure_ascii=False).replace('<', '\\u003c')
            result = dict(result, output=str(result.get('output') or '') + '\n' + OPEN + text + CLOSE,
                          extra=dict(result.get('extra') or {}, test_in_loop=payload))
        return result

    def serialize(self):
        return dict(self.base.serialize(), test_in_loop=dict(config=asdict(self.til_config), runtime=self.state,
                                                            config_source=getattr(self, 'config_source', None)))

    def restore_test_in_loop(self, agent_state):
        saved = agent_state.get('test_in_loop')
        if saved:
            if saved['runtime']['config_sha256'] != self.state['config_sha256']:
                raise ValueError('Test-in-Loop checkpoint configuration differs')
            self.state = json.loads(json.dumps(saved['runtime']))

    def restore(self, checkpoint):
        state = self.base.restore(checkpoint)
        self.restore_test_in_loop(state)
        return state


def wrap_environment(environment, config=None, journal=None):
    if config is None or isinstance(config, dict) and not config.get('enabled', False):
        return environment
    config = config if isinstance(config, TestInLoopConfig) else TestInLoopConfig(**(config or {}))
    if not config.enabled:
        return environment
    return TestInLoopEnvironment(environment, config, journal)

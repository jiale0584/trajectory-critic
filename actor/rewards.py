"""Deterministic short Python coding tests. Never relabel/rewrite model samples.

The generated function subset has no imports/decorators/dunder access. Grading
uses an isolated interpreter with an allowlist of builtins and a finite timeout;
this is a small function evaluator, not the real multi-step SWE sandbox.
"""
import ast
import json
import os
import re
import resource
import signal
import subprocess
import sys
import tempfile

from .schema import digest

HARNESS = r'''
import builtins, json, resource, sys
resource.setrlimit(resource.RLIMIT_CPU, (1, 1))
resource.setrlimit(resource.RLIMIT_FSIZE, (1048576, 1048576))
# Darwin does not implement this Linux address-space bound reliably.
if sys.platform != 'darwin':
    resource.setrlimit(resource.RLIMIT_AS, (268435456, 268435456))
payload = json.loads(sys.stdin.read())
names = ('abs all any bool dict enumerate filter float int isinstance len list map max min next range reversed round set sorted str sum tuple zip ValueError IndexError TypeError Exception'.split())
scope = {'__builtins__': {n: getattr(builtins, n) for n in names}}
try:
    exec(compile(payload['code'], '<actor-generated-function>', 'exec'), scope)
    fn = scope[payload['entrypoint']]
    outcomes = []
    for case in payload['tests']:
        try:
            outcomes.append(fn(*case['args']) == case['expected'])
        except Exception:
            outcomes.append(False)
    print(json.dumps({'passed': outcomes}))
except Exception as exc:
    print(json.dumps({'candidate_error': type(exc).__name__}))
'''


def extract_code(text):
    # Parsing for scoring only. Original tokens/text/logprobs remain unchanged.
    text = text.replace('<|im_end|>', '').replace('<|endoftext|>', '').strip()
    fences = re.findall(r'```(?:python)?\s*\n(.*?)```', text, flags=re.S)
    return fences[0].strip() if len(fences) == 1 else text


def grade(text, task, *, timeout=3., source_is_file=False):
    code = text if source_is_file else extract_code(text)
    evidence = {'kind': 'real_python_function_tests', 'task_sha256': digest(task),
        'code_sha256': digest(code), 'harness_sha256': digest(HARNESS),
        'timeout_seconds': timeout, 'extraction': 'exact file bytes' if source_is_file else 'single code fence or exact output, strip EOS strings'}
    try:
        tree = ast.parse(code)
        if len(tree.body) != 1 or not isinstance(tree.body[0], ast.FunctionDef) or tree.body[0].name != task['entrypoint']:
            raise ValueError('one required function definition only')
        fn = tree.body[0]
        if fn.decorator_list or fn.args.defaults or fn.args.kw_defaults:
            raise ValueError('decorators/default expressions are unsupported')
        for node in ast.walk(tree):
            if isinstance(node, (ast.Import, ast.ImportFrom, ast.Global, ast.Nonlocal, ast.ClassDef)):
                raise ValueError('unsupported coding subset')
            if (isinstance(node, ast.Name) and node.id.startswith('__')) or (isinstance(node, ast.Attribute) and node.attr.startswith('_')):
                raise ValueError('unsupported introspection')
    except (SyntaxError, ValueError) as exc:
        return {'status': 'graded', 'reward': 0., 'evidence': {**evidence, 'candidate_error': type(exc).__name__}}
    try:
        cpu_before = resource.getrusage(resource.RUSAGE_CHILDREN)
        with tempfile.TemporaryDirectory(prefix='tc-actor-grade-') as temp:
            result = subprocess.run([sys.executable, '-I', '-c', HARNESS],
                input=json.dumps({'code': code, **task}), text=True, capture_output=True,
                cwd=temp, env={'PATH': os.defpath}, timeout=timeout)
    except subprocess.TimeoutExpired:
        return {'status': 'graded', 'reward': 0., 'evidence': {**evidence, 'candidate_error': 'execution_timeout'}}
    except OSError as exc:
        return {'status': 'invalid_environment', 'reward': None,
                'evidence': {**evidence, 'error_type': type(exc).__name__}}
    cpu_after = resource.getrusage(resource.RUSAGE_CHILDREN)
    cpu_seconds = (cpu_after.ru_utime + cpu_after.ru_stime - cpu_before.ru_utime - cpu_before.ru_stime)
    evidence['child_cpu_seconds'] = cpu_seconds
    evidence.update(returncode=result.returncode, stdout=result.stdout, stderr=result.stderr)
    # Explicit evaluator CPU limit is a candidate failure, not infrastructure.
    # SIGKILL alone is ambiguous; classify only with measured CPU exhaustion.
    if result.returncode == -signal.SIGXCPU or (result.returncode == -signal.SIGKILL and cpu_seconds >= .95):
        return {'status': 'graded', 'reward': 0., 'evidence': {**evidence,
            'candidate_error': 'cpu_time_limit', 'returncode': result.returncode}}
    try:
        observed = json.loads(result.stdout)
    except ValueError:
        return {'status': 'invalid_environment', 'reward': None,
                'evidence': {**evidence, 'returncode': result.returncode, 'stdout': result.stdout[:2000],
                             'stderr': result.stderr[:2000]}}
    reward = float(observed.get('passed') == [True] * len(task['tests']))
    return {'status': 'graded', 'reward': reward,
            'evidence': {**evidence, 'returncode': result.returncode, 'test_results': observed}}

"""Real archived repositories + confined file tools + pristine subprocess tests."""
from __future__ import annotations

import ast
import io
import json
import os
import re
import resource
import shutil
import signal
import subprocess
import sys
import tarfile
import tempfile
import textwrap
import time
from pathlib import Path

from .schema import digest, file_sha

ROOT = Path(__file__).resolve().parents[1]
HARNESS = Path(__file__).with_name('repo_harness.py')
PUBLIC_HARNESS = Path(__file__).with_name('repo_public_harness.py')


def public_harness(task):
    if task.get('grading_suite') == 'local-repairs-v3':
        return Path(__file__).with_name('local_v3_public_harness.py')
    if task.get('grading_suite') == 'ab-repairs-v2':
        return Path(__file__).with_name('ab_v2_public_harness.py')
    return (Path(__file__).with_name('ab_public_harness.py')
            if task.get('grading_suite') == 'ab-repairs-v1' else PUBLIC_HARNESS)


def private_harness(task):
    if task.get('grading_suite') == 'local-repairs-v3':
        return Path(__file__).with_name('local_v3_private_harness.py')
    if task.get('grading_suite') == 'ab-repairs-v2':
        return Path(__file__).with_name('ab_v2_private_harness.py')
    if task.get('grading_suite') == 'ab-repairs-v1':
        return Path(__file__).with_name('ab_private_harness.py')
    return (Path(__file__).with_name('repo_development_harness.py')
            if task.get('grading_suite') == 'independent-boundary-development-v1' else HARNESS)


PROTOCOL = 'tc-repository-actions-v2.3'
SYSTEM = '''You are a coding agent in a real Python repository. Reply with ONE tool action:
READ path qualified_symbol
  Read a Python function/class/method with line numbers. Example symbol forms: chunked or OrderedMultiDict.addlist.
READ path
  Read a file (bounded output).
EDIT path qualified_symbol
def function_name(arguments):
    complete replacement Python function code
  Replace that function/method ONLY. Supply complete source with correct arguments. Methods may use self and super().
LIST
TEST
FINISH
Do not describe changes; execute them using EDIT. Do not implement tools. No JSON or markdown fences.
These are available actions, not a fixed sequence. Choose independently based on real observations.
Private grading tests are not in the workspace. TEST runs only public smoke tests.'''
SYSTEM += '''
Use actual repository-relative paths and actual qualified symbols, never the words path or qualified_symbol.
Examples of valid syntax: READ boltons/dictutils.py OrderedMultiDict.addlist
or READ more_itertools/more.py ichunked (choose files relevant to your task).
EDIT must include both the path and qualified symbol, followed by complete function source.
Do not output a plan or combine EDIT, TEST, or FINISH with another action.
Exception: multiple READ lines alone are accepted as one read-only batch, in written order.
Each response consumes one decision. Wait for real tool feedback before choosing again.'''
SYSTEM += '\nAn EDIT response ends after ONE replacement function. Never include a second EDIT header.'
SYSTEM += '''
EDIT header alone does nothing: include the entire replacement def in the SAME response.
If a replacement needs a new import, put that import INSIDE the function body.
A single fenced action is accepted. Send the action alone without surrounding prose.
On a format error, send the corrected action itself, without an apology or explanation.'''


def extract(cache, revision, destination):
    archive = subprocess.check_output(['git', '-C', str(cache), 'archive', '--format=tar', revision])
    with tarfile.open(fileobj=io.BytesIO(archive)) as stream:
        stream.extractall(destination, filter='data')
    return digest(archive.hex())


def symbol_node(source, qualified):
    parts = qualified.split('.')
    nodes = ast.parse(source).body
    found = None
    for part in parts:
        found = next((node for node in nodes if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == part), None)
        if found is None:
            raise ValueError('symbol not found: ' + qualified)
        nodes = found.body
    return found


def safe_path(work, relative):
    p = Path(relative)
    if p.is_absolute() or '..' in p.parts or '.git' in p.parts:
        raise ValueError('path outside repository')
    result = work / p
    if not result.resolve().is_relative_to(work.resolve()) or result.is_symlink():
        raise ValueError('symlink/path escape denied')
    return result


def snapshot(work, blob_store=None):
    files = {}
    for p in sorted(work.rglob('*')):
        if p.is_symlink():
            files[str(p.relative_to(work))] = {'type': 'symlink', 'target': os.readlink(p),
                'mode': p.lstat().st_mode & 0o777, 'sha256': digest(os.readlink(p))}
        elif p.is_file():
            sha = file_sha(p)
            files[str(p.relative_to(work))] = {'type': 'file', 'mode': p.stat().st_mode & 0o777,
                'size': p.stat().st_size, 'sha256': sha}
            if blob_store is not None and not (blob_store / sha).exists():
                shutil.copyfile(p, blob_store / sha)
    return {'schema': 'tc-repository-snapshot-v1', 'executor': 'tc-repository-file-rpc-v1',
        'files': files, 'files_sha256': {k: v['sha256'] for k, v in files.items()},
        'git_index': None, 'pending_processes': []}


def profile(work):
    # Seatbelt blocks network, process creation and all writes outside this
    # disposable evaluator. Home files (including private test source) denied.
    literal = lambda p: json.dumps(str(Path(p).resolve()))
    return ('(version 1)(allow default)(deny network*)(deny process-fork)'
        '(deny file-write*)(allow file-write* (subpath ' + literal(work) + ') (literal "/dev/null"))'
        '(deny file-read* (subpath ' + literal(Path.home()) + '))'
        '(allow file-read* (subpath ' + literal(ROOT / '.venv-prep') + ') (subpath ' + literal(sys.base_prefix) + ') (subpath ' + literal(work) + '))')


def limits():
    resource.setrlimit(resource.RLIMIT_CPU, (3, 3))
    resource.setrlimit(resource.RLIMIT_FSIZE, (1048576, 1048576))
    resource.setrlimit(resource.RLIMIT_NOFILE, (128, 128))
    if sys.platform == 'linux':
        resource.setrlimit(resource.RLIMIT_AS, (536870912, 536870912))


def sandbox_command(repo, harness, task, visibility, fresh):
    python = str(Path(sys.executable).resolve())
    tail = [python, '-I', '-B', '-c', harness.read_text(), task['task_id'], visibility]
    if sys.platform == 'darwin':
        return ['/usr/bin/sandbox-exec', '-p', profile(fresh), *tail]
    if sys.platform == 'linux' and os.environ.get('TC_REPO_SANDBOX') == 'chroot_seccomp':
        runtime = Path(os.environ['TC_JAIL_RUNTIME']).resolve()
        if not (runtime / 'runtime.json').is_file():
            raise OSError('prepare immutable chroot runtime before scoring')
        return [python, '-I', '-B', str(Path(__file__).with_name('chroot_seccomp.py')),
            '--runtime', str(runtime), '--repo', str(repo), '--', *tail[3:]]
    if sys.platform != 'linux' or not shutil.which('bwrap'):
        raise OSError('Linux requires bubblewrap and unprivileged user namespaces')
    command = ['bwrap', '--unshare-all', '--die-with-parent', '--new-session',
               '--cap-drop', 'ALL', '--clearenv']
    for directory in dict.fromkeys(['/usr', '/lib', '/lib64', '/bin', str(Path(sys.base_prefix).resolve()), str(Path(sys.prefix).resolve())]):
        if Path(directory).exists():
            command += ['--ro-bind', directory, directory]
    return command + ['--proc', '/proc', '--dev', '/dev', '--tmpfs', '/tmp',
        '--bind', str(repo), '/workspace', '--chdir', '/workspace',
        '--setenv', 'PYTHONHASHSEED', '0', '--setenv', 'PYTHONDONTWRITEBYTECODE', '1', *tail]


def grade(work, task, visibility, *, timeout=8.):
    begin = time.monotonic()
    with tempfile.TemporaryDirectory(prefix='tc-repository-grade-') as temporary:
        fresh = Path(temporary).resolve()
        repo = fresh / 'repo'
        shutil.copytree(work, repo, symlinks=True)
        stdout, stderr = fresh / 'stdout', fresh / 'stderr'
        harness = private_harness(task) if visibility == 'private' else public_harness(task)
        try:
            command = sandbox_command(repo, harness, task, visibility, fresh)
            with stdout.open('w') as out, stderr.open('w') as err:
                process = subprocess.Popen(command, cwd=repo, stdout=out, stderr=err,
                    env={'PATH': os.defpath, 'PYTHONDONTWRITEBYTECODE': '1', 'PYTHONHASHSEED': '0'},
                    preexec_fn=limits, start_new_session=True)
                try:
                    code = process.wait(timeout=timeout)
                    timed_out = False
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    code = process.wait()
                    timed_out = True
        except OSError as exc:
            return {'status': 'invalid_environment', 'reward': None, 'evidence': {'error': str(exc)}}
        out, err = stdout.read_text(errors='replace'), stderr.read_text(errors='replace')
        try:
            observed = json.loads(out)
        except ValueError:
            observed = None
        infrastructure = observed is None and any(marker in err for marker in ('sandbox-exec:', 'bwrap:', 'tc-sandbox:'))
        reward = None if infrastructure else float(code == 0 and observed is not None and observed.get('successful') is True)
        return {'status': 'invalid_environment' if infrastructure else 'graded', 'reward': reward,
            'evidence': {'kind': 'pristine_repository_unittest', 'task_id': task['task_id'],
                'visibility': visibility, 'harness_sha256': file_sha(harness), 'task_sha256': digest(task),
                'source_tree_sha256': digest(snapshot(work)), 'independent_copy': True,
                'returncode': code, 'stdout': out, 'stderr': err, 'test_results': observed,
                'timeout': timed_out, 'timeout_seconds': timeout, 'wall_seconds': time.monotonic() - begin,
                'logical_stdout': out.replace(str(repo), '$TASK_ROOT'),
                'logical_stderr': err.replace(str(repo), '$TASK_ROOT'),
                'sandbox_profile_sha256': digest(profile(fresh).replace(str(fresh), '$EVALUATOR_ROOT') if sys.platform == 'darwin'
                    else [x.replace(str(repo), '$TASK_ROOT') for x in command[:-4]]),
                'network_denied': True, 'writes_outside_evaluator_denied': True}}


class RepositoryEnvironment:
    def __init__(self, task, output, frozen):
        self.task, self.output, self.frozen = task, output, frozen
        self.tools = [{'name': n} for n in ('read_file', 'read_files', 'edit_function', 'list_files', 'run_tests', 'finish')]
        self.system = SYSTEM
        if task.get('grading_suite') in ('ab-repairs-v2', 'local-repairs-v3'):
            self.system = SYSTEM.replace('public smoke tests', 'public diagnostic tests') + '\nKeep replacement docstrings concise; preserve the function signature and behavior. Read related definitions when fields or helpers are unclear.'
        self.blobs = output / 'blobs'
        self.blobs.mkdir(exist_ok=True)
        self.runtime = {'executor': 'tc-repository-file-rpc-v1', 'protocol': PROTOCOL,
            'executor_source_sha256': file_sha(Path(__file__)), 'harness_sha256': file_sha(private_harness(task)),
            'public_harness_sha256': file_sha(public_harness(task)),
            'python': sys.version, 'cwd': '$ROLLOUT_ROOT', 'processes': [],
            'candidate_environment': {'PATH': os.defpath, 'PYTHONDONTWRITEBYTECODE': '1',
                                      'PYTHONHASHSEED': '0', 'sandbox': 'macOS Seatbelt' if sys.platform == 'darwin' else 'Linux bubblewrap unshare-all; workspace-only writes'}}
        if sys.platform == 'linux' and os.environ.get('TC_REPO_SANDBOX') == 'chroot_seccomp':
            self.runtime['candidate_environment']['sandbox'] = 'Linux chroot+seccomp+nobody-v1; no host proc; no network/fork'
            self.runtime['sandbox_source_sha256'] = file_sha(Path(__file__).with_name('chroot_seccomp.py'))
            self.runtime['sandbox_runtime_sha256'] = file_sha(Path(os.environ['TC_JAIL_RUNTIME']) / 'runtime.json')

    def initialize(self, work):
        extract(ROOT / self.task['source_cache'], self.task['revision'], work)
        if digest(self.observe(work)) != self.frozen['initial_snapshot_sha256']:
            raise RuntimeError('initial repository differs from pre-sampling freeze')
        return 'Fix this real repository defect:\n' + self.task['description'] + '\nUse READ path symbol to inspect focused source without dumping large files. TEST runs public tests only.'

    def observe(self, work):
        return snapshot(work, self.blobs)

    def repository_identity(self, initial):
        return {'kind': 'real-upstream-git-archive-v1', 'task_id': self.task['task_id'],
            'task_sha256': digest(self.task), 'repository': self.task['repository'],
            'git_commit': self.task['revision'], 'initial_tree_sha256': digest(initial),
            'git_index': None, 'archive_without_git_metadata': True}

    def parse(self, text):
        text = text.replace('<|im_end|>', '').replace('<|endoftext|>', '').strip()
        # Only an entire, single fenced action. Never search prose for commands.
        fenced = re.fullmatch(r'```(?:python|text)?\s*\n((?:(?!```).)*)\n```', text, re.S)
        if fenced:
            text = fenced.group(1).strip()
        elif text.count('```') == 2:
            # Observed 7B failure: prose plus one explicit fenced READ. Only
            # read-only commands qualify; never extract EDIT/TEST from prose.
            read_fence = re.search(r'```(?:python|text)?[ \t]*\n(READ[^`]*?)\n```', text)
            if read_fence:
                outside = text[:read_fence.start()] + text[read_fence.end():]
                commands = read_fence.group(1).splitlines()
                if (all(re.fullmatch(r'READ\s+\S+(?:\s+[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*)?\s*', line) for line in commands)
                    and not re.search(r'(?m)^\s*(?:READ|EDIT|TEST|LIST|FINISH)(?:\s|$)', outside)):
                    text = read_fence.group(1).strip()
        if '```' in text and not text.startswith('EDIT '):
            raise ValueError('send the action alone; remove surrounding prose and fences')
        lines = text.splitlines()
        if len(lines) > 1 and all(re.fullmatch(r'READ\s+\S+(?:\s+[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*)?\s*', line) for line in lines):
            return {'name': 'read_files', 'arguments': {'reads': [self.parse(line) for line in lines]}}
        first, _, content = text.partition('\n')
        if text in ('TEST', 'FINISH', 'LIST'):
            return {'name': {'TEST': 'run_tests', 'FINISH': 'finish', 'LIST': 'list_files'}[text], 'arguments': {}}
        parts = first.split()
        if not parts or parts[0] not in ('READ', 'EDIT') or len(parts) not in (2, 3):
            raise ValueError('expected READ path [symbol], EDIT path symbol plus complete def, TEST, LIST, FINISH')
        args = {'path': parts[1]}
        if len(parts) == 3:
            args['symbol'] = parts[2]
        if parts[0] == 'EDIT':
            if len(parts) != 3 or not content:
                raise ValueError('EDIT header alone cannot edit: include the complete replacement def in this SAME response; no function body will be inferred')
            fence = re.fullmatch(r'```(?:python)?\s*\n(.*?)\n```', content.strip(), re.S)
            args['content'] = fence.group(1) if fence else content
        elif content.strip():
            raise ValueError('READ is one line')
        return {'name': 'read_file' if parts[0] == 'READ' else 'edit_function', 'arguments': args}

    def dispatch(self, work, action):
        name, args = action['name'], action['arguments']
        result = {'name': name, 'arguments': args, 'status': 'ok', 'exit_code': 0, 'stdout': '', 'stderr': ''}
        try:
            if name == 'read_files':
                results = [self.dispatch(work, read) for read in args['reads']]
                result.update(status='ok' if all(r['exit_code'] == 0 for r in results) else 'tool_error',
                    exit_code=0 if all(r['exit_code'] == 0 for r in results) else 1,
                    stdout='\n'.join(f"READ {r['arguments']['path']}\n{r['stdout']}" for r in results),
                    stderr='\n'.join(r['stderr'] for r in results if r['stderr']), read_results=results)
            elif name in ('read_file', 'edit_function'):
                path = safe_path(work, args['path'])
                source = path.read_text()
                if name == 'read_file':
                    lines = source.splitlines()
                    node = symbol_node(source, args['symbol']) if 'symbol' in args else None
                    start, end = (node.lineno - 1, node.end_lineno) if node else (0, len(lines))
                    result['stdout'] = '\n'.join(f'{i+1}: {lines[i]}' for i in range(start, end))
                else:
                    if args['path'] not in self.task['editable_paths']:
                        raise ValueError('only task package source files are writable')
                    node = symbol_node(source, args['symbol'])
                    if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) or node.decorator_list:
                        raise ValueError('EDIT supports undecorated functions/methods')
                    content = textwrap.dedent(args['content']).strip() + '\n'
                    try:
                        parsed = ast.parse(content)
                    except SyntaxError:
                        if re.search(r'(?m)^\s*(?:EDIT\s+\S+|TEST|FINISH)\s*', content):
                            raise ValueError('Multiple tool actions in one EDIT response. Send exactly ONE complete replacement function for ONE file; wait for its result before another action.') from None
                        raise
                    if len(parsed.body) != 1 or not isinstance(parsed.body[0], (ast.FunctionDef, ast.AsyncFunctionDef)) or parsed.body[0].name != node.name:
                        raise ValueError('one complete definition with unchanged function name required')
                    lines = source.splitlines(keepends=True)
                    replacement = textwrap.indent(content, ' ' * node.col_offset)
                    updated = ''.join(lines[:node.lineno-1]) + replacement + ''.join(lines[node.end_lineno:])
                    if len(updated.encode()) > getattr(self, 'budget', {}).get('max_file_bytes', 1048576):
                        raise ValueError('file size budget exceeded')
                    path.write_text(updated)
                    result['stdout'] = f"Updated {args['path']} {args['symbol']}"
            elif name == 'list_files':
                result['stdout'] = '\n'.join(str(p.relative_to(work)) for p in sorted(work.rglob('*.py')))
            elif name == 'run_tests':
                evaluated = grade(work, self.task, 'public', timeout=getattr(self, 'budget', {}).get('tool_timeout_seconds', 8))
                if evaluated['status'] != 'graded':
                    raise RuntimeError('repository test infrastructure invalid')
                result['test_evidence'] = evaluated
                result['exit_code'] = evaluated['evidence']['returncode']
                result['stdout'] = evaluated['evidence']['logical_stdout']
                result['stderr'] = evaluated['evidence']['logical_stderr']
            elif name == 'finish':
                result['stdout'] = 'Finished. Independent terminal grading follows.'
        except (OSError, ValueError, SyntaxError) as exc:
            result.update(status='tool_error', exit_code=1, stderr=str(exc).replace(str(work), '$TASK_ROOT'))
        for key in ('stdout', 'stderr'):
            result[key + '_full_sha256'] = digest(result[key])
            limit = getattr(self, 'budget', {}).get('max_tool_output_chars', 6000)
            result[key + '_truncated'] = len(result[key]) > limit
            result[key] = result[key][:limit]
        return result

    def terminal_grade(self, work):
        return grade(work, self.task, 'private', timeout=getattr(self, 'budget', {}).get('tool_timeout_seconds', 8))

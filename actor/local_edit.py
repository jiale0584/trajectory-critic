"""Exact-text, synchronous file transactions; no inferred actions or fuzzy edits."""
import json
import os
from pathlib import Path
import re
import tempfile

from .repo_environment import RepositoryEnvironment, safe_path, snapshot
from .schema import digest, file_sha, write_new

PROTOCOL = 'tc-search-replace-actions-v1'
SYSTEM = f'''You are a coding agent repairing a real Python repository.
Reply with one action. Use these formats (paths are repository-relative):
READ path
READ path start_line end_line
  Lines are 1-based and inclusive. READ without numbers starts at line 1.
  At most 120 lines are returned; request another range when needed.
SEARCH path literal text
SEARCH . literal text
  Search exact, case-sensitive text, not regex. Results include paths and line numbers.
EDIT path
{'<'*7} SEARCH
exact old text copied from the file, WITHOUT displayed line numbers
{'='*7}
replacement text
{'>'*7} REPLACE
  Match exactly once, including whitespace. Use surrounding context to make it unique.
  Repeat EDIT path and a SEARCH/REPLACE block for more changes, including other files.
  Blocks run in written order against tentative contents. ALL blocks commit together,
  or NONE commit on error. Empty replacement deletes text; empty SEARCH is invalid.
  You may change imports, class contents, or any part of the allowed source files.
TEST
  Run real public diagnostic tests. Passing TEST does NOT prove the full repair.
FINISH
  Stop and submit the current files for independent private grading.
Send the action alone, either plain text or inside one complete code fence.
Do not append TEST or FINISH to an EDIT transaction. Wait for actual feedback.
Do not rewrite a whole function if a small local edit suffices. Preserve unrelated behavior.
After an error, inspect the indicated location and correct the action; repeating it unchanged
will not help. Use the remaining budget shown in feedback. FINISH when the repair is ready.
Example syntax on an unrelated file:
EDIT example.py
{'<'*7} SEARCH
limit = 3
{'='*7}
limit = 4
{'>'*7} REPLACE'''


class ActionError(ValueError):
    def __init__(self, code, message, **details):
        self.code, self.message, self.details = code, message, details
        super().__init__(message)

    def record(self):
        return {'code': self.code, 'message': self.message, **self.details}


def parse(text):
    text = text.strip()
    for marker in ('<|im_end|>', '<|endoftext|>'):
        if text.endswith(marker):
            text = text[:-len(marker)].rstrip()
    if text.startswith('```'):
        match = re.fullmatch(r'```[A-Za-z0-9_-]*\n(.*)\n```', text, re.S)
        if not match:
            raise ActionError('invalid_envelope', 'Use plain action text or one complete code fence.')
        text = match.group(1)
    if text in ('TEST', 'FINISH'):
        return {'name': 'run_tests' if text == 'TEST' else 'finish', 'arguments': {}}
    lines = text.split('\n')
    first = lines[0].split()
    if first and first[0] == 'READ' and len(lines) == 1 and len(first) in (2, 4):
        start, end = 1, 120
        if len(first) == 4:
            try:
                start, end = int(first[2]), int(first[3])
            except ValueError:
                raise ActionError('invalid_range', 'READ line bounds must be integers.') from None
        if start < 1 or end < start:
            raise ActionError('invalid_range', 'Use 1 <= start_line <= end_line.')
        return {'name': 'read_range', 'arguments': {'path': first[1], 'start': start, 'end': end}}
    if text.startswith('SEARCH ') and len(lines) == 1:
        fields = text.split(maxsplit=2)
        if len(fields) == 3 and fields[2]:
            return {'name': 'search_text', 'arguments': {'path': fields[1], 'text': fields[2]}}
    blocks, index = [], 0
    while index < len(lines):
        header = lines[index].split()
        if len(header) != 2 or header[0] != 'EDIT':
            raise ActionError('invalid_action', 'Use READ, SEARCH, EDIT blocks, TEST, or FINISH alone.', line=index+1)
        index += 1
        if index >= len(lines) or lines[index] != '<<<<<<< SEARCH':
            raise ActionError('missing_search_marker', 'EDIT must be followed by <<<<<<< SEARCH.', line=index+1)
        index += 1
        old = []
        while index < len(lines) and lines[index] != '=======':
            old.append(lines[index])
            index += 1
        if index == len(lines):
            raise ActionError('missing_separator', 'Expected ======= after old text.')
        index += 1
        new = []
        while index < len(lines) and lines[index] != '>>>>>>> REPLACE':
            new.append(lines[index])
            index += 1
        if index == len(lines):
            raise ActionError('missing_replace_marker', 'Expected >>>>>>> REPLACE after replacement text.')
        if not '\n'.join(old):
            raise ActionError('empty_search', 'SEARCH text cannot be empty; include unchanged context for insertion.')
        blocks.append({'path': header[1], 'old': '\n'.join(old), 'new': '\n'.join(new)})
        index += 1
        # Blank lines between blocks are separators, never part of a payload.
        while index < len(lines) and lines[index] == '':
            index += 1
    if not blocks:
        raise ActionError('invalid_action', 'Empty action.')
    return {'name': 'edit_text', 'arguments': {'blocks': blocks}}


class LocalEditEnvironment(RepositoryEnvironment):
    action_parsing = 'tc-search-replace-actions-v1; exact literal sequential blocks; atomic transaction'

    def __init__(self, task, output, frozen):
        super().__init__(task, output, frozen)
        self.system = SYSTEM
        self.tools = [{'name': n} for n in ('read_range', 'search_text', 'edit_text', 'run_tests', 'finish')]
        self.runtime.update(protocol=PROTOCOL, executor='tc-exact-text-file-rpc-v1',
            executor_source_sha256=file_sha(Path(__file__)),
            base_executor_source_sha256=file_sha(Path(__file__).with_name('repo_environment.py')),
            transaction_semantics='validate all; sequential tentative edits; commit or rollback before observation',
            boundary_checkpoint='tc-file-action-boundary-v1')

    def initialize(self, work):
        super().initialize(work)  # Same exact checkout and initial snapshot checks.
        return ('Fix this real repository defect:\n' + self.task['description'] +
            '\nUse SEARCH and focused READ ranges to inspect source. TEST runs public tests only.' +
            f"\nBudget: {self.budget['max_steps']} decisions, {self.budget['max_episode_generated_tokens']} generated tokens total, "
            f"{self.budget['max_new_tokens']} per action. FINISH explicitly when ready.")

    def parse(self, text):
        return parse(text)

    def format_parse_error(self, error):
        detail = error.record() if isinstance(error, ActionError) else {'code': 'invalid_action', 'message': str(error)}
        return {'status': 'invalid_action', 'exit_code': None, 'stdout': '',
            'stderr': json.dumps(detail, ensure_ascii=False), 'error': detail, 'dispatched': False}

    def format_observation(self, result, budget):
        hint = '\nOutput was bounded; narrow SEARCH or request a focused READ range.' if result.get('stdout_truncated') else ''
        return (f"exit_code={result['exit_code']}\nstdout:\n{result['stdout']}\nstderr:\n{result['stderr']}\n"
            f"Remaining: {budget['decisions_remaining']} decisions; "
            f"{budget['episode_generated_tokens_remaining']} generated tokens. "
            'TEST is public only. Use FINISH when the repair is ready.' + hint)

    def _path(self, work, relative):
        try:
            path = safe_path(work, relative)
            # Reject symlink ancestors too, even when they point inside the tree.
            parts = Path(relative).parts
            if any(work.joinpath(*parts[:i]).is_symlink() for i in range(1, len(parts)+1)):
                raise ValueError('symlink paths are not supported')
            if not path.is_file():
                raise ValueError('expected an existing regular repository file')
            if path.stat().st_size > self.budget.get('max_file_bytes', 1048576):
                raise ValueError('file exceeds byte limit')
            return path
        except (OSError, ValueError) as exc:
            raise ActionError('invalid_path', str(exc), path=relative) from None

    def _edit(self, work, blocks):
        original, tentative, paths = {}, {}, {}
        for index, block in enumerate(blocks):
            relative = block['path']
            if relative not in self.task['editable_paths']:
                raise ActionError('not_editable', 'Only frozen editable_paths may be modified.', path=relative, block=index)
            path = self._path(work, relative)
            if relative not in original:
                original[relative] = path.read_bytes()
                tentative[relative] = original[relative].decode('utf-8')
                paths[relative] = path
            old = block['old']
            if not old:
                raise ActionError('empty_search', 'Empty SEARCH is invalid.', block=index)
            # Count overlapping occurrences, not str.count's non-overlapping subset.
            matches = [m.start() for m in re.finditer('(?='+re.escape(old)+')', tentative[relative])]
            if len(matches) != 1:
                raise ActionError('match_not_found' if not matches else 'match_not_unique',
                    'SEARCH must match exactly once; READ the location or add context.',
                    path=relative, block=index, matches=len(matches))
            pos = matches[0]
            tentative[relative] = tentative[relative][:pos] + block['new'] + tentative[relative][pos+len(old):]
            if len(tentative[relative].encode()) > self.budget.get('max_file_bytes', 1048576):
                raise ActionError('file_too_large', 'Result exceeds file byte limit.', path=relative, block=index)
        staged, applied = {}, []
        try:
            for relative, text in tentative.items():
                path = paths[relative]
                fd, name = tempfile.mkstemp(prefix='.tc-edit-', dir=path.parent)
                staged[relative] = Path(name)
                with os.fdopen(fd, 'wb') as stream:
                    stream.write(text.encode('utf-8'))
                    stream.flush()
                    os.fsync(stream.fileno())
                os.chmod(name, path.stat().st_mode & 0o777)
            for relative, temporary in staged.items():
                applied.append(relative)
                os.replace(temporary, paths[relative])
        except BaseException as exc:
            try:
                for relative in applied:
                    paths[relative].write_bytes(original[relative])
            except OSError as rollback_error:
                raise RuntimeError('unrecoverable EDIT rollback; no closed boundary may be recorded') from rollback_error
            if isinstance(exc, OSError):
                raise ActionError('commit_failed', 'Transaction rolled back; no file changes committed.',
                    reason=str(exc).replace(str(work), '$TASK_ROOT')) from exc
            raise  # Session interruption must abort, never become a candidate format error.
        finally:
            for temporary in staged.values():
                temporary.unlink(missing_ok=True)
        return {'blocks': len(blocks), 'files': sorted(tentative),
            'changed_files': sorted(r for r in tentative if tentative[r].encode() != original[r]),
            'atomic': True}

    def dispatch(self, work, action):
        if action['name'] in ('run_tests', 'finish'):
            return super().dispatch(work, action)
        result = {'name': action['name'], 'arguments': action['arguments'], 'status': 'ok',
            'exit_code': 0, 'stdout': '', 'stderr': ''}
        try:
            args = action['arguments']
            if action['name'] == 'edit_text':
                result['transaction'] = self._edit(work, args['blocks'])
                result['stdout'] = json.dumps(result['transaction'], ensure_ascii=False)
            elif action['name'] == 'read_range':
                path = self._path(work, args['path'])
                lines = path.read_text().splitlines()
                start, end = args['start'], min(args['end'], args['start']+119, len(lines))
                if start < 1 or args['end'] < start or start > max(1, len(lines)):
                    raise ActionError('invalid_range', 'Line range is outside the file.', lines=len(lines))
                result['stdout'] = f"{args['path']} lines {start}-{end} of {len(lines)}\n" + '\n'.join(
                    f'{i+1}: {lines[i]}' for i in range(start-1, end))
            elif action['name'] == 'search_text':
                candidates = sorted(work.rglob('*')) if args['path'] == '.' else [self._path(work, args['path'])]
                hits = []
                for path in candidates:
                    if not path.is_file() or path.is_symlink():
                        continue
                    relative = str(path.relative_to(work))
                    try:
                        lines = self._path(work, relative).read_text().splitlines()
                    except (ActionError, UnicodeError):
                        continue
                    for i, line in enumerate(lines):
                        if args['text'] in line:
                            hits.append({'path': relative, 'line': i+1,
                                'context': '\n'.join(f'{j+1}: {lines[j]}' for j in range(max(0, i-1), min(len(lines), i+2)))})
                            if len(hits) == 40:
                                break
                    if len(hits) == 40:
                        break
                result['stdout'] = json.dumps({'hits': hits, 'limit': 40, 'limit_reached': len(hits) == 40}, ensure_ascii=False)
            else:
                raise ActionError('unknown_tool', 'Unknown tool.')
        except (ActionError, OSError, UnicodeError) as exc:
            detail = exc.record() if isinstance(exc, ActionError) else {'code': 'file_io_error', 'message': str(exc).replace(str(work), '$TASK_ROOT')}
            result.update(status='tool_error', exit_code=1, error=detail,
                stderr=json.dumps(detail, ensure_ascii=False))
        for key in ('stdout', 'stderr'):
            result[key+'_full_sha256'] = digest(result[key])
            limit = self.budget.get('max_tool_output_chars', 4000)
            result[key+'_truncated'] = len(result[key]) > limit
            result[key] = result[key][:limit]
        return result

    def save_boundary(self, work, path, messages, budget, cursor):
        state = {'schema': 'tc-file-action-boundary-v1', 'task_sha256': digest(self.task),
            'runtime': self.runtime, 'snapshot': self.observe(work), 'messages': messages,
            'budget': budget, 'cursor': cursor, 'blob_store': 'blobs'}
        write_new(path, {'payload': state, 'sha256': digest(state)})

    def restore_boundary(self, path, work):
        record = json.loads(path.read_text())
        state = record['payload']
        if (state['schema'] != 'tc-file-action-boundary-v1' or digest(state) != record['sha256'] or state['task_sha256'] != digest(self.task)
            or state['runtime'] != self.runtime or state['blob_store'] != 'blobs'):
            raise ValueError('boundary task/runtime/payload identity mismatch')
        if any(work.iterdir()):
            raise ValueError('restore requires an empty destination')
        for relative, info in state['snapshot']['files'].items():
            target = safe_path(work, relative)
            target.parent.mkdir(parents=True, exist_ok=True)
            if info['type'] == 'file':
                if not re.fullmatch('[a-f0-9]{64}', info['sha256']):
                    raise ValueError('invalid boundary blob identity')
                source = path.parent/'blobs'/info['sha256']
                if file_sha(source) != info['sha256']:
                    raise ValueError('boundary content blob changed')
                target.write_bytes(source.read_bytes())
                target.chmod(info['mode'])
            elif info['type'] == 'symlink':
                if not (target.parent/info['target']).resolve().is_relative_to(work.resolve()):
                    raise ValueError('boundary symlink escapes repository')
                target.symlink_to(info['target'])
            else:
                raise ValueError('unsupported boundary entry')
        if snapshot(work) != state['snapshot']:
            raise ValueError('restored state differs from closed boundary')
        return state

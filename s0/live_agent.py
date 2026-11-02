"""Real action injection at the restored, closed tool boundary (sandbox only)."""
from __future__ import annotations

import copy
import json
import os
import time
from pathlib import Path

from adaptive_rollout.checkpoint_agent import CheckpointAgent
from s0.contract import (FrozenAction, closed_boundary, digest, file_sha, git,
                         parse, repo_snapshot, write_new)


def save_proof(path, proof):
    with path.open('w') as stream:
        json.dump(proof, stream, indent=2)
        stream.flush()
        os.fsync(stream.fileno())


class ControlledAgent(CheckpointAgent):
    def resume(self):
        control = parse(Path(os.environ['TC_S0_CONTROL']).read_text())
        evidence = Path(self.config.output_path).parent / 's0-execution.json'
        # Exclusive durable admission: interrupted injections cannot be replayed.
        admission = evidence.with_suffix('.admitted.json')
        write_new(admission, {'control_hash': digest(control), 'status': 'admitted'})
        cp = Path(control['remote_checkpoint'])
        from adaptive_rollout.checkpoint import load_checkpoint
        manifest, state = load_checkpoint(cp)
        if file_sha(cp / 'manifest.json') != control['manifest_sha256']:
            raise ValueError('S0 checkpoint identity mismatch')
        closed_boundary(self.messages)
        if self.messages != state['messages']:
            raise ValueError('S0 restored messages mismatch')
        repo = self._checkpoint_repo_root()
        for filename, args in [('staged.patch', ('diff', '--no-ext-diff', '--binary', '--cached', 'HEAD')),
                               ('unstaged.patch', ('diff', '--no-ext-diff', '--binary'))]:
            if git(repo, *args) != (cp / filename).read_bytes():
                raise ValueError('S0 restored patch mismatch')
        if git(repo, 'rev-parse', 'HEAD').decode().strip() != manifest['repo']['base_commit']:
            raise ValueError('S0 restored HEAD mismatch')
        untracked = git(repo, 'ls-files', '--others', '--exclude-standard', '-z').decode().split('\0')
        if sorted(p for p in untracked if p) != sorted(manifest['repo']['untracked_files']):
            raise ValueError('S0 restored untracked inventory mismatch')
        import tarfile
        with tarfile.open(cp / 'untracked.tar.gz') as archive:
            for member in archive.getmembers():
                if not member.isfile() or archive.extractfile(member).read() != (repo / member.name).read_bytes():
                    raise ValueError('S0 restored untracked payload mismatch')
        action = FrozenAction(control['raw_message'])
        if action.executable_hash != control['executable_hash']:
            raise ValueError('S0 action identity mismatch')
        proof = {'schema': 'tc-s0-live-v1', 'status': 'executing',
                 'checkpoint_manifest_sha256': control['manifest_sha256'],
                 'prefix_hash': digest(self.messages), 'prefix_length': len(self.messages),
                 'repository_snapshot': repo_snapshot(repo),
                 'policy_hash': digest({'agent': self.config.model_dump(mode='json'),
                     'model': self.model.serialize(), 'environment': self.env.serialize()}),
                 'raw_message': control['raw_message'], 'executable_hash': action.executable_hash,
                 'treatment_hash': action.treatment_hash, 'actual_dispatches': [],
                 'pre_calls': self.n_calls, 'pre_cost': self.cost,
                 'tool_config': self.env.serialize(), 'feedback': None}
        # model.serialize can contain current stats; no credentials are serialized
        # by the existing mini-swe config. Save only its digest in the proof.
        original = self.env.execute

        def execute(arguments):
            record = {'arguments': copy.deepcopy(arguments), 'started': time.time()}
            proof['actual_dispatches'].append(record)
            # Durable intent before dispatch, output after actual executor returns.
            save_proof(evidence, proof)
            try:
                result = original(arguments)
                record['output'] = copy.deepcopy(result)
                return result
            except Exception as exc:
                record['error_type'] = type(exc).__name__
                raise
            finally:
                record['finished'] = time.time()
                save_proof(evidence, proof)

        self.env.execute = execute
        before = len(self.messages)
        try:
            self.add_messages(action.message)
            self.execute_actions(action.message)
            actual = [{'name': 'bash', 'arguments': {'command': d['arguments']['command']}}
                      for d in proof['actual_dispatches'] if 'output' in d]
            if actual != action.executable:
                raise ValueError('S0 action not actually executed in order')
            closed_boundary(self.messages)
            if self.n_calls != proof['pre_calls'] or self.cost != proof['pre_cost']:
                raise ValueError('S0 injection unexpectedly charged a model call')
            proof.update(status='executed', feedback=copy.deepcopy(self.messages[before + 1:]),
                         post_action_snapshot=repo_snapshot(repo), post_calls=self.n_calls,
                         post_cost=self.cost)
        except Exception as exc:
            proof.update(status='action_execution_invalid', error_type=type(exc).__name__)
            raise
        finally:
            self.env.execute = original
            save_proof(evidence, proof)
            self.save(self.config.output_path)
        # One frozen action uses one logical decision slot, but zero LM calls.
        # All branches have the same envelope; tools/wall are charged normally.
        self.config.step_limit -= 1
        return super().resume()

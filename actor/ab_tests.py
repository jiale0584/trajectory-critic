"""Local regressions for formal orchestration; tiny random CPU model only."""
import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from .ab_tasks import validate_splits
from .ab_train import check_cursor, completed_dev, evaluate, train_round, verify_freeze
from .ab_prepare import code_hashes
from .anchors import attach
from .checkpoint import restore, rng_state, save, state_sha
from .gigpo import config
from .gigpo_tests import tree
from .repo_environment import ROOT, RepositoryEnvironment
from .schema import digest, file_sha
from .tests import tiny_actor, tiny_components
from .train_step import make_optimizer, update


class ABTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_explicit_read_wrapper_only_and_no_body_inference(self):
        env = object.__new__(RepositoryEnvironment)
        expected = env.parse('READ a.py f')
        self.assertEqual(env.parse('Apologies.\n```python\nREAD a.py f\n```'), expected)
        self.assertEqual(env.parse('```text\nREAD a.py f\n```'), expected)
        for text in ('EDIT a.py f', 'Please fix a.py',
            'Apologies.\n```python\nEDIT a.py f\ndef f():\n    return 1\n```',
            '```\nREAD a.py\n```\nTEST', '```\nREAD a.py\n```\n```\nREAD b.py\n```'):
            with self.assertRaises(ValueError):
                env.parse(text)
        history = json.loads((ROOT / 'reports/7b-ab-archive-audit.json').read_text())
        accepted = []
        for failure in history['failures']:
            try:
                accepted.append(env.parse(failure['raw']))
            except ValueError:
                pass
        self.assertEqual(len(accepted), 16)
        self.assertTrue(all(a['name'] == 'read_file' for a in accepted))

    def test_repository_and_family_split_leakage(self):
        tasks = json.loads((ROOT / 'actor/ab_tasks_frozen.json').read_text())['tasks']
        validate_splits(tasks)
        for key in ('repository', 'repair_family'):
            changed = copy.deepcopy(tasks)
            changed[-1][key] = changed[0][key]
            with self.assertRaises(ValueError):
                validate_splits(changed)
        self.assertTrue(all(t['split'] != 'test' for t in tasks if 'more-itertools' in t['repository'] or 'boltons' in t['repository']))

    def test_cross_arm_seed_origin_and_consumed_resume_rejected(self):
        cursor = dict(arm='A', seed=1, freeze_sha256='f', common_manifest_sha256='c',
                      batch_consumed=True, next_round=2)
        check_cursor(cursor, arm='A', seed=1, freeze_sha='f', common_sha='c')
        for key, value in [('arm', 'B'), ('seed', 2), ('freeze_sha256', 'x'),
                           ('common_manifest_sha256', 'x'), ('batch_consumed', False), ('next_round', 0)]:
            with self.assertRaises(ValueError):
                check_cursor({**cursor, key: value}, arm='A', seed=1, freeze_sha='f', common_sha='c')

    def test_frozen_payload_cannot_diverge_from_hashed_definitions(self):
        protocol = json.loads((ROOT / 'actor/ab_protocol.json').read_text())
        cfg = json.loads((ROOT / protocol['base_config']).read_text())
        cfg.update(protocol['config_overrides'])
        frozen = dict(protocol=protocol, protocol_sha256=file_sha(ROOT / 'actor/ab_protocol.json'),
            task_manifest_sha256=file_sha(ROOT / protocol['task_manifest']), config=cfg,
            tasks=json.loads((ROOT / protocol['task_manifest']).read_text())['tasks'],
            gigpo=config(), code_sha256=code_hashes(), gpu_ready=True,
            linux_isolation_probe={'unit': True}, sandbox_backend='bubblewrap')
        with tempfile.TemporaryDirectory() as tmp, patch('actor.ab_train.platform.system', return_value='Linux'), patch.dict('os.environ', {'TC_REPO_SANDBOX': 'bubblewrap'}):
            path = Path(tmp) / 'freeze.json'
            path.write_text(json.dumps(frozen))
            verify_freeze(path)
            for key in ('protocol', 'tasks', 'code_sha256'):
                changed = copy.deepcopy(frozen)
                if key == 'protocol':
                    changed[key]['budget']['max_steps'] += 1
                elif key == 'tasks':
                    changed[key][0]['description'] += 'changed'
                else:
                    changed[key]['ab_train.py'] = 'changed'
                path.write_text(json.dumps(changed))
                with self.assertRaises(ValueError):
                    verify_freeze(path)

    def test_staged_resume_does_not_repeat_completed_dev_budget(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            checkpoint = root / 'round-003/checkpoint'
            self.assertFalse(completed_dev(checkpoint, 4, 7, 'actor'))
            output = root / 'dev-004'
            output.mkdir()
            (output / 'metrics.json').write_text(json.dumps(dict(split='dev', round=4, seed=7, actor_version='actor')))
            self.assertTrue(completed_dev(checkpoint, 4, 7, 'actor'))
            with self.assertRaises(ValueError):
                completed_dev(checkpoint, 4, 7, 'foreign-actor')

    def test_three_fresh_rounds_real_updates_resume_and_stale_batch_rejection(self):
        # Terminal rewards here are deliberately controlled UNIT fixtures, not
        # measured 7B capability. Real sampler, estimator, backward, Adam and save.
        actor = tiny_actor()
        optimizer = make_optimizer(actor)
        seen, hashes, batches = [], [], []

        def collect_fixture(current, frozen, split, output, seed, round_id, count):
            output.mkdir()
            records = []
            for episode in range(2):
                s = current.generate([{'role': 'user', 'content': 't3'}],
                    batch_id=f'unit-{round_id}', episode_id=f'e{episode}', task_id='unit-task', step_id=0,
                    environment_state_id=digest(tree('initial')),
                    seed=seed + round_id * 100000 + episode * 100,
                    sampling={'temperature': 1., 'top_p': 1., 'top_k': 0, 'max_new_tokens': 4},
                    budget_before={'decisions_remaining': 1, 'max_new_tokens': 4,
                                   'tool_timeout_seconds': 1, 'max_file_bytes': 100})
                s.update(environment_before=tree('initial'), terminal_reward=float(episode),
                    reward_source={'kind': 'controlled_unit_not_RL_evidence'}, actual_tool_arguments=None,
                    executor_tools=[])
                attach(s, task={'task_id': 'unit-task'}, initial=tree('initial'),
                    runtime={'executor': 'unit'}, context_limit=current.config['max_context_tokens'])
                records.append(s)
            batches.append(records)
            seen.append(current.behavior_version)
            return records, [{'task_id': 'unit-task', 'reward': 0.}, {'task_id': 'unit-task', 'reward': 1.}]

        frozen = {'gigpo': config(), 'protocol': {'budget': {'samples_per_task': 2}, 'dev_samples_per_task': 2}}
        with tempfile.TemporaryDirectory() as tmp, patch('actor.ab_train.collect', side_effect=collect_fixture), patch('actor.ab_train.audit_context', return_value={'unit_context': True}):
            root = Path(tmp)
            save(actor, optimizer, root / 'raw', cursor={'unit': True})
            raw = json.loads((root / 'raw/manifest.json').read_text())
            opt_initial = state_sha(optimizer.state_dict())
            for r in range(3):
                result = train_round(actor, optimizer, frozen, root / f'r{r}', 7, r, 'B')
                self.assertTrue(result['optimizer_step'])
                self.assertGreater(result['parameter_delta_l2'], 0)
                hashes.append(result['batch_hash'])
                if r == 0:
                    save(actor, optimizer, root / 'boundary', cursor={'next_round': 1})
                    old_opt = state_sha(optimizer.state_dict())
                    actor, optimizer, cursor = restore(root / 'boundary', device='cpu', dtype='float32', base_factory=tiny_components)
                    self.assertEqual(cursor['next_round'], 1)
                    self.assertEqual(state_sha(optimizer.state_dict()), old_opt)
                if r > 0:
                    with self.assertRaises(ValueError):
                        update(actor, optimizer, batches[0], [-.5, .5])
            self.assertEqual(len(set(seen)), 3)
            self.assertEqual(len(set(hashes)), 3)
            self.assertEqual(actor.update_index, 3)
            rng_before, actor_before = state_sha(rng_state()), actor.version()
            evaluate(actor, optimizer, frozen, 'dev', root / 'dev', 7, 3)
            self.assertEqual(state_sha(rng_state()), rng_before)
            self.assertEqual(actor.version(), actor_before)
            # Independent A restores RAW state, never B's updated state.
            a, oa, _ = restore(root / 'raw', device='cpu', dtype='float32', base_factory=tiny_components)
            self.assertEqual(a.version(), raw['actor_version'])
            self.assertEqual(a.update_index, 0)
            self.assertEqual(state_sha(oa.state_dict()), opt_initial)
            ar = train_round(a, oa, frozen, root / 'A-r0', 7, 0, 'A')
            self.assertTrue(ar['optimizer_step'])
            self.assertEqual(a.update_index, 1)


if __name__ == '__main__':
    unittest.main()

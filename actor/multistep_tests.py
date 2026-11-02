"""Targeted executor isolation and multi-decision training regression checks."""
import copy
import json
import tempfile
import unittest
from pathlib import Path

import torch

from .multistep import TOOLS, audit_context, dispatch, parse_action, pristine_grade, snapshot
from .schema import digest
from .tests import ROOT, tiny_actor
from .train_step import episode_advantages, make_optimizer, update


class MultistepTests(unittest.TestCase):
    def test_only_explicit_single_allowlisted_action_dispatched(self):
        payload = {'name': 'read_file', 'arguments': {'path': 'solution.py'}}
        self.assertEqual(parse_action('<tool_call>\n' + json.dumps(payload) + '\n</tool_call>'), payload)
        self.assertEqual(parse_action('READ solution.py'), payload)
        self.assertEqual(parse_action('WRITE solution.py\ndef f():\n    return 1')['arguments']['content'],
                         'def f():\n    return 1')
        self.assertEqual(parse_action('RUN_TESTS')['name'], 'run_tests')
        self.assertEqual(parse_action('WRITE solution.py followed by a newline:\n```python\ndef f():\n    return 1\n```')['arguments']['content'],
                         'def f():\n    return 1')
        for text in ['please read solution.py', json.dumps({'name': 'bash', 'arguments': {'command': 'ls'}}),
                     json.dumps({'name': 'read_file', 'arguments': {'path': '../secret'}}),
                     '<tool_call>' + json.dumps(payload) + '</tool_call>' * 2,
                     'prose <tool_call>' + json.dumps(payload) + '</tool_call>',
                     json.dumps({'name': 'finish', 'arguments': {'extra': 'x'}})]:
            with self.assertRaises(ValueError, msg=text):
                parse_action(text)

    def test_real_write_visible_test_and_pristine_terminal_replay(self):
        task = json.loads((ROOT / 'actor/tasks.json').read_text())['tasks'][0]
        with tempfile.TemporaryDirectory() as a, tempfile.TemporaryDirectory() as b:
            work, other = Path(a), Path(b)
            for directory in (work, other):
                (directory / 'solution.py').write_text('def first_index(xs, target):\n    return -1\n')
            original = snapshot(other)
            dispatch(work, {'name': 'write_file', 'arguments': {'path': 'solution.py', 'content':
                'def first_index(xs, target):\n    return xs.index(target) if target in xs else -1\n'}}, task)
            (work / 'fake-reward.json').write_text('{"reward": 0}')
            tested = dispatch(work, {'name': 'run_tests', 'arguments': {}}, task)
            self.assertEqual(tested['exit_code'], 0)
            graded = pristine_grade(work, task)
            self.assertEqual(graded['reward'], 1)
            self.assertEqual(graded['evidence']['pristine_files'], ['solution.py'])
            self.assertTrue(graded['evidence']['independent_directory'])
            self.assertEqual(snapshot(other), original)
            self.assertEqual(pristine_grade(other, task)['reward'], 0)
            (work / 'solution.py').write_text('```python\ndef first_index(xs, target):\n    return xs.index(target) if target in xs else -1\n```')
            self.assertEqual(pristine_grade(work, task)['reward'], 0)

    def test_all_decisions_train_and_observations_remain_conditioning_only(self):
        torch.set_num_threads(1)
        actor = tiny_actor()
        steps = []
        for episode, reward in [('e0', 1.), ('e1', 0.)]:
            messages = [{'role': 'user', 'content': 't3 t4'}]
            env = {'files': {'solution.py': 't5'}}
            for index in range(2):
                s = actor.generate(messages, tools=TOOLS, batch_id='multi-test', episode_id=episode,
                    task_id='task', step_id=index, environment_state_id=digest(env), seed=17 + index,
                    sampling={'temperature': .7, 'top_p': 1, 'top_k': 0, 'max_new_tokens': 3})
                observation = {'role': 'tool', 'content': 'real executor result t40 t41'}
                s.update(environment_after=env, observation_message=observation,
                         terminal_reward=reward, reward_source={'kind': 'regression_fixture_not_RL_evidence'})
                steps.append(s)
                messages = messages + [{'role': 'assistant', 'content': s['raw_assistant_text']}, observation]
        self.assertEqual(audit_context(actor, steps)['decisions_checked'], 4)
        tampered = copy.deepcopy(steps)
        tampered[1]['context_messages'][-1]['content'] = 'observation removed'
        with self.assertRaises(ValueError):
            audit_context(actor, tampered)
        advantages = episode_advantages(steps)
        self.assertEqual(advantages, [.5, .5, -.5, -.5])
        seen = []
        original = actor.score_step

        def track(s, **kwargs):
            if kwargs.get('differentiable'):
                seen.append((s['episode_id'], s['step_id']))
            return original(s, **kwargs)

        actor.score_step = track
        result = update(actor, make_optimizer(actor), steps, advantages)
        self.assertEqual(seen, [('e0', 0), ('e0', 1), ('e1', 0), ('e1', 1)])
        self.assertEqual(result['valid_tokens'], sum(len(s['generated_token_ids']) for s in steps))
        self.assertEqual(result['microbatches'], 4)
        self.assertGreater(result['parameter_delta_l2'], 0)


if __name__ == '__main__':
    unittest.main()

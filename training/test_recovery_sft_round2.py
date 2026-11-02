"""Offline regression checks for causal windows and the deployed JSON boundary."""
import json
import unittest

from training.recovery_sft_round2 import (
    OUT, REPORT, REVISION, PREFILL, TOTAL, encode_action, exposure, read, write_paths,
)
from training.recovery_sft_protocol_diagnostic import parse_required_call


class RecipeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from transformers import AutoTokenizer
        cls.tokenizer = AutoTokenizer.from_pretrained(
            'Qwen/Qwen2.5-Coder-7B-Instruct', revision=REVISION, local_files_only=True)

    def test_write_destination_not_diff_or_import(self):
        command = "python - <<'PY'\nfrom pathlib import Path\np=Path('/tmp/check.py')\np.write_text('import config.os')\nPY\ngit diff -- config/os.go"
        self.assertEqual(write_paths(command), ['/tmp/check.py'])
        self.assertEqual(write_paths('sed -i "s/foo/bar/" /tmp/check.py && git diff -- config/os.go'), ['/tmp/check.py'])

    def test_prefill_tokens_are_not_retokenized_or_supervised(self):
        messages = [{'role': 'system', 'content': 'Use bash.'}, {'role': 'user', 'content': 'Fix the repository.'}]
        call = {'function': {'name': 'bash', 'arguments': {'command': "printf 'hello\\n'"}}}
        row = encode_action(messages, call, self.tokenizer)
        ids = self.tokenizer.encode(row['rendered_prompt'], add_special_tokens=False)
        self.assertEqual(row['input_ids'][:row['prompt_length']], ids)
        text = self.tokenizer.decode(row['input_ids'][row['prompt_length']:])
        self.assertEqual(parse_required_call(PREFILL + text)['arguments'], call['function']['arguments'])
        self.assertNotIn('<|im_end|>', text)

    def test_future_feedback_and_score_not_in_actor_prefix(self):
        messages = [{'role': 'system', 'content': 'Use bash.'}, {'role': 'user', 'content': 'Fix it.'}]
        call = {'function': {'name': 'bash', 'arguments': {'command': 'git diff --check'}}}
        trajectory = messages + [{'role': 'tool', 'content': 'FUTURE_SCORE_SECRET'}]
        first = encode_action(trajectory[:2], call, self.tokenizer)
        trajectory[2]['content'] = 'A DIFFERENT FINAL PATCH AND GRADE'
        second = encode_action(trajectory[:2], call, self.tokenizer)
        self.assertEqual(first['input_ids'], second['input_ids'])

    def test_actual_recovery_coverage_and_submit_regression(self):
        rows = read(OUT / 'candidates.json')
        repaired = [r for r in rows if r['source'].startswith('recovery_') and r['category'] == 'repo_edit']
        self.assertEqual(len(repaired), 15)
        self.assertEqual(sum(r['old_exposure'] != 'selected' for r in repaired), 13)
        vuls = next(r for r in repaired if r['trajectory_id'] == 't04-b')
        self.assertEqual(vuls['ordinal'], 9)
        # The failing replacement (turn 7), its feedback and the intervening
        # whitespace inspection (turn 8) precede the real correction (turn 9).
        previous = [vuls['causal_messages'][i] for i in vuls['window_message_indices']]
        self.assertTrue(any('target block not found' in m['content'] for m in previous if m['role'] == 'tool'))
        self.assertFalse(any(r['category'] in ('failed_edit_attempt', 'no_op_edit_attempt') for r in rows))
        submit = next(r for r in rows if r['trajectory_id'] == 't04-b' and r['category'] == 'submit')
        self.assertEqual(submit['tool_returncodes'], [-1])
        self.assertTrue(submit['eligible'])

    def test_training_budget_and_complete_targets(self):
        arms = {a: [json.loads(line) for line in (OUT / f'{a}.tokenized.jsonl').read_text().splitlines()] for a in ('A', 'B')}
        self.assertEqual(exposure(arms['A']), exposure(arms['B']))
        for arm, rows in arms.items():
            self.assertEqual(sum(r['loss_tokens'] for r in rows), TOTAL)
            self.assertEqual(len({(r['task_id'], r['command_sha256']) for r in rows}), len(rows))
            for r in rows:
                self.assertLessEqual(len(r['input_ids']), 8192)
                self.assertEqual(r['loss_tokens'], len(r['input_ids']) - r['prompt_length'])
                text = self.tokenizer.decode(r['input_ids'][r['prompt_length']:])
                value = parse_required_call(PREFILL + text)
                self.assertEqual(value['arguments']['command'], r['commands'][r['call_index']])
                self.assertNotIn(r['repository'], read(REPORT / 'freeze.json')['evaluation_repositories'])
                if arm == 'B' and r['trajectory_id'] == 't04-b' and r['category'] == 'repo_edit':
                    prompt = self.tokenizer.decode(r['input_ids'][:r['prompt_length']])
                    self.assertIn('target block not found', prompt)
                    self.assertIn('cat -A', prompt)

    def test_failed_script_and_unexecuted_noncontrol_are_not_labels(self):
        rows = read(OUT / 'candidates.json')
        normal = [r for r in rows if r['trajectory_id'] == 't01-a']
        self.assertFalse(any(r['ordinal'] == 11 for r in normal))
        correction = next(r for r in normal if r['ordinal'] == 12)
        self.assertTrue(correction['corrects_prior_script_failure'])
        a = [json.loads(line) for line in (OUT / 'A.tokenized.jsonl').read_text().splitlines()]
        self.assertTrue(any(r['id'] == correction['id'] for r in a))
        self.assertFalse(any(r['trajectory_id'] == 't04-a' and r['ordinal'] == 12 for r in rows))
        timed = next(r for r in rows if r['trajectory_id'] == 't04-a' and r['ordinal'] == 15)
        self.assertEqual(timed['tool_returncodes'], [-1])
        self.assertTrue(timed['actually_executed'])
        self.assertTrue(all(r['actually_executed'] or r['category'] == 'submit' for r in rows))


if __name__ == '__main__':
    unittest.main()

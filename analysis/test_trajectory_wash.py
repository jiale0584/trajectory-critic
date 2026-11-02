"""Focused contract tests: temporal leakage, unknowns, and atomic selection."""
import copy
import json
import unittest

from analysis.trajectory_wash import normalize, diagnose, select


def action(command, *more):
    return {'role': 'assistant', 'extra': {'actions': [{'command': c} for c in (command, *more)]}}


def result(rc, output='', exception=''):
    return {'role': 'tool', 'content': json.dumps({'returncode': rc, 'output': output, 'exception_info': exception})}


def row(i, score=90, feedback=1, reward=0, repo='r', task='t'):
    return {'id': i, 'cohort': 'history', 'repository': repo, 'task': task,
            'label': {'reward': reward, 'reliable': True},
            'quality': {'score': score, 'feedback_coverage': feedback, 'error_types': []}}


class EvidenceTests(unittest.TestCase):
    def test_model_format_and_tool_failure_separated(self):
        messages = [action('pytest'), result(1, 'FAILED test_x'),
                    {'role': 'user', 'content': 'Tool call error: invalid JSON'}]
        q = diagnose(normalize(messages), grade_available=True)
        self.assertIn('tool_nonzero', q['error_types'])
        self.assertIn('invalid_model_action', q['error_types'])
        self.assertEqual(q['failure_onset']['event'], 0)
        self.assertFalse(q['onset_is_causal'])
        self.assertEqual(q['causal_root_cause'], 'unknown')

    def test_ordinary_test_failure_not_tool_invalidity(self):
        q = diagnose(normalize([action('pytest'), result(1, 'FAILED test_x')]))
        self.assertEqual(q['dimensions']['tool_execution']['score'], 1)
        self.assertEqual(q['dimensions']['test_feedback']['score'], 0)

    def test_inspection_attempt_is_not_recovery(self):
        q = diagnose(normalize([action('pytest'), result(1), action('cat src/a.py'), result(0)]))
        self.assertEqual(q['dimensions']['test_feedback']['score'], .5)
        self.assertIn('unresolved_test_feedback', q['error_types'])
        q = diagnose(normalize([action('pytest'), result(1), action('pytest'), result(0)]))
        self.assertEqual(q['dimensions']['test_feedback']['score'], 1)

    def test_future_feedback_cannot_support_earlier_edit(self):
        messages = [action('sed -i s/a/b/ src/a.py'), result(0), action('cat src/a.py'), result(0)]
        q = diagnose(normalize(messages))
        self.assertFalse(q['action_evidence'][0]['edit_prior_read_supported'])
        messages[-1] = result(1, 'future error')
        self.assertEqual(q['action_evidence'][0], diagnose(normalize(messages))['action_evidence'][0])

    def test_parallel_same_response_read_is_not_prior_evidence(self):
        q = diagnose(normalize([action('cat src/a.py', 'sed -i s/a/b/ src/a.py'), result(0), result(0)]))
        self.assertFalse(q['action_evidence'][1]['edit_prior_read_supported'])
        q = diagnose(normalize([action('cat src/a.py'), result(0), action('sed -i s/a/b/ src/a.py'), result(0)]))
        self.assertTrue(q['action_evidence'][1]['edit_prior_read_supported'])

    def test_missing_prefix_and_no_tests_are_unknown(self):
        q = diagnose(normalize([action('sed -i s/a/b/ src/a.py'), result(0)]), prefix_available=False)
        self.assertIsNone(q['dimensions']['edit_evidence']['score'])
        self.assertIsNone(q['dimensions']['test_feedback']['score'])
        self.assertIsNone(diagnose([], trace_available=False)['score'])

    def test_visible_feedback_only_not_hidden_raw(self):
        messages = [action('cat src/a.py'), {'role': 'user',
            'content': '<returncode>0</returncode><output>visible</output>',
            'extra': {'raw_output': 'hidden FAILED test'}}]
        events = normalize(messages)
        self.assertNotIn('hidden', events[0]['output'])
        self.assertEqual(events[0]['returncode'], 0)

    def test_new_repro_script_is_not_unread_existing_file_edit(self):
        q = diagnose(normalize([action("cat > /tmp/repro.py <<'EOF'\nopen('out.py', 'w')\nEOF"), result(0)]))
        self.assertIsNone(q['dimensions']['edit_evidence']['score'])
        self.assertNotIn('edit_without_prior_read_evidence', q['error_types'])

    def test_retry_inferred_not_causal(self):
        q = diagnose(normalize([action('ls missing'), result(2, 'No such file or directory'),
                                action('ls missing'), result(2)]))
        self.assertIn('repeat_after_nonzero', q['error_types'])
        inferred = [d for d in q['diagnostics'] if d['kind'] == 'possible_feedback_ignored']
        self.assertEqual(inferred[0]['certainty'], 'inferred')

    def test_ungraded_does_not_become_failure_or_zero_quality(self):
        q = diagnose(normalize([action('ls'), result(0)]), grade_available=False)
        self.assertGreater(q['score'], 0)
        self.assertNotIn('reward', q)
        self.assertEqual(q['dimensions']['verifiability']['score'], .5)


class SelectionTests(unittest.TestCase):
    def setUp(self):
        self.rows = [row('a', 90, reward=1), row('b', 40), row('c', 80)]
        self.pairs = [{'state_id': 's', 'chosen': 'a', 'rejected': 'b'}]

    def test_expand_preserves_low_score_negative_with_reason(self):
        selected, pairs, reasons = select(self.rows, self.pairs)
        self.assertEqual({r['id'] for r in selected}, {'a', 'b', 'c'})
        self.assertEqual(len(pairs), 1)
        self.assertEqual(reasons['b'], 'pair_companion_below_threshold')

    def test_drop_has_no_dangling_side(self):
        selected, _, _ = select(self.rows, self.pairs, pair_mode='drop')
        self.assertEqual([r['id'] for r in selected], ['c'])

    def test_hard_filters_cannot_be_rescued(self):
        self.rows[1]['quality']['feedback_coverage'] = 0
        selected, _, _ = select(self.rows, self.pairs)
        self.assertEqual([r['id'] for r in selected], ['c'])

    def test_group_cap_is_strict_and_atomic(self):
        selected, _, _ = select(self.rows, self.pairs, max_per_group=1)
        self.assertEqual([r['id'] for r in selected], ['c'])

    def test_missing_counterpart_fails_closed(self):
        selected, _, _ = select([self.rows[0]], self.pairs)
        self.assertEqual(selected, [])

    def test_outcome_label_permutation_does_not_change_selection(self):
        other = copy.deepcopy(self.rows)
        for r in other:
            r['label']['reward'] = 1-r['label']['reward']
        self.assertEqual([r['id'] for r in select(self.rows, self.pairs)[0]],
                         [r['id'] for r in select(other, self.pairs)[0]])

    def test_error_filter_hard_and_global_limit_atomic(self):
        self.rows[1]['quality']['error_types'] = ['invalid_model_action']
        selected, _, _ = select(self.rows, self.pairs, exclude_errors=['invalid_model_action'])
        self.assertEqual([r['id'] for r in selected], ['c'])
        selected, _, _ = select(self.rows, self.pairs, limit=1)
        self.assertEqual([r['id'] for r in selected], ['c'])


if __name__ == '__main__':
    unittest.main()

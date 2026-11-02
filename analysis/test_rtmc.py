"""MC arithmetic, sparse-state provenance, signatures and outcome leakage tests."""
import unittest

from analysis.rtmc import HistorySignature, action_signature, estimate


def row(episode, action, reward, step=0, state='s', namespace='task-policy', **extra):
    return dict(id=f'{episode}:{step}',episode=episode,step=step,namespace=namespace,
        reward=reward,abstract_state=state,observable_state=state,repository_state=state,
        action_pre=action,action_effect=action+':'+str(reward),context_id=state,budget_id='budget',
        root_seed=int(episode[-1]) if episode[-1].isdigit() else 0, task='t',batch='B-1',
        modified_repository=step>0,action_parsed=True,**extra)


class RtmcTests(unittest.TestCase):
    def test_Q_V_visit_weighting_and_zero_center(self):
        rows=[row('e0','a',0),row('e1','b',1),row('e2','b',1)]
        values,groups=estimate(rows,prior_count=0)
        self.assertAlmostEqual(groups[0]['V'],2/3)
        self.assertEqual(groups[0]['q'],{'a':0.,'b':1.})
        self.assertAlmostEqual(values[0]['A_raw'],-2/3)
        self.assertAlmostEqual(sum(v['A_raw'] for v in values),0)

    def test_singleton_smoothing_V_only_not_new_branch(self):
        rows=[row('e0','a',1,state='one'),row('e1','b',0,state='two')]
        values,groups=estimate(rows,prior_count=2)
        self.assertEqual(values[0]['A_raw'],0)
        self.assertAlmostEqual(values[0]['A_smoothed'],1/3)
        self.assertEqual(values[0]['Q'],1)
        self.assertFalse(values[0]['empirical_action_comparison'])
        self.assertEqual(values[0]['support'],'singleton')

    def test_same_action_varied_returns_has_no_action_credit(self):
        values,groups=estimate([row('e0','a',0),row('e1','a',1)])
        self.assertEqual([v['A_raw'] for v in values],[0,0])
        self.assertEqual(groups[0]['support'],'same_action_repeated')

    def test_revisiting_set_state_not_extra_MC_sample(self):
        rows=[row('e0','a',0),row('e0','b',0,step=1),row('e1','b',1)]
        values,groups=estimate(rows,prior_count=0)
        self.assertEqual(groups[0]['samples'],2)
        self.assertFalse(values[1]['first_visit'])
        self.assertEqual(groups[0]['q'],{'a':0.,'b':1.})

    def test_missing_action_and_missing_reward_are_not_filled(self):
        rows=[row('e0','a',0),row('e0','unseen',0,step=1),row('e1','b',None)]
        values,groups=estimate(rows)
        self.assertIsNone(values[1]['A_raw'])
        self.assertIsNone(values[2]['A_raw'])
        self.assertEqual(groups[0]['samples'],1)

    def test_no_cross_policy_task_pooling(self):
        values,groups=estimate([row('e0','a',0,namespace='policy1'),row('e1','b',1,namespace='policy2')])
        self.assertEqual(len(groups),2)
        self.assertTrue(all(v['A_raw']==0 and v['A_smoothed']==0 for v in values))

    def test_gamma_is_discounted_to_terminal(self):
        rows=[row('e0','a',1),row('e0','a',1,step=1,state='next'),row('e1','b',0)]
        _,groups=estimate(rows,gamma=.5,prior_count=0)
        root=next(g for g in groups if g['state_id']=='s')
        self.assertEqual(root['q']['a'],.5)

    def test_effect_branch_does_not_become_pre_action_evidence(self):
        rows=[row('e0','same',0),row('e1','same',1)]
        _,pre=estimate(rows,'abstract_pre')
        _,effect=estimate(rows,'abstract_effect')
        self.assertFalse(pre[0]['different_action_and_return'])
        self.assertTrue(effect[0]['outcome_only_branching'])
        self.assertEqual(effect[0]['distinct_pre_actions'],1)

    def test_view_equivalence_buckets_and_state_order_invariance(self):
        a=action_signature('cat core.py',0)
        b=action_signature('cd /testbed && nl -ba core.py',0)
        self.assertEqual(a['pre'],b['pre'])
        x=action_signature("sed -n '100,199p' core.py",0)
        y=action_signature("sed -n '110,180p' core.py",0)
        self.assertEqual(x['pre'],y['pre'])
        h1,h2=HistorySignature(),HistorySignature()
        for d in (a,action_signature('cat other.py',0)):h1.add(d)
        for d in (action_signature('cat other.py',0),a):h2.add(d)
        self.assertEqual(h1.text(),h2.text())

    def test_edit_hash_uses_old_new_not_filename(self):
        a=action_signature("python -c \"from pathlib import Path;p=Path('core.py');s=p.read_text();p.write_text(s.replace('old','new'))\"",0)
        b=action_signature("python -c \"from pathlib import Path;p=Path('core.py');s=p.read_text();p.write_text(s.replace('old','different'))\"",0)
        self.assertEqual(a['category'],'modify')
        self.assertNotEqual(a['pre'],b['pre'])
        self.assertEqual(len(a['edits'][0]['short']),4)

    def test_current_feedback_never_in_pre_action_signature(self):
        a=action_signature('python -m unittest test_core',0)
        b=action_signature('python -m unittest test_core',1)
        self.assertEqual(a['pre'],b['pre'])
        self.assertNotEqual(a['effect'],b['effect'])
        h=HistorySignature();before=h.text();h.add(a)
        self.assertNotEqual(before,h.text())

    def test_unknown_commands_preserve_identity(self):
        a=action_signature('custom --target core.py --mode a',0)
        b=action_signature('custom --target core.py --mode b',0)
        self.assertFalse(a['recognized'])
        self.assertNotEqual(a['pre'],b['pre'])

    def test_equal_files_but_context_budget_differences_are_not_strict(self):
        rows=[row('e0','a',0),row('e1','b',1)]
        rows[1]['observable_state']='different_prompt_budget'
        values,groups=estimate(rows)
        self.assertTrue(values[0]['empirical_action_comparison'])
        self.assertFalse(values[0]['strict_observable_comparison'])
        self.assertEqual(groups[0]['match_tier'],'abstract_same_repository')

    def test_optional_normalization_is_not_mean_centering(self):
        rows=[row('e0','a',1,state='one'),row('e1','b',0,state='two')]
        values,_=estimate(rows,normalize=True)
        self.assertAlmostEqual(values[0]['A_normalized'],1)
        self.assertAlmostEqual(values[1]['A_normalized'],-1)

    def test_later_revisit_does_not_inherit_strict_certification(self):
        rows=[row('e0','a',0),row('e1','b',1),row('e0','a',0,step=1)]
        rows[2]['observable_state']='different_later_context'
        values,_=estimate(rows)
        self.assertTrue(values[0]['strict_observable_comparison'])
        self.assertFalse(values[2]['strict_observable_comparison'])


if __name__=='__main__':
    unittest.main()

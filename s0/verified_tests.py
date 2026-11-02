"""Native controlled-resume contracts and real local no-API acceptance."""
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile
import unittest
import importlib.util
from unittest.mock import patch

from s0.contract import ROOT, WORK, Checkpoint, action_from_commands, closed_boundary, digest, file_sha, repo_snapshot, restore_local, write_new
from s0.verified_continuation import BUDGET, continue_agent, native_action, new_output, summarize


class NativeControlTests(unittest.TestCase):
    def test_native_null_tool_calls_boundary(self):
        closed_boundary([{'role':'user','content':'task'},
            {'role':'assistant','content':'```bash\ntrue\n```','tool_calls':None},
            {'role':'user','content':'<returncode>0</returncode>'}])

    def test_native_treatment_preserves_command_without_fabricated_generation(self):
        action=action_from_commands(['python -c "print(1)"'])
        message=native_action(action)
        self.assertNotIn('tool_calls',message)
        self.assertEqual(message['extra']['actions'][0]['command'],action.executable[0]['arguments']['command'])
        self.assertEqual(message['extra']['origin'],'controlled_first_action')

    def test_missing_returns_not_zero_and_single_sample_variance_unknown(self):
        plan={'states':[{'id':'s','critic_split':'train','candidates':[{'id':'A'},{'id':'B'}]}]}
        rows=[dict(state_id='s',action_id='A',status='scored',reward=1),
              dict(state_id='s',action_id='B',status='unscored_execution_or_infrastructure',reward=None)]
        g=summarize(plan,rows)['groups'][0]
        self.assertEqual(g['actions']['A']['Q_mean'],1)
        self.assertIsNone(g['actions']['A']['sample_variance'])
        self.assertIsNone(g['actions']['B']['Q_mean'])
        self.assertIsNone(g['observed_B_minus_A'])

    @unittest.skipUnless(importlib.util.find_spec('minisweagent'),'use the existing .venv-verified for native model adapter')
    def test_existing_model_adapter_preserves_turn_and_new_log_root_without_http(self):
        from training import verified_swebench as native
        class Response:
            status_code=200
            def __init__(self,data):self.data=data
            def json(self):return self.data
            def raise_for_status(self):pass
        responses=[Response({'count':2,'tokens':[1,2]}),Response({'id':'local-no-api',
            'object':'chat.completion','created':0,'model':'frozen-policy',
            'choices':[{'index':0,'finish_reason':'stop','message':{'role':'assistant','content':'```bash\ntrue\n```'}}],
            'usage':{'prompt_tokens':2,'completion_tokens':3,'total_tokens':5}})]
        with tempfile.TemporaryDirectory(dir='/var/folders/46/rsj4fdps52l75hmd60hqdmbc0000gn/T/opencode') as tmp:
            root=Path(tmp);directory=root/'attempt';directory.mkdir()
            config={'model_name':'hosted_vllm/offline','model_kwargs':{},'cost_tracking':'ignore_errors',
                    'action_regex':r'```bash\s*\n(.*?)\n```'}
            with patch.object(native,'RUN',root),patch.object(native,'event',lambda *a,**k:None),patch('requests.post',side_effect=responses) as http:
                model=native.make_model(config,directory,'http://unused.local',123,policy_model='frozen-policy')
                model.turn=17
                message=model.query([{'role':'user','content':'preserved prefix'}])
                self.assertEqual(message['extra']['actions'],[{'command':'true'}])
                self.assertEqual(model.turn,18)
                self.assertEqual(http.call_args_list[1].kwargs['json']['model'],'frozen-policy')
                self.assertEqual(http.call_args_list[1].kwargs['json']['messages'],[{'role':'user','content':'preserved prefix'}])
                self.assertTrue((directory/'generations.jsonl').exists())


def local_acceptance(output):
    """Real Git restore + native first action + existing ARE resume + pristine grade.

    The deliberately constructed A/B outcomes are NOT 4B research observations.
    """
    os.environ.setdefault('LITELLM_LOCAL_MODEL_COST_MAP','true')
    from s0.contract import are_modules
    checkpoint,_=are_modules()
    from adaptive_rollout.checkpoint_agent import CheckpointAgent
    from minisweagent.agents.default import DefaultAgent
    from minisweagent.environments.local import LocalEnvironment
    from training.test_in_loop_acceptance import ScriptedActor, BAD, GOOD, TEST, write_command
    out=new_output(output)
    WORK.mkdir(parents=True,exist_ok=True)
    results=[];prefixes=set();snapshots=set();workspaces=[]
    budget=dict(BUDGET,decision_slots=3,model_calls=2,tool_calls=3,wall_seconds=15,tool_timeout=3)
    with tempfile.TemporaryDirectory(prefix='verified-control-',dir=WORK) as tmp:
        root=Path(tmp);base=root/'base'
        subprocess.run(['git','clone','--shared','-q',str(ROOT),str(base)],check=True,capture_output=True)
        (base/'calc.py').write_text(BAD);(base/'test_calc.py').write_text(TEST)
        prefix_model=ScriptedActor([shlex.quote(sys.executable)+' -B -m unittest test_calc -v'])
        initial=DefaultAgent(prefix_model,LocalEnvironment(cwd=str(base)),system_template='Local controlled fixture.',
            instance_template='{{task}}',cost_limit=0,step_limit=4)
        initial.messages=[{'role':'system','content':'Local controlled fixture.'},{'role':'user','content':'Fix calc.add.'}]
        initial.step()
        self_feedback=initial.messages[-1]['content']
        assert '-1 != 5' in self_feedback
        cpdir=out/'fixture-checkpoint'
        checkpoint.create_checkpoint(cpdir,agent_state=initial.serialize(),step=initial.n_calls,
            task_id='local-controlled-fixture',run_id='prefix',repo_root=base)
        cp=Checkpoint.load(cpdir,expected_manifest_sha=file_sha(cpdir/'manifest.json'),expected_task='local-controlled-fixture')
        treatments={'A':action_from_commands([write_command(GOOD)]),
                    'B':action_from_commands([write_command('def add(a, b):\n    return a * b\n')])}
        plan={'states':[{'id':'fixture','critic_split':'acceptance_only','candidates':[{'id':'A'},{'id':'B'}]}]}
        for repeat,order in ((1,('A','B')),(2,('B','A'))):
            for aid in order:
                attempt=f'{aid}-r{repeat}';directory=out/attempt;directory.mkdir()
                restored=restore_local(cp,base,root/attempt)
                assert repo_snapshot(restored.path)==restored.initial_snapshot
                snapshots.add(restored.initial_snapshot);workspaces.append(restored.path)
                model=ScriptedActor(['cat calc.py','echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT'])
                agent=CheckpointAgent(model,LocalEnvironment(cwd=str(restored.path)),system_template='Unused restored template.',
                    instance_template='{{task}}',mode='yolo',confirm_exit=False,cost_limit=0,checkpoint_every=0,
                    output_path=directory/'trajectory.json')
                proof=continue_agent(agent,cp,treatments[aid],budget,directory)
                prefixes.add(proof['prefix_hash'])
                assert agent.messages[:len(cp.agent['messages'])]==cp.agent['messages']
                assert proof['injected_model_calls']==0 and proof['agent_counter_delta']==2
                assert model.decisions[0]['command']=='cat calc.py'
                assert len(proof['first_action_feedback'])==1
                # The same native executable is real shell input; no model API.
                patch=agent.env.execute({'command':'git add -N -- . && git diff --binary HEAD'})['output']
                (directory/'terminal.patch').write_text(patch)
                pristine=root/(attempt+'-verifier')
                subprocess.run(['git','clone','--shared','-q',str(ROOT),str(pristine)],check=True,capture_output=True)
                applied=subprocess.run(['git','apply','-'],input=patch,text=True,cwd=pristine,capture_output=True)
                assert applied.returncode==0,applied.stderr
                # Independent tests are outside the actor worktree and never
                # inserted into its context. Public test edits cannot change them.
                code='''import unittest
from calc import add
class IndependentControlledCase(unittest.TestCase):
 def test_private_sum(self):
  self.assertEqual(add(2,3),5)
  self.assertEqual(add(1,2),3)
unittest.main()
'''
                grade=subprocess.run([sys.executable,'-B','-c',code],cwd=pristine,capture_output=True,text=True,timeout=3)
                text=grade.stdout+grade.stderr
                valid=grade.returncode==0 or 'FAIL: test_private_sum' in text
                reward=int(grade.returncode==0) if valid else None
                evaluation=dict(valid=valid,reward=reward,returncode=grade.returncode,output=text,
                    grading_source='independent local unittest after canonical patch replay',synthetic=True)
                write_new(directory/'evaluation.json',evaluation)
                assert reward==(1 if aid=='A' else 0)
                assert 'IndependentControlledCase' not in json.dumps(agent.messages)
                # Exclusive injection admission refuses a replay before dispatch.
                try:continue_agent(agent,cp,treatments[aid],budget,directory)
                except FileExistsError:pass
                else:raise AssertionError('Duplicate first action was replayed')
                row=dict(id=attempt,state_id='fixture',action_id=aid,repeat=repeat,status='scored',reward=reward,
                    synthetic=True,real_model_api_calls=0,deterministic_suffix_queries=2,
                    checkpoint_fingerprint=cp.fingerprint,prefix_hash=proof['prefix_hash'],
                    initial_repository=restored.initial_snapshot,budget=budget,
                    evaluation_sha256=file_sha(directory/'evaluation.json'),executable_hash=treatments[aid].executable_hash)
                write_new(directory/'result.json',row);write_new(directory/'decisions.json',model.decisions)
                results.append(row)
        assert len(prefixes)==len(snapshots)==1
        assert len(set(workspaces))==4
        assert (base/'calc.py').read_text()==BAD
        assert all((w/'calc.py').read_text()==(GOOD if r['action_id']=='A' else 'def add(a, b):\n    return a * b\n') for w,r in zip(workspaces,results))
    result=dict(passed=True,synthetic=True,real_model_api_calls=0,paid_resources_used=False,
        restored_branches=4,forced_actions_executed=4,independent_valid_grades=4,
        distinct_initial_repository_states=len(snapshots),distinct_prefixes=len(prefixes),
        state_isolation=True,duplicate_injection_refused=True,
        source_checkpoint_manifest_sha256=cp.manifest_sha,statistics=summarize(plan,results),
        labels_are_not_real_model_action_values=True)
    write_new(out/'summary.json',result)
    print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__=='__main__':unittest.main()

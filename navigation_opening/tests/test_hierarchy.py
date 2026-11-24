import json
import unittest
import numpy as np
from navigation_opening.hierarchy.contracts import Mission,Node,Choice
from navigation_opening.hierarchy.observations import CAMERAS,JOINTS
from navigation_opening.hierarchy.planners import FixedPlanner,JsonPlanner
from navigation_opening.hierarchy.runtime import run,Limits
from navigation_opening.sequences.core import Step,Check


def observation():
    return dict({key:np.zeros((2,3,3),dtype=np.uint8) for key in CAMERAS},
        qpos={**{key:np.zeros(1) for key in JOINTS},'base':np.array([999.])},
        door_state='hidden',object_poses='hidden',reference_pose='hidden')


class Task:
    def __init__(self):self.done=set();self.actions=[];self.obs=observation();self.terminated=False
    def step(self,command):
        self.actions.append(command);self.done.add(command['kind'])
        return [self.obs],0.,[self.terminated],[False],{}
    def reset(self):raise AssertionError('No environment reset is allowed')


def registry(task,stuck=()):
    class Controller:
        def __init__(self,step):self.step=step
        def activate(self):task.done.discard(self.step.kind)
        def check(self):
            done=self.step.kind in task.done and self.step.kind not in stuck
            return Check(done,done)
        def action(self,obs):return {'kind':self.step.kind}
    return {key:Controller for key in ('navigate','align','open')}


def mission():
    return Mission.sequence('Navigate and open','door_a',[
        Step('nav','navigate',3,{'private_pose':[999.]}),Step('align','align',2),Step('open','open',3)])


class HierarchyTests(unittest.TestCase):
    def test_json_high_level_executes_three_low_level_skills_without_reset_or_private_inputs(self):
        task=Task();seen=[]
        def generate(context,frames):
            seen.append((context,frames))
            self.assertNotIn('private_pose',json.dumps(context))
            for frame in frames:
                self.assertLessEqual(frame['action_count'],len(task.actions))
                self.assertEqual(set(frame),{'action_count','cameras','joints'})
                self.assertNotIn('base',frame['joints'])
            frames[-1]['joints']['left_arm'][0]=123.
            return json.dumps({'step_id':context['available_steps'][0],'target':context['target']})
        result,_=run(task,task.obs,mission(),JsonPlanner(generate),registry(task))
        self.assertTrue(result['success']);self.assertEqual(result['actions'],3)
        self.assertEqual([a['kind'] for a in task.actions],['navigate','align','open'])
        self.assertEqual(result['decisions'],4)
        self.assertEqual(task.obs['qpos']['left_arm'][0],0.)
        self.assertFalse(result['privileged_parameters_in_model_inputs'])

    def test_invalid_switch_target_or_early_finish_causes_no_motor_actions(self):
        for choice in (Choice('open','door_a'),Choice('nav','door_b'),Choice('finish','door_a')):
            class Invalid(FixedPlanner):
                def choose(self,*args):return choice
            task=Task();result,_=run(task,task.obs,mission(),Invalid(),registry(task))
            self.assertEqual(result['status'],'error');self.assertEqual(task.actions,[])

    def test_failed_alignment_cannot_be_bypassed_and_is_not_a_success(self):
        task=Task();result,_=run(task,task.obs,mission(),FixedPlanner(),registry(task,stuck={'align'}))
        self.assertFalse(result['success']);self.assertEqual(result['actions'],3)
        self.assertNotIn('open',[a['kind'] for a in task.actions])
        self.assertEqual(result['status'],'stopped')

    def test_native_termination_and_action_budget_never_allow_extra_actions(self):
        task=Task();task.terminated=True
        result,_=run(task,task.obs,mission(),FixedPlanner(),registry(task))
        self.assertEqual(result['reason'],'native_task_terminated');self.assertEqual(len(task.actions),1)
        task=Task();result,_=run(task,task.obs,mission(),FixedPlanner(),registry(task),limits=Limits(total_actions=1))
        self.assertEqual(result['reason'],'action_budget_exhausted');self.assertEqual(len(task.actions),1)

    def test_step_graph_supports_another_navigation_and_rejects_cycles_or_missing_skills(self):
        with self.assertRaises(ValueError):
            Mission('go','door_a',(Node(Step('a','navigate',2),('a',)),))
        task=Task()
        with self.assertRaises(ValueError):
            run(task,task.obs,mission(),FixedPlanner(),{})
        extended=Mission.sequence('open and return','door_a',[
            Step('nav','navigate',3),Step('open','open',3),Step('return','navigate',3)])
        result,_=run(task,task.obs,extended,FixedPlanner(),registry(task))
        self.assertEqual([s['step_id'] for s in result['steps']],['nav','open','return'])
        self.assertTrue(result['success'])
        self.assertEqual([a['kind'] for a in task.actions],['navigate','open','navigate'])

    def test_bad_provider_output_and_provider_failure_do_not_turn_into_success(self):
        for text in ('{"step_id":"nav","target":"door_a","qpos":[0]}','not json'):
            task=Task()
            with self.assertRaises(ValueError):
                run(task,task.obs,mission(),JsonPlanner(lambda *args:text),registry(task))
            self.assertEqual(task.actions,[])


class BranchingTargetTests(unittest.TestCase):
    def test_model_can_choose_between_available_targets_and_controller_gets_that_target(self):
        task=Task()
        graph=Mission('Visit two targets','mission',(
            Node(Step('first','navigate',3),target='door_a'),
            Node(Step('second','navigate',3),target='door_b')))
        def generate(context,frames):
            key='second' if 'second' in context['available_steps'] else context['available_steps'][0]
            target=next((step['target'] for step in context['steps'] if step['step_id']==key),'mission')
            return json.dumps(dict(step_id=key,target=target))
        class Controller:
            def __init__(self,spec):self.spec=spec
            def activate(self):task.done.discard(self.spec.id)
            def check(self):
                done=self.spec.id in task.done
                return Check(done,done)
            def action(self,obs):
                return dict(kind=self.spec.kind,target=self.spec.parameters['target_id'],step_id=self.spec.id)
        original_step=task.step
        def step(command):
            value=original_step(command);task.done.add(command['step_id']);return value
        task.step=step
        result,_=run(task,task.obs,graph,JsonPlanner(generate),{'navigate':Controller})
        self.assertTrue(result['success'])
        self.assertEqual([a['target'] for a in task.actions],['door_b','door_a'])

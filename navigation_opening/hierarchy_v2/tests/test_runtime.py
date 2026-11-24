from dataclasses import replace
from types import SimpleNamespace as NS
import unittest
import numpy as np
from navigation_opening.hierarchy_v2.backend import ScriptedSupervisor
from navigation_opening.hierarchy_v2.contracts import Goal,Limits,StepResult
from navigation_opening.hierarchy_v2.evaluation import score
from navigation_opening.hierarchy_v2.observations import CAMERAS,JOINTS
from navigation_opening.hierarchy_v2.runtime import run


def observation():
    value={name:np.zeros((4,6,3),dtype=np.uint8) for name in CAMERAS}
    value['qpos']={name:np.zeros(1) for name in JOINTS}
    value['qpos']['base']=np.array([123.,456.,2.])
    value.update(arrived=True,task_success=True,reward=100.,correct_next_skill='SECRET')
    return value


def fixture(commands,limits=Limits(),safety_abort=None,opening_success=True):
    state=NS(actions=[],activated=[],cancelled=[],arrived=False,success=False)
    class ActionOnly:
        def __init__(self,name):self.name=name
        def activate(self):state.activated.append(self.name)
        def action(self,obs):return {'fixture':self.name}
        def cancel(self):state.cancelled.append(self.name)
        def check(self):raise AssertionError('Controller done checks are forbidden')
    def advance(action,skill):
        state.actions.append(skill)
        state.arrived=True  # Early native arrival is deliberately ignored.
        if skill=='open':state.success=opening_success
        return StepResult(observation())
    model=ScriptedSupervisor(commands)
    result=run(Goal('Navigate and open','The specified door'),observation(),model,
        {n:lambda n=n:ActionOnly(n) for n in ('navigate','open')},advance,
        limits=limits,safety_abort=safety_abort)
    return result,model,state


class PeriodicRuntimeTests(unittest.TestCase):
    def test_model_controls_both_handoffs_despite_early_controller_success(self):
        result,model,state=fixture(['navigate','continue','open','continue','finish'])
        self.assertEqual(result['status'],'claimed_complete')
        self.assertEqual([p['action_count'] for p in model.packets],[0,5,10,15,20])
        self.assertEqual(result['skill_actions'],{'navigate':10,'open':10})
        self.assertEqual(state.activated,['navigate','open'])
        self.assertEqual(state.cancelled,['navigate','open'])
        self.assertTrue(state.arrived);self.assertTrue(state.success)
        self.assertFalse(result['executor_completion_flags_used'])
        self.assertFalse(result['ground_truth_completion_used'])
        self.assertNotIn('arrived',model.packets[-1]);self.assertNotIn('task_success',model.packets[-1])

    def test_false_finish_is_preserved_and_only_posthoc_scoring_rejects_success(self):
        result,_,state=fixture(['navigate','open','finish'],opening_success=False)
        self.assertEqual(result['status'],'claimed_complete')
        self.assertEqual(len(state.actions),10)
        evaluation=score(result,state.success,.1)
        self.assertTrue(evaluation['false_finish'])
        self.assertFalse(evaluation['end_to_end_success'])
        self.assertTrue(result['model_claimed_complete'])

    def test_never_auto_finishes_or_switches_when_model_keeps_navigating(self):
        limits=replace(Limits(),total_actions=7,navigation_actions=100)
        result,model,state=fixture(['navigate','continue','continue'],limits)
        self.assertEqual(result['reason'],'action_budget_exhausted')
        self.assertEqual([p['action_count'] for p in model.packets],[0,5,7])
        self.assertEqual(result['skill_actions']['open'],0)
        self.assertFalse(result['model_claimed_complete'])
        self.assertEqual(state.cancelled,['navigate'])

    def test_finish_can_be_claimed_at_the_last_allowed_observation(self):
        limits=replace(Limits(),total_actions=10,navigation_actions=5,opening_actions=5)
        result,model,_=fixture(['navigate','open','finish'],limits)
        self.assertEqual(result['status'],'claimed_complete')
        self.assertEqual(result['actions'],10)
        self.assertEqual(model.packets[-1]['action_count'],10)

    def test_phase_budget_abort_does_not_automatically_start_opening(self):
        limits=replace(Limits(),navigation_actions=5)
        result,_,_=fixture(['navigate','continue'],limits)
        self.assertEqual(result['reason'],'navigate_action_budget_exhausted')
        self.assertEqual(result['skill_actions']['open'],0)

    def test_bad_order_is_a_failure_not_replaced_by_the_correct_command(self):
        result,_,state=fixture(['open'])
        self.assertEqual(result['status'],'invalid_decision')
        self.assertEqual(state.actions,[])
        result,_,_=fixture(['finish'])
        self.assertEqual(result['reason'],'finish_without_opening_execution')

    def test_repeated_same_skill_does_not_reset_the_executor_or_action_buffer(self):
        result,_,state=fixture(['navigate','navigate','open','open','finish'])
        self.assertEqual(result['actions'],20)
        self.assertEqual(state.activated,['navigate','open'])
        self.assertEqual(state.cancelled,['navigate','open'])

    def test_safety_can_only_abort_and_never_select_the_next_phase(self):
        result,_,state=fixture(['navigate'],safety_abort=lambda:True)
        self.assertEqual(result['status'],'aborted')
        self.assertEqual(result['reason'],'safety_watchdog_abort')
        self.assertEqual(state.actions,[])
        self.assertEqual(state.cancelled,['navigate'])

    def test_native_termination_is_not_interpreted_as_task_success(self):
        class Executor:
            def activate(self):pass
            def action(self,obs):return {'base':[0,0,0]}
            def cancel(self):pass
        result=run(Goal('Navigate and open','Door'),observation(),ScriptedSupervisor(['navigate']),
            {n:Executor for n in ('navigate','open')},lambda *args:StepResult(observation(),terminated=True))
        self.assertEqual(result['status'],'aborted')
        self.assertFalse(result['model_claimed_complete'])

    def test_model_error_cancels_pending_actions(self):
        result,_,state=fixture(['navigate','not_a_command'])
        self.assertEqual(result['status'],'error')
        self.assertEqual(len(state.actions),5)
        self.assertEqual(state.cancelled,['navigate'])

    def test_return_to_navigation_is_explicitly_unsupported_without_recovery_skill(self):
        result,_,state=fixture(['navigate','open','navigate'])
        self.assertEqual(result['reason'],'recovery_skill_not_implemented')
        self.assertEqual(state.activated,['navigate','open'])

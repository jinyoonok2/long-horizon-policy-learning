from contextlib import ExitStack
from pathlib import Path
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch
import numpy as np

from navigation_opening.hierarchy_v2.backend import ScriptedSupervisor
from navigation_opening.hierarchy_v2.contracts import Limits
from navigation_opening.hierarchy_v2.native_runner import run_native
from navigation_opening.hierarchy_v2.adapters import OpeningActions,NavigationActions
from .test_runtime import observation


class NativeBindingTests(unittest.TestCase):
    def test_semantic_scoring_occurs_only_after_model_finishes_and_no_handoff_reset(self):
        state=NS(actions=0,open_actions=0,scored=[],cancelled=[],closed=0)
        model=ScriptedSupervisor(['navigate','continue','open','continue','finish'])
        class Task:
            config=NS(terminate_upon_success=False)
            env=NS(check_robot_collision_in_current_pose=lambda:False)
            def step(self,action):
                state.actions+=1;state.open_actions+=action['skill']=='open'
                # Privileged info/reward must never enter the supervisor prompt.
                return [observation()],999.,[False],[False],{'success':'SECRET_ORACLE'}
            def reset(self):raise AssertionError('No native reset at skill switch')
            def judge_success(self):
                self.assert_finished()
                state.scored.append(('success',state.actions))
                return state.open_actions>=5
            def get_door_open_percentage(self):
                self.assert_finished();state.scored.append(('fraction',state.actions));return .8
            def assert_finished(self):
                if len(model.packets)!=5:raise AssertionError('Oracle read during model control')
        class Actions:
            def __init__(self,skill):self.skill=skill
            def activate(self):pass
            def action(self,obs):return {'skill':self.skill}
            def cancel(self):state.cancelled.append(self.skill)
            def check(self):raise AssertionError('No executor completion gating')
        task=Task()
        factories={n:lambda n=n:Actions(n) for n in ('navigate','open')}
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);case_path=root/'case.json';case_path.write_text('{}')
            checkpoint=root/'checkpoint';checkpoint.mkdir();(checkpoint/'model.pt').write_bytes(b'fixture')
            case=dict(seed=42,target='SECRET_BODY_ID',instruction='Navigate and open',
                upstream=dict(molmobot_commit='revision',molmospaces_commit='revision'))
            sampler=NS(close=lambda:setattr(state,'closed',state.closed+1))
            with ExitStack() as stack:
                module='navigation_opening.hierarchy_v2.native_runner.'
                stack.enter_context(patch(module+'load',return_value=(case,root/'episode.json')))
                stack.enter_context(patch(module+'subprocess.check_output',return_value='revision'))
                stack.enter_context(patch(module+'select_allocated_egl_device',return_value={'fixture':True}))
                stack.enter_context(patch(module+'load_native_task',return_value=(sampler,task,observation())))
                stack.enter_context(patch(module+'native_factories',return_value=factories))
                stack.enter_context(patch(module+'nonmutating',side_effect=lambda task,callback:callback()))
                result=run_native(case_path,checkpoint,root/'output',model,target_description='The wooden door',record=False)
            self.assertTrue(result['evaluation']['end_to_end_success'])
            self.assertEqual(state.scored,[('success',20),('fraction',20)])
            self.assertEqual(state.closed,1)
            self.assertEqual(state.cancelled,['navigate','open'])
            self.assertEqual([x['action_count'] for x in model.packets],[0,5,10,15,20])
            self.assertTrue(all('SECRET' not in str(packet) for packet in model.packets))

    def test_opening_adapter_has_no_arrival_guard_and_discards_buffer_on_cancel(self):
        events=[]
        class Policy:
            def reset(self):events.append('buffer_reset')
        executor=NS(policy=Policy(),activate=lambda target:events.append(('activate',target)),
                    action=lambda observation:{'arm':[1.]})
        with patch('navigation_opening.hierarchy_v2.adapters.MolmoBotExecutor',return_value=executor):
            adapter=OpeningActions(object(),'door','checkpoint',42)
            adapter.activate();self.assertEqual(adapter.action({}),{'arm':[1.]});adapter.cancel()
        self.assertEqual(events,[('activate','door'),'buffer_reset'])

    def test_navigation_adapter_does_not_expose_follower_completion(self):
        current=np.array([0.,0.,0.])
        fake=NS(path=np.array([[0,0],[1,0]]),activate=lambda target:None,
                action=lambda observation:{'base':np.array([0.,0.,0.])})
        with patch('navigation_opening.hierarchy_v2.adapters.AStarExecutor',return_value=fake):
            adapter=NavigationActions(object(),'door',[1,0,0])
            adapter.activate();self.assertEqual(set(adapter.action({})),{'base'})
            self.assertFalse(hasattr(adapter,'check'))
            adapter.cancel();self.assertIsNone(fake.path)

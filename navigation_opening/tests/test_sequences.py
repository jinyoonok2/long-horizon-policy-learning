import unittest
import tempfile
import json
from pathlib import Path
from types import SimpleNamespace as NS
import numpy as np
from unittest.mock import patch

from navigation_opening.sequences.core import Step,Check,run_sequence
from navigation_opening.sequences.source import command_frames
from navigation_opening.sequences.controls import absolute_base_target
from navigation_opening.sequences.pilot import select,excluded_cases
from navigation_opening.sequences.skills import Align,Navigate


class Task:
    def __init__(self):self.position=0.;self.open=False;self.actions=[]
    def step(self,command):
        self.actions.append(command)
        if 'move' in command:self.position=command['move']
        if 'open' in command:self.open=True
        return [{'position':self.position}],0.,[False],[False],{}
    def reset(self):raise AssertionError('A sequence must not reset the environment')


class SequenceTests(unittest.TestCase):
    def test_exclusion_retest_keeps_sources_and_seeds_and_removes_cached_routes(self):
        with tempfile.TemporaryDirectory() as directory:
            cases=[]
            for i,state in enumerate(('complete','no_valid_navigation_start','execution_error','no_valid_navigation_start')):
                case=dict(case_id=f'train_{i:03d}',index=i,seed=42,source={'house':i},baseline_inputs={'directory':'old'})
                cases.append(case)
                folder=Path(directory)/'episodes'/case['case_id'];(folder/'inputs').mkdir(parents=True)
                (folder/'status.json').write_text(json.dumps({'state':state}))
                (folder/'inputs/candidate_audit.json').write_text(json.dumps({'state':'no_valid_start'}))
            selected=excluded_cases({'cases':cases},directory)
            self.assertEqual([c['case_id'] for c in selected],['train_001','train_003'])
            self.assertEqual([c['previous_index'] for c in selected],[1,3])
            self.assertEqual([c['index'] for c in selected],[0,1])
            self.assertTrue(all(c['seed']==42 and 'baseline_inputs' not in c for c in selected))
            self.assertTrue(all(c['previous_audit_sha256'] for c in selected))
            self.assertTrue(all('baseline_inputs' in c for c in cases))

    def test_opening_can_be_followed_by_navigation_without_ending_mission_early(self):
        task=Task()
        class Move:
            def __init__(self,spec):self.goal=spec.parameters['goal']
            def activate(self):pass
            def check(self):return Check(task.position==self.goal,task.position==self.goal)
            def action(self,observation):return {'move':self.goal}
        class Open:
            def activate(self):pass
            def check(self):return Check(task.open,task.open)
            def action(self,observation):return {'open':True}
        steps=[Step('approach','navigate',3,dict(goal=1.)),Step('open','replay_opening',3),Step('return','navigate',3,dict(goal=0.))]
        transitions=[]
        result,_=run_sequence(task,{},steps,{'navigate':Move,'replay_opening':lambda s:Open()},
            on_transition=lambda action,spec,*args:transitions.append(spec.id))
        self.assertTrue(result['success'])
        self.assertEqual(task.position,0.)
        self.assertEqual(transitions,['approach','open','return'])
        self.assertEqual(result['actions'],3)

    def test_failed_alignment_blocks_replay_and_is_not_counted_as_success(self):
        task=Task()
        class Stuck:
            def activate(self):pass
            def check(self):return Check()
            def action(self,observation):return {}
        def forbidden(spec):raise AssertionError('Replay cannot start after failed alignment')
        result,_=run_sequence(task,{},[Step('align','align',2),Step('open','replay_opening',2)],
            {'align':lambda s:Stuck(),'replay_opening':forbidden})
        self.assertFalse(result['success'])
        self.assertEqual(result['steps'][0]['reason'],'action_budget_exhausted')
        self.assertEqual(result['actions'],2)

    def test_validation_prevents_unknown_or_duplicate_steps_before_physics(self):
        task=Task()
        with self.assertRaises(ValueError):run_sequence(task,{},[Step('a','missing',1)],{})
        with self.assertRaises(ValueError):run_sequence(task,{},[Step('a','x',1),Step('a','x',1)],{})
        self.assertFalse(task.actions)

    def test_source_padding_is_skipped_without_shifting_commands_or_compressing_idle_frames(self):
        commands=[{}, {'base':[1.,2.,0.]}, {}, {'left_gripper':[-100.]}, {'done':True}]
        result=command_frames(commands)
        self.assertEqual([frame for frame,command in result],[1,2,3])
        self.assertEqual(result[1][1],{})
        with self.assertRaises(ValueError):command_frames([{'base':[0.,0.,0.]}])
        with self.assertRaises(ValueError):command_frames([{}, {'base':[float('nan')]}])

    def test_absolute_navigation_is_bounded_and_wraps_heading_targets(self):
        target=absolute_base_target([1.,2.,0.],[2.,2.,1.])
        np.testing.assert_allclose(target,[1.05,2.,.1])
        wrapped=absolute_base_target([0.,0.,3.13],[0.,0.,-3.13])
        self.assertAlmostEqual(wrapped[2],-3.13)

    def test_source_selection_is_fixed_train_only_and_does_not_use_pose_labels(self):
        rows=[dict(source_split='train',valid_trajectory_mask=True,recorded_success=True,
            house=i,task_description=('Push' if i<8 else 'Pull')+' the door open',pose_eligible=False) for i in range(16)]
        rows.insert(0,dict(rows[0],source_split='val',house=90))
        chosen=select(rows)
        self.assertEqual(len(chosen),10)
        self.assertEqual(len({r['house'] for r in chosen}),10)
        self.assertTrue(all(r['source_split']=='train' for r in chosen))
        self.assertEqual(sum(r['task_description'].startswith('Push') for r in chosen),5)

    def test_door_motion_or_navigation_contact_blocks_a_handoff(self):
        task=NS(env=NS(check_robot_collision_in_current_pose=lambda:False),get_door_open_percentage=lambda:.1)
        align=Align(task,Step('align','align',5,dict(goal=[0.,0.,0.])),{},door_fraction=0.)
        align.activate()
        with patch('navigation_opening.sequences.skills.alignment',return_value=(True,{})):
            result=align.check()
        self.assertTrue(result.done)
        self.assertFalse(result.success)
        self.assertEqual(result.reason,'door_state_changed_before_replay')
        task.env.check_robot_collision_in_current_pose=lambda:True
        nav=Navigate(task,Step('move','navigate',5,dict(goal=[1.,0.,0.])))
        with patch('navigation_opening.sequences.skills.base_xyyaw',return_value=np.zeros(3)):
            result=nav.check()
        self.assertTrue(result.done)
        self.assertFalse(result.success)
        self.assertEqual(result.reason,'robot_environment_contact_during_navigation')


if __name__=='__main__':unittest.main()

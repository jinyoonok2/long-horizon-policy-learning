from types import SimpleNamespace as NS
import unittest

import numpy as np

from navigation_opening.sequences.core import Step,run_sequence
from navigation_opening.sequences.skills import ReplayOpening


class LaggingDoor:
    def __init__(self,success_after):
        self.commands=[];self.success_after=success_after
        self.env=NS(robots=[NS(controllers={'base':None})])
    def judge_success(self):return len(self.commands)>=self.success_after
    def get_door_open_percentage(self):return .671 if self.judge_success() else .668
    def step(self,command):
        self.commands.append(command)
        return [{}],0.,[False],[False],{}


class EndpointHoldTests(unittest.TestCase):
    def run_opening(self,task,budget):
        demo=NS(commands=[(1,{'base':[1.,2.,0.]})])
        step=Step('open','replay_opening',22,dict(endpoint_hold_steps=budget))
        return run_sequence(task,{},[step],{'replay_opening':lambda s:ReplayOpening(task,s,demo)})[0]

    def test_lagging_final_target_can_settle_without_changing_or_resampling_source_prefix(self):
        task=LaggingDoor(3);result=self.run_opening(task,20)
        self.assertTrue(result['success']);self.assertEqual(result['actions'],3)
        metrics=result['steps'][0]['metrics']
        self.assertEqual(metrics['source_commands_executed'],1)
        self.assertEqual(metrics['endpoint_holds_executed'],2)
        self.assertEqual(result['steps'][0]['reason'],'native_opening_success_after_endpoint_hold')
        for command in task.commands:np.testing.assert_array_equal(command['base'],[1.,2.,0.])

    def test_stalled_door_remains_failure_after_fixed_endpoint_budget(self):
        task=LaggingDoor(100);result=self.run_opening(task,20)
        self.assertFalse(result['success']);self.assertEqual(result['actions'],21)
        self.assertEqual(result['steps'][0]['reason'],'source_and_endpoint_hold_exhausted_without_success')

    def test_zero_budget_preserves_strict_replay_and_success_stops_before_any_extra_action(self):
        failed=LaggingDoor(3);result=self.run_opening(failed,0)
        self.assertFalse(result['success']);self.assertEqual(len(failed.commands),1)
        self.assertEqual(result['steps'][0]['reason'],'source_commands_exhausted_without_success')
        successful=LaggingDoor(1);result=self.run_opening(successful,20)
        self.assertTrue(result['success']);self.assertEqual(len(successful.commands),1)

    def test_invalid_or_unbounded_holds_are_rejected(self):
        for budget in (-1,21,1.5,True):
            with self.subTest(budget=budget),self.assertRaises(ValueError):
                self.run_opening(LaggingDoor(1),budget)


if __name__=='__main__':unittest.main()

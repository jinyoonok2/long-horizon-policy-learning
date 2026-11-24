import copy
import unittest

from navigation_opening.sequences.recorded_holds import restore_holds


class RecordedHoldTests(unittest.TestCase):
    def test_fill_omitted_groups_preserving_explicit_commands_and_idle_frame_timing(self):
        commands=[(1,dict(right_gripper=[100.])),(2,{})]
        original=copy.deepcopy(commands)
        targets=[{},dict(base=[1.,2.,3.],right_gripper=[-100.]),dict(base=[4.,5.,6.])]
        restored,audit=restore_holds(commands,targets)
        self.assertEqual(commands,original)
        self.assertEqual(restored,[(1,dict(right_gripper=[100.],base=[1.,2.,3.])),
                                  (2,dict(base=[4.,5.,6.]))])
        self.assertEqual(audit['supplemented_frames'],2)
        self.assertFalse(audit['original_action_noise_recovered'])

    def test_terminal_sentinel_keeps_original_command_without_stale_target_fill(self):
        commands=[(1,dict(base=[1.,2.,3.])),(2,dict(right_gripper=[100.]))]
        restored,audit=restore_holds(commands,[{},dict(base=[1.,2.,3.]),{}])
        self.assertEqual(restored,commands)
        self.assertEqual(audit['unavailable_target_frames'],[2])

    def test_invalid_target_dimensions_nonfinite_values_or_missing_frames_are_rejected(self):
        for targets in [[{}],[{},dict(base=[1.,2.])],[{},dict(base=[0.,0.,float('nan')])],
                        [{},dict(unknown=[0.])]]:
            with self.subTest(targets=targets), self.assertRaises(ValueError):
                restore_holds([(1,{})],targets)


if __name__=='__main__':unittest.main()

import unittest
import numpy as np
from navigation_opening.navdp_training.data import targets

class TargetsTests(unittest.TestCase):
    def test_forward_and_held_terminal(self):
        poses=np.c_[np.arange(31)*.02,np.zeros(31),np.zeros(31)]
        row=targets(poses,0,30)
        np.testing.assert_allclose(row['waypoints'][:6,0],np.arange(1,7)*.1)
        np.testing.assert_allclose(row['waypoints'][6:,0],.6)
        np.testing.assert_allclose(row['actions'][6:],0,atol=1e-7)
        self.assertEqual(row['history'],[-35,-30,-25,-20,-15,-10,-5,0])
    def test_left_positive_and_rotated_goal(self):
        poses=np.c_[np.zeros(31),np.arange(31)*.02,np.full(31,np.pi/2)]
        row=targets(poses,0,30)
        np.testing.assert_allclose(row['waypoints'][:6,0],np.arange(1,7)*.1,atol=1e-7)
        np.testing.assert_allclose(row['waypoints'][:,1],0,atol=1e-7)
        np.testing.assert_allclose(row['goal'],[.6,0,0],atol=1e-7)
    def test_yaw_wrap(self):
        poses=np.array([[0,0,3.13],[0,0,-3.13]])
        row=targets(poses,0,1,stride=1)
        self.assertGreater(row['actions'][0,2],0)
        self.assertLess(row['actions'][0,2],.1)
    def test_no_future_opening_state(self):
        poses=np.c_[np.arange(50)*.02,np.zeros(50),np.zeros(50)]
        row=targets(poses,9,10)
        self.assertEqual(set(row['future']),{10})
    def test_clip_yaw_only(self):
        poses=np.c_[np.zeros(11),np.zeros(11),np.arange(11)*.1]
        with self.assertRaises(ValueError):targets(poses,0,10)
        row=targets(poses,0,10,clip_yaw=True)
        np.testing.assert_allclose(row['actions'][:2,2],1)
        np.testing.assert_allclose(row['waypoints'][1,2],.5)
        with self.assertRaises(ValueError):targets([[0,0,0],[1,0,0]],0,1,stride=1,clip_yaw=True)
    def test_reject_clipped_actions_and_nonfinite(self):
        with self.assertRaises(ValueError):targets([[0,0,0],[1,0,0]],0,1,stride=1)
        with self.assertRaises(ValueError):targets([[0,0,0],[float('nan'),0,0]],0,1)

if __name__=='__main__':unittest.main()

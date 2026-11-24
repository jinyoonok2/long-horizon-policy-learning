import unittest
import numpy as np

from navigation_opening.door_map_audit import door_grids,component_report,side
from navigation_opening.tests.test_start_sampling import GridPlanner


class DoorMapAuditTests(unittest.TestCase):
    def test_added_door_mask_includes_radius_only_in_diagnostic_variant(self):
        planner=GridPlanner((11,11));original=planner.downscaled_grid.copy()
        grids=door_grids(planner,[dict(minimum_xy=[5.,5.],maximum_xy=[5.,5.])],2.)
        np.testing.assert_array_equal(planner.downscaled_grid,original)
        self.assertTrue(grids['current'][5,8])
        self.assertFalse(grids['radius_padded'][5,8])
        self.assertTrue(grids['radius_padded'][0,0])
        self.assertFalse(np.any(grids['radius_padded'] & ~grids['current']))

    def test_closed_door_padding_can_disconnect_false_gap_without_moving_goal(self):
        planner=GridPlanner((9,9));planner._downscaled_grid[:]=False
        planner._downscaled_grid[4,:]=True
        planner._downscaled_grid[1:8,1]=True
        planner._downscaled_grid[1:8,7]=True
        grids=door_grids(planner,[dict(minimum_xy=[4.,1.],maximum_xy=[4.,2.])],2.)
        current,_=component_report(grids['current'],(4,7),[(4,1)])
        padded,_=component_report(grids['radius_padded'],(4,7),[(4,1)])
        self.assertTrue(current['candidate_reachable'][0])
        self.assertTrue(padded['goal_free'])
        self.assertFalse(padded['candidate_reachable'][0])

    def test_side_classification_does_not_equate_opposite_side_with_unreachable(self):
        self.assertEqual(side([1.,0.],[0.,0.],[1.,0.])['side'],1)
        self.assertEqual(side([-1.,0.],[0.,0.],[1.,0.])['side'],-1)
        self.assertEqual(side([.01,0.],[0.,0.],[1.,0.])['side'],0)
        reachable,_=component_report(np.ones((4,4),bool),(1,1),[(1,2)])
        self.assertTrue(reachable['candidate_reachable'][0])


if __name__=='__main__':unittest.main()

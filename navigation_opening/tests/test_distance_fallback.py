import unittest

import numpy as np

from navigation_opening.start_sampling import SamplingLimits,choose,START_SELECTION_POLICY
from navigation_opening.tests.test_start_sampling import GridPlanner


class DistanceFallbackTests(unittest.TestCase):
    def test_two_metre_floor_accepts_two_and_rejects_shorter_map(self):
        self.assertEqual(SamplingLimits().minimum_path_m,2.)
        choice,audit=choose(GridPlanner((1,3)),[0.,0.,0.],lambda p:True)
        self.assertEqual(choice['path_length_m'],2.)
        self.assertEqual(choice['straight_line_m'],2.)
        old,_=choose(GridPlanner((1,3)),[0.,0.,0.],lambda p:True,limits=SamplingLimits(minimum_path_m=3.))
        self.assertIsNone(old)
        choice,audit=choose(GridPlanner((1,2)),[0.,0.,0.],lambda p:True)
        self.assertIsNone(choice);self.assertEqual(audit['reason'],'insufficient_reachable_distance')
        self.assertEqual(audit['candidates'],[])

    def test_farthest_band_and_cell_are_tried_first(self):
        choice,audit=choose(GridPlanner((1,9)),[0.,0.,0.],lambda p:True)
        self.assertEqual(choice['path_length_m'],8.)
        self.assertEqual(audit['candidates'][0]['graph_distance_m'],8.)
        self.assertEqual(audit['selected_distance_band'],{'lower_m':7.,'upper_m':8.})
        self.assertEqual(audit['selection_policy'],START_SELECTION_POLICY)
        self.assertFalse(audit['global_farthest_guaranteed'])
        self.assertTrue(all(b['attempted_candidates']==0 for b in audit['distance_bands'][1:]))

    def test_colliding_long_starts_fall_back_to_shorter_clear_start(self):
        # Every route with x > 2 collides; the complete 2 m route is clear.
        choice,audit=choose(GridPlanner((1,9)),[0.,0.,0.],lambda p:p[0]<=2.)
        self.assertEqual(choice['path_length_m'],2.)
        distances=[c['graph_distance_m'] for c in audit['candidates']]
        self.assertEqual(distances,[8.,7.,6.,5.,4.,3.,2.])
        self.assertTrue(all(c['reason']=='robot_body_collision' for c in audit['candidates'][:-1]))
        self.assertEqual(audit['distance_bands'][-1]['state'],'accepted')
        self.assertEqual(audit['selected_path_length_m'],2.)

    def test_global_budget_reaches_every_occupied_band_when_all_starts_fail(self):
        choice,audit=choose(GridPlanner(),[0.,0.,0.],lambda p:False)
        self.assertIsNone(choice);self.assertEqual(len(audit['candidates']),32)
        self.assertEqual(audit['reason'],'candidate_budget_exhausted')
        bands=audit['distance_bands']
        self.assertEqual([(b['lower_m'],b['upper_m']) for b in bands],[(7.,8.),(6.,7.),(5.,6.),(4.,5.),(3.,4.),(2.,3.)])
        self.assertTrue(all(b['attempted_candidates']>0 for b in bands))
        self.assertEqual(sum(b['candidate_budget'] for b in bands),32)
        self.assertTrue(all(c['state']=='rejected' for c in audit['candidates']))

    def test_seeded_band_search_is_reproducible_and_checks_separated_positions(self):
        def run():return choose(GridPlanner(),[0.,0.,0.],lambda p:False,seed=17)[1]
        first,second=run(),run()
        self.assertEqual(first,second)
        a,b=first['candidates'][:2]
        self.assertEqual(a['distance_band'],b['distance_band'])
        self.assertGreater(np.linalg.norm(np.asarray(a['start_xy'])-b['start_xy']),4.)

    def test_all_rejected_grid_cells_are_distinct_from_budget_exhaustion(self):
        choice,audit=choose(GridPlanner((1,3)),[0.,0.,0.],lambda p:False)
        self.assertIsNone(choice)
        self.assertEqual(audit['reason'],'all_eligible_candidates_rejected')
        self.assertTrue(audit['all_eligible_grid_candidates_checked'])
        self.assertEqual(len(audit['candidates']),1)
        self.assertEqual(audit['distance_bands'][0]['state'],'all_band_nodes_rejected')

    def test_band_width_and_budget_must_be_valid(self):
        for arguments in [dict(distance_band_m=0.),dict(distance_band_m=float('nan')),dict(maximum_candidates=True),dict(maximum_candidates=1.5)]:
            with self.subTest(arguments=arguments),self.assertRaises(ValueError):SamplingLimits(**arguments)


if __name__=='__main__':unittest.main()

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from navigation_opening.sequences import pilot


class CombinedRegressionTests(unittest.TestCase):
    def test_fresh_sampling_keeps_all_baseline_sources_order_and_seeds_without_old_routes(self):
        rows=[dict(source_split='train',valid_trajectory_mask=True,recorded_success=True,
                   task_description='Push the door open' if i<5 else 'Pull the door open',house=i)
              for i in range(10)]
        original=[dict(case_id=f'train_{i:03d}',index=i,seed=42+i,source=row,
                       baseline_inputs={'old_route':'must not be reused'}) for i,row in enumerate(rows)]
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);inventory=root/'sources/demonstrations/molmobot/inventory'
            inventory.mkdir(parents=True)
            (inventory/'train_trajectories.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
            baseline=root/'baseline';baseline.mkdir()
            (baseline/'plan.json').write_text(json.dumps(dict(source_split='train',cases=original)))
            with patch.object(pilot.subprocess,'check_output',return_value='frozen_revision'):
                pilot.freeze(root,root/'new',baseline_run=baseline,resample_all=True,
                             preserve_recorded_holds=True)
            plan=json.loads((root/'new/plan.json').read_text())
            self.assertEqual([(c['case_id'],c['seed'],c['source']) for c in plan['cases']],
                             [(c['case_id'],c['seed'],c['source']) for c in original])
            self.assertTrue(all('baseline_inputs' not in c for c in plan['cases']))
            self.assertEqual(plan['map_clearance_policy'],'live_door_robot_radius_v1')
            self.assertEqual(plan['sampling_limits']['minimum_path_m'],2.)
            self.assertEqual(plan['sampling_limits']['maximum_path_m'],8.)
            self.assertEqual(plan['sampling_limits']['distance_band_m'],1.)
            self.assertEqual(plan['start_selection_policy'],'farthest_distance_bands_with_spatial_spread_v1')
            self.assertTrue(plan['preserve_recorded_holds'])
            self.assertFalse(plan['success_filter_applied']);self.assertFalse(plan['replacement_on_failure'])
            self.assertEqual(json.loads((baseline/'plan.json').read_text())['cases'],original)

    def test_fresh_matched_source_sampling_requires_a_baseline_and_unambiguous_scope(self):
        for arguments in [dict(resample_all=True),dict(resample_all=True,baseline_run='unused',resample_exclusions=True)]:
            with self.subTest(arguments=arguments),self.assertRaises(ValueError):
                pilot.freeze('unused','unused',**arguments)


if __name__=='__main__':unittest.main()

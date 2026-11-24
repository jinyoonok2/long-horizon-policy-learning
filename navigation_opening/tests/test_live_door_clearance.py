from contextlib import ExitStack
from pathlib import Path
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock,patch

import numpy as np

from navigation_opening.door_map_audit import door_grids
from navigation_opening.start_sampling import block_boxes,door_obstacle_mask,choose,SamplingLimits
from navigation_opening.tests.test_start_sampling import GridPlanner


class LiveDoorClearanceTests(unittest.TestCase):
    def test_default_uses_planner_radius_and_matches_audited_grid_without_double_inflation(self):
        planner=GridPlanner((11,11));planner.config.agent_radius=2.
        boxes=[dict(minimum_xy=[5.,5.],maximum_xy=[5.,5.])]
        expected=door_grids(planner,boxes,2.)['radius_padded']
        planner._graph=object();planner._dt=object()
        receipt=block_boxes(planner,boxes)
        np.testing.assert_array_equal(planner.downscaled_grid,expected)
        self.assertEqual(receipt['robot_radius_m'],2.)
        self.assertIsNone(planner._graph);self.assertIsNone(planner._dt)
        block_boxes(planner,boxes)
        np.testing.assert_array_equal(planner.downscaled_grid,expected)

    def test_no_eligible_component_stops_before_any_candidate_path_or_robot_probe(self):
        planner=GridPlanner((9,9));planner.config.agent_radius=2.
        planner._downscaled_grid[:]=False;planner._downscaled_grid[4,:]=True
        planner._downscaled_grid[1:8,1]=True;planner._downscaled_grid[3:6,7]=True
        block_boxes(planner,[dict(minimum_xy=[4.,1.],maximum_xy=[4.,2.])])
        planner._compute_plan=Mock(side_effect=AssertionError('No candidate route should be planned'))
        free=Mock(side_effect=AssertionError('No robot probe should run'))
        choice,audit=choose(planner,[7.,4.,0.],free,limits=SamplingLimits(minimum_path_m=3.))
        self.assertIsNone(choice)
        self.assertEqual(audit['reason'],'insufficient_reachable_distance')
        self.assertEqual(audit['eligible_grid_nodes'],0);self.assertEqual(audit['candidates'],[])
        self.assertLess(audit['maximum_reachable_distance_within_search_m'],3.)
        self.assertEqual(audit['map_clearance']['profile'],'live_door_robot_radius_v1')
        planner._compute_plan.assert_not_called();free.assert_not_called()

    def test_out_of_map_geometry_does_not_wrap_negative_slices_into_free_space(self):
        planner=GridPlanner((5,5))
        mask=door_obstacle_mask(planner,[dict(minimum_xy=[-100.,-100.],maximum_xy=[-90.,-90.])])
        self.assertFalse(mask.any())

    def test_production_clearance_requires_explicit_radius_when_config_is_missing(self):
        planner=GridPlanner();del planner.config
        with self.assertRaisesRegex(ValueError,'agent radius'):block_boxes(planner,[])
        block_boxes(planner,[],robot_radius=0.)

    def test_runtime_geometry_exclusion_runs_no_opening_reference_or_mission(self):
        from navigation_opening.sequences import runtime
        reference={'base':[0.,0.,0.]}
        demo=NS(initial_qpos=reference,commands=[(1,{})],first_success_frame=1,
                config={'robot_config':{'action_noise_config':{'enabled':True}}})
        # dataclasses.replace requires the real source dataclass.
        from navigation_opening.sequences.source import Demonstration
        demo=Demonstration({}, {},demo.config,reference,[0.,0.,0.],{},demo.commands,1)
        episode={'data_split':'train','task':{'door_body_name':'door_a','robot_base_pose':[0.,0.,0.,1.,0.,0.,0.]}}
        sampler=NS(close=Mock());task=NS(get_observations=lambda:[{}],get_door_open_percentage=lambda:0.,replay_initialization_audit={})
        audit=dict(state='no_valid_start',reason='insufficient_reachable_distance',candidates=[],eligible_grid_nodes=0)
        kinds=[]
        def execute(task,obs,steps,*args,**kwargs):
            kinds.extend(s.kind for s in steps)
            if any(s.kind!='align' for s in steps):raise AssertionError('Opening must not run after geometry exclusion')
            return {'success':True}
        def select(planner,goal,*args,**kwargs):
            np.testing.assert_array_equal(goal,np.zeros(3))
            return None,audit
        replacements=dict(read=lambda row:demo,export=lambda *args,**kwargs:(episode,{}),
            feasible_posture=lambda *args:(reference,{}),alignment=lambda *args:(True,{}),
            snapshot=lambda *args:(reference,{}),episode_with_posture=lambda *args:episode,
            execute=execute,physics_identity=lambda task:None,assert_same_physics=lambda *args:None,
            base_xyyaw=lambda task:np.array([1e-7,-1e-7,8e-8]),collision_probe=lambda task:lambda p:True,
            AStarExecutor=lambda *args:NS(planner=NS()),live_door_boxes=lambda task:[],
            block_boxes=lambda *args:None,choose=select,preview=lambda *args:None)
        with tempfile.TemporaryDirectory() as directory,ExitStack() as stack:
            for name,value in replacements.items():stack.enter_context(patch.object(runtime,name,value))
            stack.enter_context(patch.object(runtime.environment,'load',return_value=(sampler,task,{})))
            folder=Path(directory)/'case';result=runtime.run({},folder,'unused')
            self.assertEqual(result['state'],'no_valid_navigation_start')
            self.assertIsNone(result['reference_success'])
            self.assertEqual(result['reference_validation'],'not_run_geometry_excluded')
            self.assertEqual(result['opening_commands_executed'],0)
            self.assertEqual(kinds,['align'])
            self.assertFalse((folder/'reference').exists());self.assertFalse((folder/'mission').exists())
        sampler.close.assert_called_once()


if __name__=='__main__':unittest.main()

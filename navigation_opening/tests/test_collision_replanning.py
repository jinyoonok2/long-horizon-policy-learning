from types import SimpleNamespace as NS
import unittest

import numpy as np

from navigation_opening.collision_replanning import CollisionReplanner,ReplanLimits,collision_contacts
from navigation_opening.heading_paths import HEADING_MODE,pose_probes
from navigation_opening.start_sampling import choose,SamplingLimits,collision_probe
from navigation_opening.tests.test_start_sampling import GridPlanner


class CollisionReplanningTests(unittest.TestCase):
    def test_contact_feedback_reroutes_the_same_candidate_and_keeps_all_sweeps_clear(self):
        limits=SamplingLimits(minimum_path_m=3.,maximum_path_m=20.,maximum_candidates=1)
        baseline,_=choose(GridPlanner((9,9)),[1.,1.,0.],lambda p:True,seed=2,limits=limits,heading_mode=HEADING_MODE)
        path=np.asarray(baseline['waypoints']);bad=path[len(path)//2]
        def free(pose):return np.linalg.norm(pose[:2]-bad)>.2
        free.last_contacts=[dict(robot_body='arm',obstacle_body='wall')]
        choice,audit=choose(GridPlanner((9,9)),[1.,1.,0.],free,seed=2,limits=limits,
                            heading_mode=HEADING_MODE,collision_replanning=True)
        self.assertIsNotNone(choice)
        np.testing.assert_allclose(choice['navigation_start'][:2],baseline['navigation_start'][:2])
        self.assertEqual(len(audit['candidates']),1)
        self.assertGreater(len(audit['candidates'][0]['route_attempts']),1)
        self.assertTrue(audit['collision_replanning']['blocked_regions'])
        first=audit['candidates'][0]['route_attempts'][0]
        self.assertEqual(first['collision_contacts'],free.last_contacts)
        self.assertTrue(all(free(p) for p in pose_probes(choice['pose_waypoints'],limits)))

    def test_endpoint_and_global_budget_protection_do_not_remove_valid_goal(self):
        planner=GridPlanner();limits=ReplanLimits(maximum_blocked_regions=1)
        replan=CollisionReplanner(planner,limits)
        original=planner.downscaled_grid.copy()
        refusal=replan.block([1.,1.,0.],(1,1),(10,10))
        self.assertFalse(refusal['applied']);np.testing.assert_array_equal(planner.downscaled_grid,original)
        self.assertTrue(replan.block([5.,5.,0.],(1,1),(10,10))['applied'])
        changed=planner.downscaled_grid.copy()
        self.assertFalse(replan.block([7.,7.,0.],(1,1),(10,10))['applied'])
        np.testing.assert_array_equal(planner.downscaled_grid,changed)
        self.assertIn((1,1),planner.graph);self.assertIn((10,10),planner.graph)

    def test_replanning_never_accepts_a_colliding_route_or_exceeds_candidate_budget(self):
        limits=SamplingLimits(maximum_candidates=2)
        choice,audit=choose(GridPlanner(),[1.,1.,0.],lambda p:False,seed=7,limits=limits,
                            heading_mode=HEADING_MODE,collision_replanning=True)
        self.assertIsNone(choice);self.assertLessEqual(len(audit['candidates']),2)
        self.assertTrue(all(len(c['route_attempts'])<=4 for c in audit['candidates']))
        self.assertLessEqual(len(audit['collision_replanning']['blocked_regions']),12)

    def test_named_mujoco_contacts_preserve_live_state_and_exclude_floor(self):
        import mujoco
        model=mujoco.MjModel.from_xml_string('''<mujoco><worldbody>
          <body name="floor"><geom name="floor_geom" type="plane" size="3 3 .1"/></body>
          <body name="robot_0/base" pos="0 0 .15"><joint name="x" type="slide" axis="1 0 0"/>
          <joint name="y" type="slide" axis="0 1 0"/><joint name="yaw" type="hinge" axis="0 0 1"/>
          <geom name="robot_shell" type="box" size=".2 .2 .2" mass="1"/></body>
          <body name="wall"><geom name="wall_geom" type="box" pos="1 0 .2" size=".2 .2 .2"/></body>
          </worldbody></mujoco>''')
        data=mujoco.MjData(model);mujoco.mj_forward(model,data)
        class Base:
            @property
            def pose(self):
                result=np.eye(4);result[:2,3]=data.qpos[:2];result[2,3]=.15
                return result
            @pose.setter
            def pose(self,value):data.qpos[:2]=value[:2,3]
        view=NS(base=Base())
        def collision(view,pose):
            view.base.pose=pose;data.time+=1.;data.qvel[:]=4.
            mujoco.mj_forward(model,data)
            return bool(collision_contacts(model,data))
        task=NS(env=NS(mj_model=model,mj_datas=[data],robots=[NS(robot_view=view)],check_if_robot_collision_at_base_pose=collision))
        probe=collision_probe(task)
        self.assertFalse(probe([1.,0.,0.]))
        self.assertTrue(probe.last_contacts)
        self.assertEqual(probe.last_contacts[0]['robot_geom'],'robot_shell')
        self.assertEqual(probe.last_contacts[0]['obstacle_geom'],'wall_geom')
        self.assertTrue(all(c['obstacle_root']=='wall' for c in probe.last_contacts))
        np.testing.assert_array_equal(data.qpos,[0.,0.,0.]);np.testing.assert_array_equal(data.qvel,[0.,0.,0.])
        self.assertEqual(data.time,0.)
        self.assertTrue(probe([0.,0.,0.]));self.assertEqual(probe.last_contacts,[])


if __name__=='__main__':unittest.main()

"""Adapter and continuous-physics checks; these do not execute a learned policy."""

from types import SimpleNamespace as NS
import math
import unittest
from unittest.mock import patch
import numpy as np

from navigation_opening.native import (AStarExecutor, MolmoBotExecutor, angle_delta,
                                       relative_base_action, validate_controls)
from navigation_opening.runner import drive
from navigation_opening.coordinator import Limits


class NativeAdapterTests(unittest.TestCase):
    def test_world_joint_deltas_are_bounded_and_yaw_uses_short_path(self):
        action=relative_base_action([0.,0.,math.pi-.01],[1.,0.,-math.pi+.01])
        np.testing.assert_allclose(action["base"],[.05,0.,.02],atol=1e-8)
        self.assertAlmostEqual(angle_delta(-math.pi+.01,math.pi-.01),.02)

    def test_control_modes_must_match_native_policy_semantics(self):
        modes=dict(base="holo_joint_rel_planar_position",arm="joint_rel_position",
                   gripper="joint_position",head=None,torso="height")
        task=NS(config=NS(robot_config=NS(command_mode=modes)))
        validate_controls(task)
        modes['base']='holo_joint_planar_position'
        with self.assertRaisesRegex(ValueError,"base"):
            validate_controls(task)

    def test_native_astar_core_plans_without_gpu_or_scene_assets(self):
        from molmo_spaces.configs.policy_configs import AStarNavToObjPolicyConfig
        from molmo_spaces.planner.astar_planner import AStarPlanner, AStarPlannerConfig

        class Map:
            px_per_m=20
            occupancy=np.ones((80,80),dtype=bool)
            def pos_m_to_px(self,p):return np.asarray([p[1]*20+20,p[0]*20+20])
            def pos_px_to_m(self,p):return np.column_stack(((p[:,1]-20)/20,(p[:,0]-20)/20))

        planner=AStarPlanner(AStarPlannerConfig(downscale_factor=2),"unused_procthor.xml")
        planner._map=Map()
        pose=np.eye(4);pose[:2,3]=[.2,.2]
        path=planner.motion_plan(np.array([1.,1.,0.]),NS(base=NS(pose=pose)))
        self.assertIsNotNone(path)
        self.assertLess(np.linalg.norm(path[-1]-[1.,1.]),.15)

    def test_astar_cannot_hide_an_invalid_start_by_snapping_to_distant_free_space(self):
        pose=np.eye(4)
        task=NS(env=NS(robots=[NS(robot_view=NS(base=NS(pose=pose)))]))
        planner=NS(motion_plan=lambda target, view:np.array([[.8,0.],[1.,0.]]))
        executor=AStarExecutor(task,"door_a",[1.,0.,0.],planner=planner)
        with self.assertRaisesRegex(RuntimeError,"navigation start"):
            executor.activate("door_a")
        self.assertIsNone(executor.path)

    def test_map_renderer_receives_the_native_environment_egl_device(self):
        from molmo_spaces.configs.policy_configs import AStarNavToObjPolicyConfig
        task=NS(env=NS(current_model_path="procthor_scene.xml"))
        with patch("molmo_spaces.utils.scene_maps.ProcTHORMap.from_mj_model_path", return_value=object()) as render:
            with patch.dict("os.environ", {"MUJOCO_EGL_DEVICE_ID":"2"}):
                AStarExecutor(task,"door_a",[1.,0.,0.])
        self.assertEqual(render.call_args.kwargs["device_id"],2)

    def test_continuous_mujoco_handoff_resets_policy_only(self):
        import mujoco
        model=mujoco.MjModel.from_xml_string('''<mujoco><option timestep="0.002" gravity="0 0 0"/>
          <worldbody><body><joint name="x" type="slide" axis="1 0 0" damping="10"/>
          <joint name="y" type="slide" axis="0 1 0" damping="10"/>
          <joint name="yaw" type="hinge" axis="0 0 1" damping="10"/>
          <geom type="box" size=".1 .1 .1" mass="1"/></body>
          <body pos="2 0 0"><joint name="door" type="hinge" axis="0 0 1" damping="3"/>
          <geom type="box" size=".1 .3 .5" mass="1"/></body></worldbody>
          <actuator><position joint="x" kp="100"/><position joint="y" kp="100"/>
          <position joint="yaw" kp="100"/><position joint="door" kp="100"/></actuator></mujoco>''')
        data=mujoco.MjData(model)

        class View:
            @property
            def base(self):
                pose=np.eye(4);c,s=np.cos(data.qpos[2]),np.sin(data.qpos[2])
                pose[:2,:2]=[[c,-s],[s,c]];pose[:2,3]=data.qpos[:2]
                return NS(pose=pose)

        class OpeningPolicy:
            def __init__(self, config, task):self.first=None
            def reset(self):self.first=None
            def get_action(self, observation):
                if self.first is None:self.first=observation["base"].copy()
                return {"door":1.}

        class Task:
            def __init__(self):
                self.resets=0
                self._registered_policy=None
                self.env=NS(robots=[NS(robot_view=View())],mj_datas=[data])
                self.config=NS(task_config=NS(door_body_name="door_a"),
                               policy_config=NS(policy_cls=OpeningPolicy))
            def judge_success(self):return data.qpos[3]>.67
            def register_policy(self, policy):
                raise AssertionError("Door-task policy attachment would implicitly reset physics")
            def get_door_open_percentage(self):return float(data.qpos[3])
            def observation(self):return {"base":data.qpos[:3].copy()}
            def step(self,action):
                if "base" in action:data.ctrl[:3]=data.qpos[:3]+action["base"]
                if "door" in action:data.ctrl[3]=action["door"]
                for _ in range(50):mujoco.mj_step(model,data)
                return [self.observation()],0.,[False],[False],{}

        task=Task()
        path_planner=NS(motion_plan=lambda target,view:np.array([[0.,0.],[.6,0.]]))
        nav=AStarExecutor(task,"door_a",[.6,0.,0.],planner=path_planner)
        opener=MolmoBotExecutor(task,"door_a","unused_checkpoint",42)
        case=dict(target="door_a",instruction="Open door A",approach_pose=[.6,0.,0.])
        report=drive(task,task.observation(),case,nav,opener,limits=Limits(total_actions=150))
        self.assertTrue(report['full_chain_success'])
        self.assertGreater(report['navigation_actions'],0)
        self.assertGreater(report['opening_actions'],0)
        self.assertEqual(task.resets,0)
        self.assertTrue(opener.handoffs[0]['physics_preserved'])
        self.assertIs(task._registered_policy, opener.policy)
        self.assertGreater(opener.handoffs[0]['sim_time'],0.)
        self.assertLess(abs(opener.policy.first[0]-.6),.08)


if __name__ == "__main__":
    unittest.main()

from types import SimpleNamespace as NS
import unittest
import numpy as np
from navigation_opening.hierarchy.adapters import drive_with_executors,native_registry
from navigation_opening.hierarchy.planners import FixedPlanner
from navigation_opening.native import AStarExecutor,MolmoBotExecutor
from navigation_opening.tests.test_hierarchy import observation


class NativeHierarchyTests(unittest.TestCase):
    def test_existing_astar_and_molmobot_adapter_share_reached_observation_and_physics(self):
        data=NS(time=0.,qpos=np.zeros(4),qvel=np.zeros(4),ctrl=np.zeros(4))
        class View:
            @property
            def base(self):
                pose=np.eye(4);pose[:2,3]=data.qpos[:2];return NS(pose=pose)
        class Policy:
            def __init__(self,config,task):self.first=None
            def reset(self):self.first=None
            def get_action(self,obs):
                if self.first is None:self.first=obs['qpos']['base'].copy()
                return {'door':.8}
        modes=dict(base='holo_joint_rel_planar_position',arm='joint_rel_position',gripper='joint_position',head=None,torso='height')
        class Task:
            def __init__(self):
                self.config=NS(task_config=NS(door_body_name='door_a'),robot_config=NS(command_mode=modes),
                               policy_config=NS(policy_cls=Policy))
                self.env=NS(robots=[NS(robot_view=View())],mj_datas=[data],check_robot_collision_in_current_pose=lambda:False)
            def judge_success(self):return data.qpos[3]>.67
            def get_door_open_percentage(self):return float(data.qpos[3])
            def observation(self):
                obs=observation();obs['qpos']['base']=data.qpos[:3].copy();return obs
            def step(self,command):
                if 'base' in command:data.qpos[:3]+=command['base']
                if 'door' in command:data.qpos[3]=command['door']
                data.time+=.1
                return [self.observation()],0.,[False],[False],{}
            def reset(self):raise AssertionError('A high-level switch must not reset the task')
        task=Task();case=dict(target='door_a',instruction='Navigate and open',approach_pose=[1.,0.,0.])
        nav=AStarExecutor(task,'door_a',case['approach_pose'],planner=NS(motion_plan=lambda *args:np.array([[0.,0.],[1.,0.]])))
        opener=MolmoBotExecutor(task,'door_a','fixture_checkpoint',42)
        result,_=drive_with_executors(task,task.observation(),case,nav,opener,FixedPlanner())
        self.assertTrue(result['full_chain_success']);self.assertGreater(result['navigation_actions'],0)
        self.assertGreater(opener.policy.first[0],.9)
        self.assertTrue(opener.handoffs[0]['physics_preserved'])
        self.assertFalse(result['recorded_opening_replay'])
        self.assertFalse(result['observation_only_system'])
        modes['base']='holo_joint_planar_position'
        with self.assertRaises(ValueError):native_registry(task,case,nav,opener)
